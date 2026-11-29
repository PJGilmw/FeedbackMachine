# -*- coding: utf-8 -*-
"""Drop-in, faster variant of :class:`FeedbackMachine.machine.FeedbackMachine`.

This module makes one change relative to :mod:`FeedbackMachine.machine`: the
per-time-step, per-feedback LCA (``FeedbackMachine._run_feedback_step_lca``)
no longer goes through ``bw_timex.TimexLCA`` -- see "Why this is safe" below.

Everything else — stock/feedback driver level bookkeeping, the instantaneous coupling
matrix ``R``, the one-off final impact assembly
(``prepare_computation_total_feedback_impact`` /
``compute_impact_feedback_dynamic`` / ``compute_impact_feedback_static_methods``)
— is inherited unchanged from :class:`~FeedbackMachine.machine.FeedbackMachine`.

Why this is safe
-----------------
Within a single call to ``_run_feedback_step_lca``, the temporalized feedback
foreground only ever has activities at *one* absolute date (``dict_effects[...]
["time steps"] = [0]``). The only thing that is genuinely "dynamic" about that
one LCA is therefore not a multi-date graph — it is simply: which background
database vintage(s) apply on that date, and how they should be blended.
``TimexLCA.build_timeline()`` answers that question by doing a full
priority-first graph traversal over the *entire* reachable supply chain (which,
against a full ecoinvent-scale background, dominates the runtime), even though
the answer for a single-date foreground reduces to a couple of numbers per
background link.

``TimexLCA`` builds its background blend as a per-producer linear combination
of that producer's *unit* LCI computed independently in each bracketing static
background database, weighted by linear proximity in time
(``TimelineBuilder.get_weights_for_interpolation_between_nearest_years`` /
``bw_timex.utils.linear_interpolation_weights``). Because LCA is linear and the
interpolation is only ever applied at the foreground/background frontier (the
default, non-``traverse_background`` behaviour also used by
``machine.FeedbackMachine``), running the *entire* small feedback demand once
per bracketing vintage and linearly combining the two resulting inventories is
mathematically equivalent to that per-producer blend — see the module-level
derivation in the package documentation / commit message for the algebra.
That is exactly what :meth:`FeedbackMachineFaster._run_interpolated_background_lca`
does, using a plain ``bw2calc.LCA`` instead of ``TimexLCA``.

Assumption
----------
Like ``TimexLCA.add_full_interdatabase_activity_mapping``, cross-vintage
relinking here identifies "the same activity" across background databases by
``(name, reference product, location)``, not by activity *code* — premise
superstructure databases do not guarantee stable codes for every activity
(e.g. a restructured market or supplier can get a new code in a given
scenario/year), but do preserve this triplet for the activities the
foreground actually links to. If a linked activity has no match in a
bracketing vintage, :meth:`FeedbackMachineFaster._relink_foreground_to_background`
raises a ``ValueError`` naming the missing ``(name, reference product,
location)`` and the vintage database that lacks it.

Why there is no automatic multiprocessing
------------------------------------------
Earlier versions of this module ran each time step's independent
per-feedback LCA *solves* in parallel worker processes (first via Ray, then
via a plain ``concurrent.futures.ProcessPoolExecutor``). Both were
abandoned: bw2data's project metadata (``databases.json`` and friends) is
stored as plain JSON files with no cross-process locking (see
``bw2data/fatomic.py`` / ``bw2data/serialization.py``). Every worker process
independently calls ``bd.projects.set_current(...)`` to open the shared
project, and ``SerializedDict.load()`` has a fallback that, on *any*
transient read failure (e.g. catching another process mid-write), silently
replaces the in-memory metadata with ``{}`` and immediately flushes that
empty dict back to disk::

    def load(self):
        try:
            self.data = self.deserialize()
        except IOError:
            self.data = {}
            self.flush(signal=False)   # persists the empty dict immediately

This isn't a hypothetical: it was reproduced in practice and wiped an entire
project's database registry (``bd.databases`` reduced to ``{}``) while
leaving the underlying SQLite rows untouched -- recoverable, but only
because the raw activity/exchange data happened to survive; the registry
pointing to it did not. Guarding the code *this package* controls (e.g. with
a ``multiprocessing.Lock`` around every ``bc.LCA(...)`` construction) cannot
close this hole, because the vulnerable call
(``bd.projects.set_current(...)``) happens inside bw2data itself, unlocked,
at the top of every worker process, before any of our own code runs. Making
this genuinely safe would mean patching bw2data's metadata layer, not this
package. See git history (``machine_parallel.py``, ``machine_ray_tasks.py``,
both now unused) for the two abandoned designs.

Given that risk, and that the achievable speedup is capped by Amdahl's law
(the sequential per-time-step bookkeeping can't be parallelized, only the
per-feedback solves within a step), this module now always runs strictly
sequentially, in a single process -- identical in structure to
:class:`~FeedbackMachine.machine.FeedbackMachine`, just without ``TimexLCA`` in
the hot loop.
"""

import logging
from bisect import bisect_left
from collections import defaultdict
from typing import Optional

import numpy as np
import pandas as pd

from .machine import FeedbackMachine, FeedbackMatrixGenerator

try:
    import bw2data as bd
    import bw2calc as bc
    from bw2data.backends.schema import ActivityDataset as AD
    _BRIGHTWAY_IMPORT_ERROR: Optional[ImportError] = None
except ImportError as _exc:  # pragma: no cover - exercised only without Brightway
    bd = bc = AD = None
    _BRIGHTWAY_IMPORT_ERROR = _exc

logger = logging.getLogger("FeedbackMachine")


def _require_brightway() -> None:
    if bd is None:
        raise ImportError(
            "The FeedbackMachine engine requires the Brightway stack "
            "(bw2data, bw2calc). Install the package's dependencies "
            "(e.g. `pip install -e .`) in a Brightway environment."
        ) from _BRIGHTWAY_IMPORT_ERROR


def _linear_interpolation_weights(date, sorted_dates: tuple) -> dict:
    """Return ``{date: weight}`` linear-interpolation weights for ``date``.

    ``sorted_dates`` is an ascending tuple of the available background-database
    dates. Weight is split between the two nearest bracketing dates,
    proportional to temporal proximity; if ``date`` is on or outside the range
    of ``sorted_dates``, the single nearest in-range date gets weight 1.

    Deliberately reimplemented locally (rather than imported from bw_timex)
    so this module only depends on ``bw2data``/``bw2calc`` at solve time, not
    on bw_timex's internals. The rule mirrors
    ``bw_timex.utils.linear_interpolation_weights`` exactly.
    """
    if not sorted_dates:
        return {}

    position = bisect_left(sorted_dates, date)

    if position < len(sorted_dates) and sorted_dates[position] == date:
        return {sorted_dates[position]: 1}
    if position == 0:
        return {sorted_dates[0]: 1}
    if position == len(sorted_dates):
        return {sorted_dates[-1]: 1}

    closest_lower = sorted_dates[position - 1]
    closest_higher = sorted_dates[position]
    weight = int((date - closest_lower).total_seconds()) / int(
        (closest_higher - closest_lower).total_seconds()
    )
    return {closest_lower: round(1 - weight, 3), closest_higher: round(weight, 3)}


class FeedbackMachineFaster(FeedbackMachine):
    """:class:`~FeedbackMachine.machine.FeedbackMachine` with a non-TimexLCA hot loop.

    Use exactly like :class:`~FeedbackMachine.machine.FeedbackMachine` — same input
    dictionary, same ``propagate()`` / ``get_results()`` / impact-assembly API.
    Always runs sequentially, in a single process -- see the module
    docstring's "Why there is no automatic multiprocessing" section.
    """

    def _run_feedback_step_lca(self, feedback_key, dict_effects, absolute_time, suffix_extra=""):
        """Build the temporalized feedback db for one feedback at one time step and run it.

        Identical to ``FeedbackMachine._run_feedback_step_lca`` except for the
        final LCA call: a plain, background-interpolated ``bw2calc.LCA`` is used
        instead of ``bw_timex.TimexLCA``.
        """
        feedback = self.feedbacks[feedback_key]
        year = str(absolute_time.year)
        suffix = feedback["suffix"] + year + suffix_extra
        fu_name = feedback["functional_unit_name"] + suffix
        output_db_name = feedback["foreground_name"] + suffix

        # Only the present time step.
        for key in dict_effects:
            dict_effects[key]["time steps"] = [0]

        self._build_temporal_database(feedback, fu_name, output_db_name, dict_effects, suffix, absolute_time)

        emissions = self._run_interpolated_background_lca(output_db_name, fu_name, absolute_time)
        self._discard_step_database(output_db_name)  # no-op unless settings["delete_step_databases"]
        return emissions

    def _build_temporal_database(self, feedback, fu_name, output_db_name, dict_effects, suffix, absolute_time) -> None:
        """Build the per-step temporalized foreground database.

        Extracted as its own method (pure extraction, no behavior change) to
        isolate this write-heavy step from the bookkeeping in
        :meth:`_run_feedback_step_lca` around it.
        """
        converter = FeedbackMatrixGenerator(
            dict_effects=dict_effects,
            exogenous_vars=feedback["exogenous_dict"],
            functional_unit_name=fu_name,
            foreground_db=feedback["foreground_name"],  # original static database
            output_db_name=output_db_name,  # new version
            suffix=suffix,  # common to all activities, avoids code duplicates across databases
            initial_time_db=absolute_time,
            initial_time_start=self.first_emission_time,
            common_time_step=self.common_time_step,
            suffix_base_copyact=self.settings["suffix_base_copyact"],
        )
        converter.create_temporal_database()

    def _background_weights_for_date(self, absolute_time) -> dict:
        """Which background database(s) apply at ``absolute_time``, and their weight.

        Mirrors what ``TimexLCA.build_timeline(interpolation_type="linear")``
        would resolve for a node dated ``absolute_time``: the two vintages
        bracketing that date, weighted by linear proximity (or a single vintage
        with weight 1 if ``absolute_time`` is on or outside the vintage range).
        """
        dates_to_dbs = defaultdict(list)
        for db_name, date in self.background_dbs_list.items():
            dates_to_dbs[date].append(db_name)

        sorted_dates = tuple(sorted(dates_to_dbs))
        weights_by_date = _linear_interpolation_weights(absolute_time, sorted_dates)

        weights_by_db = {}
        for date, weight in weights_by_date.items():
            for db_name in dates_to_dbs[date]:
                weights_by_db[db_name] = weights_by_db.get(db_name, 0.0) + weight
        return weights_by_db

    def _background_activity_index(self, db_name: str) -> dict:
        """``{(name, reference product, location): code}`` for every activity in ``db_name``.

        Built once per background database and cached for the whole
        propagation (not just one call). Reads only the scalar
        ``ActivityDataset`` columns (no pickled-data unpickling), the same
        trick ``bw_timex`` uses for its own node cache (see
        ``bw_timex.helper_classes.LazyActivity``) to keep this cheap even for
        an ecoinvent-scale database.
        """
        cache = self.__dict__.setdefault("_bg_activity_index_cache", {})
        if db_name not in cache:
            rows = (
                AD.select(AD.name, AD.product, AD.location, AD.code)
                .where(AD.database == db_name)
                .tuples()
            )
            cache[db_name] = {(name, product, location): code for name, product, location, code in rows}
        return cache[db_name]

    def _relink_foreground_to_background(self, output_db_name, target_bg_db) -> None:
        """Point every foreground exchange that targets a background database at ``target_bg_db``.

        The feedback foreground's cross-database technosphere links are created
        once, in :meth:`FeedbackMatrixGenerator.create_foreground_db`, still
        pointing at whatever background database the original static foreground
        was built against. This retargets them to the requested vintage by
        matching ``(name, reference product, location)`` — the same key
        ``TimexLCA.add_full_interdatabase_activity_mapping`` uses to identify
        "the same activity" across background vintage databases (activity
        *codes* are not guaranteed to be stable across premise superstructure
        databases, e.g. when a market or supplier is restructured for a given
        scenario/year).
        """
        fg_db = bd.Database(output_db_name)
        target_index = self._background_activity_index(target_bg_db)
        for act in fg_db:
            for exc in act.exchanges():
                if exc["type"] != "technosphere":
                    continue
                in_db, in_code = exc["input"]
                if in_db == output_db_name or in_db == target_bg_db:
                    continue
                if in_db not in self.background_dbs_list:
                    continue  # not a recognized background link; leave untouched

                source_act = bd.Database(in_db).get(in_code)
                key = (source_act.get("name"), source_act.get("reference product"), source_act.get("location"))
                target_code = target_index.get(key)
                if target_code is None:
                    raise ValueError(
                        f"No activity matching (name, reference product, location)={key} "
                        f"found in background database '{target_bg_db}' (looked up from "
                        f"exchange currently linked to ('{in_db}', '{in_code}')). "
                        "TimexLCA relies on this same match to relink activities across "
                        "background vintages; check that the vintage databases were "
                        "generated consistently (e.g. from the same premise run)."
                    )
                exc["input"] = (target_bg_db, target_code)
                exc.save()

    def _run_interpolated_background_lca(self, output_db_name, fu_name, absolute_time) -> pd.DataFrame:
        """Run the small feedback foreground against the interpolated background.

        Solves one plain ``bw2calc.LCA`` per background vintage bracketing
        ``absolute_time`` and linearly combines the resulting inventories with
        the same weights ``TimexLCA`` would use. Returns a ``(date, flow,
        amount)`` DataFrame in the same shape as
        ``TimexLCA.dynamic_inventory_df.groupby(["date", "flow"])["amount"].sum()``,
        which is what the rest of :class:`FeedbackMachine` expects.
        """
        _require_brightway()

        weights = self._background_weights_for_date(absolute_time)
        demand = {(output_db_name, fu_name): 1}

        combined_frames = []
        for bg_db_name, weight in weights.items():
            if weight == 0:
                continue

            lca = self._relink_and_construct_lca(output_db_name, bg_db_name, fu_name, demand)
            lca.lci()

            inventory_amounts = np.asarray(lca.inventory.sum(axis=1)).ravel()
            nonzero_rows = inventory_amounts.nonzero()[0]

            combined_frames.append(pd.DataFrame({
                "date": [absolute_time] * len(nonzero_rows),
                "flow": [lca.dicts.biosphere.reversed[r] for r in nonzero_rows],
                "amount": inventory_amounts[nonzero_rows] * weight,
            }))

        if not combined_frames:
            return pd.DataFrame({"date": [], "flow": [], "amount": []})

        return (
            pd.concat(combined_frames, ignore_index=True)
              .groupby(["date", "flow"], as_index=False)["amount"]
              .sum()
        )

    def _relink_and_construct_lca(self, output_db_name, bg_db_name, fu_name, demand):
        """Relink the foreground to ``bg_db_name`` and construct the ``bc.LCA`` for it.

        Extracted as its own method for the same reason as
        :meth:`_build_temporal_database`: it's the one remaining write-heavy
        step here -- relinking writes exchanges, and constructing
        ``bc.LCA(...)`` itself calls bw2data's ``prepare_lca_inputs()`` ->
        ``databases.clean()``, another metadata write.
        ``.lci()`` is deliberately called by the caller, not here: it only
        reads already-processed datapackage files and solves in memory,
        touching no bw2data metadata.
        """
        self._relink_foreground_to_background(output_db_name, bg_db_name)
        return bc.LCA(demand, self.method)
