# -*- coding: utf-8 -*-
"""Core feedback-propagation engine for :mod:`FeedbackMachine`.

This module contains the two classes that drive the computation:

* :class:`FeedbackMachine` — propagates environmental feedbacks over time from an
  initial elementary-flow perturbation, tracking feedback driver level/demand stocks and
  emitting a time-resolved inventory, then assembles the total (dynamic or static)
  characterized impact.
* :class:`FeedbackMatrixGenerator` — builds, for a single time step, the
  temporalized Brightway foreground database encoding the feedback effects
  (efficiency modifications and induced demands) used by :class:`FeedbackMachine`.


"""

import copy
import logging
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from scipy.sparse import csr_matrix, hstack

# The engine relies on the Brightway stack. Import it lazily-tolerantly so that
# the pure-Python parts of the package (responses, input validation) remain
# importable — and testable in CI — even without a full Brightway install. The
# engine methods call :func:`_require_brightway` and fail with a clear message if
# the stack is missing.
try:
    import bw2data as bd
    import bw2calc as bc
    from bw_temporalis import TemporalDistribution
    from bw_timex import TimexLCA
    from bw_timex.utils import add_temporal_distribution_to_exchange
    _BRIGHTWAY_IMPORT_ERROR: Optional[ImportError] = None
except ImportError as _exc:  # pragma: no cover - exercised only without Brightway
    bd = bc = TimexLCA = TemporalDistribution = add_temporal_distribution_to_exchange = None
    _BRIGHTWAY_IMPORT_ERROR = _exc

# tqdm is optional; used only for the progress bar in propagate(). Plain
# tqdm.std (not tqdm.auto) deliberately: tqdm.auto switches to the
# ipywidgets-based tqdm.notebook bar whenever it detects an IPython kernel
# (IPKernelApp in the config) -- true for Spyder's console as well as real
# Jupyter, but Spyder doesn't render ipywidgets, so that bar silently never
# appears there. Plain tqdm's text bar works identically in Spyder, plain
# terminals, and Jupyter notebook/Lab output cells.
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None


logger = logging.getLogger("FeedbackMachine")


class RunawayFeedbackError(RuntimeError):
    """Raised when the feedback propagation diverges. Four independent,
    unrelated failure modes are detected and all raise this:

    1. *Within-year*, numerical divergence: the instantaneous coupling matrix
       ``(I - R)`` for a single time step is either exactly singular, or so
       ill-conditioned (see :data:`_MAX_COUPLING_CONDITION_NUMBER`) that
       solving it is no longer numerically meaningful.
    2. *Within-year*, physical divergence: ``(I - R)`` can be perfectly
       well-conditioned -- nowhere near triggering (1) -- while ``R``'s
       spectral radius has already crossed 1, the exact point past which the
       within-year cascade of feedback reflections stops being a convergent
       series. The closed-form solve still returns *a* unique answer, it just
       no longer represents anything a converging physical process could
       produce, and can come out sign-flipped or otherwise nonsensical. See
       :data:`_MAX_SPECTRAL_RADIUS` -- unlike (1), this is an exact
       mathematical boundary, not a numerical-precision margin.
    3. *Between-year*, astronomical divergence: no single year's ``(I - R)`` is
       ever singular or even particularly ill-conditioned, but each year's
       output feeds the next year's input (via the feedback driver level/demand stocks),
       and that recursion compounds until some value reaches an outright
       implausible magnitude -- the discrete-time equivalent of an unstable
       ``x[n+1] = a * x[n]`` with ``|a| > 1``, caught once it's obviously out
       of hand. See :data:`_MAX_PROPAGATED_MAGNITUDE`.
    4. *Between-year*, sustained exponential growth: the same compounding
       recursion as (3), but caught by its growth *rate* rather than by
       waiting for an astronomical magnitude -- a trend can climb for years at
       an individually unremarkable scale (tens, then hundreds...) before (3)
       would ever fire. See :data:`_MAX_GROWTH_RATIO`.

    Every raise site prints a full diagnostic report (the trailing feedback driver level/
    emissions trajectory, and whatever of the coupling-matrix condition
    estimate/spectral radius / this step's largest flows is available) before
    raising -- see :meth:`FeedbackMachine._raise_runaway`.
    """


# Threshold on np.linalg.cond(I - R) above which the instantaneous-coupling
# solve is treated as diverged rather than merely large. float64 carries
# ~15-16 significant decimal digits; a condition number here already means
# several digits of precision are lost, and in practice the values seen at
# this point are astronomically past any physically plausible feedback
# response (see RunawayFeedbackError's raise site for the full rationale) --
# 1e8 leaves a wide margin below outright numerical garbage while still
# catching this failure mode well before it does.
_MAX_COUPLING_CONDITION_NUMBER = 1e8

# Unlike _MAX_COUPLING_CONDITION_NUMBER (a generous numerical-precision
# margin), this is an exact mathematical boundary, not a heuristic: g_instant
# = (I - R)^-1 f_perturb - f_perturb is the closed-form solution of the same
# system a convergent within-year cascade of reflections would sum to
# (f_perturb + R f_perturb + R^2 f_perturb + ...), and that series only
# converges when R's spectral radius (the largest eigenvalue magnitude) is
# < 1. (I - R) can stay perfectly well-conditioned -- nowhere near the
# _MAX_COUPLING_CONDITION_NUMBER check above -- while the spectral radius has
# already crossed 1 (confirmed in practice: a real run's condition estimate
# stayed around 1-4 for many years, then both it and the spectral radius
# jumped together the one year the propagated emissions flipped sign). Past
# this point the closed-form solution is still the unique algebraic answer,
# it just no longer represents anything a converging physical process could
# produce -- which is exactly the sign-flipping, physically nonsensical
# output this is meant to catch, checked directly rather than waited out.
_MAX_SPECTRAL_RADIUS = 1.0

# Threshold on the magnitude of any single propagated value (endogenous
# feedback driver level, or total emissions of any one flow in one year), relative to the
# initial perturbation's own magnitude (always 1 at propagation start -- see
# propagate()'s g_accumulated initialization). This catches *between-year*
# divergence: a feedback that compounds across years without any single
# year's (I - R) ever being singular or ill-conditioned (see
# RunawayFeedbackError's docstring). No legitimate feedback response --
# even a deliberately strong one, tuned via large driver-pattern/induced-
# demand values for a demo -- should amplify a unit perturbation a million-
# fold; reaching that is a reliable, scale-independent sign of runaway
# growth rather than "just a strong effect".
#
# Checked against the ENDOGENOUS feedback driver level specifically (self.feedback_driver_level_states_endo),
# not the total (endogenous + exogenous): an exogenous trajectory can
# legitimately be large or swing a lot on its own (that's a modeling choice,
# not a sign of runaway feedback), and mixing it in would make this check
# trip on exogenous behavior that has nothing to do with feedback stability.
_MAX_PROPAGATED_MAGNITUDE = 1e6

# A value crossing _MAX_PROPAGATED_MAGNITUDE must stay above it for this many
# *consecutive* years before propagate() actually raises -- a single large
# year is not, on its own, evidence of runaway: the exogenous trajectory
# feeding into next year's total, or a driver pattern with a decaying tail,
# can bring a transient spike back down on its own. Each year the threshold
# is crossed without yet reaching this streak length, propagate() logs a
# warning (so the trend is visible) and continues rather than stopping.
_RUNAWAY_MIN_CONSECUTIVE_YEARS = 3

# _MAX_PROPAGATED_MAGNITUDE only catches divergence once it's already
# astronomical -- a sustained exponential trend can climb for years at a
# perfectly "reasonable"-looking scale (tens, then hundreds, then
# thousands...) before ever crossing it, by which point the run has wasted a
# lot of time computing years that were already doomed and can look, from any
# single year's value alone, unremarkable. This catches the *trend* directly:
# every _GROWTH_WINDOW_YEARS, compare a value's magnitude against what it was
# that many years ago. Growing by more than _MAX_GROWTH_RATIO over one such
# window isn't inherently wrong (a feedback ramping up is normal), but
# sustained for _RUNAWAY_MIN_CONSECUTIVE_YEARS windows in a row is a reliable
# sign of an exponential (unstable) trend rather than settling toward a new
# equilibrium. _GROWTH_NOISE_FLOOR (relative to the initial pulse, always 1)
# skips the ratio where either side is too close to zero for it to be
# meaningful -- otherwise near-zero numerical noise can produce enormous,
# meaningless ratios.
_MAX_GROWTH_RATIO = 5.0
_GROWTH_WINDOW_YEARS = 3
_GROWTH_NOISE_FLOOR = 1e-6


@dataclass
class PropagationResults:
    """Bundle of the main outputs produced by :meth:`FeedbackMachine.propagate`.

    The same data remains available as individual attributes on the machine; this
    object simply gathers them for convenience.
    """

    total: dict
    accumulated: dict
    instantaneous: dict
    feedback_driver_level_track: dict
    stock_track: dict
    delayed_demand_track: Optional[dict] = None


def _require_brightway() -> None:
    """Raise a clear error if the optional Brightway stack is not importable."""
    if bd is None:
        raise ImportError(
            "The FeedbackMachine engine requires the Brightway stack "
            "(bw2data, bw2calc, bw_timex, bw_temporalis). Install the package's "
            "dependencies (e.g. `pip install -e .`) in a Brightway environment."
        ) from _BRIGHTWAY_IMPORT_ERROR


def _ensure_feedback_flow_rows(all_pairs, year, feedback_flows):
    """Add a zero row for any active feedback flow absent from ``all_pairs`` this year.

    ``all_pairs`` (``year``/``flow`` columns) lists the flows emitted by this year's
    instantaneous LCIs. A feedback's own flow may be missing from it (e.g. its
    effect's LCI emits only other compartments of the substance); it still needs a
    row/column in the coupling matrix, with zero emissions.
    """
    present = set(int(f) for f in all_pairs.loc[all_pairs["year"] == year, "flow"])
    missing = [int(f) for f in dict.fromkeys(feedback_flows) if int(f) not in present]
    if not missing:
        return all_pairs
    extra = pd.DataFrame({"year": [year] * len(missing), "flow": missing})
    return (
        pd.concat([all_pairs[["year", "flow"]], extra])
          .sort_values(["year", "flow"])
          .reset_index(drop=True)
    )


def _swap_feedback_columns(R, listflows, all_pairs):
    """Permute the columns of ``R`` so feedback columns align with their biosphere flows.

    Column ``i < len(listflows)`` holds the instantaneous LCI of the feedback owning
    ``listflows[i]``; it is moved to the column whose index is that flow's row in
    ``all_pairs``. The remaining (all-zero padding) columns fill the free slots.
    Built as one permutation rather than successive pairwise swaps, which put a
    feedback column in the wrong place whenever two feedback flows had to trade
    positions (e.g. the second feedback's flow sits in row 0).
    """
    dense = np.asarray(R.todense())
    flows = [int(f) for f in all_pairs["flow"]]
    target = {i: flows.index(int(flow)) for i, flow in enumerate(listflows)}

    out = np.zeros_like(dense)
    for i, j in target.items():
        out[:, j] = dense[:, i]

    padding_columns = [c for c in range(dense.shape[1]) if c not in target]
    free_slots = [c for c in range(dense.shape[1]) if c not in target.values()]
    for c, slot in zip(padding_columns, free_slots):
        out[:, slot] = dense[:, c]
    return csr_matrix(out)


def _apply_associated_flow_coupling(Rnew, row_ids, all_pairs, flow_to_feedback, year):
    """Let an associated flow's row react the same as its owning feedback's own row.

    ``Rnew``'s columns, as built by :meth:`FeedbackMachine.propagate`, only exist
    for each active feedback's *own* flow (one instantaneous LCA run per feedback).
    An *associated* flow (``feedback["flow"][2]``) has no such column, so perturbing
    its row can't retrigger anything within the same year -- it only reaches its
    owning feedback via *next* year's stock update, a one-year delay relative to how
    the owning feedback's own flow is treated, even though ``flow_to_feedback`` says
    they represent the same driver.

    This fixes that: for every row whose flow is registered in ``flow_to_feedback``
    with at least one non-self ``(target, weight)`` pair, that row's column becomes
    its existing column (the flow's own instantaneous response if it is also the own
    flow of a feedback, zero otherwise) plus the sum of
    ``weight * Rnew[:, target's own-flow row]`` over every such target
    that has a row this year (a target with no row this year has nothing to
    redistribute onto -- the same limit the ``coupling_track`` snapshot already
    accepts). Summed, not overwritten: ``flow_to_feedback`` already supports one
    flow feeding multiple targets (see its construction in ``propagate()``), and the
    existing end-of-year ``g_feedbacks[target] += g_tot[flow_id] * weight`` loop
    sums over them for the same reason -- mirrored here for consistency. Rows with
    only the trivial self-entry (an active feedback's own flow, not also claimed by
    anyone else) or no entry at all are left untouched.


    Strict generalization, not a new code path: a row with only a self-entry (or no
    entry) in ``flow_to_feedback`` is left exactly as it was, so when no feedback
    declares associated flows this returns ``Rnew`` unchanged.
    """
    dense = np.asarray(Rnew.todense()) if hasattr(Rnew, "todense") else np.asarray(Rnew)
    edited = dense.copy()

    for row_idx, flow_at_row in enumerate(all_pairs["flow"]):
        targets = flow_to_feedback.get(str(flow_at_row))
        if not targets:
            continue

        # Start from the existing column, not zeros: a flow can be the own flow of one
        # feedback *and* an associated flow of another (e.g. CO2 in two feedbacks).
        # Its own response is then kept and the associated part added to it. For a
        # flow without a feedback of its own this column is zero, so nothing changes.
        new_column = dense[:, row_idx].copy()
        applied = False
        for target_flow, weight in targets:
            if str(target_flow) == str(flow_at_row):
                continue  # self-entry: its own response is already in new_column
            target_row_id = f"{year}_{target_flow}"
            if target_row_id not in row_ids:
                continue  # that feedback has no row this year; nothing to redistribute onto
            target_idx = row_ids.index(target_row_id)
            new_column += weight * dense[:, target_idx]
            applied = True

        if applied:
            edited[:, row_idx] = new_column

    return csr_matrix(edited)


def extract_year(s, mode):
    """Extract an integer from an underscore-joined ``flow_year`` string.

    Parameters
    ----------
    s : str
        A string of the form ``"<flow>_<year>"``.
    mode : {"flow", "year"}
        Which component to return.
    """
    if mode == "flow":
        try:
            return int(s.split('_')[0])
        except (IndexError, ValueError):
            return None
    elif mode == "year":
        try:
            return int(s.split('_')[1])
        except (IndexError, ValueError):
            return None


class FeedbackMachine:

    """Model and propagate environmental feedbacks in time.

    Parameters
    ----------
    dict_feedbacks : dict
        The full input dictionary with two top-level keys:

        * ``"settings"`` — global settings (initial perturbation, method, time
          horizon, biosphere name, background database dates, response-model
          registry, ...). The optional ``"pipeline_length"`` (default: the time
          horizon) is the longest response pattern the feedback driver level/demand stocks
          can hold; set it above ``time_horizon`` to keep the part of the
          patterns that falls after the horizon and plot what is still queued
          when the propagation ends (:func:`FeedbackMachine.plot_stock_pipeline`,
          :func:`FeedbackMachine.plot_demand_pipeline`).
        * ``"feedbacks"`` — one entry per feedback describing its elementary flow,
          effects, driver pattern, exogenous evolutions and initialization
          database.

    See the demonstration notebook in ``examples/`` for the full structure.
    """

    def __init__(self, dict_feedbacks: dict) -> None:

        """Collect inputs from the input dictionary and initialize stocks.

        The input dictionary is validated up front; a malformed configuration
        raises a :class:`ValueError` with an actionable message instead of failing
        deep inside :meth:`propagate`.
        """

        self.dict_feedbacks = dict_feedbacks

        self._validate_inputs()

        self.settings = self.dict_feedbacks["settings"]

        self.response_models = self.settings["response_models"]

        self.feedbacks = self.dict_feedbacks["feedbacks"]

        self.combined_propagation_g = {}

        for feedback in self.feedbacks:
            self.feedbacks[feedback]["g_cu_solo"] = {}

            self.feedbacks[feedback]["g_instant_solo"] = {}

        self.database_dates_bg = self.settings["database_dates_bg"]

        self.first_emission_time = self.settings["first_emission_time"]

        self.background_dbs_list = self.settings["database_dates_bg"]

        self.mode = self.settings["mode"]

        self.method = self.settings["method"]

        self.time_horizon = self.settings["time_horizon"]

        # Width of the feedback driver level/demand stocks, i.e. the longest response pattern
        # they can hold. The propagation itself always stops at ``time_horizon``;
        # a larger ``pipeline_length`` only lets patterns extend past it, so the
        # effects still queued when the horizon ends can be inspected
        # (``stock_track`` / ``delayed_demand_track``).
        self.pipeline_length = self.settings.get("pipeline_length", self.time_horizon)

        # Optional (default False): delete each per-time-step feedback database
        # (``<foreground><suffix><year>`` and its ``...instant`` twin) as soon as
        # its LCA has run. Nothing reads them afterwards -- every step database is
        # rebuilt from the original foreground, and the impact assessment uses
        # only the in-memory ``dict_gtot_time_step`` -- so this only bounds the
        # project's disk growth on long horizons, without changing any result.
        # Leave it False to keep the step databases for inspection.
        self.delete_step_databases = bool(self.settings.get("delete_step_databases", False))

        # Optional (default True): keep the dense per-year coupling matrices
        # ``R`` and ``I_minus_R`` (and ``row_ids``) in ``self.R_track``. They are
        # square over every flow with feedbacks that year, so on a long horizon
        # with many flows they add up fast (~9 GB for a 76-year crop-yield run),
        # in memory and in anything that pickles the machine or its results.
        # Set False to keep only the scalar diagnostics per year
        # (``condition_estimate``, ``spectral_radius``, ``n_rows``), which is all
        # ``plot_coupling_condition_estimate`` reads. A year whose (I - R) is
        # exactly singular still keeps its full matrix, for debugging.
        self.keep_coupling_matrices = bool(self.settings.get("keep_coupling_matrices", True))

        self.common_time_step = 1  # So far, we stick to this default time step. To change the resolution we can modify the input dictionaries.

        self.biosphere_name = self.settings["biosphere_name"]

        self.FU_perturbation = self.settings["FU_perturbation"]

        """ Initialize stocks """

        self.stock_counts = {}

        self.stock_track = {}

        # Same snapshots as stock_track, for the delayed-demand stocks:
        # {absolute_time: {feedback_key: {effect_key: ndarray}}}.
        self.delayed_demand_track = {}

        self.feedback_driver_level_track = {}

        self.coupling_track = {}  # Per-year feedback-to-feedback instantaneous coupling snapshot (see propagate())

        # Per-year full instantaneous-coupling matrix, keyed by year:
        # {year: {"row_ids": [...], "R": ndarray, "I_minus_R": ndarray,
        # "condition_estimate": float or None, "spectral_radius": float or None,
        # "n_rows": int}}. With settings["keep_coupling_matrices"] = False, only
        # the scalar entries are kept (see keep_coupling_matrices above). Unlike coupling_track (which
        # only keeps the reduced feedback-to-feedback view, for the network
        # plot), this keeps the *entire* matrix over *every* flow with
        # feedbacks that year, recorded for every step that reaches the
        # (I - R) solve (not just ones that end up flagged as runaway) -- so
        # the coupling behaviour over the whole propagation can be inspected
        # afterward, e.g. to see a condition-estimate trend building up
        # before a RunawayFeedbackError, or to check a specific year's matrix
        # even when nothing was ever flagged.
        self.R_track = {}

        self._raise_on_runaway = True  # see propagate()'s raise_on_runaway parameter

        self.pre_computed_charac_matrices = False  # see compute_impact_feedback_static_methods()

        # Consecutive-years-over-threshold counters for the magnitude-based
        # between-year runaway checks in propagate() (see
        # RunawayFeedbackError's docstring and _MAX_PROPAGATED_MAGNITUDE) --
        # {key: streak_length}, reset to 0 whenever that key drops back under
        # the threshold.
        self._feedback_driver_level_runaway_streak = {}
        self._gtot_runaway_streak = {}

        # Same idea, for the growth-*rate* checks (see _MAX_GROWTH_RATIO):
        # consecutive _GROWTH_WINDOW_YEARS-windows in a row where a value grew
        # by more than _MAX_GROWTH_RATIO.
        self._feedback_driver_level_growth_streak = {}
        self._gtot_growth_streak = {}

        self.delayed_demands_counts = {}

        self.demand_states_endo_total = {}

        self.feedback_driver_level_states_total = {}

        self.feedback_driver_level_states_endo = {}

        self.feedback_dict_states = {}

        for feedback_key in self.feedbacks:

            feedback_dict = {}
            feedback_dict_states = {}

            feedback = self.feedbacks[feedback_key]

            self.feedback_driver_level_states_total[feedback_key] = float(self.feedbacks[feedback_key]["exogenous_feedback_driver_level_evolution"](0))

            self.stock_counts[feedback_key] = np.zeros((0, self.pipeline_length))

            self.feedback_driver_level_states_endo[feedback_key] = 0

            self.demand_states_endo_total[feedback_key] = {}

            # We make a copy of the input effect dictionary that will contain
            # the updated values for each time step at any time during the propagation.
            feedback["effects_instant"] = copy.deepcopy(feedback["effects"])

            for key in feedback["effects"]:

                if feedback["effects"][key]["type"] == "induced demand":

                    feedback_dict[key] = np.zeros((1, self.pipeline_length))

                    feedback_dict_states[key] = [0]

                    self.demand_states_endo_total[feedback_key][key] = 0

            self.delayed_demands_counts[feedback_key] = feedback_dict
            self.feedback_dict_states[feedback_key] = feedback_dict_states

    _REQUIRED_SETTINGS = (
        "suffix_base_copyact", "first_emission_time", "method", "time_horizon",
        "biosphere_name", "database_dates_bg", "mode", "FU_perturbation",
        "response_models",
    )
    _REQUIRED_FEEDBACK_KEYS = (
        "flow", "exogenous_dict", "effects", "foreground_name", "suffix",
        "functional_unit_name", "mode", "feedback_driver_level_pattern",
        "exogenous_feedback_driver_level_evolution",
    )

    def _validate_inputs(self) -> None:
        """Validate ``dict_feedbacks`` and raise a clear ``ValueError`` on any problem.

        Purely additive: it only fails earlier (and with an actionable message)
        for configurations that were already invalid.
        """
        d = self.dict_feedbacks
        if not isinstance(d, dict):
            raise ValueError(
                "dict_feedbacks must be a dict with 'settings' and 'feedbacks' keys."
            )
        for top in ("settings", "feedbacks"):
            if top not in d:
                raise ValueError(
                    f"dict_feedbacks is missing the required top-level key '{top}'."
                )

        settings = d["settings"]
        missing = [k for k in self._REQUIRED_SETTINGS if k not in settings]
        if missing:
            raise ValueError(f"settings is missing required key(s): {missing}.")

        pipeline_length = settings.get("pipeline_length")
        if pipeline_length is not None and (
            not isinstance(pipeline_length, (int, np.integer))
            or pipeline_length < settings["time_horizon"]
        ):
            raise ValueError(
                f"settings['pipeline_length']={pipeline_length!r} must be an integer >= "
                f"settings['time_horizon']={settings['time_horizon']!r}."
            )

        feedbacks = d["feedbacks"]
        if not feedbacks:
            raise ValueError(
                "dict_feedbacks['feedbacks'] is empty; define at least one feedback."
            )

        registry = settings["response_models"]
        known_models = set(getattr(registry, "models", {}))

        seen_suffixes = {}
        feedback_flows = set()
        for name, fb in feedbacks.items():
            miss = [k for k in self._REQUIRED_FEEDBACK_KEYS if k not in fb]
            if miss:
                raise ValueError(f"Feedback '{name}' is missing required key(s): {miss}.")

            suffix = fb["suffix"]
            if suffix in seen_suffixes:
                raise ValueError(
                    f"Feedback '{name}' reuses suffix '{suffix}' already used by "
                    f"'{seen_suffixes[suffix]}'. Suffixes must be unique across feedbacks."
                )
            seen_suffixes[suffix] = name
            feedback_flows.add(fb["flow"][1])

            for eff_key, eff in fb["effects"].items():
                etype = eff.get("type")
                if etype == "efficiency modification":
                    model_name = eff.get("response")
                    if model_name not in known_models:
                        raise ValueError(
                            f"Feedback '{name}', effect {eff_key}: response model "
                            f"'{model_name}' is not registered in response_models."
                        )
                    target = eff_key[1]
                    if target not in fb["exogenous_dict"]:
                        raise ValueError(
                            f"Feedback '{name}', effect {eff_key}: efficiency-modified "
                            f"activity '{target}' has no entry in this feedback's "
                            "exogenous_dict (needed for its exogenous demand level)."
                        )
                elif etype == "induced demand":
                    model_name = eff.get("modulation")
                    if model_name not in known_models:
                        raise ValueError(
                            f"Feedback '{name}', effect {eff_key}: modulation model "
                            f"'{model_name}' is not registered in response_models."
                        )
                else:
                    raise ValueError(
                        f"Feedback '{name}', effect {eff_key}: unknown effect type "
                        f"'{etype}'. Expected 'efficiency modification' or 'induced demand'."
                    )

        fu = settings["FU_perturbation"]
        if fu not in feedback_flows:
            raise ValueError(
                f"settings['FU_perturbation']={fu!r} does not match any feedback flow "
                f"id {sorted(map(str, feedback_flows))}."
            )

    def get_results(self) -> "PropagationResults":
        """Return the main propagation outputs bundled into a :class:`PropagationResults`.

        The individual attributes (``dict_gtot_time_step`` etc.) remain available.
        Call after :meth:`propagate`.
        """
        return PropagationResults(
            total=self.dict_gtot_time_step,
            accumulated=self.dict_gtot_time_step_accu,
            instantaneous=self.dict_gtot_time_step_instant,
            feedback_driver_level_track=self.feedback_driver_level_track,
            stock_track=self.stock_track,
            delayed_demand_track=self.delayed_demand_track,
        )

    def _compute_accumulated_emissions(self, corresponding_absolute_time) -> None:
        """Run the accumulated-effects LCA for every feedback at this time step.

        Writes into ``self.feedbacks[feedback_key]["g_cu_solo"][year]``. 
        """
        for feedback_key in self.feedbacks:

            logger.debug("Computing emissions from accumulated effects for feedback %s", feedback_key)

            if feedback_key in self.feedbacks_to_propagate:
                # If there is a feedback driver level or a delayed demand due to this feedback,
                # we compute the new emissions (matrix Mcu: the emissions due to the
                # cumulated effects); otherwise there is no matrix to build.
                logger.debug("Active feedback at this timestep")

                self.feedbacks[feedback_key]["g_cu_solo"][corresponding_absolute_time.year] = self._run_feedback_step_lca(
                    feedback_key, self.feedbacks[feedback_key]["effects"], corresponding_absolute_time)

            else:

                logger.debug("No accumulated feedback effect for %s", feedback_key)
                # No propagation for this feedback at this time

                dfempty = pd.DataFrame({"date": [],
                                        "flow": [],
                                        "amount": []})

                self.feedbacks[feedback_key]["g_cu_solo"][corresponding_absolute_time.year] = dfempty

    def _compute_instantaneous_emissions(self, corresponding_absolute_time) -> dict:
        """Run the instantaneous-effects LCA for every propagating feedback at this time step.

        Returns ``dict_feedback_instant`` . Must be called after :meth:`prepare_inputs_for_instantaneous_matrices`
        has updated ``self.feedbacks_to_propagate`` and each feedback's
        ``effects_instant`` values for this time step. See
        :meth:`_compute_accumulated_emissions` for why this is a separate,
        overridable method.
        """
        dict_feedback_instant = {}

        for feedback_key in self.feedbacks:

            if feedback_key in self.feedbacks_to_propagate:

                # The emissions due to the instantaneous feedback effect.
                dict_feedback_instant[feedback_key] = self._run_feedback_step_lca(
                    feedback_key, self.feedbacks[feedback_key]["effects_instant"],
                    corresponding_absolute_time, suffix_extra="instant")

        return dict_feedback_instant

    def _run_feedback_step_lca(self, feedback_key, dict_effects, absolute_time, suffix_extra=""):
        """Build the temporalized feedback db for one feedback at one time step and run it.

        Generates the feedback foreground via :class:`FeedbackMatrixGenerator`, runs
        :class:`bw_timex.TimexLCA`, and returns the emissions aggregated per
        ``(date, flow)``. Shared by the accumulated (``suffix_extra=""``) and
        instantaneous (``suffix_extra="instant"``) passes.
        """
        feedback = self.feedbacks[feedback_key]
        year = str(absolute_time.year)
        suffix = feedback["suffix"] + year + suffix_extra
        fu_name = feedback["functional_unit_name"] + suffix
        output_db_name = feedback["foreground_name"] + suffix

        # Only the present time step.
        for key in dict_effects:
            dict_effects[key]["time steps"] = [0]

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

        database_dates = self.background_dbs_list.copy()
        database_dates[output_db_name] = "dynamic"  # the created foreground is the dynamic one

        tlca = TimexLCA(
            demand={(output_db_name, fu_name): 1},
            method=self.method,
            database_dates=database_dates,
        )
        tlca.build_timeline(starting_datetime=absolute_time)
        tlca.lci()
        tlca.static_lcia()

        # TLCA returns one line per emission associated with a process; aggregate into emissions.
        emissions = tlca.dynamic_inventory_df.groupby(["date", "flow"], as_index=False)["amount"].sum()
        self._discard_step_database(output_db_name)
        return emissions

    def _discard_step_database(self, output_db_name) -> None:
        """Delete one per-time-step feedback database if ``settings["delete_step_databases"]``.

        Called right after that step's LCA result has been extracted (see the
        attribute's comment in ``__init__`` for why this is safe).
        """
        if self.delete_step_databases and output_db_name in bd.databases:
            logger.debug("Deleting step database '%s'", output_db_name)
            del bd.databases[output_db_name]

    def _runaway_report(self, corresponding_absolute_time, reason, condition_estimate=None, spectral_radius=None,
                         g_tot=None, flagged_feedback_key=None, flagged_flow_id=None) -> str:
        """Build a full diagnostic report for a detected runaway/divergent feedback.

        Shared by every divergence detector in :meth:`propagate` -- the
        within-year ill-conditioned/singular ``(I - R)`` checks and the
        between-year magnitude/growth-rate checks -- so a run stopped by any
        of them leaves the same kind of trail to diagnose from. Includes
        whichever of ``condition_estimate``/``g_tot`` is relevant to the check
        that fired; the trailing feedback driver level/emissions trajectory is always
        included, since that's what shows a between-year compounding trend
        build up over several years (a within-year check firing on its very
        first bad step just won't have much trend to show yet).

        ``flagged_feedback_key``/``flagged_flow_id`` -- whichever specific
        feedback or flow actually tripped the check -- get their own full
        year-by-year history section: the summary sections above only show
        the last 6 years and, for emissions, a *total across every flow*, so
        the one quantity that's actually diverging can easily not be visible
        in them at all (e.g. a single background flow reacting to rising
        overall activity, buried among thousands of others that year).
        """
        lines = [
            "=" * 78,
            f"RUNAWAY FEEDBACK DETECTED at {corresponding_absolute_time.year}",
            "=" * 78,
            f"Reason: {reason}",
            "",
            "Endogenous feedback driver level trajectory leading up to this point (last up to 6 years):",
        ]
        dates = sorted(self.feedback_driver_level_track)
        for dt in dates[-6:]:
            formatted = ", ".join(f"{k}={v:.6g}" for k, v in self.feedback_driver_level_track[dt].items())
            lines.append(f"  {dt.year}: {formatted}")
        if not dates:
            lines.append("  (none recorded yet)")

        lines.append("")
        lines.append("Total propagated emissions leading up to this point "
                      "(sum |amount| across flows, last up to 6 years):")
        years = sorted(self.dict_gtot_time_step)
        for year in years[-6:]:
            total_abs = sum(abs(v) for v in self.dict_gtot_time_step[year].values())
            lines.append(f"  {year}: sum|amount|={total_abs:.6g} across {len(self.dict_gtot_time_step[year])} flow(s)")
        if not years:
            lines.append("  (none recorded yet)")

        if condition_estimate is not None:
            lines.append("")
            lines.append(
                f"Instantaneous coupling matrix (I - R) condition estimate this step: {condition_estimate:.6g} "
                f"(threshold {_MAX_COUPLING_CONDITION_NUMBER:.0e})"
            )

        if spectral_radius is not None:
            lines.append(
                f"Spectral radius of R this step: {spectral_radius:.6g} "
                "(>= 1 means the within-year feedback reflections no longer form a "
                "convergent cascade, independent of whether (I - R) is well-conditioned)"
            )

        if g_tot is not None:
            lines.append("")
            lines.append(f"Largest-magnitude flows this step (top 5 of {len(g_tot)} by |amount|):")
            top = sorted(g_tot.items(), key=lambda kv: -abs(kv[1]))[:5]
            for flow_id, amount in top:
                lines.append(f"  flow={flow_id}: amount={amount:.6g}")

        if flagged_feedback_key is not None:
            lines.append("")
            lines.append(f"Full endogenous feedback driver level history for flagged feedback {flagged_feedback_key!r}:")
            for dt in dates:
                value = self.feedback_driver_level_track[dt].get(flagged_feedback_key)
                if value is not None:
                    lines.append(f"  {dt.year}: {value:.6g}")

        if flagged_flow_id is not None:
            lines.append("")
            lines.append(f"Full propagated-amount history for flagged flow {flagged_flow_id!r}:")
            for year in years:
                value = self.dict_gtot_time_step[year].get(flagged_flow_id)
                if value is not None:
                    lines.append(f"  {year}: {value:.6g}")
            # dict_gtot_time_step doesn't yet hold the current year at the
            # g_tot-based check sites (assigned right after); g_tot itself
            # (if given) has this step's value.
            if g_tot is not None and flagged_flow_id in g_tot and corresponding_absolute_time.year not in years:
                lines.append(f"  {corresponding_absolute_time.year}: {g_tot[flagged_flow_id]:.6g}  (current step)")

        lines.append("=" * 78)
        return "\n".join(lines)

    def _raise_runaway(self, corresponding_absolute_time, reason, condition_estimate=None, spectral_radius=None,
                        g_tot=None, flagged_feedback_key=None, flagged_flow_id=None, hard: bool = True) -> None:
        """Print a full diagnostic report (see :meth:`_runaway_report`) and, usually, raise ``RunawayFeedbackError``.

        Two independent things decide whether this actually raises:

        ``hard`` (fixed per call site, not user-facing): whether the check
        that called this is a precise, non-heuristic signal (an exactly
        singular or ill-conditioned ``(I - R)``, a spectral radius that has
        provably crossed 1, or a non-finite value -- none of these have a
        legitimate "it's just a strong effect" interpretation) or a cruder,
        threshold-based heuristic trying to *predict* divergence from a trend
        (the between-year growth-rate check) before the precise checks would
        catch it. Heuristic checks (``hard=False``) always just warn -- they
        were the best available signal before the spectral-radius check was
        added, and still give useful early visibility into a trend building
        up, but shouldn't have the authority to stop a run that the precise
        checks haven't (yet) called divergent.

        ``self._raise_on_runaway`` (user-facing, see :meth:`propagate`'s
        parameter of the same name): a global override for exploratory runs
        that should keep going even past a *hard* divergence.

        Either way, when this doesn't raise, it prints/logs the report as a
        warning instead of an error and returns normally, so the caller's own
        control flow decides what happens next -- see the call sites in
        :meth:`propagate` for how each one copes with that (a fallback value
        where one is needed, e.g. the singular-matrix case, or just letting
        the loop continue where the computation already has something usable).
        """
        report = self._runaway_report(
            corresponding_absolute_time, reason, condition_estimate=condition_estimate,
            spectral_radius=spectral_radius, g_tot=g_tot,
            flagged_feedback_key=flagged_feedback_key, flagged_flow_id=flagged_flow_id)
        # print() only, deliberately not also logger.error/warning(report): a
        # configured logging handler (e.g. one set up by an imported library)
        # can echo to the console/notebook too, which duplicated every report
        # in practice. logger.warning/error still fires, just with a short
        # message instead of the full report, so log-based monitoring still
        # sees *that* something happened without the duplication.
        should_raise = hard and getattr(self, "_raise_on_runaway", True)
        print(report)
        if not should_raise:
            logger.warning("Runaway check (non-fatal): %s", reason)
            return
        logger.error("Runaway check (fatal): %s", reason)
        raise RunawayFeedbackError(
            f"Runaway (divergent) feedback in {corresponding_absolute_time.year}: {reason} "
            "See the diagnostic report printed above for the full trace."
        )

    def _log_runaway_summary(self, corresponding_absolute_time, description, unit, entries) -> None:
        """Log one consolidated warning for every key that crossed a soft threshold this step.

        Each of the four below-hard-streak checks in :meth:`propagate` used to
        call ``logger.warning(...)`` once per offending key inline -- fine
        for a couple of feedbacks, but a single year can have hundreds of
        flows simultaneously past a growth-rate or magnitude threshold, which
        drowned out everything else. Collect ``(key, metric_value, streak)``
        tuples during the loop instead and call this once after, naming just
        the count and the single worst offender.
        """
        if not entries:
            return
        worst_key, worst_value, worst_streak = max(entries, key=lambda e: e[1])
        logger.warning(
            "%s in %s: %d %s past threshold this step (worst: %r at %.6g, "
            "%d/%d consecutive so far) -- continuing in case it's a transient "
            "spike rather than sustained runaway.",
            description, corresponding_absolute_time.year, len(entries), unit,
            worst_key, worst_value, worst_streak, _RUNAWAY_MIN_CONSECUTIVE_YEARS,
        )

    def propagate(self, progress: bool = False, raise_on_runaway: bool = True) -> None:

        """Compute the feedback propagation.

        The propagation starts with a +1 emission of the biosphere flow associated
        with :attr:`FU_perturbation` and iterates over the time horizon, at each
        step updating the feedback driver level/demand stocks, computing the emissions from
        accumulated and instantaneous effects, and coupling all feedbacks through
        the instantaneous matrix ``R``.

        Parameters
        ----------
        progress : bool
            If ``True`` and ``tqdm`` is installed, show a progress bar over the
            time steps.
        raise_on_runaway : bool
            When a divergence check (see :class:`RunawayFeedbackError`) fires,
            the default (``True``) prints the diagnostic report and stops the
            propagation there. Pass ``False`` to keep going instead, purely
            for exploratory/diagnostic runs (e.g. to see how ``self.R_track``
            or ``self.feedback_driver_level_track`` keep evolving well past the point a
            normal run would stop) -- the same report is still printed, just
            as a warning, and the run continues to the full ``time_horizon``
            (or until it stops on its own via the "no more effects left"
            condition). Results from a run like this are not meaningful for
            actual LCA use -- treat them as diagnostic only.
        """

        _require_brightway()

        self._raise_on_runaway = raise_on_runaway

        """Initialization"""
        g_feedbacks = {self.feedbacks[feedback_key]["flow"][1]: 0 for feedback_key in self.feedbacks}

        # Map each flow_id to the feedback flow(s) it contributes to.
        #
        # A source flow can feed into more than one feedback's channel -- e.g.
        # the same real-world flow can be one feedback's own flow while also
        # being listed as an associated flow of another feedback (with its own
        # weight), or several feedbacks can independently share the same own
        # flow. Each source flow therefore maps to a SET of (target flow id,
        # weight) pairs rather than a single one: using a set (not a list)
        # keeps a flow that multiple feedbacks declare as their own (always
        # registered as the identical (flow, 1) pair) from being double-counted
        # below, while still letting genuinely different (target, weight)
        # contributions from different feedbacks coexist and all apply.

        flow_to_feedback = {}
        for feedback in self.feedbacks.values():
            feedback_flow = str(feedback["flow"][1])

            # The feedback's own flow
            flow_to_feedback.setdefault(feedback_flow, set()).add((feedback_flow, 1))

            # Flows associated with this feedback
            for flow_id in feedback["flow"][2]:
                flow_to_feedback.setdefault(str(flow_id), set()).add(
                    (feedback_flow, feedback["flow"][2][flow_id]))

        self.flow_to_feedback = flow_to_feedback

        self.dict_gtot_time_step = {}  # Total emissions at each time step
        self.dict_gtot_time_step_accu = {}  # Emissions due to accumulated feedback effects associated with past emissions at each time step
        self.dict_gtot_time_step_instant = {}  # Emissions due to instantaneous feedback effects at each time step

        """Propagation"""
        time_steps = range(self.time_horizon)
        if progress and tqdm is not None:
            time_steps = tqdm(time_steps, desc="Propagating feedbacks")

        for relative_time_step in time_steps:

            logger.debug("time step %s", relative_time_step)
            # relative_time_step = time since the first emission initiating the propagation

            # We collect the corresponding absolute time

            corresponding_absolute_time = self.first_emission_time + relativedelta(years=relative_time_step)

            # 1) We update the stocks of feedback driver levels and demands
            self.update_stocks_demands_and_compute_new_feedback_driver_level(g_feedbacks, relative_time_step)

            # A snapshot of the stocks at this time step
            self.stock_track[corresponding_absolute_time] = copy.deepcopy(self.stock_counts)
            self.delayed_demand_track[corresponding_absolute_time] = copy.deepcopy(self.delayed_demands_counts)

            # 2) We compute the new efficiencies and demands from the accumulated stocks

            self.update_efficiencies_and_demands()

            self.feedback_driver_level_track[corresponding_absolute_time] = copy.deepcopy(self.feedback_driver_level_states_endo)

            # Between-year divergence check (see RunawayFeedbackError's
            # docstring): catches a feedback that compounds across years
            # without any single year's (I - R) ever being singular or
            # ill-conditioned -- the within-year checks further below can't
            # see this. Checked here, right after this step's feedback driver levels are
            # computed and before any (possibly expensive) per-feedback LCA
            # solve for this step, so a diverged run is caught before wasting
            # time solving it. Uses the ENDOGENOUS feedback driver level specifically
            # (not total): the exogenous trajectory is a modeling input, not
            # a sign of feedback instability, and can legitimately be large
            # or change a lot on its own -- see _MAX_PROPAGATED_MAGNITUDE.
            magnitude_warnings = []
            for feedback_key, value in self.feedback_driver_level_states_endo.items():
                if not np.isfinite(value):
                    self._raise_runaway(
                        corresponding_absolute_time,
                        f"feedback {feedback_key!r} endogenous feedback driver level is non-finite ({value}).",
                        flagged_feedback_key=feedback_key,
                    )
                    continue
                if abs(value) > _MAX_PROPAGATED_MAGNITUDE:
                    streak = self._feedback_driver_level_runaway_streak.get(feedback_key, 0) + 1
                    self._feedback_driver_level_runaway_streak[feedback_key] = streak
                    if streak >= _RUNAWAY_MIN_CONSECUTIVE_YEARS:
                        self._raise_runaway(
                            corresponding_absolute_time,
                            f"feedback {feedback_key!r} endogenous feedback driver level has stayed above "
                            f"{_MAX_PROPAGATED_MAGNITUDE:.0e} for {streak} consecutive years "
                            f"(currently {value:.6g}) -- a sustained trend, not a transient spike.",
                            flagged_feedback_key=feedback_key,
                        )
                    else:
                        magnitude_warnings.append((feedback_key, abs(value), streak))
                else:
                    self._feedback_driver_level_runaway_streak[feedback_key] = 0
            self._log_runaway_summary(
                corresponding_absolute_time, "Feedback(s) above the magnitude threshold",
                "feedback(s)", magnitude_warnings,
            )

            # Growth-rate check (see _MAX_GROWTH_RATIO's docstring): catches a
            # sustained exponential trend directly, at any scale -- not just
            # once it's already astronomical like the magnitude check above.
            # self.feedback_driver_level_track already includes this step's value (set
            # just above), so index -(_GROWTH_WINDOW_YEARS + 1) is "current"
            # minus that many years.
            history_dates = sorted(self.feedback_driver_level_track)
            if len(history_dates) > _GROWTH_WINDOW_YEARS:
                lookback_date = history_dates[-(_GROWTH_WINDOW_YEARS + 1)]
                growth_warnings = []
                for feedback_key, value in self.feedback_driver_level_states_endo.items():
                    previous_value = self.feedback_driver_level_track[lookback_date].get(feedback_key, 0.0)
                    if abs(value) < _GROWTH_NOISE_FLOOR or abs(previous_value) < _GROWTH_NOISE_FLOOR:
                        self._feedback_driver_level_growth_streak[feedback_key] = 0
                        continue
                    ratio = abs(value) / abs(previous_value)
                    if ratio > _MAX_GROWTH_RATIO:
                        streak = self._feedback_driver_level_growth_streak.get(feedback_key, 0) + 1
                        self._feedback_driver_level_growth_streak[feedback_key] = streak
                        # Always soft (hard=False -- never raises) and always
                        # just joins the one-line-per-year summary below,
                        # never a full report: with potentially hundreds of
                        # flows, many can cross the sustained-streak point in
                        # the same year, and a full report per flow (even
                        # just the first time each one does) still floods the
                        # output. The precise checks (spectral radius,
                        # ill-conditioning, singularity) are what print full
                        # reports now; this is purely an early heads-up.
                        growth_warnings.append((feedback_key, ratio, streak))
                    else:
                        self._feedback_driver_level_growth_streak[feedback_key] = 0
                self._log_runaway_summary(
                    corresponding_absolute_time, "Feedback(s) past the growth-rate threshold",
                    "feedback(s)", growth_warnings,
                )

            # We test if there is any effect left, now or in the future. If not we stop the propagation.
            # There is an effect left if any row of any feedback driver level stock or any
            # delayed-demand stock still holds a non-zero value. Checking every row, not only
            # the newest one: a year with no emission adds an all-zero row while effects of
            # earlier emissions are still queued (e.g. a pattern [0, 0, 1]), and stopping
            # there dropped them.
            some_effect_left = True

            if relative_time_step > 0:
                some_effect_left = (
                    any(np.any(self.stock_counts[fk]) for fk in self.delayed_demands_counts)
                    or any(
                        np.any(arr)
                        for fk in self.delayed_demands_counts
                        for arr in self.delayed_demands_counts[fk].values()
                    )
                )

            if not some_effect_left:
                logger.info(
                    "The propagation stopped at time %s i.e. in %s because there were no more effects to propagate.",
                    relative_time_step, corresponding_absolute_time.year)
                break
            else:
                # 3) Compute the emissions due to accumulated effects of previous emissions

                self._compute_accumulated_emissions(corresponding_absolute_time)

                """Collect the g_cu for all feedbacks, and aggregate them into g_cu from all feedbacks"""

                collect_all_accu = [self.feedbacks[feedback_key]["g_cu_solo"][corresponding_absolute_time.year] for feedback_key in self.feedbacks]
                # The emissions at this time step due to the cumulated effects of all previous feedbacks

                g_accu_pre_process = [
                    df.astype({"flow": "int64"})
                    for df in collect_all_accu
                ]

                # Sum

                g_accu_pre_process_2 = (
                    pd.concat(g_accu_pre_process, ignore_index=True)
                      .groupby(["date", "flow"], as_index=False)["amount"]
                      .sum()
                )

                # g_accumulated contains all the emissions due to the accumulated effects of all feedbacks up to this time.
                g_accumulated = {}

                for row_index in range(g_accu_pre_process_2.shape[0]):

                    g_accumulated[str(g_accu_pre_process_2.iloc[row_index]["flow"])] = g_accu_pre_process_2.iloc[row_index]["amount"]

                # For the first time step, the initial perturbation acts as the total emissions due to all accumulated feedbacks
                if relative_time_step == 0:

                    g_accumulated = {self.feedbacks[feedback_key]["flow"][1]: 0 for feedback_key in self.feedbacks}

                    for i, feedback_key in enumerate(self.feedbacks):

                        if self.feedbacks[feedback_key]["flow"][1] == self.FU_perturbation:

                            g_accumulated[self.feedbacks[feedback_key]["flow"][1]] = 1

                """ Now we make these emissions loop instantaneously over the instantaneous technosphere of this time step"""

                self.prepare_inputs_for_instantaneous_matrices()

                # self.feedbacks_to_propagate has been updated in
                # prepare_inputs_for_instantaneous_matrices to contain only
                # feedbacks with instantaneous components.
                dict_feedback_instant = self._compute_instantaneous_emissions(corresponding_absolute_time)

                # Snapshot each feedback's own instantaneous-effects LCI this
                # year (g_instant_solo), mirroring how _compute_accumulated_emissions
                # stores g_cu_solo -- dict_feedback_instant only has entries for
                # this year's active feedbacks (see _compute_instantaneous_emissions),
                # so inactive ones get an empty frame, same convention as g_cu_solo.
                dfempty_instant = pd.DataFrame({"date": [], "flow": [], "amount": []})
                for feedback_key in self.feedbacks:
                    self.feedbacks[feedback_key]["g_instant_solo"][corresponding_absolute_time.year] = (
                        dict_feedback_instant.get(feedback_key, dfempty_instant)
                    )

                """Build R, the instantaneous feedback-coupling matrix"""

                # Collect gin for all feedbacks

                flows_with_feedbacks = [str(corresponding_absolute_time.year) + "_" + str(self.feedbacks[feedback_key]["flow"][1]) for feedback_key in self.feedbacks_to_propagate]

                # Collect the list of all flows_id

                dfs_year = []
                for key in dict_feedback_instant:
                    # An empty LCI comes back with float64 columns; concatenating it
                    # with real frames would turn the flow ids into floats, which
                    # cannot represent ids this large exactly (> 2**53). Same cast
                    # as the accumulated path above.
                    df_copy = dict_feedback_instant[key].astype({"flow": "int64"})
                    df_copy['year'] = pd.to_datetime(df_copy['date']).dt.year
                    df_copy = df_copy.drop(columns=['date'])
                    dfs_year.append(df_copy)

                # Every flow emitted this year needs a row: the flows of this
                # year's instantaneous LCIs AND the flows emitted by the
                # accumulated effects of past emissions. Building the rows from
                # the instantaneous LCIs alone silently dropped from g_tot any
                # flow that only past effects emit this year, and crashed
                # (empty concat) in a year where no feedback has an
                # instantaneous effect at all (e.g. a purely delayed pattern).
                accumulated_pairs = pd.DataFrame({
                    "year": [corresponding_absolute_time.year] * len(g_accumulated),
                    "flow": [int(f) for f in g_accumulated],
                }, dtype="int64")

                all_pairs = (
                    pd.concat([df[['year', 'flow']].astype("int64") for df in dfs_year] + [accumulated_pairs])
                      .drop_duplicates()
                      .sort_values(['year', 'flow'])  # Sort so always same order
                      .reset_index(drop=True)
                )

                # An active feedback's own flow must have a row even if none of this
                # year's instantaneous LCIs happened to emit it (otherwise R is not
                # square and the column swap below cannot find the flow).
                all_pairs = _ensure_feedback_flow_rows(
                    all_pairs, corresponding_absolute_time.year,
                    [self.feedbacks[key]["flow"][1] for key in self.feedbacks_to_propagate])

                if all_pairs.empty:
                    # Nothing is emitted this year: no instantaneous effect and no
                    # accumulated emission, while effects are still queued for
                    # later years (e.g. a pattern [0, 0, 1]). No coupling to solve;
                    # nothing feeds the stocks next year.
                    g_feedbacks = {self.feedbacks[key]["flow"][1]: 0 for key in self.feedbacks}
                    self.dict_gtot_time_step[corresponding_absolute_time.year] = {}
                    self.dict_gtot_time_step_accu[corresponding_absolute_time.year] = g_accumulated
                    self.dict_gtot_time_step_instant[corresponding_absolute_time.year] = np.zeros(0)
                    continue

                # Create a unique ID (string)
                all_pairs['id'] = all_pairs['year'].astype(str) + "_" + all_pairs['flow'].astype(str)

                # Save ordered ID list
                row_ids = all_pairs['id'].tolist()

                self.all_pairs = all_pairs
                # Create MultiIndex for alignment
                # Here we make sure it's always in the same order.

                full_index = pd.MultiIndex.from_frame(all_pairs[['year', 'flow']])

                #  Extend each dataframe and convert into vectors

                vectors = []

                for df in dfs_year:
                    df2 = df.set_index(['year', 'flow']).reindex(full_index, fill_value=0)
                    vectors.append(df2['amount'].to_numpy())

                # Combine into sparse matrix

                # No vector when no feedback has an instantaneous effect this year:
                # R is then all zeros (built below from the padding columns only).
                matrix = csr_matrix(np.column_stack(vectors)) if vectors else csr_matrix((len(row_ids), 0))

                # Step 1: group column indices by flow
                flow_to_cols = defaultdict(list)
                for idx, flow in enumerate(flows_with_feedbacks):
                    flow_to_cols[flow].append(idx)

                # Step 2: define new column order (unique flows, preserving order)
                unique_flows_with_year = list(dict.fromkeys(flows_with_feedbacks))

                unique_flows = list(dict.fromkeys([self.feedbacks[key]["flow"][1] for key in self.feedbacks_to_propagate]))

                # Step 3: aggregate columns
                new_columns = []

                for flow in unique_flows_with_year:
                    cols = flow_to_cols[flow]

                    if len(cols) == 1:
                        # no aggregation needed
                        new_col = matrix[:, cols[0]]
                    else:
                        # sum columns
                        new_col = matrix[:, cols].sum(axis=1)  # (n,1)

                    new_col = csr_matrix(new_col).reshape(-1, 1)

                    new_columns.append(new_col)

                # Step 4: sparse-safe stacking
                new_matrix = hstack(new_columns).tocsr() if new_columns else csr_matrix((len(row_ids), 0))

                n_rows = new_matrix.shape[0]

                # So far only flows with feedbacks

                # For flows without feedbacks

                flows_to_add = [f for f in row_ids if f not in flows_with_feedbacks]

                cols = []

                for f in flows_to_add:

                    col_data = [0 for flow in row_ids]

                    col_sparse = csr_matrix(col_data).T  # make it a column vector
                    cols.append(col_sparse)

                # Stack new columns horizontally
                new_cols = hstack(cols) if cols else csr_matrix((n_rows, 0))  # This makes it square by adding the column that corresponds to the flows without feedback

                R = hstack([new_matrix, new_cols])

                # Now we correct R by swapping columns so that the feedback columns align with their corresponding biosphere flows

                self.R = R
                self.unique_flows = unique_flows

                Rnew = _swap_feedback_columns(R, unique_flows, all_pairs)

                # --- associated-flow coupling ---
                # Let an associated flow's row react the same as its owning feedback's
                # own row, scaled by its weight, so it can retrigger the SAME within-year
                # cascade instead of only reaching its feedback via next year's stock
                # update (see _apply_associated_flow_coupling's docstring for the full
                # derivation). Strict generalization: a no-op when no feedback declares
                # associated flows. Applied here, before self.Rnew/coupling_track/the
                # solve below, so everything downstream consistently reflects the matrix
                # actually being solved.
                Rnew = _apply_associated_flow_coupling(
                    Rnew, row_ids, all_pairs, self.flow_to_feedback, corresponding_absolute_time.year)

                self.Rnew = Rnew

                # Snapshot this year's feedback-to-feedback instantaneous coupling
                # for the network panel in plotting.py: for every pair of feedbacks,
                # Rnew read at their own-flow row/column (located via row_ids) gives
                # how much of one feedback's own-flow perturbation instantaneously
                # couples into the other's. Feedbacks with no own flow in row_ids
                # this year (inactive this step) keep a zero row/column.
                coupling_labels = list(self.feedbacks.keys())
                feedback_row_index = {}
                for feedback_key in coupling_labels:
                    flow_id = str(corresponding_absolute_time.year) + "_" + str(self.feedbacks[feedback_key]["flow"][1])
                    if flow_id in row_ids:
                        feedback_row_index[feedback_key] = row_ids.index(flow_id)

                coupling_matrix = np.zeros((len(coupling_labels), len(coupling_labels)))
                for i, dst_key in enumerate(coupling_labels):
                    if dst_key not in feedback_row_index:
                        continue
                    for j, src_key in enumerate(coupling_labels):
                        if src_key not in feedback_row_index:
                            continue
                        coupling_matrix[i, j] = Rnew[feedback_row_index[dst_key], feedback_row_index[src_key]]

                self.coupling_track[corresponding_absolute_time.year] = {
                    "labels": coupling_labels,
                    "matrix": coupling_matrix,
                }

                #  Now we have R, the matrix that turns emissions into new ones according to all instantaneous feedbacks

                # Compute the perturbation vector which equates g_accumulated.
                
               
                f_perturb = np.zeros(len(row_ids))

                for i, flow_at_row in enumerate(all_pairs["flow"]):
                    f_perturb[i] = g_accumulated.get(str(flow_at_row), 0)

                try:
                    I_env = np.eye(len(row_ids))
                    I_minus_R = np.asarray(I_env - Rnew)

                    # An exactly singular (I - R) raises LinAlgError below and is
                    # caught as a hard RunawayFeedbackError. But (I - R) can also
                    # be merely *ill-conditioned* -- close to, without exactly
                    # reaching, singularity -- in which case np.linalg.solve still
                    # returns a finite result, just one wildly (and often
                    # sign-flipping) amplified beyond anything physically
                    # meaningful. That's caught here explicitly: a very high
                    # condition number means driver values this year have likely
                    # pushed some response/modulation model's derivative far
                    # outside the range it was fit/validated on.
                    #
                    # np.linalg.cond() (SVD-based) is deliberately avoided: it was
                    # found to crash natively (no catchable Python exception) on
                    # at least one real deployment environment, which would be a
                    # far worse failure mode than the one being guarded against
                    # here. The ratio of the largest to smallest eigenvalue
                    # magnitude of (I - R) -- computed via np.linalg.eigvals(),
                    # confirmed stable on that same environment -- is a standard,
                    # cheaper proxy for the same thing: how close the matrix is to
                    # singular relative to its own scale.
                    eigenvalues = np.linalg.eigvals(I_minus_R)
                    min_abs_eigenvalue = np.min(np.abs(eigenvalues))
                    max_abs_eigenvalue = np.max(np.abs(eigenvalues))
                    condition_estimate = (
                        np.inf if min_abs_eigenvalue == 0 else max_abs_eigenvalue / min_abs_eigenvalue
                    )

                    # R and (I - R) share the same eigenvectors -- for any
                    # eigenvector v of R with eigenvalue lambda:
                    # (I - R)v = v - Rv = (1 - lambda)v -- so R's eigenvalues
                    # are just 1 - eigenvalues, no extra decomposition needed.
                    # condition_estimate (above) answers "how close is the
                    # CLOSEST eigenvalue of R to exactly 1" (what actually
                    # makes (I - R) singular); spectral_radius answers a
                    # related but different question -- "is the largest
                    # eigenvalue of R, by magnitude, still < 1" -- which is
                    # what a *convergent* cascade of within-year feedback
                    # reflections requires. (I - R) can stay well-conditioned
                    # (no eigenvalue near 1) while R's spectral radius is
                    # already >= 1, e.g. from a large *negative* or complex
                    # eigenvalue -- solvable, but the solution no longer
                    # represents a converging within-year process.
                    r_eigenvalues = 1 - eigenvalues
                    spectral_radius = float(np.max(np.abs(r_eigenvalues)))

                    # Recorded for every step that gets this far (not just
                    # ones that end up flagged) -- see self.R_track's
                    # docstring in __init__. Row/column order matches row_ids
                    # (both axes: (I - R) is square, indexed by the same
                    # "<year>_<flow>" ids on rows and columns).
                    year_entry = {
                        "condition_estimate": float(condition_estimate),
                        "spectral_radius": spectral_radius,
                        "n_rows": len(row_ids),
                    }
                    if self.keep_coupling_matrices:
                        year_entry["row_ids"] = list(row_ids)
                        year_entry["R"] = np.asarray(Rnew.todense()) if hasattr(Rnew, "todense") else np.asarray(Rnew)
                        year_entry["I_minus_R"] = I_minus_R.copy()
                    self.R_track[corresponding_absolute_time.year] = year_entry

                    if condition_estimate > _MAX_COUPLING_CONDITION_NUMBER:
                        self._raise_runaway(
                            corresponding_absolute_time,
                            "the instantaneous coupling matrix (I - R) is ill-conditioned "
                            f"(condition estimate {condition_estimate:.3g}, threshold "
                            f"{_MAX_COUPLING_CONDITION_NUMBER:.0e}), i.e. the within-year "
                            "feedback is effectively unbounded even though the matrix isn't "
                            "exactly singular. Check the response/modulation models and driver "
                            "patterns for this year -- response-function derivatives evaluated "
                            "far outside their validated/sample range are a common cause.",
                            condition_estimate=condition_estimate,
                            spectral_radius=spectral_radius,
                        )

                    # See _MAX_SPECTRAL_RADIUS's docstring: an exact
                    # mathematical boundary, not a numerical-precision
                    # heuristic like the condition-number check above, and
                    # checked independently of it -- (I - R) can be perfectly
                    # well-conditioned (solvable, no precision concern) while
                    # R's spectral radius has already crossed 1, at which
                    # point the closed-form solution stops representing a
                    # convergent physical process and can come out sign-
                    # flipped or otherwise nonsensical.
                    if spectral_radius > _MAX_SPECTRAL_RADIUS:
                        self._raise_runaway(
                            corresponding_absolute_time,
                            f"the instantaneous coupling matrix R has spectral radius "
                            f"{spectral_radius:.3g} > {_MAX_SPECTRAL_RADIUS:.3g}, i.e. the "
                            "within-year cascade of feedback reflections no longer converges "
                            "-- (I - R) may still be well-conditioned and solvable, but the "
                            "solution no longer represents a physically convergent process and "
                            "can come out sign-flipped or otherwise nonsensical.",
                            condition_estimate=condition_estimate,
                            spectral_radius=spectral_radius,
                        )

                    g_instant = np.linalg.solve(I_minus_R, f_perturb) - f_perturb  # We remove the initial accumulated perturbation as we will add the whole g accumulated vector at the end

                except np.linalg.LinAlgError:

                    # (I - R) itself (pre-solve) is still worth keeping even
                    # though the solve failed -- exact singularity is visible
                    # directly from this matrix (e.g. via its determinant or
                    # rank), which is exactly what a user investigating this
                    # error would want to check first.
                    self.R_track[corresponding_absolute_time.year] = {
                        "row_ids": list(row_ids),
                        "R": np.asarray(Rnew.todense()) if hasattr(Rnew, "todense") else np.asarray(Rnew),
                        "I_minus_R": I_minus_R.copy(),
                        "condition_estimate": None,  # eigvals() never got a usable result
                        "spectral_radius": None,
                        "n_rows": len(row_ids),
                    }  # kept in full even with keep_coupling_matrices=False: one year, needed to debug it
                    self._raise_runaway(
                        corresponding_absolute_time,
                        "the instantaneous coupling matrix (I - R) is singular, i.e. the "
                        "within-year feedback is infinite. Check the response/modulation "
                        "models and driver patterns for this year.",
                    )
                    # Only reached with raise_on_runaway=False: an exactly
                    # singular (I - R) has no unique solution at all (unlike
                    # the ill-conditioned case above, which still solves, just
                    # unreliably) -- there is no meaningful g_instant to fall
                    # back to, so treat this step as contributing no
                    # instantaneous coupling and let the propagation continue.
                    g_instant = np.zeros(len(row_ids))

                """ Sum g_accu and g_instant to get the total emissions due to all feedbacks at this time step"""

                g_feedbacks = {}  # The new emissions for next iteration
                g_tot = {}

                for flow in [self.feedbacks[feedback_key]["flow"][1] for feedback_key in self.feedbacks]:
                    g_feedbacks[flow] = 0

                for i, flows in enumerate(list(full_index)):

                    flow_id = str(flows[1])
                    # g total = g cumulated + g instant

                    g_tot[flow_id] = g_accumulated.get(flow_id, 0) + g_instant[i]

                    if flow_id in self.flow_to_feedback:  # If the flow is associated with a feedback, we will need it for the next step of the propagation
                        # A single source flow can feed into more than one
                        # feedback's channel (see flow_to_feedback's
                        # construction above); apply every registered target.
                        for target_flow, weight in self.flow_to_feedback[flow_id]:
                            g_feedbacks[target_flow] += g_tot[flow_id] * weight

                # Between-year divergence check (see RunawayFeedbackError's
                # docstring), same rationale as the feedback driver level check earlier in
                # this loop -- checked again here since a within-year coupling
                # solve that's finite and well-conditioned can still produce a
                # g_tot value that's already diverged, before it even gets a
                # chance to feed into next year's feedback driver level. Same grace-period
                # logic too: a flow crossing the threshold for one year isn't
                # enough on its own -- see _RUNAWAY_MIN_CONSECUTIVE_YEARS.
                magnitude_warnings = []
                for flow_id, amount in g_tot.items():
                    if not np.isfinite(amount):
                        self._raise_runaway(
                            corresponding_absolute_time,
                            f"flow {flow_id!r} total propagated amount is non-finite ({amount}).",
                            g_tot=g_tot,
                            flagged_flow_id=flow_id,
                        )
                        continue
                    if abs(amount) > _MAX_PROPAGATED_MAGNITUDE:
                        streak = self._gtot_runaway_streak.get(flow_id, 0) + 1
                        self._gtot_runaway_streak[flow_id] = streak
                        if streak >= _RUNAWAY_MIN_CONSECUTIVE_YEARS:
                            self._raise_runaway(
                                corresponding_absolute_time,
                                f"flow {flow_id!r} total propagated amount has stayed above "
                                f"{_MAX_PROPAGATED_MAGNITUDE:.0e} for {streak} consecutive years "
                                f"(currently {amount:.6g}) -- a sustained trend, not a transient spike.",
                                g_tot=g_tot,
                                flagged_flow_id=flow_id,
                            )
                        else:
                            magnitude_warnings.append((flow_id, abs(amount), streak))
                    else:
                        self._gtot_runaway_streak[flow_id] = 0
                self._log_runaway_summary(
                    corresponding_absolute_time, "Flow(s) above the magnitude threshold",
                    "flow(s)", magnitude_warnings,
                )

                # Growth-rate check (see _MAX_GROWTH_RATIO's docstring), same
                # rationale as the feedback driver level growth check earlier in this
                # loop. self.dict_gtot_time_step does NOT yet include this
                # step (assigned just below), so the lookback is
                # -_GROWTH_WINDOW_YEARS, not -(_GROWTH_WINDOW_YEARS + 1).
                gtot_years = sorted(self.dict_gtot_time_step)
                if len(gtot_years) >= _GROWTH_WINDOW_YEARS:
                    lookback_year = gtot_years[-_GROWTH_WINDOW_YEARS]
                    lookback_gtot = self.dict_gtot_time_step[lookback_year]
                    growth_warnings = []
                    for flow_id, amount in g_tot.items():
                        previous_amount = lookback_gtot.get(flow_id, 0.0)
                        if abs(amount) < _GROWTH_NOISE_FLOOR or abs(previous_amount) < _GROWTH_NOISE_FLOOR:
                            self._gtot_growth_streak[flow_id] = 0
                            continue
                        ratio = abs(amount) / abs(previous_amount)
                        if ratio > _MAX_GROWTH_RATIO:
                            streak = self._gtot_growth_streak.get(flow_id, 0) + 1
                            self._gtot_growth_streak[flow_id] = streak
                            # Always soft and always just joins the one-line
                            # summary -- see the matching comment on the
                            # feedback driver level growth-rate check above (with
                            # potentially thousands of flows, a full report
                            # per flow floods the output even limited to each
                            # flow's first crossing).
                            growth_warnings.append((flow_id, ratio, streak))
                        else:
                            self._gtot_growth_streak[flow_id] = 0
                    self._log_runaway_summary(
                        corresponding_absolute_time, "Flow(s) past the growth-rate threshold",
                        "flow(s)", growth_warnings,
                    )

                self.dict_gtot_time_step[corresponding_absolute_time.year] = g_tot
                self.dict_gtot_time_step_accu[corresponding_absolute_time.year] = g_accumulated
                self.dict_gtot_time_step_instant[corresponding_absolute_time.year] = g_instant

    def _check_pattern_fits_pipeline(self, pattern_length: int, feedback_key, what: str) -> None:
        """Raise a clear error if a response pattern is longer than the stocks are wide."""
        if pattern_length > self.pipeline_length:
            raise ValueError(
                f"Feedback '{feedback_key}': the {what} has {pattern_length} values but the stocks hold "
                f"{self.pipeline_length} (settings['pipeline_length'], default settings['time_horizon']). "
                "Shorten the pattern or raise settings['pipeline_length']."
            )

    def update_stocks_demands_and_compute_new_feedback_driver_level(self, g, time_step):

        """Update the stocks of accumulated feedback driver levels and demands (called each time step)."""

        # The emissions ``g`` added to the stocks here were emitted last year, so every
        # pattern describing their effects (driver level and induced demands) is chosen
        # with the driver levels of that year -- the same levels that chose their
        # same-year part (pattern[0], see prepare_inputs_for_instantaneous_matrices).
        # Snapshot them before the loop below updates any level: querying the live dict
        # made the result depend on the order of the feedbacks (a feedback listed later
        # saw the already-updated levels of the earlier ones), and the demand patterns,
        # queried after their own feedback's update, used this year's levels instead.
        levels_at_emission = dict(self.feedback_driver_level_states_total)

        # For each feedback key
        for i, feedback_key in enumerate(self.feedbacks):

            flow = self.feedbacks[feedback_key]["flow"][1]

            # We collect the exogenous feedback driver level evolution (what is not due to the studied feedback)
            exogenous_feedback_driver_level_evolution = self.feedbacks[feedback_key]["exogenous_feedback_driver_level_evolution"]

            # Add new emission of the time

            # The emissions at this time
            emission_t = g[flow]

            feedback_driver_level_pattern = self.feedbacks[feedback_key]["feedback_driver_level_pattern"].query(levels_at_emission)

            # Reshape
            feedback_driver_level_pattern = np.array(feedback_driver_level_pattern).reshape(1, len(feedback_driver_level_pattern))

            self._check_pattern_fits_pipeline(feedback_driver_level_pattern.shape[1], feedback_key, "feedback driver level pattern")

            # New row in the feedback driver level counter
            new_row =emission_t * np.hstack([feedback_driver_level_pattern, np.zeros((1, self.stock_counts[feedback_key].shape[1] - feedback_driver_level_pattern.shape[1]))])

            self.stock_counts[feedback_key] = np.vstack([self.stock_counts[feedback_key], new_row])

            # Time shift

            # Shifting the stock counter to the left
            self.stock_counts[feedback_key] = self.stock_counts[feedback_key][:, 1:]

            # Add a column of zeros at the end
            zeros_col = np.zeros((self.stock_counts[feedback_key].shape[0], 1))

            self.stock_counts[feedback_key] = np.hstack([self.stock_counts[feedback_key], zeros_col])

            # The endogenous feedback driver level applying at that time is the sum of the first column of the feedback driver level counter
            feedback_driver_level_t = self.stock_counts[feedback_key][:, 0].sum()

            self.feedback_driver_level_states_endo[feedback_key] = feedback_driver_level_t

            # The total feedback driver level for a feedback is the sum of the endogenous and exogenous one
            self.feedback_driver_level_states_total[feedback_key] = self.feedback_driver_level_states_endo[feedback_key] + exogenous_feedback_driver_level_evolution(time_step)

            # We do the same for demand stocks

            for e, key in enumerate(self.feedbacks[feedback_key]["effects"]):

                if self.feedbacks[feedback_key]["effects"][key]["type"] == "induced demand":

                    pattern_demand = self.feedbacks[feedback_key]["effects"][key]["values"].query(levels_at_emission)

                    # Add new delayed demands

                    self._check_pattern_fits_pipeline(len(pattern_demand), feedback_key, f"demand pattern of effect {key}")

                    new_row =emission_t * np.hstack([np.array(pattern_demand).reshape(1, len(pattern_demand)), np.zeros((1, len(self.delayed_demands_counts[feedback_key][key][0]) - len(pattern_demand)))])

                    self.delayed_demands_counts[feedback_key][key] = np.vstack([self.delayed_demands_counts[feedback_key][key], new_row])

                    # Time shift

                    self.delayed_demands_counts[feedback_key][key] = self.delayed_demands_counts[feedback_key][key][:, 1:]

                    # Add a column of zeros at the end

                    zeros_col = np.zeros((self.delayed_demands_counts[feedback_key][key].shape[0], 1))

                    self.delayed_demands_counts[feedback_key][key] = np.hstack([self.delayed_demands_counts[feedback_key][key], zeros_col])

                    # The endogenous demand applying at that time is the sum of the first column of the demand counter

                    demand_t = self.delayed_demands_counts[feedback_key][key][:, 0].sum()

                    self.demand_states_endo_total[feedback_key][key] = demand_t

    def update_efficiencies_and_demands(self):

        """Compute efficiency modifications and demands from accumulated stocks.

        Updates the dictionaries of effects accordingly and records which feedbacks
        must be propagated at this time step.
        """

        self.feedbacks_to_propagate = []  # list of feedbacks to propagate for this time step. They are the ones for which there will either be at least an endogenous efficiency modification or an induced demand

        for i, feedback_key in enumerate(self.feedbacks):

            dict_effects = self.feedbacks[feedback_key]["effects"]

            for key in dict_effects:

                if dict_effects[key]["type"] == "efficiency modification":

                    # Collect the response function for this effect
                    reponse_model_name = dict_effects[key]["response"]

                    # Compute new efficiency, function of the total feedback driver level (exo+endo)
                    absolute_new_efficiency = self.response_models(reponse_model_name, self.feedback_driver_level_states_total)

                    # Isolate the modification of efficiency due to the feedback
                    # The feedback driver level due to the feedback (endogenous) * the partial derivative of the response to the feedback driver level, which is a function of all feedbacks

                    endo_efficiency_change = self.feedback_driver_level_states_endo[feedback_key] * self.response_models.partial(reponse_model_name,
                                                                                                                     {key: self.feedback_driver_level_states_total[key] - self.feedback_driver_level_states_endo[key] for key in self.feedback_driver_level_states_total},
                                                                                                                     feedback_key)  # Derivative taken just before adding the endogenous feedback driver level

                    self.feedbacks[feedback_key]["effects"][key]["value_eff"] = [[float(absolute_new_efficiency)]]
                    self.feedbacks[feedback_key]["effects"][key]["eff_margi_change"] = [[float(endo_efficiency_change)]]

                    if endo_efficiency_change != 0 and feedback_key not in self.feedbacks_to_propagate:
                        # Then we will need to propagate this feedback at the current time step

                        self.feedbacks_to_propagate.append(feedback_key)

                elif dict_effects[key]["type"] == "induced demand":

                    modulation_model_name = dict_effects[key]["modulation"]

                    # The additional demand is modulated according to the feedback driver level of all feedbacks

                    modulated_demand = self.demand_states_endo_total[feedback_key][key] * self.response_models(modulation_model_name, self.feedback_driver_level_states_total)

                    self.feedbacks[feedback_key]["effects"][key]["modulated_demand"] = [[modulated_demand]]

                    if modulated_demand != 0 and feedback_key not in self.feedbacks_to_propagate:

                        # Then we will need to propagate this feedback at the current time step
                        self.feedbacks_to_propagate.append(feedback_key)

    def prepare_inputs_for_instantaneous_matrices(self):

        """Compute efficiency modifications and demands from instantaneous feedback driver levels/demands.

        Updates the dictionaries of instantaneous effects accordingly and records
        which feedbacks must be propagated at this time step.
        """

        feedback_driver_level_instant_dict = {}
        demand_instant_dict = {}

        # Collect instantaneous feedback driver levels and demands for all feedbacks
        for i, feedback_key in enumerate(self.feedbacks):

            feedback_driver_level_pattern = self.feedbacks[feedback_key]["feedback_driver_level_pattern"].query(self.feedback_driver_level_states_total)
            # Feedback driver level due to endogenous feedbacks only

            feedback_driver_level_t = feedback_driver_level_pattern[0]  # Instantaneous
            feedback_driver_level_instant_dict[feedback_key] = feedback_driver_level_t
            # No update of total feedback driver level used for absolute efficiency change as it's constant within a time step

            # Demands
            demand_instant_dict[feedback_key] = {}

            for e, key in enumerate(self.feedbacks[feedback_key]["effects_instant"]):

                if self.feedbacks[feedback_key]["effects_instant"][key]["type"] == "induced demand":

                    pattern_demand = self.feedbacks[feedback_key]["effects_instant"][key]["values"].query(self.feedback_driver_level_states_total)

                    demand_t = pattern_demand[0]

                    demand_instant_dict[feedback_key][key] = demand_t

        # Now prepare the instantaneous effects dictionary

        self.feedbacks_to_propagate = []  # list of feedbacks to propagate for this time step. They are the ones for which there will be either an endogenous efficiency modification or an induced demand
        for i, feedback_key in enumerate(self.feedbacks):

            dict_effects = self.feedbacks[feedback_key]["effects_instant"]

            for key in dict_effects:

                if dict_effects[key]["type"] == "efficiency modification":

                    reponse_model_name = dict_effects[key]["response"]

                    absolute_new_efficiency = self.response_models(reponse_model_name, self.feedback_driver_level_states_total)

                    endo_efficiency_change = feedback_driver_level_instant_dict[feedback_key] * self.response_models.partial(reponse_model_name,
                                                                                                                 {key: self.feedback_driver_level_states_total[key] - self.feedback_driver_level_states_endo[key] for key in self.feedback_driver_level_states_total},
                                                                                                                 feedback_key)  # Derivative taken just before adding the endogenous feedback driver level

                    self.feedbacks[feedback_key]["effects_instant"][key]["value_eff"] = [[float(absolute_new_efficiency)]]
                    self.feedbacks[feedback_key]["effects_instant"][key]["eff_margi_change"] = [[float(endo_efficiency_change)]]

                    if endo_efficiency_change != 0 and feedback_key not in self.feedbacks_to_propagate:  # Then we will need to propagate this feedback at the current time step

                        self.feedbacks_to_propagate.append(feedback_key)

                elif dict_effects[key]["type"] == "induced demand":

                    modulation_model_name = dict_effects[key]["modulation"]

                    # The additional demand is modulated according to the feedback driver level of all feedbacks

                    modulated_demand = demand_instant_dict[feedback_key][key] * self.response_models(modulation_model_name, self.feedback_driver_level_states_total)

                    self.feedbacks[feedback_key]["effects_instant"][key]["modulated_demand"] = [[modulated_demand]]

                    if modulated_demand != 0 and feedback_key not in self.feedbacks_to_propagate:  # Then we will need to propagate this feedback at the current time step

                        self.feedbacks_to_propagate.append(feedback_key)

    def prepare_computation_total_feedback_impact(self) -> None:

        """Assemble the temporalized inventory into a virtual activity for impact assessment."""

        _require_brightway()

        # Collect and organize emissions of each time step
        records = {
            f"{inner_key}_{outer_key}": value
            for outer_key, inner_dict in self.dict_gtot_time_step.items()
            for inner_key, value in inner_dict.items()
        }

        # Create DataFrame
        g_df = pd.DataFrame.from_dict(records, orient="index", columns=["values"])
        g_df = g_df.reset_index()

        self.tempo_inventory_total_feedback = g_df

        """ Collect and organize the temporalized inventory into an activity"""

        LCI_feedback = self.tempo_inventory_total_feedback.copy()

        LCI_feedback["flow_name"] = LCI_feedback["index"].apply(extract_year, mode="flow")
        LCI_feedback["year"] = LCI_feedback["index"].apply(extract_year, mode="year")

        self.LCI_feedback_inventory = LCI_feedback

        # To make it compatible with timex structure, we separate the positive and negative flows

        LCI_feedback_negative = LCI_feedback[LCI_feedback["values"] < 0]
        LCI_feedback_positive = LCI_feedback[LCI_feedback["values"] >= 0]

        # For the negative flows we keep the absolute values
        LCI_feedback_negative["values"] = LCI_feedback_negative["values"].apply(abs)

        # We sum them all and compute the share of the sum that each flow represents
        LCI_feedback_negative["sum_by_flow"] = LCI_feedback_negative.groupby("flow_name")["values"].transform("sum")
        LCI_feedback_negative["ratio"] = LCI_feedback_negative["values"] / LCI_feedback_negative["sum_by_flow"]

        # The relative year (0= first year) that this share of the flow happens
        LCI_feedback_negative["relative_year"] = LCI_feedback_negative["year"].apply(int) - self.first_emission_time.year

        # same logic for positive flows
        LCI_feedback_positive["sum_by_flow"] = LCI_feedback_positive.groupby("flow_name")["values"].transform("sum")
        LCI_feedback_positive["ratio"] = LCI_feedback_positive["values"] / LCI_feedback_positive["sum_by_flow"]

        LCI_feedback_positive["relative_year"] = LCI_feedback_positive["year"].apply(int) - self.first_emission_time.year

        self.LCI_feedback_positive = LCI_feedback_positive
        self.LCI_feedback_negative = LCI_feedback_negative

        """ Create extra database"""

        # We create an extra database which will contain the virtual activities to compute the total impact
        name_db_feedback_impact = "db_feedback_impact" + "-" + str(self.FU_perturbation)

        if name_db_feedback_impact in bd.databases:

            del bd.databases[name_db_feedback_impact]

        database_feedback = bd.Database(name_db_feedback_impact)
        database_feedback.register()

        # The virtual activity whose impact will be the total dynamic impact with retroactions
        name_acti_feedback = "acti_feedback" + str(self.FU_perturbation)

        data = {
            (name_db_feedback_impact, name_acti_feedback): {
                "name": name_acti_feedback,
                **{"reference product": name_acti_feedback},
                "location": "GLO",
                "exchanges": [
                    {
                        "input": (name_db_feedback_impact, name_acti_feedback),  # self-reference for production
                        "amount": 1,                        # production amount = 1
                        "type": "production"
                    }
                ]
            }
        }

        # Write the data to the database
        database_feedback.write(data)

        act_feedback = database_feedback.get(name_acti_feedback)

        """Create and add activities/flows using timex temporal distributions"""

        # Negative flows

        # we create the virtual activities with negative values for each flow

        for flow_name in np.unique(LCI_feedback_negative["flow_name"]):

            subselec = LCI_feedback_negative[LCI_feedback_negative["flow_name"] == flow_name]

            subselec = subselec.sort_values(by="relative_year")

            total_amount_flow = subselec.iloc[0]["sum_by_flow"]

            act = database_feedback.new_node(
                name=str(flow_name) + "negative",
                code=str(flow_name) + "negative",
                database=name_db_feedback_impact,
                **{"reference product": str(flow_name) + "negative"},
                location="GLO"
            )

            act.new_exchange(
                input=act,
                amount=1,
                type="production"
            ).save()

            # this virtual activity has a negative flow (i.e. negative emissions) equal to the total value
            act.new_exchange(
                input=bd.Database(self.biosphere_name).get(id=flow_name),
                amount=-total_amount_flow,  # negative sign
                type="biosphere"
            ).save()
            act.save()

            # Add to feedback act

            act_feedback.new_exchange(
                input=act,
                amount=1,
                type="technosphere"
            ).save()

            list_years = list(subselec["relative_year"])

            list_ratios = list(subselec["ratio"])

            # We use the temporal distribution to divide the total sum into timed shares of this total flow amount across time.
            tempo_dist = TemporalDistribution(
                date=np.array(list_years, dtype="timedelta64[Y]"),
                amount=np.array(list_ratios)
            )
            add_temporal_distribution_to_exchange(
                temporal_distribution=tempo_dist,
                input_code=act["code"],
                input_database=name_db_feedback_impact,
                output_code=act_feedback["code"],
                output_database=name_db_feedback_impact
            )

        # Positive
        # Same logic
        for flow_name in np.unique(LCI_feedback_positive["flow_name"]):

            subselec = LCI_feedback_positive[LCI_feedback_positive["flow_name"] == flow_name]

            subselec = subselec.sort_values(by="relative_year")

            total_amount_flow = subselec.iloc[0]["sum_by_flow"]

            act = database_feedback.new_node(
                name=str(flow_name) + "positive",
                code=str(flow_name) + "positive",
                database=name_db_feedback_impact,
                **{"reference product": str(flow_name) + "positive"},
                location="GLO"

            )

            act.new_exchange(
                input=act,
                amount=1,
                type="production"
            ).save()

            act.new_exchange(
                input=bd.Database(self.biosphere_name).get(id=flow_name),
                amount=total_amount_flow,  # positive sign
                type="biosphere"
            ).save()
            act.save()

            # Add to feedback act

            act_feedback.new_exchange(
                input=act,
                amount=1,
                type="technosphere"
            ).save()

            list_years = list(subselec["relative_year"])
            list_ratios = list(subselec["ratio"])

            tempo_dist = TemporalDistribution(
                date=np.array(list_years, dtype="timedelta64[Y]"),
                amount=np.array(list_ratios)
            )
            add_temporal_distribution_to_exchange(
                temporal_distribution=tempo_dist,
                input_code=act["code"],
                input_database=name_db_feedback_impact,
                output_code=act_feedback["code"],
                output_database=name_db_feedback_impact
            )

        self.name_db_feedback_impact = name_db_feedback_impact
        self.name_acti_feedback = name_acti_feedback

    def compute_impact_feedback_dynamic(self, perturbation_amount: float, metric, method,
                                        characterization_functions: Optional[dict] = None,
                                        cutoff: float = 1e-15, max_calc: int = 100_000) -> None:

        """Compute the dynamically characterized impact of the propagated feedbacks.

        ``cutoff``/``max_calc`` are passed straight through to
        :meth:`bw_timex.TimexLCA.build_timeline`, whose own defaults
        (``cutoff=1e-9``, ``max_calc=2000``) are tuned for a normal
        single-product LCA graph traversal, not this method's usage: the
        virtual "feedback impact" activity built by
        :meth:`prepare_computation_total_feedback_impact` links to one
        sub-activity per flow with a unit (amount=1) technosphere exchange,
        so ``build_timeline``'s RELATIVE cutoff (a branch is pruned once its
        contribution drops below ``cutoff`` times the total) compares each
        feedback's *characterized* contribution against the whole
        propagation's total -- and a feedback whose flows are individually
        small relative to a much larger co-propagating feedback can fall
        below the default ``1e-9`` entirely and vanish from
        ``non_charac_dynamic``/``dfs_dynamic``/``static_score`` with no
        warning (confirmed directly: a demo run's smaller "FB2" feedback
        had correct nonzero values in every year of
        ``dict_gtot_time_step``, yet zero rows survived into
        ``non_charac_dynamic`` at the default cutoff). A near-zero cutoff
        (``bw_timex`` requires ``cutoff > 0``, so not exactly ``0``) avoids
        silently dropping a whole feedback's contribution to the total
        score; ``max_calc`` is raised well above ``bw_timex``'s own default
        to match, since a smaller cutoff means more branches get explored
        before the traversal's iteration cap would silently (no warning
        either) truncate it instead.
        """

        _require_brightway()

        self.FU_amount = perturbation_amount

        # No more background databases. This has been preprocessed and we are just working with emissions now.
        database_dates = {
            self.name_db_feedback_impact: "dynamic"
        }

        tlca = TimexLCA(
            demand={(self.name_db_feedback_impact, self.name_acti_feedback): 1},
            method=method,
            database_dates=database_dates
        )

        df = tlca.build_timeline(
            starting_datetime=datetime.strptime(str(self.first_emission_time.year), "%Y"),
            cutoff=cutoff, max_calc=max_calc,
        )
        tlca.lci()
        tlca.static_lcia()

        self.static_score = tlca.static_score

        if not characterization_functions:
            # timex will use the IPCC ones

            dfs = tlca.dynamic_lcia(
                metric=metric,
                time_horizon=self.time_horizon,
                fixed_time_horizon=True
            )

            logger.info(" total GWP: %s", dfs["amount"].sum())

            non_charac = tlca.dynamic_inventory_df

        else:

            dfs = tlca.dynamic_lcia(
                metric=metric,
                time_horizon=self.time_horizon,
                fixed_time_horizon=True,
                characterization_functions=characterization_functions
            )

            non_charac = tlca.dynamic_inventory_df
            logger.info(" total GWP: %s", dfs["amount"].sum())

        # Final results
        self.tlca_feedback = tlca
        self.dfs_dynamic = dfs
        self.non_charac_dynamic = non_charac

    def compute_impact_feedback_static_methods(self, perturbation_amount: float, methods_static: list) -> None:

        """Compute the total feedback impact for a list of static LCIA methods."""

        _require_brightway()

        self.FU_amount = perturbation_amount

        self.methods_static = methods_static

        if self.pre_computed_charac_matrices == False:

            # Create empty dictionary to collect characterization matrices
            self.C_matrixes = {}

            # Make a LCA. It's only to load a LCA object. We do not care about the result.
            Lca = bc.LCA({(self.name_db_feedback_impact, self.name_acti_feedback): 1}, methods_static[0])
            Lca.lci()
            Lca.lcia()

            # Use switch_method and collect the characterization matrix for every change
            for meth in methods_static:
                Lca.switch_method(meth)
                self.C_matrixes[meth] = Lca.characterization_matrix

            self.pre_computed_charac_matrices = True

        lca = bc.LCA(
            demand={(self.name_db_feedback_impact, self.name_acti_feedback): 1},
            method=methods_static[0],
        )

        lca.lci()
        lca.lcia()

        self.results_methods_static = {}

        for m in methods_static:

            logger.info("Calculating impact %s", m)

            # Keyed by the full method tuple, not just m[1] (the LCIA
            # framework/dataset name, e.g. "ReCiPe 2016 v1.03, midpoint (H)"):
            # many distinct impact categories share that one element, so
            # keying by it alone would silently collide and overwrite when
            # comparing more than one category from the same framework.
            self.results_methods_static[m] = (self.C_matrixes[m] * lca.inventory).sum()  # This calculates the LCIA


class FeedbackMatrixGenerator:

    """Generate the feedback foreground database for one time step.

    Copies the initialization foreground, duplicates its activities, applies the
    efficiency modifications and induced demands encoded in ``dict_effects``, and
    relinks the resulting activities into an ordinary Brightway database -- no
    ``bw_timex``/temporal-distribution machinery involved, since every exchange
    it builds is already scoped to this single time step. Callers are free to
    solve the result with :class:`bw_timex.TimexLCA` (:class:`FeedbackMachine`)
    or plain :class:`bw2calc.LCA` (:class:`FeedbackMachineFaster`).
    """

    def __init__(self, dict_effects, exogenous_vars, functional_unit_name,
                 foreground_db, output_db_name, suffix, initial_time_db, initial_time_start, common_time_step, suffix_base_copyact="_year"):

        _require_brightway()

        self.suffix = suffix

        self.dict_effects = dict_effects

        self.common_step = common_time_step

        def add_suffix_to_dict_keys(input_dict, suffix):

            """Return a copy of ``input_dict`` with ``suffix`` appended to each key.

            If a key is a tuple, the suffix is added to each element; if a string,
            to the string itself.
            """

            new_dict = {}

            for key, value in input_dict.items():

                if isinstance(key, tuple):
                    new_key = tuple(f"{element}{suffix}" for element in key)

                elif isinstance(key, str):

                    new_key = f"{key}{suffix}"

                else:

                    raise ValueError(f"Unsupported key type: {type(key)}")

                new_dict[new_key] = value

            return new_dict

        self.dict_effects = add_suffix_to_dict_keys(self.dict_effects, self.suffix)

        self.exogenous_vars = exogenous_vars

        self.exogenous_vars = add_suffix_to_dict_keys(self.exogenous_vars, self.suffix)

        self.functional_unit_name = functional_unit_name

        self.foreground_db = foreground_db

        self.output_db_name = f"{output_db_name}"

        self.initial_time_db = initial_time_db

        self.initial_time_start = initial_time_start

        """ Create the feedback foreground db"""

        #  Create the database if not already present

        if output_db_name not in bd.databases:

            self.foreground_tempo = self.create_foreground_db()

        else:
            logger.debug("Database '%s' already exists. Deleting it.", self.output_db_name)
            del bd.databases[self.output_db_name]

            self.foreground_tempo = self.create_foreground_db()

        self.foreground_tempo = bd.Database(output_db_name)

        self.FU_act = self.foreground_tempo.get(functional_unit_name)

        self.time_steps = self.get_time_steps()

        self.list_modifs_efficiency_all = [k for k, v in self.dict_effects.items() if v["type"] == "efficiency modification"]

        self.activities_to_work_on = list(np.unique([k[1] for k in self.dict_effects]))

        self.suffix_base_copyact = suffix_base_copyact

    def create_temporal_database(self):

        """Wrapper that generates the full feedback database for the time step."""

        self.copy_FU()

        self.duplicate_activities()

        self.efficiency_modifications()

        self.induced_demands()

        self.clean_FU_exchanges()

        self.relink_temporalized_exchanges()

        self.clean_db()

    def create_foreground_db(self):

        """Generate the foreground feedback db by copying and suffixing the source foreground.

        Builds the same content a bulk ``Database.write()`` call would, but via
        ``new_node()``/``new_exchange()`` plus ``.save()`` instead of one bulk write.
        bw2data's ``Database.write()`` unconditionally VACUUMs the whole project's
        sqlite file afterward (``_efficient_write_many_data``), which takes a
        full-file exclusive lock -- and this method runs on every single
        per-time-step LCA call (every feedback, every step, both the accumulated
        and instantaneous pass), so that VACUUM was previously paid on every one
        of those calls. ``Activity.save()``/``Exchange.save()`` mark the database
        dirty the same way ``write()`` does (so ``databases.clean()`` still
        reprocesses it before any LCA reads it), just without ever vacuuming.
        """

        source_db = self.foreground_db

        target_db = self.output_db_name

        suffix = self.suffix

        # Read the live nodes/exchanges rather than Database.load(): load() returns the
        # exchange lists stored in the activity data, which are stale (or empty) for
        # activities built with .copy()/.new_exchange() instead of Database.write().
        src = {}
        for node in bd.Database(source_db):
            data = {k: v for k, v in node.as_dict().items() if k != "exchanges"}
            data["exchanges"] = [exc.as_dict() for exc in node.exchanges()]
            src[node.key] = data

        new_data = {}

        for (db, code), act in src.items():

            new_code = code + suffix

            new_name = act["name"] + suffix

            # Build new activity dict
            new_act = {k: v for k, v in act.items() if k != "exchanges"}
            new_act["code"] = new_code
            new_act["name"] = new_name

            new_exchanges = []
            for exc in act.get("exchanges", []):
                new_exc = exc.copy()
                in_db, in_code = new_exc["input"]

                # if input comes from same db, add suffix
                if in_db == source_db:
                    new_exc["input"] = (target_db, in_code + suffix)

                new_exchanges.append(new_exc)

            new_act["exchanges"] = new_exchanges

            new_data[(target_db, new_code)] = new_act

        # Create the database node-by-node/exchange-by-exchange instead of via
        # a single bulk Database.write() call (see docstring above for why).
        if target_db in bd.databases:
            del bd.databases[target_db]

        new_db = bd.Database(target_db)
        new_db.register()

        # Pass 1: create every node first, so pass 2 can resolve same-db
        # exchange targets regardless of write order (mirrors the two-pass
        # pattern already used in duplicate_activities() below).
        new_nodes = {}
        for (_, new_code), act_data in new_data.items():
            node_kwargs = {
                k: v for k, v in act_data.items()
                if k not in ("code", "database", "id", "exchanges")
            }
            try:
                new_node = new_db.new_node(code=new_code, **node_kwargs)
            except Exception as exc:
                # bw2data's own error here doesn't say which (database, code)
                # collided; add that context without changing any behavior
                # (re-raised as a plain RuntimeError, chained via `from exc`,
                # so the original error/traceback is still fully visible).
                existing_ids = (
                    [a.id for a in bd.Database(target_db) if a["code"] == new_code]
                    if target_db in bd.databases else "n/a"
                )
                raise RuntimeError(
                    f"{exc} -- pid={os.getpid()} target_db={target_db!r} new_code={new_code!r} "
                    f"existing_ids_for_this_db_code={existing_ids}"
                ) from exc
            new_node.save()
            new_nodes[new_code] = new_node

        # Pass 2: create exchanges. new_exchange() sets `output` to the
        # producing node automatically, so the exchange dict's own (stale,
        # source-db-suffixed) "output"/"id" fields are dropped rather than
        # passed through.
        for (_, new_code), act_data in new_data.items():
            node = new_nodes[new_code]
            for exc_data in act_data["exchanges"]:
                exc_input = exc_data["input"]
                input_ = new_nodes[exc_input[1]] if exc_input[0] == target_db else exc_input
                exc_kwargs = {
                    k: v for k, v in exc_data.items()
                    if k not in ("input", "output", "id")
                }
                node.new_exchange(input=input_, **exc_kwargs).save()
            node.save()

        return new_db

    def copy_act_withexchanges(self, act, new_name, new_code):

        """Clean copy of an activity together with its exchanges."""

        copy = self.foreground_tempo.new_node(
            name=new_name,
            code=new_code,
            location=act['location'],
            database=act['database']
        )
        copy.save()

        # Copy exchanges, always from original
        for exc in act.exchanges():

            if exc['type'] == "production":

                input_ = copy
            else:
                input_ = exc.input

            copy.new_exchange(
                input=input_,
                amount=exc['amount'],
                type=exc['type']
            ).save()
        copy.save()
        return copy

    def duplicate_activities(self):
        """Duplicate activities so that they can be modified as desired."""

        target_db = self.foreground_tempo

        suffix_base = self.suffix_base_copyact

        original_activities = list(target_db)

        years = self.time_steps

        target_db_name = self.output_db_name

        for i in years:
            suffix = f"{suffix_base}{i}"

            new_key_map = {}
            new_activities = {}
            new_node_map = {}

            # 1) Define new activity specs
            for act in original_activities:
                new_code = f"{act['code']}{suffix}"
                new_name = f"{act['name']}{suffix}"

                new_key = (target_db_name, new_code)
                new_key_map[act.key] = new_key

                new_activities[new_key] = {
                    'name': new_name,
                    'code': new_code,
                    'location': act.get('location', 'GLO'),
                    'reference product': act.get('reference product', ''),
                    'unit': act.get('unit', 'unit'),
                    'exchanges': [],
                    'time': i
                }

            # 2) Copy exchanges but don't link yet
            for act in original_activities:
                new_key = new_key_map[act.key]
                new_exchanges = []

                for exc in act.exchanges():
                    amount = float(exc['amount'])
                    exc_dict = {
                        'amount': amount,
                        'type': exc['type']

                    }

                    if exc.input[0] == target_db_name and exc.input in new_key_map:
                        exc_dict['input'] = new_key_map[exc.input]
                    else:
                        exc_dict['input'] = exc["input"]

                    new_exchanges.append(exc_dict)

                new_activities[new_key]['exchanges'] = new_exchanges

            # 3) Create all new activities first
            for new_key, act_data in new_activities.items():
                # `reference product` has a space, so it can't be passed as a
                # Python keyword argument -- kwarg'd as `reference_product` it
                # would land in the node's data dict under that literal
                # (underscored) key instead of bw2data's actual convention.
                node_kwargs = {
                    'name': act_data['name'],
                    'code': act_data['code'],
                    'location': act_data['location'],
                    'reference product': act_data['reference product'],
                    'unit': act_data['unit'],
                    'time': act_data['time'],
                }
                new_node = target_db.new_node(**node_kwargs)
                new_node.save()
                new_node_map[new_key] = new_node

            # 4) Now safely create exchanges
            for new_key, act_data in new_activities.items():
                new_node = new_node_map[new_key]

                for exc in act_data['exchanges']:
                    input_db_name, input_code = exc['input']

                    if input_db_name == target_db_name and exc['input'] in new_node_map:
                        input_act = new_node_map[exc['input']]
                    else:
                        input_db = bd.Database(input_db_name)
                        input_act = input_db.get(input_code)

                    new_exchange = new_node.new_exchange(
                        input=input_act,
                        amount=exc['amount'],
                        type=exc['type']

                    )
                    new_exchange.save()

                new_node.save()

    def efficiency_modifications(self):

        """Update the feedback matrix to account for the efficiency modifications induced by the feedback."""

        for act_to_work_on in self.activities_to_work_on:

            list_modifs = [key for key in self.dict_effects if key[1] == act_to_work_on]

            list_eff_mods = [k for k in list_modifs if self.dict_effects[k]["type"] == "efficiency modification"]

            if not list_eff_mods:
                continue

            act = self.foreground_tempo.get(act_to_work_on)

            for time_index, time in enumerate(self.time_steps):  # There's only one time step anyway. This could be useful in the future.

                # Create two copies of the activities.

                # The exo one will be used to model the effect of the exogenous demand when the feedback applies.
                # The "reuse" one will be used whenever it produces an output that is used by any activity in the feedback database.

                act_for_exo, act_for_reuse_fg = self.copy_and_name_activities(act_to_work_on, time, self.FU_act_copy_ori if act_to_work_on == self.functional_unit_name else act)

                act_for_exo.save()

                act_for_reuse_fg.save()

                list_exc_exo = list(act_for_exo.exchanges())
                list_to_mod_and_keep = []

                for modif_eff in list_eff_mods:

                    eff_value_change = self.dict_effects[modif_eff]["eff_margi_change"][time_index]  # What is due to the feedback
                    absolute_eff = self.dict_effects[modif_eff]["value_eff"][time_index]  # What is due to all feedbacks, plus exogenous variables.

                    # Modify exo copy
                    input_ = modif_eff[0]
                    exc = next(exc for exc in list_exc_exo if exc["input"][1] == input_)
                    list_to_mod_and_keep.append(exc)

                    ori_amt = exc["amount"]

                    exc["amount"] = ori_amt * eff_value_change[0]

                    exc.save()

                    # Modify reusable copy
                    reuse_exc = next(e for e in act_for_reuse_fg.exchanges() if e["input"] == exc["input"])
                    reuse_exc["amount"] = ori_amt * absolute_eff[0]

                    reuse_exc.save()

                # Remove the other exchanges to the exo activity.
                for exc in list_exc_exo:
                    if exc not in list_to_mod_and_keep and exc["type"] != "production":
                        exc["amount"] = 0
                        exc.save()

                act_for_exo.save()
                act_for_reuse_fg.save()

                # Add the exo act as an input to the FU one.
                self.link_exogenous_demand(act_to_work_on, act_for_exo)

    def link_exogenous_demand(self, name, act_for_exo):

        """Add the exo activity as an input to the FU activity."""

        # Get the corresponding value for the exogenous demand. Relative time
        # step 0 (initial_time_db == initial_time_start, the first emission
        # year) must read index 0 -- a trailing "- 1" here previously wrapped
        # that first year around to values[-1] (the *last* entry) via Python's
        # negative indexing, and shifted every later year's lookup back by one.
        time_index_for_exo_var = int((self.initial_time_db.year - self.initial_time_start.year) / self.common_step)

        amount = self.exogenous_vars[name]["values"][time_index_for_exo_var]

        self.FU_act.new_exchange(amount=amount, input=act_for_exo, type="technosphere").save()

        self.FU_act.save()

    def induced_demands(self):

        """Update the feedback matrix to account for the demands induced by the feedback."""

        for key in self.dict_effects:
            if self.dict_effects[key]["type"] != "induced demand":
                continue
            receiver = key[1]

            if receiver != self.functional_unit_name:
                raise ValueError("Induced demand must be associated with the perturbation FU")

            for time_index, time in enumerate(self.time_steps):

                sender = key[0]

                sender_act = self.foreground_tempo.get(sender + "_copy_ori") if sender == self.functional_unit_name else self.foreground_tempo.get(sender)

                # Make a copy of the activity. The activity is called "endo" because it captures demand that is due to the feedback (endogenous)
                act_copy = self.copy_act_withexchanges(sender_act, f"{sender}_endo_{time}", f"{sender}_endo_{time}")

                demand_value = self.dict_effects[key]["modulated_demand"][time_index][0]

                # Modify the efficiencies of this copy
                for mod_eff in self.list_modifs_efficiency_all:
                    if mod_eff[1] == sender:
                        eff_value = self.dict_effects[mod_eff]["value_eff"][time_index][0]
                        for exc in act_copy.exchanges():
                            if exc["input"][1] == mod_eff[0]:
                                exc["amount"] *= eff_value
                                exc.save()

                act_copy.save()

                # Add the endo demand activity as an input to the perturbation FU
                self.FU_act.new_exchange(amount=demand_value, input=act_copy, type="technosphere").save()

                self.FU_act.save()

    def relink_temporalized_exchanges(self):

        """Establish the missing links between the newly created activities."""

        list_acts = list(self.foreground_tempo)

        # We use the "reuse" acts to collect the necessary information (exchanges), and modify the duplicated activities accordingly.
        # The "reuse" activities will not be linked to the useful activities, and will be deleted at the end.
        for act in list_acts:

            if "_reuse_fg_" in act["code"]:

                # Get the act
                act_reuse = self.foreground_tempo.get(act["code"])

                time = "0"

                # We look for the counterpart activity in the duplicates ("mirror")

                corresponding_act_code = act_reuse["code"].replace("_reuse_fg_" + time, '', 1) + self.suffix_base_copyact + time

                act_mirror = self.foreground_tempo.get(corresponding_act_code)

                act_mirror.save()

                for exc in list(act_mirror.exchanges()):  # delete all original exchanges

                    if exc["type"] != "production":
                        exc.delete()

                for exc_reuse in list(act_reuse.exchanges()):  # add the new ones with the right values

                    if exc_reuse["type"] != "production":

                        if exc_reuse["input"][0] == self.output_db_name:  # if it's a technosphere input from the foreground (it can't be a reuse act)
                            # We collect the corresponding input in the mirror act
                            code_corresponding_mirror = exc_reuse["input"][1] + self.suffix_base_copyact + time
                        else:
                            code_corresponding_mirror = exc_reuse["input"][1]  # if it's not technosphere, it's the same input origin

                        new_exc = act_mirror.new_exchange(amount=exc_reuse["amount"], input=bd.Database(exc_reuse["input"][0]).get(code_corresponding_mirror), type=exc_reuse["type"])

                        new_exc.save()
                act_mirror.save()

            else:
                logger.debug("No 'reuse' activities")

        # Now we link activities by using the duplicated/mirror version, with the right efficiencies everywhere in the feedback database

        for act in list_acts:

            if not any(tag in act["code"] for tag in ["_endo_", "_exo_", "_reuse_fg_"]):  # filter not temporalized out

                continue

            timeact = "0"

            for exc in list(act.exchanges()):

                if exc["type"] == "technosphere":

                    if exc["input"][0] == self.output_db_name:

                        # mirror act
                        code_corresponding_mirror = exc["input"][1] + self.suffix_base_copyact + timeact

                        ori_amount = exc["amount"]

                        exc.delete()

                        new_exc = act.new_exchange(amount=ori_amount, input=self.foreground_tempo.get(code_corresponding_mirror), type="technosphere")

                        new_exc.save()

    def clean_db(self):

        """Delete the unnecessary activities used to ease database building."""

        # Only the helper activities this class creates ("_reuse_fg_<t>" and the FU's
        # "_copy_ori"). Matching a bare "copy"/"reuse" also deleted user activities
        # whose name merely contained those words (e.g. "pv_installation_copy"),
        # silently removing their whole effect.
        strings_to_match = ["_reuse_fg_", "_copy_ori"]

        # Collect activities to delete first (avoid modifying while iterating)
        acts_to_delete = [act for act in self.foreground_tempo if any(s in act["code"] for s in strings_to_match)]

        for act in acts_to_delete:
            act.delete()

    """Tool functions"""

    def get_time_steps(self):
        sample_key = next(iter(self.dict_effects))
        return self.dict_effects[sample_key]["time steps"]

    def copy_FU(self):

        FU_act_copy_ori = self.copy_act_withexchanges(self.FU_act, self.FU_act["name"] + "_copy_ori", self.FU_act["name"] + "_copy_ori")

        self.FU_act_copy_ori = FU_act_copy_ori

    def copy_and_name_activities(self, name, time, source_act):

        suffixtime = f"_{time}"

        act_for_exo = self.copy_act_withexchanges(source_act, f"{name}_exo{suffixtime}", f"{name}_exo{suffixtime}")

        act_for_reuse_fg = self.copy_act_withexchanges(source_act, f"{name}_reuse_fg{suffixtime}", f"{name}_reuse_fg{suffixtime}")

        return act_for_exo, act_for_reuse_fg

    def clean_FU_exchanges(self):

        """Clean the perturbation FU activity."""

        for exc in list(self.FU_act.exchanges()):
            if exc["type"] == "production":
                continue
            input_code = exc["input"][1]
            if "_endo_" not in input_code and "_exo_" not in input_code and "_reuse_fg_" not in input_code:
                exc.delete()

        self.FU_act.save()


# ---------------------------------------------------------------------------
# Deprecated aliases (kept for backward compatibility, to be removed later).
# ---------------------------------------------------------------------------
Feedback_machine = FeedbackMachine
Feedback_Matrix_Generator = FeedbackMatrixGenerator
