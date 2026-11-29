# -*- coding: utf-8 -*-
"""Analysis and plotting functions for :class:`FeedbackMachine.FeedbackMachine` results.

Every function here is a plain function of plain data (dicts / DataFrames /
numpy arrays / callables), not a method on
:class:`~FeedbackMachine.machine.FeedbackMachine` -- so a propagation can be run once,
its results exported (see :func:`collect_results_for_plotting`), and plotted later
without a live Brightway project. This mirrors the ``export_results`` pattern used
in the demonstration notebook, and the two "headline" plots
(:func:`plot_dynamic_inventory`, :func:`plot_dynamic_characterized_impact`)
intentionally mirror ``bw_timex.TimexLCA.plot_dynamic_inventory`` /
``plot_dynamic_characterized_inventory``, applied to the corresponding
:class:`~FeedbackMachine.machine.FeedbackMachine` attributes.

The functions fall into four groups:

Final result (what the propagation produced)
    :func:`plot_dynamic_inventory`, :func:`plot_dynamic_characterized_impact`,
    :func:`plot_flow_contribution_summary`.

Intermediate / diagnostic (how the propagation got there)
    :func:`plot_feedback_driver_level_trajectories`, :func:`plot_stock_pipeline`,
    :func:`plot_emissions_decomposition`, :func:`plot_feedback_flow_emissions`,
    :func:`plot_amplification_factor`,
    :func:`plot_endogenous_vs_exogenous`, :func:`plot_feedback_network`,
    :func:`compute_feedback_accumulated_emission_flows`,
    :func:`plot_coupling_condition_estimate`.

Comprehensive / composite (several results woven into one reading)
    :func:`plot_propagation_dashboard`, :func:`animate_propagation`.

Input exploration (sanity-check what you defined before propagating)
    :func:`plot_driver_pattern`, :func:`plot_driver_pattern_lookup`,
    :func:`plot_response_function`, :func:`plot_exogenous_evolution`.

Every plotting function accepts ``savefig`` (a path; format is inferred from the
extension, e.g. ``"figure.jpg"``) and ``dpi`` to save a copy directly.
:func:`export_analysis_report` runs every applicable one from the first three
groups on a single ``results`` bundle and saves them all into one consistently
organized folder -- the one function meant to be called routinely at the end
of a propagation (see the demonstration notebook). The "Input exploration"
group isn't included there, since those inspect the live objects used to
*build* a propagation, not its results.

matplotlib is an optional dependency of the package (install with
``pip install FeedbackMachine[plotting]`` or plain ``pip install matplotlib``); it is
imported lazily so that ``import FeedbackMachine`` never requires it.
"""

import logging
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .machine import _MAX_COUPLING_CONDITION_NUMBER

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    _MATPLOTLIB_IMPORT_ERROR = None
except ImportError as _exc:  # pragma: no cover - exercised only without matplotlib
    plt = None
    mpatches = None
    _MATPLOTLIB_IMPORT_ERROR = _exc


logger = logging.getLogger("FeedbackMachine")


def _require_matplotlib() -> None:
    """Raise a clear error if matplotlib is not importable."""
    if plt is None:
        raise ImportError(
            "This function requires matplotlib. Install it with "
            "`pip install matplotlib` or `pip install FeedbackMachine[plotting]`."
        ) from _MATPLOTLIB_IMPORT_ERROR


# ---------------------------------------------------------------------------
# Shared style: a validated categorical palette (fixed order, never cycled
# past 8 series) plus sequential/diverging ramps and neutral chart ink.
# ---------------------------------------------------------------------------

_CATEGORICAL = [
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
]
_BLUE = _CATEGORICAL[0]
_RED = _CATEGORICAL[7]
_SEQUENTIAL_BLUES = ["#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#184f95"]

_INK_PRIMARY = "#0b0b0b"
_INK_SECONDARY = "#52514e"
_GRID = "#e1e0d9"
_BASELINE = "#c3c2b7"
_SURFACE = "#fcfcfb"

_DEFAULT_DPI = 150
_YEARLY_ALIASES = ("Y", "YE", "A", "AS", "YS")


def _color_cycle(n):
    """Return ``n`` colors from the fixed categorical order, warning past 8."""
    if n > len(_CATEGORICAL):
        logger.warning(
            "%d series requested but only %d colors validated for CVD-safety; "
            "colors will repeat. Consider filtering to fewer series.",
            n, len(_CATEGORICAL),
        )
    return [_CATEGORICAL[i % len(_CATEGORICAL)] for i in range(n)]


def _year_to_date(year):
    """Place a bare year (as used by ``dict_gtot_time_step`` and friends) at Jan 1st.

    ``dict_gtot_time_step`` is keyed by integer year only, so this is the finest
    resolution representable -- not an approximation of a more precise date.
    """
    return pd.Timestamp(year=int(year), month=1, day=1)


def _series_dict_to_track(series_dict, first_year):
    """Convert ``{key: [v0, v1, ...]}`` into ``{date: {key: value}}`` from ``first_year``.

    The inverse-ish shape of :attr:`FeedbackMachine.feedback_driver_level_track`, used to reuse
    :func:`plot_feedback_driver_level_trajectories` for other per-feedback time series (e.g.
    exogenous evolutions, selected exogenous demands).
    """
    n = max((len(v) for v in series_dict.values()), default=0)
    return {
        _year_to_date(first_year + t): {
            k: v[t] for k, v in series_dict.items() if t < len(v)
        }
        for t in range(n)
    }


def _resample_sum(df, resolution):
    """Return the ``"amount"`` column of ``df`` (with a ``"date"`` column) resampled and summed.

    For yearly resolutions the resulting bins are re-anchored to Jan 1st of their
    year (rather than pandas' default year-end labeling), so this lines up with
    :func:`_year_to_date`-based panels when combined in :func:`plot_propagation_dashboard`
    or :func:`animate_propagation`.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    binned = df.set_index("date")["amount"].resample(resolution).sum()
    if resolution in _YEARLY_ALIASES:
        binned.index = binned.index.to_period("Y").to_timestamp()
    return binned


def _adaptive_bar_width_days(index, default=300):
    """Bar width (in days) that scales with the actual spacing of a resampled date index."""
    if len(index) < 2:
        return default
    spacing = np.diff(pd.DatetimeIndex(index).values).astype("timedelta64[D]").astype(float)
    return float(np.median(spacing)) * 0.7


def _set_robust_ylim(ax, y_values, percentiles=(10, 90), pad_fraction=0.1):
    """Zoom ``ax``'s y-axis to a percentile range of ``y_values`` rather than its bare min/max.

    A handful of extreme values (a transient spike, a divergent run) can
    otherwise stretch a linear axis so far that every other, individually
    reasonable value gets squashed flat near zero. Values outside the
    percentile range are still drawn -- their bars/line just extend past the
    visible frame -- this only changes what's *in frame*, not the data.
    Always includes 0 in the visible range, since these plots draw a
    ``axhline(0, ...)`` baseline.
    """
    finite = y_values[np.isfinite(y_values)]
    if finite.size == 0:
        return
    lo, hi = np.percentile(finite, percentiles)
    lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
    span = hi - lo
    pad = span * pad_fraction if span > 0 else max(abs(hi), abs(lo), 1e-12) * pad_fraction
    ax.set_ylim(lo - pad, hi + pad)


def _annotate_clipped_bars(ax, x_values, y_values):
    """Say which bars extend past a zoomed y-axis, instead of letting them look like a glitch.

    A zoomed axis (see :func:`_set_robust_ylim`) deliberately lets outliers run off
    the frame. The largest one gets its true value written inside the frame next to
    where it leaves it, and a note counts how many bars are cut (the full-scale
    version of the figure shows them whole).
    """
    lo, hi = ax.get_ylim()
    clipped = [(x, y) for x, y in zip(x_values, y_values) if np.isfinite(y) and (y > hi or y < lo)]
    if not clipped:
        return
    x_big, y_big = max(clipped, key=lambda item: abs(item[1]))
    edge = hi if y_big > hi else lo
    ax.annotate(f"{y_big:.3g}  (bar cut)", xy=(x_big, edge), xytext=(6, -4 if y_big > hi else 4),
                textcoords="offset points", ha="left", va="top" if y_big > hi else "bottom",
                fontsize=8, color=_INK_PRIMARY, annotation_clip=False,
                bbox=dict(boxstyle="round,pad=0.2", facecolor=_SURFACE, edgecolor=_BASELINE, linewidth=0.6))
    ax.text(0.99, 1.01, f"{len(clipped)} bar(s) cut -- see the full-scale figure",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=_INK_SECONDARY)


def _safe_slug(text):
    """Turn arbitrary text (e.g. an LCIA indicator name) into a filesystem-safe slug."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(text)).strip("_")


def _legend_outside(ax, fontsize=9, **kwargs):
    """Legend in the margin to the right of ``ax``, so it never covers bars, lines or arrows.

    Standalone figures (:func:`_new_ax`) and the dashboard use a constrained layout, which
    makes room for it; elsewhere ``tight_layout`` / ``bbox_inches="tight"`` do.
    """
    return ax.legend(frameon=False, fontsize=fontsize, loc="upper left", bbox_to_anchor=(1.02, 1),
                     borderaxespad=0, **kwargs)


def _new_ax(ax, figsize=(8, 4.5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    else:
        fig = ax.figure
    return fig, ax


def _flow_label(flow_labels, flow_id):
    """Look up a friendly name for ``flow_id`` in ``flow_labels``, robust to
    int-vs-str key mismatches: ``flow_labels`` is typically built straight
    from Brightway (``{f.id: f.get("name") for f in biosphere}``, integer
    keys), while flow ids elsewhere in this package are usually strings
    (e.g. ``feedback_associated_flow_ids``) -- a plain ``flow_labels.get(f)``
    silently misses whenever the two disagree, always falling back to the
    raw id even when a name is actually available. Tries the value as
    given, then as a string, then as an int, before giving up and returning
    the raw id (as a string).
    """
    if not flow_labels:
        return str(flow_id)
    if flow_id in flow_labels:
        return flow_labels[flow_id]
    str_key = str(flow_id)
    if str_key in flow_labels:
        return flow_labels[str_key]
    try:
        int_key = int(flow_id)
    except (TypeError, ValueError):
        return str_key
    return flow_labels.get(int_key, str_key)


def _style_axes(ax, ylabel=None, xlabel=None, title=None, grid_axis="y"):
    ax.set_facecolor(_SURFACE)
    ax.grid(True, axis=grid_axis, color=_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(_BASELINE)
    ax.tick_params(colors=_INK_SECONDARY, labelsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=_INK_SECONDARY, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=_INK_SECONDARY, fontsize=10)
    if title:
        ax.set_title(title, color=_INK_PRIMARY, fontsize=11, loc="left")
    return ax


def _empty_panel(ax, message, title):
    """Placeholder panel for a composite figure when the underlying data is missing."""
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes,
             color=_INK_SECONDARY, fontsize=9)
    _style_axes(ax, title=title)


def _maybe_savefig(fig, savefig, dpi):
    """Save ``fig`` to ``savefig`` if given (format inferred from its extension)."""
    if savefig:
        fig.savefig(savefig, dpi=dpi, bbox_inches="tight")


def _slice_by_year(d, upto_year):
    """Restrict a ``{year: ...}`` dict to years ``<= upto_year``."""
    return {y: v for y, v in d.items() if y <= upto_year}


def _slice_df_by_year(df, upto_year):
    """Restrict a dataframe with a ``"date"`` column to rows in years ``<= upto_year``."""
    if df is None or not len(df):
        return df
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    return df[df["date"].dt.year <= upto_year]


# ---------------------------------------------------------------------------
# Export helper
# ---------------------------------------------------------------------------

def collect_results_for_plotting(machine) -> dict:
    """Bundle a :class:`~FeedbackMachine.machine.FeedbackMachine`'s results for this module.

    Extends the ``export_results`` pattern from the demonstration notebook (which
    only carries the final-impact keys) with the intermediate propagation results
    and input variables needed by the other functions in this module, so the whole
    bundle can be pickled/exported and plotted later, independently of the machine
    instance or a live Brightway project.

    Call after :meth:`FeedbackMachine.propagate`. The keys that depend on
    :meth:`~FeedbackMachine.prepare_computation_total_feedback_impact` /
    :meth:`~FeedbackMachine.compute_impact_feedback_dynamic` are ``None`` if those
    steps have not been run yet.

    Parameters
    ----------
    machine : FeedbackMachine.FeedbackMachine
        A machine instance on which :meth:`~FeedbackMachine.propagate` has run.

    Returns
    -------
    dict
    """
    n_steps = len(machine.dict_gtot_time_step) or machine.time_horizon

    exogenous_feedback_driver_level_track = {
        key: [float(fb["exogenous_feedback_driver_level_evolution"](t)) for t in range(n_steps)]
        for key, fb in machine.feedbacks.items()
    }
    exogenous_demands = {
        key: {
            act: [float(np.ravel(val)[0]) for val in spec["values"]]
            for act, spec in fb.get("exogenous_dict", {}).items()
        }
        for key, fb in machine.feedbacks.items()
    }

    # Own + associated flow ids per feedback -- e.g. every CO2-fossil variant
    # feeding FB1's channel, not just its one "primary" flow -- so a
    # per-feedback dynamic-inventory plot (see plot_dynamic_inventory's
    # `flows` argument) can show everything actually attributed to that
    # feedback, not just the single id it happens to be keyed by.
    feedback_associated_flow_ids = {
        k: [v["flow"][1]] + list(v["flow"][2]) for k, v in machine.feedbacks.items()
    }

    # Human-readable names of the feedbacks' flows (for plots that list flows). Needs a
    # live Brightway project; silently left empty (plots then show the raw ids) if
    # bw2data or the project is not available.
    flow_labels = {}
    try:
        import bw2data as bd
        for flow_ids in feedback_associated_flow_ids.values():
            for flow_id in flow_ids:
                node = bd.get_node(id=int(flow_id))
                categories = ", ".join(str(c) for c in (node.get("categories") or ()))
                flow_labels[str(flow_id)] = f"{node['name']} ({categories})" if categories else str(node["name"])
    except Exception:  # noqa: BLE001 -- labels are cosmetic
        pass

    # Raw pattern data (not the live PatternLookup object) behind each
    # feedback's feedback_driver_level_pattern, so it can be replotted later from the
    # pickled bundle alone. ``None`` for any feedback whose pattern isn't a
    # PatternLookup (the only mode currently supported, but this
    # degrades gracefully rather than raising if that ever changes).
    driver_patterns = {
        k: list(v["feedback_driver_level_pattern"].lists) if hasattr(v["feedback_driver_level_pattern"], "lists") else None
        for k, v in machine.feedbacks.items()
    }

    return {
        # Final result (as in the demonstration notebook's export_results).
        "name_db_feedback_impact": getattr(machine, "name_db_feedback_impact", None),
        "name_acti_feedback": getattr(machine, "name_acti_feedback", None),
        "database_dates_compute_impact": machine.database_dates_bg,
        "dfs": getattr(machine, "dfs_dynamic", None),
        "non_charac_dynamic": getattr(machine, "non_charac_dynamic", None),
        "static_score": getattr(machine, "static_score", None),
        "results_methods_static": getattr(machine, "results_methods_static", None),
        "first_emission_time_year": machine.first_emission_time.year,
        "first_emission_time": machine.first_emission_time,
        "time_horizon": machine.time_horizon,
        # Intermediate / diagnostic results.
        "dict_gtot_time_step": machine.dict_gtot_time_step,
        "dict_gtot_time_step_accu": machine.dict_gtot_time_step_accu,
        "feedback_driver_level_track": machine.feedback_driver_level_track,
        "stock_track": machine.stock_track,
        "delayed_demand_track": getattr(machine, "delayed_demand_track", None),
        "coupling_track": getattr(machine, "coupling_track", None),
        "R_track": getattr(machine, "R_track", None),
        "feedback_keys": list(machine.feedbacks.keys()),
        "feedback_flow_ids": {k: v["flow"][1] for k, v in machine.feedbacks.items()},
        "feedback_associated_flow_ids": feedback_associated_flow_ids,
        "flow_to_feedback": getattr(machine, "flow_to_feedback", None),
        "flow_labels": flow_labels,
        # Each feedback's own accumulated-effects LCI, per propagated year --
        # {feedback_key: {year: DataFrame(date, flow, amount)}} -- i.e. what
        # machine.feedbacks[key]["g_cu_solo"] holds live. This is feedback
        # key's own solo inventory (summed together with every other
        # feedback's to build dict_gtot_time_step_accu), so splitting one
        # feedback's own g_cu_solo rows by which feedback's flow set they
        # fall into is what compute_feedback_accumulated_emission_flows uses.
        "g_cu_solo": {k: dict(v.get("g_cu_solo", {})) for k, v in machine.feedbacks.items()},
        # Same idea as g_cu_solo, but each feedback's own *instantaneous*-effects
        # LCI (the within-year LCA run on its own flow's instantaneous
        # perturbation) instead of the accumulated one -- what
        # machine.feedbacks[key]["g_instant_solo"] holds live. Used by
        # compute_feedback_instantaneous_emission_flows for the instantaneous
        # coupling network panel: an actual emitted quantity, unlike
        # coupling_track's Rnew coefficient.
        "g_instant_solo": {k: dict(v.get("g_instant_solo", {})) for k, v in machine.feedbacks.items()},
        "driver_patterns": driver_patterns,
        "FU_perturbation": machine.FU_perturbation,
        "LCI_feedback_positive": getattr(machine, "LCI_feedback_positive", None),
        "LCI_feedback_negative": getattr(machine, "LCI_feedback_negative", None),
        # Input variables (for plot_endogenous_vs_exogenous).
        "exogenous_feedback_driver_level_track": exogenous_feedback_driver_level_track,
        "exogenous_demands": exogenous_demands,
    }


# ---------------------------------------------------------------------------
# Diagnostic plots: how the propagation got there
# ---------------------------------------------------------------------------

def plot_feedback_driver_level_trajectories(feedback_driver_level_track, feedback_keys=None, title=None, ylabel=None,
                                 ax=None, savefig=None, dpi=_DEFAULT_DPI):
    """Plot each feedback's endogenous feedback driver level trajectory over the propagation.

    The endogenous feedback driver level is the part of a feedback's driver level
    attributable to the propagated feedback itself, as opposed to its exogenous
    evolution; it is the quantity snapshotted at every time step into
    :attr:`FeedbackMachine.feedback_driver_level_track`. A trajectory that keeps growing
    instead of settling is the qualitative sign of a feedback that has not yet
    reached a new equilibrium -- see :func:`plot_amplification_factor` for a more
    direct, single-flow version of the same diagnostic, and
    :func:`plot_endogenous_vs_exogenous` to compare it against its drivers.

    ``title``/``ylabel`` let this function double as a generic "one line per
    feedback over time" plotter -- :func:`plot_endogenous_vs_exogenous` reuses it
    for the exogenous-side panels.

    Parameters
    ----------
    feedback_driver_level_track : dict
        ``FeedbackMachine.feedback_driver_level_track``: ``{absolute_time: {feedback_key: value}}``.
    feedback_keys : list of str, optional
        Restrict the plot to these feedbacks (default: all found in ``feedback_driver_level_track``).
    title, ylabel : str, optional
        Override the default title/y-axis label.
    ax : matplotlib.axes.Axes, optional
        Draw into an existing axes instead of creating a new figure.
    savefig : str, optional
        Path to save the figure to (format inferred from the extension).
    dpi : int
        Resolution used when saving.

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    dates = sorted(feedback_driver_level_track)
    keys = feedback_keys or sorted({k for d in dates for k in feedback_driver_level_track[d]})
    colors = _color_cycle(len(keys))

    owns_fig = ax is None
    fig, ax = _new_ax(ax)
    for key, color in zip(keys, colors):
        y = [feedback_driver_level_track[d].get(key, np.nan) for d in dates]
        ax.plot(dates, y, color=color, linewidth=2, solid_capstyle="round", label=key)
        if len(keys) == 1:  # with several lines the legend names them
            ax.annotate(key, xy=(dates[-1], y[-1]), xytext=(4, 0),
                        textcoords="offset points", color=color, fontsize=9, va="center")

    ax.axhline(0, color=_BASELINE, linewidth=1, linestyle="--", zorder=0)
    _style_axes(ax, ylabel=ylabel or "Endogenous feedback driver level", xlabel="Year",
                title=title or "Feedback driver level trajectories")
    if len(keys) >= 2:
        _legend_outside(ax, fontsize=9)
    if owns_fig:
        fig.autofmt_xdate()
    _maybe_savefig(fig, savefig, dpi)
    return fig, ax


def _plot_pipeline(matrix, row_dates, at_time, horizon_last_year, by_cohort, ylabel, title,
                   ax, savefig, dpi):
    """Shared drawing of a queued-effects pipeline: one bar per year still to unfold.

    ``matrix`` has one row per past emission (dated by ``row_dates``) and one column per
    year ahead of ``at_time``. A divider marks the end of the time horizon: bars to its
    right are effects the propagation never reaches.
    """
    matrix = np.atleast_2d(np.asarray(matrix, dtype=float))
    n_cols = matrix.shape[1]
    years_ahead = np.arange(n_cols)

    # Column c is the year at_time.year + c; the horizon's last year is horizon_last_year.
    last_in_horizon = max(int(horizon_last_year) - at_time.year, 0)
    beyond = years_ahead > last_in_horizon

    fig, ax = _new_ax(ax)
    if by_cohort and matrix.shape[0]:
        n_rows = matrix.shape[0]
        few = n_rows <= len(_CATEGORICAL)
        colors = _color_cycle(n_rows) if few else list(plt.get_cmap("Blues")(np.linspace(0.3, 0.9, n_rows)))
        bottom_pos = np.zeros(n_cols)
        bottom_neg = np.zeros(n_cols)
        for row, date, color in zip(matrix, row_dates, colors):
            bottom = np.where(row >= 0, bottom_pos, bottom_neg)
            ax.bar(years_ahead, row, bottom=bottom, color=color, width=0.7, zorder=2, label=f"{date:%Y}")
            bottom_pos = bottom_pos + np.where(row >= 0, row, 0.0)
            bottom_neg = bottom_neg + np.where(row < 0, row, 0.0)
        if few:
            _legend_outside(ax, fontsize=9, title="Emission year", title_fontsize=9)
    else:
        queued = matrix.sum(axis=0)
        colors = [_SEQUENTIAL_BLUES[4] if b else _SEQUENTIAL_BLUES[1] for b in beyond]
        ax.bar(years_ahead, queued, color=colors, width=0.7, zorder=2)

    if beyond.any():
        ax.axvline(last_in_horizon + 0.5, color=_INK_SECONDARY, linewidth=1.2, linestyle="--", zorder=3)
        ax.annotate("after the time horizon \u2192", xy=(last_in_horizon + 0.5, 1.0),
                    xycoords=("data", "axes fraction"), xytext=(4, -4), textcoords="offset points",
                    ha="left", va="top", fontsize=9, color=_INK_SECONDARY)
    _style_axes(ax, ylabel=ylabel, xlabel=f"Years ahead of {at_time:%Y}", title=title)
    _maybe_savefig(fig, savefig, dpi)
    return fig, ax


def plot_stock_pipeline(stock_track, feedback_key, at_time, ax=None, savefig=None, dpi=_DEFAULT_DPI,
                        by_cohort=False, horizon_last_year=None):
    """Plot a feedback's future feedback driver level effect already queued at ``at_time``.

    :attr:`FeedbackMachine.stock_track` stores, at every time step, a snapshot of
    the internal cohort matrices (:attr:`FeedbackMachine.stock_counts`): one row
    per past emission, one column per year still to unfold, holding the
    not-yet-materialized share of that emission's feedback driver level pattern. Summing over
    the rows gives, for each future year, the total endogenous feedback driver level already
    "in the pipeline" -- the propagation's memory at that instant, and a preview
    of feedback driver level still to come even if no further emission occurred.

    Taken at the last propagated year, the bars right of the dashed divider are the
    effect still queued when the time horizon ends. They are only non-zero if the
    response patterns extend past the horizon *and* the stocks are wide enough to
    hold them (``settings["pipeline_length"]`` > ``settings["time_horizon"]``).

    Parameters
    ----------
    stock_track : dict
        ``FeedbackMachine.stock_track``: ``{absolute_time: {feedback_key: ndarray}}``.
    feedback_key : str
        Which feedback's stock to plot.
    at_time : datetime
        Which snapshot to use; must be a key of ``stock_track`` (pick one from
        ``sorted(stock_track)``).
    ax : matplotlib.axes.Axes, optional
    savefig : str, optional
    dpi : int
    by_cohort : bool
        Stack each bar by the emission year that queued it (one segment per row of the
        stock matrix) instead of drawing the total.
    horizon_last_year : int, optional
        Calendar year of the last step inside the time horizon, i.e.
        ``first_emission_time.year + time_horizon - 1``. Defaults to ``at_time``'s
        year (right when ``at_time`` is the last propagated step); pass it explicitly
        when plotting an earlier snapshot, or a run that stopped before the horizon.

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    matrix = np.asarray(stock_track[at_time][feedback_key])
    # Row r of the stock matrix is the emission queued at the r-th propagated step.
    row_dates = [d for d in sorted(stock_track) if d <= at_time]
    return _plot_pipeline(
        matrix, row_dates, at_time, horizon_last_year if horizon_last_year is not None else at_time.year,
        by_cohort, "Queued endogenous feedback driver level",
        f"Feedback driver level pipeline for '{feedback_key}' at {at_time:%Y}", ax, savefig, dpi,
    )


def plot_demand_pipeline(delayed_demand_track, feedback_key, effect_key, at_time, ax=None, savefig=None,
                         dpi=_DEFAULT_DPI, by_cohort=False, horizon_last_year=None):
    """Plot an induced-demand effect's future demand already queued at ``at_time``.

    The demand counterpart of :func:`plot_stock_pipeline`, for one ``"induced demand"``
    effect of one feedback, read from :attr:`FeedbackMachine.delayed_demand_track`
    (``{absolute_time: {feedback_key: {effect_key: ndarray}}}``). Each bar is the
    demand (in the activity's own unit) that emissions already made will trigger
    ``n`` years from ``at_time``. At the last propagated year, the bars right of the
    dashed divider are demand the propagation never reaches.

    Parameters
    ----------
    delayed_demand_track : dict
        ``FeedbackMachine.delayed_demand_track``.
    feedback_key : str
        Which feedback.
    effect_key : tuple
        The effect's key in the feedback's ``"effects"`` dictionary, e.g.
        ``("cooling_electricity_demand_AT_SA", "FB12_cooling_PV")``.
    at_time : datetime
        Which snapshot to use; must be a key of ``delayed_demand_track``.
    ax, savefig, dpi, by_cohort, horizon_last_year
        As in :func:`plot_stock_pipeline`.

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    matrix = np.asarray(delayed_demand_track[at_time][feedback_key][effect_key])
    # Row 0 is the all-zero placeholder the stock starts with; row r >= 1 is the
    # emission queued at the (r-1)-th propagated step.
    matrix = matrix[1:]
    row_dates = [d for d in sorted(delayed_demand_track) if d <= at_time]
    target = effect_key[0] if isinstance(effect_key, tuple) else effect_key
    return _plot_pipeline(
        matrix, row_dates, at_time, horizon_last_year if horizon_last_year is not None else at_time.year,
        by_cohort, "Queued induced demand",
        f"Demand pipeline for '{feedback_key}': {target} at {at_time:%Y}", ax, savefig, dpi,
    )


def plot_emissions_decomposition(dict_gtot_time_step, dict_gtot_time_step_accu, flow=None, flows=None,
                                  ax=None, savefig=None, dpi=_DEFAULT_DPI, title=None, separate_instant=False):
    """Decompose each year's propagated emissions into accumulated vs. instantaneous.

    At every time step the machine computes two contributions (see
    :meth:`FeedbackMachine.propagate`): emissions carried over from previously
    queued effects (``dict_gtot_time_step_accu``) and emissions from the
    within-year feedback coupling, taken here as the remainder
    (``total - accumulated``). Their relative weight is a useful sanity check of
    the propagation: a growing instantaneous share signals strong same-year
    coupling between feedbacks -- the ``(I - R)`` system in
    :meth:`FeedbackMachine.propagate` -- which is where runaway feedback first
    shows up (see :class:`FeedbackMachine.RunawayFeedbackError`).

    Years are placed at Jan 1st for display, since ``dict_gtot_time_step`` is
    keyed by year only.

    Parameters
    ----------
    dict_gtot_time_step : dict
        ``FeedbackMachine.dict_gtot_time_step``: ``{year: {flow_id: amount}}``.
    dict_gtot_time_step_accu : dict
        ``FeedbackMachine.dict_gtot_time_step_accu``, same structure.
    flow : str, optional
        Restrict to one elementary-flow id.
    flows : list, optional
        Restrict to these elementary-flow ids (their amounts are summed, as in
        :func:`plot_dynamic_inventory`'s ``flows``). Pass the union of the
        feedbacks' own + associated flows
        (``results["feedback_associated_flow_ids"]``) to leave out the thousands of
        unrelated background flows the propagated inventory also contains, which
        otherwise dominate the sum. Ids are compared as strings. Default (both
        ``flow`` and ``flows`` omitted): sum over every flow present each year.
    ax : matplotlib.axes.Axes, optional
    savefig : str, optional
    dpi : int
    title : str, optional
        Overrides the default title.
    separate_instant : bool
        Add a second panel under the stacked one with the instantaneous part alone, on its
        own y-axis (only when ``ax`` is not given). The instantaneous part is typically orders
        of magnitude below the accumulated one -- and far below the initial emission -- so on
        the shared scale its bars are too thin to see. The returned axes is the stacked one;
        the other is ``fig.axes[1]``.

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    years = sorted(dict_gtot_time_step)
    dates = [_year_to_date(y) for y in years]
    selected = {str(f) for f in flows} if flows is not None else None
    if flow is not None:
        selected = {str(flow)}

    def _year_total(d, year):
        row = d.get(year, {})
        if selected is not None:
            return float(sum(v for k, v in row.items() if str(k) in selected))
        return float(sum(row.values()))

    total = np.array([_year_total(dict_gtot_time_step, y) for y in years])
    accu = np.array([_year_total(dict_gtot_time_step_accu, y) for y in years])
    instant = total - accu
    width = _adaptive_bar_width_days(dates)

    owns_fig = ax is None
    ax_instant_only = None
    if separate_instant and ax is None:
        fig, (ax, ax_instant_only) = plt.subplots(2, 1, figsize=(9.5, 6.5), sharex=True,
                                                  gridspec_kw={"height_ratios": [2, 1.3]})
    else:
        fig, ax = _new_ax(ax)
    ax.bar(dates, accu, width=width, color=_CATEGORICAL[0], label="Accumulated (past emissions)",
           edgecolor=_SURFACE, linewidth=0.6, zorder=2)
    ax.bar(dates, instant, bottom=accu, width=width, color=_CATEGORICAL[1],
           label="Instantaneous (same-year coupling)", edgecolor=_SURFACE, linewidth=0.6, zorder=2)
    ax.axhline(0, color=_BASELINE, linewidth=1, zorder=1)
    default_title = "Accumulated vs. instantaneous emissions"
    if flow is not None:
        default_title += f" ({flow})"
    elif flows is not None:
        default_title += " (feedback-associated flows)"
    _style_axes(ax, ylabel="Emissions [kg]", xlabel="Date", title=title or default_title)
    _legend_outside(ax, fontsize=9)
    if ax_instant_only is not None:
        ax_instant_only.bar(dates, instant, width=width, color=_CATEGORICAL[1], edgecolor=_SURFACE,
                            linewidth=0.6, zorder=2)
        ax_instant_only.axhline(0, color=_BASELINE, linewidth=1, zorder=1)
        _style_axes(ax_instant_only, ylabel="Emissions [kg]", xlabel="Date",
                    title="Instantaneous part only (own scale)")
    if owns_fig:
        fig.autofmt_xdate()
        if ax_instant_only is not None:
            fig.tight_layout()
    _maybe_savefig(fig, savefig, dpi)
    return fig, ax


def plot_emissions_decomposition_by_feedback(dict_gtot_time_step, dict_gtot_time_step_accu,
                                             feedback_associated_flow_ids, savefig=None, dpi=_DEFAULT_DPI):
    """Accumulated vs. instantaneous emissions, one row per feedback (its own + associated flows).

    Left: the stacked decomposition of :func:`plot_emissions_decomposition` restricted to that
    feedback's flows; right: its instantaneous part alone, on its own scale. Each row has its own
    y-axes, so a feedback whose flows are emitted in tiny amounts (e.g. arsenic) is readable next to
    CO2-driven ones. Feedbacks that share flows (here FB1 and FB2) show the same numbers.

    Returns
    -------
    (matplotlib.figure.Figure, numpy.ndarray of Axes)
    """
    _require_matplotlib()
    keys = list(feedback_associated_flow_ids)
    fig, axes = plt.subplots(len(keys), 2, figsize=(12, 3.0 * max(len(keys), 1)), squeeze=False)
    years = sorted(dict_gtot_time_step)
    dates = [_year_to_date(y) for y in years]
    width = _adaptive_bar_width_days(dates)
    for row, key in enumerate(keys):
        selected = {str(f) for f in feedback_associated_flow_ids[key]}

        def _total(d, year):
            return float(sum(v for k, v in d.get(year, {}).items() if str(k) in selected))

        total = np.array([_total(dict_gtot_time_step, y) for y in years])
        accu = np.array([_total(dict_gtot_time_step_accu, y) for y in years])
        instant = total - accu
        ax_stack, ax_inst = axes[row]
        ax_stack.bar(dates, accu, width=width, color=_CATEGORICAL[0], label="Accumulated", zorder=2,
                     edgecolor=_SURFACE, linewidth=0.4)
        ax_stack.bar(dates, instant, bottom=accu, width=width, color=_CATEGORICAL[1], label="Instantaneous",
                     zorder=2, edgecolor=_SURFACE, linewidth=0.4)
        ax_inst.bar(dates, instant, width=width, color=_CATEGORICAL[1], zorder=2, edgecolor=_SURFACE, linewidth=0.4)
        for axis in (ax_stack, ax_inst):
            axis.axhline(0, color=_BASELINE, linewidth=1, zorder=1)
        _style_axes(ax_stack, ylabel="Emissions [kg]", title=f"{key}: accumulated + instantaneous")
        _style_axes(ax_inst, title=f"{key}: instantaneous only (own scale)")
        if row == 0:
            _legend_outside(ax_stack, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    _maybe_savefig(fig, savefig, dpi)
    return fig, axes


def plot_feedback_flow_emissions(dict_gtot_time_step, feedback_flow_ids, cumulative=False, ax=None,
                                  savefig=None, dpi=_DEFAULT_DPI):
    """Plot, per feedback, the total emissions of its own defining elementary flow over time.

    Tracks how strongly each feedback keeps re-triggering itself: for feedback
    ``k`` with elementary-flow id ``feedback_flow_ids[k]``, reads
    ``dict_gtot_time_step[year][feedback_flow_ids[k]]`` at every propagated year.
    For the feedback whose flow matches ``settings["FU_perturbation"]``, year 0 is
    the initial +1 pulse.

    Parameters
    ----------
    dict_gtot_time_step : dict
        ``FeedbackMachine.dict_gtot_time_step``.
    feedback_flow_ids : dict
        ``{feedback_key: flow_id}``, e.g.
        ``{k: v["flow"][1] for k, v in machine.feedbacks.items()}`` (also available
        as ``collect_results_for_plotting(machine)["feedback_flow_ids"]``).
    cumulative : bool
        Plot the running total instead of the per-year amount.
    ax : matplotlib.axes.Axes, optional
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    years = sorted(dict_gtot_time_step)
    dates = [_year_to_date(y) for y in years]
    colors = _color_cycle(len(feedback_flow_ids))

    owns_fig = ax is None
    fig, ax = _new_ax(ax)
    for (feedback_key, flow_id), color in zip(feedback_flow_ids.items(), colors):
        y = np.array([float(dict_gtot_time_step[yr].get(flow_id, 0.0)) for yr in years])
        if cumulative:
            y = np.cumsum(y)
        ax.plot(dates, y, color=color, linewidth=2, marker="o", markersize=4, label=feedback_key)

    ax.axhline(0, color=_BASELINE, linewidth=1, linestyle="--", zorder=0)
    ylabel = "Cumulative emissions" if cumulative else "Emissions per year"
    _style_axes(ax, ylabel=ylabel, xlabel="Date", title="Emissions of each feedback's own flow")
    _legend_outside(ax, fontsize=9)
    if owns_fig:
        fig.autofmt_xdate()
    _maybe_savefig(fig, savefig, dpi)
    return fig, ax


def plot_amplification_factor(dict_gtot_time_step, flow, ax=None, log_scale=True,
                               savefig=None, dpi=_DEFAULT_DPI):
    """Plot a flow's yearly propagated emissions relative to the initial +1 pulse.

    A value above 1 means that, at that time step, the flow's total propagated
    emissions (accumulated + instantaneous) exceed the size of the original
    perturbation. A persistently growing curve is the practical, single-flow
    early-warning sign of the ``(I - R)`` divergence that raises
    :class:`FeedbackMachine.RunawayFeedbackError`: use it to watch the trend build up
    over the years preceding a divergent run, or to compare how close different
    scenarios/response models get to instability.

    Parameters
    ----------
    dict_gtot_time_step : dict
        ``FeedbackMachine.dict_gtot_time_step``.
    flow : str
        The elementary-flow id to track (typically ``settings["FU_perturbation"]``).
    ax : matplotlib.axes.Axes, optional
    log_scale : bool
        Use a log y-axis (recommended: amplification can span orders of magnitude).
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    years = sorted(dict_gtot_time_step)
    dates = [_year_to_date(y) for y in years]
    y = np.array([float(dict_gtot_time_step[yr].get(flow, 0.0)) for yr in years])

    owns_fig = ax is None
    fig, ax = _new_ax(ax)
    ax.plot(dates, y, color=_CATEGORICAL[0], linewidth=2, marker="o", markersize=4, zorder=2)
    ax.axhline(1, color=_BASELINE, linewidth=1, linestyle="--", zorder=1)
    if log_scale:
        ax.set_yscale("log")
    _style_axes(ax, ylabel="Relative to initial pulse",
                xlabel="Date", title="Feedback amplification factor")
    if owns_fig:
        fig.autofmt_xdate()
    _maybe_savefig(fig, savefig, dpi)
    return fig, ax


def plot_coupling_condition_estimate(R_track, log_scale=True, ax=None, savefig=None, dpi=_DEFAULT_DPI):
    """Plot how close the instantaneous coupling matrix ``(I - R)`` came to singular, per year.

    Reads ``FeedbackMachine.R_track`` (also available as
    ``results["R_track"]`` from :func:`collect_results_for_plotting`): a
    full snapshot of ``R``/``(I - R)`` recorded for *every* propagated year,
    not just ones that ended up flagged -- see that attribute's docstring.
    This plots just the scalar ``condition_estimate`` from each year, the
    same ratio-of-eigenvalue-magnitudes check :meth:`FeedbackMachine.propagate`
    itself uses to decide whether ``(I - R)`` is too ill-conditioned to trust
    (see :class:`FeedbackMachine.RunawayFeedbackError`). A flat, low trend means
    the within-year coupling stayed well-behaved throughout; a trend climbing
    toward the threshold line (even if it never crosses it) is a useful early
    signal in its own right -- and rules out within-year ill-conditioning as
    the cause of an unrelated divergence (e.g. the between-year magnitude/
    growth-rate checks firing instead; see :func:`plot_amplification_factor`
    for that side of the picture).

    To inspect the actual matrices behind this trend (e.g. to check a
    specific year's ``R`` or ``(I - R)`` directly, or compute your own
    diagnostic from them), use ``R_track[year]["R"]`` / ``R_track[year]["I_minus_R"]``
    -- plain ``numpy`` arrays, row/column-indexed by ``R_track[year]["row_ids"]``.

    Parameters
    ----------
    R_track : dict
        ``FeedbackMachine.R_track`` / ``results["R_track"]``.
    log_scale : bool
        Use a log y-axis (recommended: the condition estimate can span many
        orders of magnitude).
    ax : matplotlib.axes.Axes, optional
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    years = sorted(R_track)
    dates, values = [], []
    for year in years:
        estimate = R_track[year].get("condition_estimate")
        if estimate is not None:
            dates.append(_year_to_date(year))
            values.append(estimate)

    owns_fig = ax is None
    fig, ax = _new_ax(ax)
    ax.plot(dates, values, color=_CATEGORICAL[0], linewidth=2, marker="o", markersize=4, zorder=2)
    ax.axhline(_MAX_COUPLING_CONDITION_NUMBER, color=_RED, linewidth=1, linestyle="--", zorder=1,
               label=f"Runaway threshold ({_MAX_COUPLING_CONDITION_NUMBER:.0e})")
    if log_scale:
        ax.set_yscale("log")
    _legend_outside(ax, fontsize=9)
    _style_axes(ax, ylabel="(I - R) condition estimate", xlabel="Date",
                title="Instantaneous coupling matrix conditioning")
    if owns_fig:
        fig.autofmt_xdate()
    _maybe_savefig(fig, savefig, dpi)
    return fig, ax


def plot_endogenous_vs_exogenous(results, demand_selection=None, feedback_keys=None,
                                  figsize=None, savefig=None, dpi=_DEFAULT_DPI):
    """Plot endogenous feedback driver level next to its exogenous drivers, to see what explains the propagation.

    Endogenous feedback driver level (:func:`plot_feedback_driver_level_trajectories`) is only one side of
    a feedback's driver level; the other is exogenous -- the background trajectory
    (``exogenous_feedback_driver_level_evolution``) and, for feedbacks with an efficiency
    modification, the exogenous demand for the affected activities
    (``exogenous_dict``). The three are different quantities in different units,
    so they are stacked on a shared time axis rather than overlaid on one -- this
    makes it possible to see which side actually drives a given result: e.g. a
    flat endogenous feedback driver level next to a rising exogenous one means the
    *background* trend dominates, not the feedback itself.

    Parameters
    ----------
    results : dict
        A bundle from :func:`collect_results_for_plotting` (needs
        ``"feedback_driver_level_track"``, ``"exogenous_feedback_driver_level_track"``,
        ``"exogenous_demands"``, ``"first_emission_time_year"``).
    demand_selection : list of (str, str), optional
        ``(feedback_key, activity_name)`` pairs to add as a third panel of
        exogenous demand curves, e.g. ``[("FB2", "act2")]``. Omit for no demand
        panel.
    feedback_keys : list of str, optional
        Restrict the two feedback driver level panels to these feedbacks (default: all).
    figsize : tuple, optional
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, tuple of matplotlib.axes.Axes)
    """
    _require_matplotlib()
    feedback_driver_level_track = results["feedback_driver_level_track"]
    exo_feedback_driver_level = results.get("exogenous_feedback_driver_level_track") or {}
    exo_demands = results.get("exogenous_demands") or {}
    first_year = results.get("first_emission_time_year") or results["first_emission_time"].year

    keys = feedback_keys or sorted(
        {k for d in feedback_driver_level_track for k in feedback_driver_level_track[d]} | set(exo_feedback_driver_level)
    )

    n_panels = 2 + (1 if demand_selection else 0)
    figsize = figsize or (8, 3.4 * n_panels)
    fig, axes = plt.subplots(n_panels, 1, figsize=figsize, sharex=True)
    axes = np.atleast_1d(axes)

    plot_feedback_driver_level_trajectories(feedback_driver_level_track, feedback_keys=keys, ax=axes[0],
                                 title="Endogenous feedback driver level (feedback-attributable)",
                                 ylabel="Endogenous feedback driver level")

    exo_track = _series_dict_to_track(exo_feedback_driver_level, first_year)
    plot_feedback_driver_level_trajectories(exo_track, feedback_keys=keys, ax=axes[1],
                                 title="Exogenous feedback driver level (background trajectory)",
                                 ylabel="Exogenous feedback driver level")

    if demand_selection:
        demand_series = {
            f"{fb}:{act}": exo_demands.get(fb, {}).get(act, [])
            for fb, act in demand_selection
        }
        demand_track = _series_dict_to_track(demand_series, first_year)
        plot_feedback_driver_level_trajectories(demand_track, ax=axes[2],
                                     title="Selected exogenous demands", ylabel="Demand")

    for ax in axes[:-1]:
        ax.set_xlabel("")
    fig.autofmt_xdate()
    fig.tight_layout()
    _maybe_savefig(fig, savefig, dpi)
    return fig, tuple(axes)


# ---------------------------------------------------------------------------
# Final-result plots: what the propagation produced
# ---------------------------------------------------------------------------

def plot_dynamic_inventory(non_charac_dynamic, flows=None, cumulative=False, resolution="YE",
                            title=None, robust_ylim=True, ax=None, savefig=None, dpi=_DEFAULT_DPI):
    """Plot the non-characterized dynamic inventory of the total propagated feedback.

    Mirrors ``bw_timex.TimexLCA.plot_dynamic_inventory``, applied to
    ``FeedbackMachine.non_charac_dynamic`` (``tlca.dynamic_inventory_df`` from
    :meth:`FeedbackMachine.compute_impact_feedback_dynamic`): every elementary-flow
    emission that makes up the total feedback-augmented inventory, resolved in
    time, before any characterization.

    Parameters
    ----------
    non_charac_dynamic : pandas.DataFrame
        Must have ``"date"`` and ``"amount"`` columns, and a ``"flow"`` column if
        ``flows`` is used.
    flows : list, optional
        Restrict to these elementary-flow ids (default: all). Pass one
        feedback's own + associated flow ids (e.g.
        ``results["feedback_associated_flow_ids"][feedback_key]`` from
        :func:`collect_results_for_plotting`) to see just what that feedback
        contributes.
    cumulative : bool
        Plot the running total instead of the per-period amount.
    resolution : str
        Pandas offset alias used to bin ``"date"`` (default yearly, ``"YE"``;
        pandas >= 3.0 removed the older ``"Y"`` alias entirely).
    title : str, optional
        Overrides the default "Dynamic inventory (non-characterized)" title
        -- e.g. to name which feedback's flows are shown.
    robust_ylim : bool or (float, float)
        Zoom the y-axis to a percentile range of the plotted series (plus
        padding) instead of its bare min/max -- ``True`` (default) uses the
        10th-90th percentile; pass an explicit ``(low, high)`` pair (e.g.
        ``(25, 75)`` to zoom in harder, or ``(1, 99)`` to barely trim at all)
        for finer control; ``False`` uses the bare min/max. Two series
        plotted separately can differ by orders of magnitude (e.g. one
        feedback's own flows vs. another's), and even *within* one series a
        single extreme year (a transient spike, or a divergent run caught by
        :class:`FeedbackMachine.RunawayFeedbackError`) can otherwise stretch the
        axis so far that every other, individually-reasonable year is
        squashed flat near zero. With this on, such a year is still drawn
        (its bar just extends past the visible frame) rather than dictating
        the scale for everything else.
    ax : matplotlib.axes.Axes, optional
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    df = non_charac_dynamic
    if flows is not None:
        # Compared as strings deliberately: flow ids as used elsewhere in this
        # package (e.g. FeedbackMachine.feedbacks[key]["flow"][1], and thus
        # results["feedback_associated_flow_ids"]) are strings, but
        # non_charac_dynamic["flow"] comes from bw_timex/bw2calc internals as
        # plain (numpy) integers -- comparing them directly with .isin() would
        # silently match nothing.
        flows_str = {str(f) for f in flows}
        df = df[df["flow"].astype(str).isin(flows_str)]

    owns_fig = ax is None
    fig, ax = _new_ax(ax)

    if not len(df):
        # A restricted-to-`flows` selection landing empty is a real,
        # distinct case from "no data at all" -- most commonly bw_timex's
        # graph-traversal cutoff (see TimexLCA.build_timeline's `cutoff`,
        # threaded through FeedbackMachine.compute_impact_feedback_dynamic)
        # pruning a feedback whose flows are small relative to the total,
        # not a plotting/scaling issue. An empty `ax.bar([], [])` would
        # otherwise leave matplotlib's date axis at its uninitialized
        # default range (an unlabeled sliver near year 1) instead of
        # something legible.
        message = ("No data for these flows in the dynamic inventory\n"
                    "(flows without a characterization factor, or pruned by the timeline cutoff,\n"
                    "do not appear here -- see plot_yearly_inventory for the yearly emissions)"
                    if flows is not None else "No data")
        _empty_panel(ax, message, title or "Dynamic inventory (non-characterized)")
        if owns_fig:
            fig.autofmt_xdate()
        _maybe_savefig(fig, savefig, dpi)
        return fig, ax

    binned = _resample_sum(df, resolution)

    if cumulative:
        cum = binned.cumsum()
        ax.plot(cum.index, cum.values, color=_BLUE, linewidth=2)
        ax.fill_between(cum.index, 0, cum.values, color=_BLUE, alpha=0.15)
        ylabel = "Cumulative amount [kg]"
        y_values = cum.values
    else:
        colors = [_RED if v >= 0 else _BLUE for v in binned.values]
        ax.bar(binned.index, binned.values, width=_adaptive_bar_width_days(binned.index),
               color=colors, zorder=2)
        ylabel = "Amount per period [kg]"
        y_values = binned.values

    ax.axhline(0, color=_BASELINE, linewidth=1, zorder=1)
    _style_axes(ax, ylabel=ylabel, xlabel="Date", title=title or "Dynamic inventory (non-characterized)")
    if robust_ylim and len(y_values) >= 3:
        percentiles = robust_ylim if isinstance(robust_ylim, tuple) else (10, 90)
        _set_robust_ylim(ax, y_values, percentiles=percentiles)
        if not cumulative:
            _annotate_clipped_bars(ax, binned.index, y_values)

    if owns_fig:
        fig.autofmt_xdate()
    _maybe_savefig(fig, savefig, dpi)
    return fig, ax


def plot_yearly_inventory(dict_gtot_time_step, flows, flow_labels=None, title=None, robust_ylim=False,
                          ax=None, savefig=None, dpi=_DEFAULT_DPI):
    """Plot the yearly emissions of a set of flows straight from the propagation, before bw_timex.

    :func:`plot_dynamic_inventory` shows the inventory *after* the timeline /
    dynamic-LCIA treatment, which drops flows that carry no characterization
    factor for the chosen metric (e.g. arsenic for a climate-change metric) or that
    the timeline cutoff prunes -- they simply never appear. This function reads
    ``dict_gtot_time_step`` instead (``{year: {flow_id: amount}}``, the machine's own
    yearly emissions), so every emission of the selected flows is shown, year by
    year, one stacked colour per flow.

    Parameters
    ----------
    dict_gtot_time_step : dict
        ``FeedbackMachine.dict_gtot_time_step``.
    flows : list
        Elementary-flow ids to show, e.g. one feedback's own + associated flows
        (``results["feedback_associated_flow_ids"][feedback_key]``). Compared as
        strings. Flows that are zero in every year are left out.
    flow_labels : dict, optional
        ``{flow_id: name}`` for the legend (e.g. ``results["flow_labels"]``).
    title : str, optional
    robust_ylim : bool or (float, float)
        As in :func:`plot_dynamic_inventory`. Default ``False``: full scale, so a
        dominant first year is shown whole rather than cut. Clipped bars are labelled
        with their true value when zoomed.
    ax : matplotlib.axes.Axes, optional
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    years = sorted(dict_gtot_time_step)
    dates = [_year_to_date(y) for y in years]
    flow_ids = list(dict.fromkeys(str(f) for f in flows))

    def _amount(year, flow_id):
        row = dict_gtot_time_step.get(year, {})
        for key in (flow_id, int(flow_id) if flow_id.lstrip("-").isdigit() else None):
            if key is not None and key in row:
                return float(row[key])
        return 0.0

    series = {f: np.array([_amount(y, f) for y in years]) for f in flow_ids}
    series = {f: v for f, v in series.items() if np.any(v != 0)}

    owns_fig = ax is None
    fig, ax = _new_ax(ax)
    default_title = "Yearly inventory (before the timeline treatment)"
    if not series:
        _empty_panel(ax, "These flows are not emitted in any propagated year", title or default_title)
        if owns_fig:
            fig.autofmt_xdate()
        _maybe_savefig(fig, savefig, dpi)
        return fig, ax

    width = _adaptive_bar_width_days(dates)
    colors = _color_cycle(len(series))
    bottom_pos = np.zeros(len(years))
    bottom_neg = np.zeros(len(years))
    for (flow_id, values), color in zip(series.items(), colors):
        bottom = np.where(values >= 0, bottom_pos, bottom_neg)
        label = _flow_label(flow_labels, flow_id)
        ax.bar(dates, values, bottom=bottom, width=width, color=color, label=label[:48], zorder=2,
               edgecolor=_SURFACE, linewidth=0.4)
        bottom_pos = bottom_pos + np.where(values >= 0, values, 0.0)
        bottom_neg = bottom_neg + np.where(values < 0, values, 0.0)

    ax.axhline(0, color=_BASELINE, linewidth=1, zorder=1)
    _style_axes(ax, ylabel="Amount per year [kg]", xlabel="Date", title=title or default_title)
    _legend_outside(ax, fontsize=7)
    net = sum(series.values())
    if robust_ylim and len(net) >= 3:
        percentiles = robust_ylim if isinstance(robust_ylim, tuple) else (10, 90)
        _set_robust_ylim(ax, np.concatenate([bottom_pos, bottom_neg]), percentiles=percentiles)
        _annotate_clipped_bars(ax, dates, bottom_pos + bottom_neg)
    if owns_fig:
        fig.autofmt_xdate()
    _maybe_savefig(fig, savefig, dpi)
    return fig, ax


def plot_dynamic_characterized_impact(dfs, cumsum=False, ylabel=None, resolution="YE", total_value=None,
                                       total_label="Total impact", ax=None, savefig=None, dpi=_DEFAULT_DPI):
    """Plot the dynamically characterized impact of the total propagated feedback.

    Mirrors ``bw_timex.TimexLCA.plot_dynamic_characterized_inventory``, applied to
    ``FeedbackMachine.dfs_dynamic`` (the output of
    :meth:`FeedbackMachine.compute_impact_feedback_dynamic`). This is the headline
    result of the whole propagation: the time-resolved characterized impact (e.g.
    radiative forcing, GWP) of the initial perturbation once all of its
    feedback-induced emissions are folded in.

    Parameters
    ----------
    dfs : pandas.DataFrame
        Must have ``"date"`` and ``"amount"`` columns (``FeedbackMachine.dfs_dynamic``).
    cumsum : bool
        Plot the running total instead of the per-period amount.
    ylabel : str, optional
        Defaults to a generic "impact" label; pass e.g. ``"GWP100 [kg CO2-eq]"``
        for a metric-specific one.
    resolution : str
        Pandas offset alias used to bin ``"date"`` (default yearly, ``"YE"``).
    total_value : float, optional
        Draw a horizontal reference line at this value -- typically the total
        cumulated dynamic impact (``dfs["amount"].sum()``, the same total
        this plot itself bins/bars, just as a single reference number), so a
        viewer can see how much of that total the curve has accounted for at
        each point (most informative with ``cumsum=True``, where the curve
        should reach it by the end of the horizon). Any other total (e.g. a
        static-LCIA score for comparison) can be passed instead -- pair with
        ``total_label`` to say what it is.
    total_label : str
        Legend label prefix for ``total_value`` (ignored if ``total_value``
        is ``None``); the value itself is appended automatically.
    ax : matplotlib.axes.Axes, optional
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    binned = _resample_sum(dfs, resolution)

    owns_fig = ax is None
    fig, ax = _new_ax(ax)
    if cumsum:
        cum = binned.cumsum()
        ax.plot(cum.index, cum.values, color=_BLUE, linewidth=2)
        ax.fill_between(cum.index, 0, cum.values, color=_BLUE, alpha=0.15)
        label = ylabel or "Cumulative impact"
    else:
        colors = [_RED if v >= 0 else _BLUE for v in binned.values]
        ax.bar(binned.index, binned.values, width=_adaptive_bar_width_days(binned.index),
               color=colors, zorder=2)
        label = ylabel or "Impact per period"

    if total_value is not None:
        ax.axhline(total_value, color=_INK_SECONDARY, linewidth=1.5, linestyle=":", zorder=1,
                   label=f"{total_label} = {total_value:.3g}")
        _legend_outside(ax, fontsize=9)

    ax.axhline(0, color=_BASELINE, linewidth=1, zorder=1)
    _style_axes(ax, ylabel=label, xlabel="Date", title="Dynamically characterized feedback impact")
    if owns_fig:
        fig.autofmt_xdate()
    _maybe_savefig(fig, savefig, dpi)
    return fig, ax


def plot_flow_contribution_summary(LCI_feedback_positive, LCI_feedback_negative, top_n=10,
                                    flow_labels=None, ax=None, savefig=None, dpi=_DEFAULT_DPI):
    """Rank the elementary flows behind the total propagated inventory by net contribution.

    Reads ``FeedbackMachine.LCI_feedback_positive`` / ``LCI_feedback_negative``
    (built by :meth:`FeedbackMachine.prepare_computation_total_feedback_impact`),
    where each flow's total contribution over the whole propagation window is
    already split into a positive and a negative share (``sum_by_flow``). This
    answers "which elementary flows actually drive the total feedback-augmented
    inventory", independent of when they occur -- a classic contribution-analysis
    view, adapted to a propagation instead of a single static LCA.

    Parameters
    ----------
    LCI_feedback_positive, LCI_feedback_negative : pandas.DataFrame
        The two ``FeedbackMachine`` attributes of the same name.
    top_n : int
        Number of flows to show, ranked by ``|net contribution|``.
    flow_labels : dict, optional
        ``{flow_id: label}`` for friendlier axis ticks (e.g. built from
        ``{f.id: f["name"] for f in bd.Database(biosphere_name)}``); defaults to
        the raw flow id.
    ax : matplotlib.axes.Axes, optional
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    pos = LCI_feedback_positive.drop_duplicates("flow_name").set_index("flow_name")["sum_by_flow"]
    neg = LCI_feedback_negative.drop_duplicates("flow_name").set_index("flow_name")["sum_by_flow"]
    net = pos.add(-neg, fill_value=0.0)
    net = net.reindex(net.abs().sort_values(ascending=False).index).head(top_n).iloc[::-1]

    labels = [_flow_label(flow_labels, f) for f in net.index]
    colors = [_RED if v >= 0 else _BLUE for v in net.values]

    fig, ax = _new_ax(ax, figsize=(7, 0.4 * len(net) + 1.5))
    ax.barh(labels, net.values, color=colors, zorder=2)
    ax.axvline(0, color=_BASELINE, linewidth=1, zorder=1)
    _style_axes(ax, xlabel="Net contribution", title=f"Top {len(net)} contributing flows",
                grid_axis="x")
    _maybe_savefig(fig, savefig, dpi)
    return fig, ax


def plot_static_impact_score(method, score, ax=None, savefig=None, dpi=_DEFAULT_DPI):
    """Plot one static LCIA method's total feedback-augmented impact as a single bar.

    Reads one entry of ``FeedbackMachine.results_methods_static`` (the output
    of :meth:`FeedbackMachine.compute_impact_feedback_static_methods`): the
    total impact of the propagated feedback under one additional impact
    category, alongside the primary method already covered by
    :func:`plot_dynamic_characterized_impact`. Deliberately one method per
    figure rather than a combined bar chart across methods: different impact
    categories have different units (e.g. kg CO2-eq vs. kg P-eq), so plotting
    them on one shared axis would be misleading.

    Parameters
    ----------
    method : tuple
        The Brightway method tuple this score belongs to, e.g.
        ``("ecoinvent-3.11", "ReCiPe 2016 v1.03, midpoint (H)",
        "particulate matter formation", "particulate matter formation potential (PMFP)")``
        -- a key of ``results["results_methods_static"]``. Only the last
        element (the specific indicator) and, if present, the one before it
        (the impact category) are used for the title/labels.
    score : float
        The corresponding value.
    ax : matplotlib.axes.Axes, optional
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    indicator = method[-1] if len(method) >= 1 else str(method)
    category = method[-2] if len(method) >= 2 else None

    fig, ax = _new_ax(ax, figsize=(4, 3))
    color = _RED if score >= 0 else _BLUE
    ax.bar([0], [score], color=color, width=0.5, zorder=2)
    ax.axhline(0, color=_BASELINE, linewidth=1, zorder=1)
    ax.set_xticks([0])
    ax.set_xticklabels([category or indicator])
    ax.annotate(f"{score:.3g}", xy=(0, score), xytext=(0, 6 if score >= 0 else -14),
                textcoords="offset points", ha="center", fontsize=10, color=_INK_PRIMARY)
    _style_axes(ax, ylabel=indicator, title=category or indicator, grid_axis="y")
    _maybe_savefig(fig, savefig, dpi)
    return fig, ax


# ---------------------------------------------------------------------------
# Shared geometry for the feedback ring diagrams (plot_feedback_network,
# and the accumulated-emission-flow variant): node placement and non-overlapping,
# outward-bowed arrow routing.
# ---------------------------------------------------------------------------

# Curvature and sideways anchor-point offset shared by every edge -- see
# _edge_layout for why both are needed to keep edges from overlapping.
_NETWORK_RAD = 0.22
_NETWORK_ANCHOR_OFFSET = 0.075


def _feedback_ring_positions(labels):
    """Place each feedback on a unit circle, evenly spaced starting from the top."""
    n = len(labels)
    angles = np.pi / 2 + 2 * np.pi * np.arange(n) / max(n, 1)
    return {label: (np.cos(a), np.sin(a)) for label, a in zip(labels, angles)}


def _edge_layout(labels, positions, src, dst):
    """Endpoints and curvature for the ``src -> dst`` arc: ``(p_src, p_dst, rad)``.

    Both the anchor-point offset and the curvature are built from one
    ``sign``, computed relative to the pair's *canonical* (undirected)
    orientation -- ``lo, hi = sorted((src, dst), key=labels.index)`` -- so
    it flips exactly once between a pair's two directed edges (not zero
    times, and not twice, either of which would make both edges land on the
    same points -- see the note at the bottom):

    1. Both endpoints are nudged sideways by a small fixed amount
       (:data:`_NETWORK_ANCHOR_OFFSET`) along the pair's *canonical* normal
       direction (``canon_left``, from ``lo -> hi``, never recomputed per
       query direction), signed. Since the sign flips between the two
       directed edges, one edge's endpoints shift one way and the other's
       shift the opposite way -- landing them on two distinct, parallel
       line segments with different start/end points on each node's rim,
       instead of sharing the same two points.
    2. The arc bows away from the ring's center (:data:`_NETWORK_RAD`)
       instead of straight through it -- straight-through chords cross
       badly in the middle with more than two feedbacks -- using the same
       sign, so the pair's two (now offset) arcs bow to opposite sides of
       each other rather than both bulging the same way.

    For two points on a circle centered at the origin, the perpendicular
    bisector of their chord always passes through the origin, so "which
    side is outward" is just the sign of the chord midpoint's position
    along ``canon_left`` (verified empirically for adjacent, opposite, and
    reversed-direction node pairs). This degenerates for diametrically
    opposite nodes (any even ``n``, e.g. exactly 2 feedbacks, or opposite
    corners of a 4-feedback ring): their chord's midpoint is the origin
    itself, so "outward" is genuinely undefined -- resolved by picking a
    fixed (arbitrary but consistent) side in that case, which is all that's
    actually needed here.

    Note: an earlier version computed the offset from the *actual* query
    direction's own left-hand normal (which itself flips sign with
    direction) combined with an outward sign *also* recomputed per query
    direction -- two sign flips that cancel out, so both directed edges of
    a pair ended up offset identically and landed on the exact same two
    points. Building both the offset and the curvature from one canonical,
    single-flip ``sign`` (as above) is what actually separates them.
    """
    lo, hi = sorted((src, dst), key=labels.index)
    x_lo, y_lo = positions[lo]
    x_hi, y_hi = positions[hi]
    dx, dy = x_hi - x_lo, y_hi - y_lo
    length = np.hypot(dx, dy) or 1.0
    canon_left_x, canon_left_y = -dy / length, dx / length  # unit left-hand normal of lo->hi
    mx, my = (x_lo + x_hi) / 2, (y_lo + y_hi) / 2
    outward_sign = 1.0 if (canon_left_x * mx + canon_left_y * my) >= -1e-9 else -1.0
    direction_sign = 1.0 if (src, dst) == (lo, hi) else -1.0
    sign = outward_sign * direction_sign

    offset_x = canon_left_x * sign * _NETWORK_ANCHOR_OFFSET
    offset_y = canon_left_y * sign * _NETWORK_ANCHOR_OFFSET
    x_src, y_src = positions[src]
    x_dst, y_dst = positions[dst]
    p_src = (x_src + offset_x, y_src + offset_y)
    p_dst = (x_dst + offset_x, y_dst + offset_y)

    return p_src, p_dst, sign * _NETWORK_RAD


# Data units spanned by a network axes (xlim = ylim = +-_NETWORK_LIMIT). The limit leaves room
# beyond the ring (radius 1) for the self-loops, which bulge outward past the disks, and for the
# arrowheads: tighter limits cut them off.
_NETWORK_LIMIT = 2.5
_NETWORK_AXIS_SPAN = 2 * _NETWORK_LIMIT


def _wrap_node_label(label):
    """Break a feedback key at its underscores so a long name fits inside its disk."""
    parts = [part for part in str(label).split("_") if part]
    return "\n".join(parts) if parts else str(label)


def _node_geometry(ax, labels):
    """``(radius, fontsize, arrow_shrink_points)`` so every feedback name fits inside its disk.

    The disk is sized from the text (in points, whatever the physical size of the
    axes), capped so neighbouring disks on the ring never overlap; if the cap is
    reached the font shrinks instead (down to 4.5 pt). The arrow shrink matches the
    disk radius so arrowheads stop at the rim rather than under the disk.
    """
    fig = ax.figure
    position = ax.get_position()
    axis_points = min(position.width * fig.get_figwidth(), position.height * fig.get_figheight()) * 72
    points_per_unit = max(axis_points / _NETWORK_AXIS_SPAN, 1.0)

    wrapped = [_wrap_node_label(label).split("\n") for label in labels] or [[""]]
    longest = max(len(line) for lines in wrapped for line in lines)
    n_lines = max(len(lines) for lines in wrapped)

    def needed_points(fontsize):
        width = 0.62 * fontsize * longest
        height = 1.25 * fontsize * n_lines
        return 0.5 * float(np.hypot(width, height)) + 3.0

    n = max(len(labels), 1)
    cap = min(0.55, 0.45 * 2 * np.sin(np.pi / n)) if n > 1 else 0.55
    fontsize = 8.0
    while fontsize > 4.5 and needed_points(fontsize) / points_per_unit > cap:
        fontsize -= 0.5
    radius = min(max(needed_points(fontsize) / points_per_unit, 0.2), cap)
    return radius, fontsize, radius * points_per_unit + 2.0


def _draw_feedback_ring_nodes(ax, labels, positions, geometry=None):
    radius, fontsize, _ = geometry or _node_geometry(ax, labels)
    color_by_label = dict(zip(sorted(labels), _color_cycle(len(labels))))
    for label in labels:
        x, y = positions[label]
        ax.add_patch(mpatches.Circle((x, y), radius, facecolor=color_by_label[label],
                                      edgecolor=_SURFACE, linewidth=1.5, zorder=4))
        ax.text(x, y, _wrap_node_label(label), ha="center", va="center", color=_SURFACE,
                fontsize=fontsize, fontweight="bold", linespacing=1.0, zorder=5)


def _draw_feedback_arrow(ax, p_src, p_dst, rad, shrink=18, **kwargs):
    arrow = mpatches.FancyArrowPatch(
        p_src, p_dst,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=shrink, shrinkB=shrink,
        **kwargs,
    )
    ax.add_patch(arrow)
    return arrow


def _arrow_strength(value, vmax):
    # Square root, not linear: a linear strength = |value| / vmax leaves every value
    # well below vmax clustered near the thinnest width, so a real change between
    # two small values is barely visible. sqrt boosts the low end (a value at 1% of
    # vmax gets 10% strength, not 1%).
    return min((abs(value) / vmax) ** 0.5, 1.0)


def _arrow_mutation_scale(strength):
    return 12 + 10 * strength


def _arrow_linewidth(strength):
    return 0.8 + 2.5 * strength


def _arrow_alpha(strength):
    return 0.35 + 0.55 * strength


_SELF_LOOP_OFFSET = 0.16
_SELF_LOOP_RAD = 3.2


def _self_loop_layout(positions, label, node_radius=0.0):
    """Endpoints and curvature for a self-loop arc at ``label``'s own node.

    Two points offset a small amount tangentially from the node's own
    position (not the node's exact center, which would be a degenerate
    zero-length chord), curved with a large ``rad`` so the resulting arc
    bulges out and back to approximate a loop. The sign is fixed by
    inspection (empirically verified to bulge away from the ring's center)
    rather than derived from :func:`_edge_layout`'s general two-node
    "outward" formula -- a chord this short relative to its curvature
    doesn't follow the same "positive rad bows left of travel" relationship
    in a way that generalizes cleanly.
    """
    x, y = positions[label]
    length = np.hypot(x, y) or 1.0
    ox, oy = x / length, y / length  # outward unit vector
    tx, ty = -oy, ox  # unit tangent (90-degree rotation of the outward direction)
    # Anchor the loop near the node's rim (not its centre), so it stays visible
    # outside a larger disk.
    cx, cy = x + ox * node_radius * 0.75, y + oy * node_radius * 0.75
    offset = max(_SELF_LOOP_OFFSET, 0.45 * node_radius)
    p1 = (cx + tx * offset, cy + ty * offset)
    p2 = (cx - tx * offset, cy - ty * offset)
    return p1, p2, -_SELF_LOOP_RAD


def plot_feedback_network(coupling_matrix, labels, vmax=None, show_self_loops=False, ax=None, title=None,
                           savefig=None, dpi=_DEFAULT_DPI):
    """Draw the instantaneous feedback-to-feedback coupling as a small node-link graph.

    Each node is one feedback; a curved arrow from feedback A to feedback B is
    drawn when ``coupling_matrix`` shows a nonzero instantaneous effect of A's
    own flow on B's (see :attr:`FeedbackMachine.coupling_track`, snapshotted from
    the ``Rnew`` matrix in :meth:`FeedbackMachine.propagate`). Arrow width/opacity
    scales with magnitude (square-root, not linear -- see the note on
    ``strength`` below), color marks sign (amplifying vs. dampening). A
    feedback's self-coupling (``coupling_matrix``'s diagonal) is only drawn
    (as a small loop back to the same node) if ``show_self_loops=True``. This
    defaults to ``False`` so this function stays usable with any square
    labeled matrix -- including a diagonal that is genuinely meaningless (a
    coupling solve that doesn't feed a feedback's own flow back into itself).
    But ``Rnew`` now includes each feedback's own-flow term, so
    ``coupling_track``'s diagonal *is* a real auto-feedback coefficient, and
    every current call site (the dashboard's instantaneous-coupling panel,
    its animation, and the standalone diagnostic export) passes
    ``show_self_loops=True`` accordingly.
    :func:`compute_feedback_accumulated_emission_flows`'s matrix likewise
    uses the diagonal for something real (see below), so
    :func:`plot_propagation_dashboard` turns it on for that panel too.

    This is a *coefficient*, not an emission quantity -- it says how
    sensitive B's channel is to A's, within this one year's coupling solve,
    not how many kg actually moved from A to B. For an actual accumulated-kg
    version (with a meaningful diagonal: how much of a feedback's own
    accumulated inventory lands back in its own channel), see
    :func:`compute_feedback_accumulated_emission_flows` -- reusing this same
    function to draw it, since both are just a labeled square matrix.
    :func:`plot_propagation_dashboard` puts one of each side by side.

    Arrows are routed to bow away from the ring's center rather than
    straight through it, and a pair's two opposite-direction arrows are
    nudged to separate anchor points on each node's rim -- both to keep
    edges from overlapping or crossing each other, which gets hard to read
    with more than two feedbacks (see :func:`_edge_layout`).

    Parameters
    ----------
    coupling_matrix : numpy.ndarray
        Square ``(n, n)`` matrix; ``coupling_matrix[i, j]`` is the instantaneous
        effect of feedback ``labels[j]``'s own flow on feedback ``labels[i]``'s.
    labels : list of str
        Feedback keys, in the same order as ``coupling_matrix``'s rows/columns.
    vmax : float, optional
        Magnitude that maps to the thickest/most opaque arrow (default: this
        matrix's own max absolute value, off-diagonal only unless
        ``show_self_loops=True``). Pass a fixed value across the frames of
        an animation so arrow widths stay comparable year to year -- see
        :func:`animate_propagation`.
    show_self_loops : bool
        Also draw the diagonal as a small self-loop at each node with a
        nonzero value. Default ``False``.
    ax : matplotlib.axes.Axes, optional
    title : str, optional
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    n = len(labels)
    fig, ax = _new_ax(ax, figsize=(4.5, 4.5))

    positions = _feedback_ring_positions(labels)

    # Fix the view first: the disk size and the arrow shrink depend on the axes' size.
    ax.set_xlim(-_NETWORK_LIMIT, _NETWORK_LIMIT)
    ax.set_ylim(-_NETWORK_LIMIT, _NETWORK_LIMIT)
    ax.set_aspect("equal")
    node_radius, _, shrink_points = geometry = _node_geometry(ax, labels)

    # Self-loops and cross arrows share one vmax -- computed from the WHOLE
    # matrix (diagonal included) whenever show_self_loops=True, so a given
    # |value| always maps to the same strength/width/opacity/arrowhead size
    # (see _ARROW_MUTATION_SCALE/_ARROW_LINEWIDTH/_ARROW_ALPHA below, used
    # identically by both loops) no matter whether it came from the diagonal
    # or off it. If a caller passes vmax explicitly (e.g. the dashboard,
    # for a stable scale across an animation's years), that single value
    # is likewise used for both, unchanged here.
    if show_self_loops:
        vmax_source = np.abs(coupling_matrix)
    else:
        vmax_source = coupling_matrix[~np.eye(n, dtype=bool)] if n > 1 else np.array([])
    vmax_max = np.abs(vmax_source).max() if vmax_source.size else 0.0
    vmax = vmax if vmax else (vmax_max if vmax_max > 0 else 1.0)

    # Width/opacity/arrowhead come from the module-level _arrow_* helpers so that
    # several graphs (see plot_feedback_network_pair) can share exactly one scale.
    for i, dst in enumerate(labels):
        for j, src in enumerate(labels):
            if i == j or not coupling_matrix[i, j]:
                continue
            value = coupling_matrix[i, j]
            strength = _arrow_strength(value, vmax)
            color = _RED if value > 0 else _BLUE
            p_src, p_dst, rad = _edge_layout(labels, positions, src, dst)
            _draw_feedback_arrow(
                ax, p_src, p_dst, rad, shrink=shrink_points,
                arrowstyle="-|>", mutation_scale=_arrow_mutation_scale(strength),
                linewidth=_arrow_linewidth(strength), color=color, alpha=_arrow_alpha(strength),
                zorder=2,
            )

    if show_self_loops:
        for i, label in enumerate(labels):
            value = coupling_matrix[i, i]
            if not value:
                continue
            strength = _arrow_strength(value, vmax)
            color = _RED if value > 0 else _BLUE
            p1, p2, rad = _self_loop_layout(positions, label, node_radius)
            arrow = mpatches.FancyArrowPatch(
                p1, p2, connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>", mutation_scale=_arrow_mutation_scale(strength),
                linewidth=_arrow_linewidth(strength), color=color, alpha=_arrow_alpha(strength),
                shrinkA=2, shrinkB=2, zorder=2,
            )
            ax.add_patch(arrow)

    _draw_feedback_ring_nodes(ax, labels, positions, geometry)

    ax.set_xlim(-_NETWORK_LIMIT, _NETWORK_LIMIT)
    ax.set_ylim(-_NETWORK_LIMIT, _NETWORK_LIMIT)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title or "Feedback coupling network", color=_INK_PRIMARY, fontsize=11, loc="left")
    _maybe_savefig(fig, savefig, dpi)
    return fig, ax


def _last_active_year(years, matrix_fn):
    """Latest of ``years`` whose ``matrix_fn(year)`` matrix has a nonzero entry (else the latest year).

    The final propagated year has no accumulated emissions by construction, so
    "latest year" would show an empty accumulated graph.
    """
    years = sorted(years)
    for year in reversed(years):
        matrix = matrix_fn(year)
        if np.size(matrix) and np.any(matrix):
            return year
    return years[-1] if years else None


def _shared_network_vmax(run_vmaxes, matrices):
    """One arrow-scale maximum for several network graphs.

    ``run_vmaxes``: stable (whole-run) maxima if the caller has them (animation);
    otherwise the largest |value| over ``matrices`` (diagonal included).
    """
    run = [float(v) for v in run_vmaxes if v]
    if run:
        return max(run)
    magnitudes = [float(np.abs(m).max()) for m in matrices if m is not None and np.size(m)]
    magnitudes = [m for m in magnitudes if m > 0]
    return max(magnitudes) if magnitudes else None


def plot_feedback_network_pair(accumulated_matrix, instant_matrix, labels, year=None, vmax=None,
                                show_self_loops=True, figsize=(12, 5.4), savefig=None, dpi=_DEFAULT_DPI):
    """Draw the accumulated and instantaneous emission-flow networks side by side, on one arrow scale.

    Both panels are :func:`plot_feedback_network` graphs of the same feedbacks;
    here they share **one** ``vmax`` (the largest |value| over both matrices,
    self-loops included, unless ``vmax`` is given), so an arrow of a given width
    means the same number of kg in the left and the right panel. A legend under
    the figure shows what three reference widths correspond to. Disks are sized to
    contain the feedback names.

    Parameters
    ----------
    accumulated_matrix, instant_matrix : numpy.ndarray
        ``(n, n)`` matrices as returned by
        :func:`compute_feedback_accumulated_emission_flows` and
        :func:`compute_feedback_instantaneous_emission_flows`.
    labels : list of str
        Feedback keys, in the matrices' row/column order.
    year : int, optional
        Only used in the panel titles.
    vmax : float, optional
        Override the shared scale maximum.
    show_self_loops : bool
        Draw the diagonals as self-loops (default ``True``).
    figsize : tuple
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, (matplotlib.axes.Axes, matplotlib.axes.Axes))
    """
    _require_matplotlib()
    shared = vmax or _shared_network_vmax([], [accumulated_matrix, instant_matrix]) or 1.0
    fig, (ax_accu, ax_instant) = plt.subplots(1, 2, figsize=figsize)
    # Fix the layout first: the disks are sized from the axes' final size.
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.17, wspace=0.05)
    suffix = f" -- {year}" if year is not None else ""
    plot_feedback_network(accumulated_matrix, labels, vmax=shared, show_self_loops=show_self_loops,
                          ax=ax_accu, title=f"Accumulated emission flows{suffix}")
    plot_feedback_network(instant_matrix, labels, vmax=shared, show_self_loops=show_self_loops,
                          ax=ax_instant, title=f"Instantaneous emission flows (kg){suffix}")
    _add_arrow_scale_legend(fig, shared)
    _maybe_savefig(fig, savefig, dpi)
    return fig, (ax_accu, ax_instant)


def _add_arrow_scale_legend(fig, vmax):
    """Figure-level legend: what three reference arrow widths mean (same for every panel)."""
    from matplotlib.lines import Line2D
    handles, texts = [], []
    for fraction in (1.0, 0.1, 0.01):
        strength = _arrow_strength(fraction * vmax, vmax)
        handles.append(Line2D([0], [0], color=_INK_SECONDARY, linewidth=_arrow_linewidth(strength),
                               alpha=_arrow_alpha(strength)))
        texts.append(f"{fraction * vmax:.2g} kg")
    fig.legend(handles, texts, loc="lower center", ncol=3, frameon=False, fontsize=9,
               title="Arrow width (square-root scale, identical in all panels; red = positive, blue = negative)",
               title_fontsize=8, handlelength=3.5)


def compute_feedback_accumulated_emission_flows(g_cu_solo, feedback_associated_flow_ids, year=None):
    """Compute one year's cross-feedback *accumulated* emission flows (an actual quantity, not a coefficient).

    Each feedback's own accumulated-effects LCI that year --
    ``g_cu_solo[feedback_key][year]``, a ``(date, flow, amount)`` dataframe
    (this is feedback key's own contribution before every feedback's
    dataframe is summed together into ``dict_gtot_time_step_accu``; see
    :meth:`FeedbackMachine._compute_accumulated_emissions`) -- is split by
    which feedback's own + associated flows (``feedback_associated_flow_ids``)
    each row belongs to. For source feedback A: the rows landing in A's own
    flow set sum to the *reflexive* amount (how much of A's own accumulated
    LCI is attributable to A's own channel -- self-loop arrow A -> A); the
    rows landing in another feedback B's flow set sum to the cross amount
    (arrow A -> B). Doing this once per feedback and stacking the results is
    what makes the matrix, symmetric in the sense that every feedback's own
    ``g_cu_solo`` is treated identically, not just a distinguished pair.

    An earlier version of this function derived a similar-looking quantity
    two different ways -- first from :attr:`FeedbackMachine.flow_to_feedback`
    (the declared own-flow/associated-flow *routing table*, which only has a
    cross-feedback entry when one feedback's flow is *explicitly* declared as
    another's associated flow -- empty for feedbacks that only interact
    through the shared technosphere, the normal case), then from
    :attr:`FeedbackMachine.coupling_track`'s ``Rnew`` *coefficient* scaled by
    an accumulated amount. Both were proxies; this reads the actual
    accumulated-effects inventory directly, and picks up self-loops (the
    coefficient version explicitly excluded the diagonal) for free.

    Parameters
    ----------
    g_cu_solo : dict
        ``{feedback_key: {year: DataFrame(date, flow, amount)}}`` -- e.g.
        ``results["g_cu_solo"]`` from :func:`collect_results_for_plotting`.
    feedback_associated_flow_ids : dict
        ``{feedback_key: [flow_id, ...]}`` (own + associated flows) -- e.g.
        ``results["feedback_associated_flow_ids"]``.
    year : int, optional
        Defaults to the latest year present across every feedback's
        ``g_cu_solo``.

    Returns
    -------
    (numpy.ndarray, list of str)
        ``(matrix, labels)``: an ``(n, n)`` array, row = destination
        feedback, column = source feedback (matching
        :func:`plot_feedback_network`'s ``coupling_matrix`` convention, but
        with a *meaningful* diagonal this time -- pass
        ``show_self_loops=True`` to actually draw it), and the feedback keys
        in the order used for its rows/columns (``feedback_associated_flow_ids``'s
        own order).
    """
    labels = list(feedback_associated_flow_ids)
    n = len(labels)
    matrix = np.zeros((n, n))

    if not g_cu_solo:
        return matrix, labels
    if year is None:
        all_years = {y for per_feedback in g_cu_solo.values() for y in per_feedback}
        if not all_years:
            return matrix, labels
        year = max(all_years)

    flow_sets = {key: {str(f) for f in flow_ids} for key, flow_ids in feedback_associated_flow_ids.items()}

    for j, src_key in enumerate(labels):
        df = g_cu_solo.get(src_key, {}).get(year)
        if df is None or not len(df):
            continue
        df_flows = df["flow"].astype(str)
        for i, dst_key in enumerate(labels):
            matrix[i, j] = float(df.loc[df_flows.isin(flow_sets[dst_key]), "amount"].sum())

    return matrix, labels


def _accumulated_emission_vmax(g_cu_solo, feedback_associated_flow_ids):
    """Max |accumulated-emission-flow| (including self-loops) across every propagated year, for a stable arrow scale."""
    if not g_cu_solo:
        return None
    all_years = sorted({y for per_feedback in g_cu_solo.values() for y in per_feedback})
    if not all_years:
        return None
    magnitudes = []
    for year in all_years:
        matrix, _ = compute_feedback_accumulated_emission_flows(g_cu_solo, feedback_associated_flow_ids, year=year)
        if matrix.size:
            magnitudes.append(np.abs(matrix).ravel())
    if not magnitudes:
        return None
    all_magnitudes = np.concatenate(magnitudes)
    return float(all_magnitudes.max()) if all_magnitudes.size and all_magnitudes.max() > 0 else None


def _coupling_vmax(coupling_track):
    """Max |coupling| (including self-loops) across a whole ``coupling_track``, for a stable arrow scale."""
    if not coupling_track:
        return None
    magnitudes = []
    for snapshot in coupling_track.values():
        matrix = snapshot["matrix"]
        if matrix.size:
            magnitudes.append(np.abs(matrix).ravel())
    if not magnitudes:
        return None
    all_magnitudes = np.concatenate(magnitudes)
    return float(all_magnitudes.max()) if all_magnitudes.size and all_magnitudes.max() > 0 else None


def compute_feedback_channel_amounts(dict_gtot_time_step, feedback_flow_ids, flow_to_feedback, year):
    """Amount (kg) of each feedback's channel emitted in ``year``, in units of its own flow.

    A feedback's channel gathers its own flow plus its associated flows, each with its
    weight (``flow_to_feedback``): ``sum over flows of weight * dict_gtot_time_step[year][flow]``,
    the same quantity ``propagate()`` carries to the next year. It is the number of "units" of
    the feedback's own flow that the within-year response acts on, i.e. the factor that turns
    the per-unit instantaneous response into actual kg (see
    :func:`compute_feedback_instantaneous_emission_flows`'s ``channel_amounts``).

    Returns
    -------
    dict
        ``{feedback_key: amount}``.
    """
    row = dict_gtot_time_step.get(year, {}) or {}
    amounts = {}
    for key, main_flow in feedback_flow_ids.items():
        total = 0.0
        for flow, value in row.items():
            for target, weight in (flow_to_feedback or {}).get(str(flow), ()):
                if str(target) == str(main_flow):
                    total += weight * float(value)
        amounts[key] = total
    return amounts


def _instantaneous_matrix_kg(dict_gtot, g_instant_solo, feedback_associated_flow_ids, feedback_flow_ids,
                             flow_to_feedback, year):
    """Instantaneous emission-flow matrix of ``year`` in kg when the data to scale it is available."""
    channel_amounts = None
    if dict_gtot and feedback_flow_ids and flow_to_feedback:
        channel_amounts = compute_feedback_channel_amounts(dict_gtot, feedback_flow_ids, flow_to_feedback, year)
    return compute_feedback_instantaneous_emission_flows(
        g_instant_solo, feedback_associated_flow_ids, year=year, channel_amounts=channel_amounts)


def compute_feedback_instantaneous_emission_flows(g_instant_solo, feedback_associated_flow_ids, year=None,
                                                  channel_amounts=None):
    """Compute one year's cross-feedback *instantaneous* emission flows.

    **Without** ``channel_amounts`` this is a *per-unit* response: each feedback's
    instantaneous LCI is the within-year LCA of the effects triggered by ONE unit
    (1 kg) of its own flow, so the entries read "kg emitted into destination
    feedback's flows per kg of the source feedback's flow" -- a sensitivity, comparable
    to the ``coupling_track`` coefficient, **not** an amount actually emitted. A
    feedback whose flow is emitted in tiny amounts (e.g. arsenic) can still show a large
    per-unit response. **With** ``channel_amounts`` (``{feedback_key: kg}``, see
    :func:`compute_feedback_channel_amounts`) each column is multiplied by its feedback's
    actual channel amount that year, giving the kg really emitted instantaneously --
    the quantity the instantaneous part of :func:`plot_emissions_decomposition` adds up
    (the entries sum, over destinations, to that year's ``g_instant`` of the feedbacks' flows).

    Same construction as :func:`compute_feedback_accumulated_emission_flows`,
    applied to each feedback's own *instantaneous*-effects LCI instead of its
    accumulated one -- ``g_instant_solo[feedback_key][year]``, a
    ``(date, flow, amount)`` dataframe (this is feedback key's own contribution
    to the within-year cascade, before every feedback's dataframe is combined
    to build ``Rnew``; see ``propagate()``'s snapshot right after
    ``_compute_instantaneous_emissions()``, and :attr:`FeedbackMachine.coupling_track`
    for the ``Rnew`` *coefficient* view of the same cascade).

    Reading the actual instantaneous LCI directly, rather than
    ``coupling_track``'s ``Rnew`` coefficient, matters for the same reason it
    did for the accumulated panel (see that function's docstring): the
    coefficient is read at exactly one row/column pair (a feedback's own
    flow), so it stays zero -- and any self-loop arrow invisible -- whenever a
    feedback's own instantaneous cascade actually returns through one of its
    *associated* flows rather than the literal same flow id, even though that
    is still, physically, the feedback's own emissions landing back in its
    own channel. Summing this dataframe by flow-set membership picks that up
    directly, no matter which of a feedback's own + associated flows it comes
    back through.

    Parameters
    ----------
    g_instant_solo : dict
        ``{feedback_key: {year: DataFrame(date, flow, amount)}}`` -- e.g.
        ``results["g_instant_solo"]`` from :func:`collect_results_for_plotting`.
    feedback_associated_flow_ids : dict
        ``{feedback_key: [flow_id, ...]}`` (own + associated flows) -- e.g.
        ``results["feedback_associated_flow_ids"]``.
    year : int, optional
        Defaults to the latest year present across every feedback's
        ``g_instant_solo``.
    channel_amounts : dict, optional
        ``{feedback_key: kg}`` to scale each source column by (see above).

    Returns
    -------
    (numpy.ndarray, list of str)
        ``(matrix, labels)``: an ``(n, n)`` array, row = destination
        feedback, column = source feedback (matching
        :func:`plot_feedback_network`'s ``coupling_matrix`` convention, but
        with a *meaningful* diagonal -- pass ``show_self_loops=True`` to
        actually draw it), and the feedback keys in the order used for its
        rows/columns (``feedback_associated_flow_ids``'s own order).
    """
    labels = list(feedback_associated_flow_ids)
    n = len(labels)
    matrix = np.zeros((n, n))

    if not g_instant_solo:
        return matrix, labels
    if year is None:
        all_years = {y for per_feedback in g_instant_solo.values() for y in per_feedback}
        if not all_years:
            return matrix, labels
        year = max(all_years)

    flow_sets = {key: {str(f) for f in flow_ids} for key, flow_ids in feedback_associated_flow_ids.items()}

    for j, src_key in enumerate(labels):
        df = g_instant_solo.get(src_key, {}).get(year)
        if df is None or not len(df):
            continue
        df_flows = df["flow"].astype(str)
        for i, dst_key in enumerate(labels):
            matrix[i, j] = float(df.loc[df_flows.isin(flow_sets[dst_key]), "amount"].sum())

    if channel_amounts is not None:
        matrix = matrix * np.array([float(channel_amounts.get(label, 0.0)) for label in labels])[None, :]

    return matrix, labels


def _instantaneous_emission_vmax(g_instant_solo, feedback_associated_flow_ids, dict_gtot=None,
                                 feedback_flow_ids=None, flow_to_feedback=None):
    """Max |instantaneous-emission-flow| (including self-loops) across every propagated year, for a stable arrow scale.

    In kg when ``dict_gtot``, ``feedback_flow_ids`` and ``flow_to_feedback`` are given (as the
    plots use it), per-unit otherwise.
    """
    if not g_instant_solo:
        return None
    all_years = sorted({y for per_feedback in g_instant_solo.values() for y in per_feedback})
    if not all_years:
        return None
    magnitudes = []
    for year in all_years:
        matrix, _ = _instantaneous_matrix_kg(dict_gtot, g_instant_solo, feedback_associated_flow_ids,
                                             feedback_flow_ids, flow_to_feedback, year)
        if matrix.size:
            magnitudes.append(np.abs(matrix).ravel())
    if not magnitudes:
        return None
    all_magnitudes = np.concatenate(magnitudes)
    return float(all_magnitudes.max()) if all_magnitudes.size and all_magnitudes.max() > 0 else None


# ---------------------------------------------------------------------------
# Comprehensive / composite plots: several results woven into one reading
# ---------------------------------------------------------------------------

def _dashboard_feedback_keys(results):
    """Feedback keys to give their own per-feedback panel in the dashboard.

    From ``results["feedback_keys"]`` if present, else derived from
    ``feedback_associated_flow_ids``, else a single placeholder slot so the
    dashboard's layout is always well-defined (same count needed to build
    the axes grid up front and to slice it back apart when drawing).
    """
    keys = results.get("feedback_keys") or list(results.get("feedback_associated_flow_ids") or {})
    return keys or ["(feedback)"]


def _new_dashboard_axes(fig, feedback_keys):
    """Build the dashboard's axes: characterized impact, feedback driver level, one panel
    per feedback's own dynamic inventory, and amplification factor all share
    one x-axis (stacked, full width); the last row instead holds two
    side-by-side (non-time) network panels -- accumulated emission flows on
    the left, instantaneous coupling on the right -- hence a 2-column
    GridSpec instead of ``plt.subplots``."""
    n_fb = len(feedback_keys)
    n_rows = 4 + n_fb
    height_ratios = [1] * (n_rows - 1) + [3.0]
    gs = fig.add_gridspec(n_rows, 2, height_ratios=height_ratios)
    ax_impact = fig.add_subplot(gs[0, :])
    ax_feedback_driver_level = fig.add_subplot(gs[1, :], sharex=ax_impact)
    ax_flows = [fig.add_subplot(gs[2 + i, :], sharex=ax_impact) for i in range(n_fb)]
    ax_amp = fig.add_subplot(gs[2 + n_fb, :], sharex=ax_impact)
    ax_network_accu = fig.add_subplot(gs[3 + n_fb, 0])
    ax_network_instant = fig.add_subplot(gs[3 + n_fb, 1])
    return (ax_impact, ax_feedback_driver_level, *ax_flows, ax_amp, ax_network_accu, ax_network_instant)


def _new_dashboard_figure(figsize):
    """Figure for the dashboard: constrained layout, so the legends in the right margin fit."""
    return plt.figure(figsize=figsize, layout="constrained")


def _default_dashboard_figsize(n_feedbacks):
    return (10.5, 2.6 * (4 + n_feedbacks))


def _tidy_dashboard_time_axes(axes, n_feedbacks):
    """Date tick labels on the bottom time panel only.

    ``fig.autofmt_xdate`` assumes the last gridspec row is a time axis, but it holds
    the network panels, so it would hide every date label.
    """
    time_axes = axes[:3 + n_feedbacks]
    for ax in time_axes[:-1]:
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
    bottom = time_axes[-1]
    bottom.set_xlabel("")
    bottom.tick_params(labelbottom=True)
    for label in bottom.get_xticklabels():
        label.set_rotation(30)
        label.set_horizontalalignment("right")


def _freeze_dashboard_layout(fig):
    """Resolve the constrained layout once, then keep the axes where they are.

    The network panels size their disks from the axes' size, so they must be drawn
    once the layout is final; freezing it also keeps an animation's panels still
    from one frame to the next.
    """
    fig.canvas.draw()
    fig.set_layout_engine("none")


def _draw_dashboard_panels(axes, results, upto_year=None, cumulative_impact=True,
                            ylabel_impact=None, resolution="YE",
                            network_vmax_accu=None, network_vmax_instant=None, only_networks=False):
    """Shared panel-drawing logic for :func:`plot_propagation_dashboard` and :func:`animate_propagation`.

    ``only_networks=True`` redraws just the two (already cleared) network panels.
    """
    feedback_keys = _dashboard_feedback_keys(results)
    n_fb = len(feedback_keys)
    ax_impact, ax_feedback_driver_level = axes[0], axes[1]
    ax_flows = axes[2:2 + n_fb]
    ax_amp = axes[2 + n_fb]
    ax_network_accu = axes[3 + n_fb]
    ax_network_instant = axes[4 + n_fb]

    dict_gtot = results.get("dict_gtot_time_step")
    feedback_driver_level_track = results.get("feedback_driver_level_track")
    non_charac_dynamic = results.get("non_charac_dynamic")
    feedback_associated_flow_ids = results.get("feedback_associated_flow_ids") or {}
    g_cu_solo = results.get("g_cu_solo")
    g_instant_solo = results.get("g_instant_solo")
    dfs = results.get("dfs")
    fu = results.get("FU_perturbation")

    if upto_year is not None:
        dict_gtot = _slice_by_year(dict_gtot, upto_year) if dict_gtot else dict_gtot
        if feedback_driver_level_track:
            feedback_driver_level_track = {d: v for d, v in feedback_driver_level_track.items() if d.year <= upto_year}
        non_charac_dynamic = _slice_df_by_year(non_charac_dynamic, upto_year)
        if g_cu_solo:
            g_cu_solo = {fk: _slice_by_year(per_year, upto_year) for fk, per_year in g_cu_solo.items()}
        if g_instant_solo:
            g_instant_solo = {fk: _slice_by_year(per_year, upto_year) for fk, per_year in g_instant_solo.items()}
        dfs = _slice_df_by_year(dfs, upto_year)

    if not only_networks:
        if dfs is not None and len(dfs):
            plot_dynamic_characterized_impact(dfs, cumsum=cumulative_impact, ylabel=ylabel_impact,
                                               resolution=resolution, ax=ax_impact)
        else:
            _empty_panel(ax_impact, "No characterized impact yet\n(run compute_impact_feedback_dynamic)",
                         "Dynamically characterized feedback impact")

        if feedback_driver_level_track:
            plot_feedback_driver_level_trajectories(feedback_driver_level_track, ax=ax_feedback_driver_level)
        else:
            _empty_panel(ax_feedback_driver_level, "No feedback driver level data", "Feedback driver level trajectories")

        for key, ax in zip(feedback_keys, ax_flows):
            flow_ids = feedback_associated_flow_ids.get(key)
            has_dynamic = bool(
                non_charac_dynamic is not None and len(non_charac_dynamic) and flow_ids
                and non_charac_dynamic["flow"].astype(str).isin({str(f) for f in flow_ids}).any())
            if has_dynamic:
                plot_dynamic_inventory(non_charac_dynamic, flows=flow_ids,
                                        title=f"Dynamic inventory -- {key} (own + associated flows)", ax=ax)
            elif dict_gtot and flow_ids:
                # Nothing of this feedback's flows reaches the dynamic inventory (e.g. no
                # characterization factor for the metric): show its yearly emissions instead.
                plot_yearly_inventory(dict_gtot, flow_ids, flow_labels=results.get("flow_labels"),
                                      title=f"Yearly inventory -- {key} (not in the dynamic inventory)", ax=ax)
            else:
                _empty_panel(ax, "No inventory data for this feedback\n(run compute_impact_feedback_dynamic)",
                             f"Dynamic inventory -- {key}")

        if dict_gtot and fu is not None:
            plot_amplification_factor(dict_gtot, fu, ax=ax_amp)
        else:
            _empty_panel(ax_amp, "No emissions data", "Feedback amplification factor")

    accu_matrix = instant_matrix = None
    accu_years = {y for per_feedback in (g_cu_solo or {}).values() for y in per_feedback}
    if accu_years and feedback_associated_flow_ids:
        accu_year = _last_active_year(accu_years, lambda y: compute_feedback_accumulated_emission_flows(
            g_cu_solo, feedback_associated_flow_ids, year=y)[0])
        accu_matrix, accu_labels = compute_feedback_accumulated_emission_flows(
            g_cu_solo, feedback_associated_flow_ids, year=accu_year)

    instant_years = {y for per_feedback in (g_instant_solo or {}).values() for y in per_feedback}
    if instant_years and feedback_associated_flow_ids:
        # same year as the accumulated panel whenever possible, so the two are comparable
        def _instant_kg(year):
            return _instantaneous_matrix_kg(dict_gtot, g_instant_solo, feedback_associated_flow_ids,
                                            results.get("feedback_flow_ids"), results.get("flow_to_feedback"), year)

        instant_year = accu_year if (accu_matrix is not None and accu_year in instant_years) else _last_active_year(
            instant_years, lambda y: _instant_kg(y)[0])
        instant_matrix, instant_labels = _instant_kg(instant_year)

    # One arrow scale for both network panels (whole-run maxima when the caller has them).
    shared_vmax = _shared_network_vmax([network_vmax_accu, network_vmax_instant], [accu_matrix, instant_matrix])

    if accu_matrix is not None:
        plot_feedback_network(accu_matrix, accu_labels, vmax=shared_vmax, show_self_loops=True,
                               title=f"Accumulated emission flows -- {accu_year}", ax=ax_network_accu)
    else:
        _empty_panel(ax_network_accu, "No accumulated-flow data\n(g_cu_solo not available)",
                     "Accumulated emission flows")

    if instant_matrix is not None:
        plot_feedback_network(instant_matrix, instant_labels, vmax=shared_vmax, show_self_loops=True,
                               title=f"Instantaneous emission flows (kg) -- {instant_year}", ax=ax_network_instant)
    else:
        _empty_panel(ax_network_instant, "No instantaneous-flow data\n(g_instant_solo not available)",
                     "Instantaneous emission flows")

    if shared_vmax:
        for ax in (ax_network_accu, ax_network_instant):
            ax.text(0.5, -0.02, f"same arrow scale in both panels; widest arrow = {shared_vmax:.2g} kg",
                    transform=ax.transAxes, ha="center", va="top", fontsize=7, color=_INK_SECONDARY)


def plot_propagation_dashboard(results, cumulative_impact=True, ylabel_impact=None, resolution="YE",
                                figsize=None, savefig=None, dpi=_DEFAULT_DPI):
    """Combine the propagation's headline result with its key diagnostics in one figure.

    The top panels share one time axis and tell the whole propagation story
    at a glance: the characterized impact building up
    (:func:`plot_dynamic_characterized_impact`), what is driving it
    (:func:`plot_feedback_driver_level_trajectories`), then one panel *per feedback*
    showing just its own dynamic inventory -- its own + associated flows
    only, not lumped together with every other flow the propagated system
    touched (:func:`plot_dynamic_inventory`, same as each
    ``dynamic_inventory_<feedback_key>.png`` in :func:`export_analysis_report`,
    with its own y-axis so one feedback's scale never squashes another's),
    and whether the propagation is converging or heading towards runaway
    feedback (:func:`plot_amplification_factor`). The bottom row holds two
    network panels side by side, both via :func:`plot_feedback_network`, at
    the latest available year: on the left, actual cross-feedback
    *accumulated* emission flows -- kg carried over from earlier years'
    propagation, split out of each feedback's own accumulated-effects LCI
    (``g_cu_solo``) by which feedback's flows they belong to, self-loops
    included (see :func:`compute_feedback_accumulated_emission_flows`); on
    the right, the *instantaneous* within-year coupling coefficient
    (``coupling_track`` / the ``Rnew`` matrix). Arrow width uses a
    square-root scale (see
    :func:`plot_feedback_network`), so it stays visibly responsive to
    changes rather than flattening out once a run's few largest values
    dominate a plain linear scale. Any panel whose underlying data is not
    available yet (e.g. before :meth:`FeedbackMachine.compute_impact_feedback_dynamic`
    has run) is shown as a placeholder instead of failing.

    Parameters
    ----------
    results : dict
        A bundle from :func:`collect_results_for_plotting`.
    cumulative_impact : bool
        Show the running total impact instead of the per-period one (default: True).
    ylabel_impact : str, optional
        Passed through to :func:`plot_dynamic_characterized_impact`.
    resolution : str
        Passed through to the time-binned panels.
    figsize : tuple, optional
        Defaults to a height that scales with the number of feedbacks (each
        gets its own panel), ``(9, 2.6 * (4 + n_feedbacks))``.
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, tuple of matplotlib.axes.Axes)
    """
    _require_matplotlib()
    feedback_keys = _dashboard_feedback_keys(results)
    if figsize is None:
        figsize = _default_dashboard_figsize(len(feedback_keys))
    fig = _new_dashboard_figure(figsize)
    axes = _new_dashboard_axes(fig, feedback_keys)
    draw_kwargs = dict(cumulative_impact=cumulative_impact, ylabel_impact=ylabel_impact, resolution=resolution)
    _draw_dashboard_panels(axes, results, **draw_kwargs)
    _tidy_dashboard_time_axes(axes, len(feedback_keys))
    fig.suptitle("Feedback propagation overview", color=_INK_PRIMARY, fontsize=13, x=0.01, ha="left")
    _freeze_dashboard_layout(fig)
    # The disks of the network panels depend on their final size: redraw them now.
    for ax in axes[-2:]:
        ax.clear()
    _draw_dashboard_panels(axes, results, only_networks=True, **draw_kwargs)
    _maybe_savefig(fig, savefig, dpi)
    return fig, axes


def animate_propagation(results, save_path=None, fps=2, dpi=150, figsize=None,
                         cumulative_impact=True, resolution="YE"):
    """Animate the propagation's headline result building up alongside its key drivers.

    Each frame adds one more propagated year to the same panels as
    :func:`plot_propagation_dashboard` (characterized impact, endogenous
    feedback driver level, one per-feedback dynamic-inventory panel per feedback,
    amplification factor, and the two feedback network panels), so the
    viewer watches the impact accumulate together with the mechanism (rising
    or falling feedback driver level, growing or shrinking net flows per feedback, and
    which feedback is driving which, both in accumulated emissions and in
    instantaneous coupling) that produces it. Both network panels' arrow
    widths are scaled against the whole run's magnitudes (not just the
    current frame's), so they stay comparable frame to frame instead of
    rescaling every frame -- combined with the square-root width scale (see
    :func:`plot_feedback_network`), a real change from one year to the next
    stays visible instead of being swamped once the run's eventual peak
    magnitude is known.

    Parameters
    ----------
    results : dict
        A bundle from :func:`collect_results_for_plotting`.
    save_path : str, optional
        If given, save the animation there. A ``.gif`` path uses Pillow (bundled
        with matplotlib); a ``.mp4`` path requires ffmpeg to be installed
        separately and on ``PATH``.
    fps : int
        Frames per second.
    dpi : int
        Resolution used when saving.
    figsize : tuple, optional
        Defaults to a height that scales with the number of feedbacks, same
        as :func:`plot_propagation_dashboard`.
    cumulative_impact : bool
        Passed through to the impact panel.
    resolution : str
        Passed through to the time-binned panels.

    Returns
    -------
    matplotlib.animation.FuncAnimation
        Keep a reference to it (e.g. in a notebook: ``HTML(ani.to_jshtml())``) --
        matplotlib does not keep animations alive on its own, and it is garbage
        collected (silently stopping) if dropped.
    """
    _require_matplotlib()
    from matplotlib.animation import FuncAnimation, PillowWriter
    try:
        from matplotlib.animation import FFMpegWriter
    except ImportError:  # pragma: no cover - ffmpeg binding not always available
        FFMpegWriter = None

    years = sorted(results.get("dict_gtot_time_step") or {})
    if not years:
        raise ValueError("results['dict_gtot_time_step'] is empty; nothing to animate.")

    feedback_keys = _dashboard_feedback_keys(results)
    if figsize is None:
        figsize = _default_dashboard_figsize(len(feedback_keys))

    network_vmax_accu = _accumulated_emission_vmax(
        results.get("g_cu_solo"), results.get("feedback_associated_flow_ids"),
    ) if results.get("feedback_associated_flow_ids") else None
    network_vmax_instant = _instantaneous_emission_vmax(
        results.get("g_instant_solo"), results.get("feedback_associated_flow_ids"),
        dict_gtot=results.get("dict_gtot_time_step"), feedback_flow_ids=results.get("feedback_flow_ids"),
        flow_to_feedback=results.get("flow_to_feedback"),
    ) if results.get("feedback_associated_flow_ids") else None

    fig = _new_dashboard_figure(figsize)
    axes = _new_dashboard_axes(fig, feedback_keys)
    xmin, xmax = _year_to_date(years[0]), _year_to_date(years[-1])
    draw_kwargs = dict(cumulative_impact=cumulative_impact, resolution=resolution,
                       network_vmax_accu=network_vmax_accu, network_vmax_instant=network_vmax_instant)

    # Lay the figure out once, on the whole run (its legends are the widest), and keep it
    # fixed for every frame.
    _draw_dashboard_panels(axes, results, **draw_kwargs)
    _tidy_dashboard_time_axes(axes, len(feedback_keys))
    title = fig.suptitle("Feedback propagation", color=_INK_PRIMARY, fontsize=13, x=0.01, ha="left")
    _freeze_dashboard_layout(fig)

    def update(frame_idx):
        for ax in axes:
            ax.clear()
        upto_year = years[frame_idx]
        _draw_dashboard_panels(axes, results, upto_year=upto_year, **draw_kwargs)
        _tidy_dashboard_time_axes(axes, len(feedback_keys))
        axes[-3].set_xlim(xmin, xmax)
        # Update the existing title: calling fig.suptitle again would reset its position
        # to the default, which collides with the first panel once the layout is frozen.
        title.set_text(f"Feedback propagation — year {upto_year}")
        return axes

    ani = FuncAnimation(fig, update, frames=len(years), interval=1000 / fps, repeat=True)

    if save_path:
        if str(save_path).lower().endswith(".mp4"):
            if FFMpegWriter is None:
                raise ImportError(
                    "Saving to .mp4 requires ffmpeg to be installed and on PATH; "
                    "save to a .gif path instead, which only needs matplotlib/Pillow."
                )
            writer = FFMpegWriter(fps=fps)
        else:
            writer = PillowWriter(fps=fps)
        ani.save(save_path, writer=writer, dpi=dpi)

    return ani


# ---------------------------------------------------------------------------
# Input exploration: sanity-check what you defined before propagating
# ---------------------------------------------------------------------------

def plot_driver_pattern(pattern, label=None, ax=None, savefig=None, dpi=_DEFAULT_DPI):
    """Plot a single driver/demand pattern: the step response following one unit emission.

    Accepts the flat list form used for driver patterns (e.g.
    ``driver_patterns_FB1[i]``) or the list-of-single-value-lists form used for
    induced-demand patterns (e.g. ``demand_pattern_2_x``) -- both describe "how
    much of the effect occurs t years after the triggering emission".

    Parameters
    ----------
    pattern : list
        A pattern as registered in a :class:`FeedbackMachine.PatternLookup`,
        or the ``"values"`` of an induced-demand effect.
    label : str, optional
    ax : matplotlib.axes.Axes, optional
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    values = np.asarray(pattern, dtype=float).reshape(-1)
    years_after = np.arange(len(values))

    fig, ax = _new_ax(ax)
    ax.bar(years_after, values, color=_SEQUENTIAL_BLUES[3], width=0.7, zorder=2)
    ax.axhline(0, color=_BASELINE, linewidth=1, zorder=1)
    _style_axes(ax, ylabel="Pattern value", xlabel="Years after emission",
                title="Driver / demand pattern" + (f" -- {label}" if label else ""))
    _maybe_savefig(fig, savefig, dpi)
    return fig, ax


def plot_driver_pattern_lookup(lookup, labels=None, ax=None, savefig=None, dpi=_DEFAULT_DPI):
    """Plot every candidate pattern registered in a :class:`FeedbackMachine.PatternLookup`.

    Useful to eyeball the whole set of driver-level-dependent patterns behind a
    feedback's ``feedback_driver_level_pattern`` before running the propagation.

    Parameters
    ----------
    lookup : FeedbackMachine.PatternLookup or list of list
        Either a live lookup object, or its raw ``.lists`` data directly (e.g.
        ``results["driver_patterns"][feedback_key]`` from
        :func:`collect_results_for_plotting`, for replotting from an exported
        bundle without the live object).
    labels : list of str, optional
        One label per pattern (default: ``"sample 0"``, ``"sample 1"``, ...).
    ax : matplotlib.axes.Axes, optional
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    patterns = lookup.lists if hasattr(lookup, "lists") else lookup
    labels = labels or [f"sample {i}" for i in range(len(patterns))]
    colors = _color_cycle(len(patterns))

    fig, ax = _new_ax(ax)
    for pattern, label, color in zip(patterns, labels, colors):
        values = np.asarray(pattern, dtype=float).reshape(-1)
        ax.plot(np.arange(len(values)), values, color=color, linewidth=2,
                marker="o", markersize=4, label=label)

    ax.axhline(0, color=_BASELINE, linewidth=1, linestyle="--", zorder=0)
    _style_axes(ax, ylabel="Pattern value", xlabel="Years after emission",
                title="Registered driver patterns")
    if len(patterns) >= 2:
        _legend_outside(ax, fontsize=9)
    _maybe_savefig(fig, savefig, dpi)
    return fig, ax


def plot_response_function(registry, model_name, varying_key, x_range, fixed_values=None,
                            n=100, show_partial=False, ax=None, savefig=None, dpi=_DEFAULT_DPI):
    """Sweep one driver through a response/modulation model and plot its output.

    Evaluates a model registered in a :class:`FeedbackMachine.ModelRegistry` (e.g. an
    ``"efficiency modification"`` response or an ``"induced demand"`` modulation)
    while varying ``varying_key`` over ``x_range`` and holding every other driver
    at ``fixed_values`` -- a direct check of the shape of a response function
    before running the full propagation, and, with ``show_partial=True``, of the
    partial derivative the machine actually uses to isolate one feedback's
    contribution among several interacting ones (see
    :meth:`FeedbackMachine.update_efficiencies_and_demands`).

    Parameters
    ----------
    registry : FeedbackMachine.ModelRegistry
    model_name : str
        Name the model was registered under.
    varying_key : str
        Which driver to sweep.
    x_range : (float, float)
        ``(min, max)`` of the sweep.
    fixed_values : dict, optional
        Values for every other driver the model needs (default: none; provide
        every other key the model expects).
    n : int
        Number of sweep points.
    show_partial : bool
        Also plot the partial derivative of the model with respect to
        ``varying_key`` in a second, stacked panel. Incompatible with passing ``ax``.
    ax : matplotlib.axes.Axes, optional
        Ignored (must be ``None``) if ``show_partial=True``.
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes) or
    (matplotlib.figure.Figure, (matplotlib.axes.Axes, matplotlib.axes.Axes))
        The pair of axes (value, partial) if ``show_partial=True``.
    """
    _require_matplotlib()
    if show_partial and ax is not None:
        raise ValueError("show_partial=True builds two stacked panels; pass ax=None.")

    fixed_values = dict(fixed_values or {})
    xs = np.linspace(x_range[0], x_range[1], n)
    ys = []
    dys = [] if show_partial else None
    for xv in xs:
        point = {**fixed_values, varying_key: xv}
        ys.append(float(registry(model_name, point)))
        if show_partial:
            dys.append(float(registry.partial(model_name, point, varying_key)))

    if show_partial:
        fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    else:
        fig, ax0 = _new_ax(ax)

    ax0.plot(xs, ys, color=_CATEGORICAL[0], linewidth=2)
    _style_axes(ax0, ylabel=f"{model_name}(...)", xlabel="" if show_partial else varying_key,
                title=f"Response function '{model_name}'")

    if show_partial:
        ax1.plot(xs, dys, color=_CATEGORICAL[1], linewidth=2)
        ax1.axhline(0, color=_BASELINE, linewidth=1, linestyle="--", zorder=0)
        _style_axes(ax1, ylabel=f"d({model_name})/d({varying_key})", xlabel=varying_key,
                    title="Partial derivative")
        fig.tight_layout()

    _maybe_savefig(fig, savefig, dpi)
    return (fig, (ax0, ax1)) if show_partial else (fig, ax0)


def plot_exogenous_evolution(evolution_fn, n_steps, first_emission_time=None, label=None,
                              ax=None, savefig=None, dpi=_DEFAULT_DPI):
    """Plot a raw exogenous evolution callable over time, before building the full feedback dictionary.

    Evaluates a callable such as one built with :func:`FeedbackMachine.create_curve`
    (e.g. ``exo_evolution_driverFB1``) at every step, to sanity-check an exogenous
    trajectory (driver level or activity demand) in isolation. Once a machine has
    propagated, prefer :func:`plot_endogenous_vs_exogenous` to see the same kind
    of curve next to the endogenous result it feeds into.

    Parameters
    ----------
    evolution_fn : callable
        A function of a single relative time step, ``evolution_fn(t) -> float``.
    n_steps : int
        Number of steps to evaluate, ``t = 0, 1, ..., n_steps - 1``.
    first_emission_time : datetime, optional
        If given, the x-axis shows calendar dates from this point; otherwise it
        shows plain relative time steps.
    label : str, optional
        Y-axis label.
    ax : matplotlib.axes.Axes, optional
    savefig : str, optional
    dpi : int

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    _require_matplotlib()
    ys = [float(evolution_fn(t)) for t in range(n_steps)]
    if first_emission_time is not None:
        xs = [_year_to_date(first_emission_time.year + t) for t in range(n_steps)]
        xlabel = "Date"
    else:
        xs = list(range(n_steps))
        xlabel = "Time step"

    owns_fig = ax is None
    fig, ax = _new_ax(ax)
    ax.plot(xs, ys, color=_CATEGORICAL[0], linewidth=2, marker="o", markersize=3)
    _style_axes(ax, ylabel=label or "Exogenous value", xlabel=xlabel, title="Exogenous evolution")
    if first_emission_time is not None and owns_fig:
        fig.autofmt_xdate()
    _maybe_savefig(fig, savefig, dpi)
    return fig, ax


# ---------------------------------------------------------------------------
# Aggregated export: everything at once, into one organized folder
# ---------------------------------------------------------------------------

def export_analysis_report(results, output_dir, exp_pkl=False, demand_selection=None,
                            include_animation=False, animation_kwargs=None, dpi=_DEFAULT_DPI) -> dict:
    """Run every applicable plot in this module on ``results`` and save them to ``output_dir``.

    The one function meant to be called routinely at the end of a propagation
    (see the demonstration notebook): everything in the "Final result",
    "Intermediate / diagnostic", and "Comprehensive / composite" groups (see
    the module docstring) that ``results`` has data for gets plotted and
    saved under a consistent folder layout, alongside the ``results`` bundle
    itself (pickled, so the whole export -- figures and the data behind
    them -- can be revisited later without a live Brightway project or
    re-running the propagation). A plot is skipped -- printed as a one-line
    note, not raised as an error -- when the ``results`` key(s) it needs are
    ``None``/empty, e.g. ``results["dfs"]`` before
    :meth:`~FeedbackMachine.machine.FeedbackMachine.compute_impact_feedback_dynamic`
    has run. Driver patterns (one per feedback) are included here too, from the
    raw pattern data :func:`collect_results_for_plotting` captures -- unlike
    the rest of the "Input exploration" group (:func:`plot_response_function`
    and friends), which inspect *live* registry/callable objects rather than
    anything ``results`` carries, and so still need to be called directly,
    before propagating.

    Folder layout under ``output_dir``::

        results.pkl                                    -- the results dict itself
        final_result/
            dynamic_inventory_<feedback_key>.png        -- one per feedback: its own + associated flows only
                                                        (zoomed on the later years; clipped bars are labelled)
            dynamic_inventory_<feedback_key>_full_scale.png  -- same, scaled to the largest bar (e.g. the initial emission)
            yearly_inventory_<feedback_key>.png         -- the feedback's own + associated flows, year by year, straight
                                                        from the propagation (before the timeline treatment, so flows
                                                        without a characterization factor, e.g. arsenic, still show)
            yearly_inventory_<feedback_key>_zoomed.png  -- only when the first year dwarfs the later ones
            dynamic_characterized_impact.png            -- includes a reference line at the total cumulated dynamic impact
            impact_categories/
                <method_indicator>.png                  -- one per entry in results["results_methods_static"]
        diagnostics/
            driver_pattern_<feedback_key>.png
            feedback_driver_level_trajectories.png
            emissions_decomposition.png          -- feedback-associated flows only; the instantaneous part
                                                 is repeated alone, on its own scale, below the stacked panel
            emissions_decomposition_by_feedback.png -- one row per feedback (its own + associated flows)
            feedback_flow_emissions.png
            feedback_flow_emissions_cumulative.png
            amplification_factor.png
            endogenous_vs_exogenous.png
            feedback_networks_<year>.png         -- latest year with accumulated emissions: accumulated (left) and
                                                 instantaneous (right) emission-flow networks, both in kg, on ONE
                                                 shared arrow-width scale
            coupling_condition_estimate.png      -- (I - R) condition estimate, every year
            stock_pipeline_<feedback_key>.png    -- one per feedback, latest year; bars right of the dashed
                                                 divider are the feedback driver level still queued after the time horizon
            demand_pipeline_<feedback_key>_<activity>.png -- same for each induced-demand effect (skipped when
                                                 the effect never queued any demand)
        dashboard/
            propagation_dashboard.png
            propagation_animation.gif            -- only if include_animation=True

    Parameters
    ----------
    results : dict
        A bundle from :func:`collect_results_for_plotting`.
    output_dir : str or pathlib.Path
        Created if it doesn't exist yet (and its subfolders).
    demand_selection : list of (str, str), optional
        Passed through to :func:`plot_endogenous_vs_exogenous`.
    include_animation : bool
        Also build :func:`animate_propagation` -- by far the slowest export,
        one frame per propagated year. Default ``False``.
    animation_kwargs : dict, optional
        Extra keyword arguments for :func:`animate_propagation` (e.g.
        ``fps``, ``figsize``), used only if ``include_animation=True``.
    dpi : int
        Resolution for every saved figure.

    Returns
    -------
    dict
        ``{name: pathlib.Path}`` for every file actually written. A plot
        whose required data wasn't available in ``results`` is simply absent
        from this dict, not an error.
    """
    _require_matplotlib()
    output_dir = Path(output_dir)
    final_dir = output_dir / "final_result"
    impact_cat_dir = final_dir / "impact_categories"
    diag_dir = output_dir / "diagnostics"
    dash_dir = output_dir / "dashboard"
    for d in (output_dir, final_dir, impact_cat_dir, diag_dir, dash_dir):
        d.mkdir(parents=True, exist_ok=True)

    written = {}

    def _skip(name, reason):
        print(f"  [skip] {name}: {reason}")

    def _save(name, path, plot_fn, *args, **kwargs):
        plot_fn(*args, savefig=path, dpi=dpi, **kwargs)
        plt.close("all")
        written[name] = path
        print(f"  [ok]   {name} -> {path}")

    if exp_pkl:
        results_pkl = output_dir / "results.pkl"
        with open(results_pkl, "wb") as f:
            pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
        written["results"] = results_pkl
        print(f"  [ok]   results -> {results_pkl}")

    print("Final result:")
    if results.get("non_charac_dynamic") is not None and len(results["non_charac_dynamic"]):
        associated_flow_ids = results.get("feedback_associated_flow_ids") or {}
        for feedback_key, flow_ids in associated_flow_ids.items():
            name = f"dynamic_inventory_{feedback_key}"
            _save(name, final_dir / f"{name}.png",
                  plot_dynamic_inventory, results["non_charac_dynamic"], flows=flow_ids,
                  title=f"Dynamic inventory -- {feedback_key} (own + associated flows)")
            # Same figure at full scale: the zoomed one above lets an outlier (typically the
            # initial emission) run off the frame; this one is scaled to the largest bar.
            name_full = f"{name}_full_scale"
            _save(name_full, final_dir / f"{name_full}.png",
                  plot_dynamic_inventory, results["non_charac_dynamic"], flows=flow_ids, robust_ylim=False,
                  title=f"Dynamic inventory -- {feedback_key} (full scale)")
    else:
        _skip("dynamic_inventory", "results['non_charac_dynamic'] is empty/None")

    # Yearly emissions straight from the propagation, before the timeline treatment: shows
    # every feedback's flows, including ones with no characterization factor (e.g. arsenic
    # for a climate metric), which the dynamic inventory above cannot show.
    if results.get("dict_gtot_time_step") and results.get("feedback_associated_flow_ids"):
        years_sorted = sorted(results["dict_gtot_time_step"])
        for feedback_key, flow_ids in results["feedback_associated_flow_ids"].items():
            name = f"yearly_inventory_{feedback_key}"
            _save(name, final_dir / f"{name}.png",
                  plot_yearly_inventory, results["dict_gtot_time_step"], flow_ids,
                  flow_labels=results.get("flow_labels"),
                  title=f"Yearly inventory -- {feedback_key} (own + associated flows, before timeline treatment)")
            totals = [abs(sum(float(v) for k, v in results["dict_gtot_time_step"][y].items()
                              if str(k) in {str(f) for f in flow_ids})) for y in years_sorted]
            if len(totals) >= 3 and np.median(totals[1:]) > 0 and totals[0] > 5 * np.median(totals[1:]):
                name_zoom = f"{name}_zoomed"
                _save(name_zoom, final_dir / f"{name_zoom}.png",
                      plot_yearly_inventory, results["dict_gtot_time_step"], flow_ids,
                      flow_labels=results.get("flow_labels"), robust_ylim=True,
                      title=f"Yearly inventory -- {feedback_key} (zoomed; clipped bars labelled)")
    else:
        _skip("yearly_inventory", "results['dict_gtot_time_step'/'feedback_associated_flow_ids'] not available")

    if results.get("dfs") is not None and len(results["dfs"]):
        # Total *cumulated dynamic* score (not the static one): the sum of
        # the same dfs this plot bins/bars, so the reference line shows
        # exactly where the running total of this curve ends up.
        total_dynamic = float(results["dfs"]["amount"].sum())
        _save("dynamic_characterized_impact", final_dir / "dynamic_characterized_impact.png",
              plot_dynamic_characterized_impact, results["dfs"], total_value=total_dynamic,
              total_label="Total cumulated dynamic impact")
    else:
        _skip("dynamic_characterized_impact", "results['dfs'] is empty/None")

    results_methods_static = results.get("results_methods_static")
    if results_methods_static:
        for method, score in results_methods_static.items():
            indicator = method[-1] if len(method) >= 1 else str(method)
            name = f"impact_category_{_safe_slug(indicator)}"
            _save(name, impact_cat_dir / f"{_safe_slug(indicator)}.png",
                  plot_static_impact_score, method, score)
    else:
        _skip("impact_categories", "results['results_methods_static'] is empty/None")

    print("Diagnostics:")
    driver_patterns = results.get("driver_patterns") or {}
    for feedback_key, patterns in driver_patterns.items():
        if not patterns:
            continue
        name = f"driver_pattern_{feedback_key}"
        _save(name, diag_dir / f"{name}.png",
              plot_driver_pattern_lookup, patterns)

    if results.get("feedback_driver_level_track"):
        _save("feedback_driver_level_trajectories", diag_dir / "feedback_driver_level_trajectories.png",
              plot_feedback_driver_level_trajectories, results["feedback_driver_level_track"])
    else:
        _skip("feedback_driver_level_trajectories", "results['feedback_driver_level_track'] is empty")

    if results.get("dict_gtot_time_step") and results.get("dict_gtot_time_step_accu"):
        # Only the flows attributed to a feedback (own + associated), as in the per-feedback
        # dynamic inventories -- not the thousands of unrelated background flows.
        feedback_flows = sorted({str(f) for ids in (results.get("feedback_associated_flow_ids") or {}).values()
                                 for f in ids})
        _save("emissions_decomposition", diag_dir / "emissions_decomposition.png",
              plot_emissions_decomposition, results["dict_gtot_time_step"], results["dict_gtot_time_step_accu"],
              flows=feedback_flows or None, separate_instant=True)
        if results.get("feedback_associated_flow_ids"):
            _save("emissions_decomposition_by_feedback", diag_dir / "emissions_decomposition_by_feedback.png",
                  plot_emissions_decomposition_by_feedback, results["dict_gtot_time_step"],
                  results["dict_gtot_time_step_accu"], results["feedback_associated_flow_ids"])
    else:
        _skip("emissions_decomposition", "results['dict_gtot_time_step'/'_accu'] not available")

    if results.get("dict_gtot_time_step") and results.get("feedback_flow_ids"):
        _save("feedback_flow_emissions", diag_dir / "feedback_flow_emissions.png",
              plot_feedback_flow_emissions, results["dict_gtot_time_step"], results["feedback_flow_ids"])
        _save("feedback_flow_emissions_cumulative", diag_dir / "feedback_flow_emissions_cumulative.png",
              plot_feedback_flow_emissions, results["dict_gtot_time_step"], results["feedback_flow_ids"],
              cumulative=True)
    else:
        _skip("feedback_flow_emissions", "results['dict_gtot_time_step'/'feedback_flow_ids'] not available")

    if results.get("dict_gtot_time_step") and results.get("FU_perturbation") is not None:
        _save("amplification_factor", diag_dir / "amplification_factor.png",
              plot_amplification_factor, results["dict_gtot_time_step"], results["FU_perturbation"])
    else:
        _skip("amplification_factor", "results['dict_gtot_time_step'/'FU_perturbation'] not available")

    if results.get("feedback_driver_level_track"):
        _save("endogenous_vs_exogenous", diag_dir / "endogenous_vs_exogenous.png",
              plot_endogenous_vs_exogenous, results, demand_selection=demand_selection)
    else:
        _skip("endogenous_vs_exogenous", "results['feedback_driver_level_track'] is empty")

    g_instant_solo = results.get("g_instant_solo")
    g_cu_solo = results.get("g_cu_solo")
    instant_years = {y for per_feedback in (g_instant_solo or {}).values() for y in per_feedback}
    accu_years = {y for per_feedback in (g_cu_solo or {}).values() for y in per_feedback}
    if instant_years and accu_years and results.get("feedback_associated_flow_ids"):
        last_year = _last_active_year(accu_years, lambda y: compute_feedback_accumulated_emission_flows(
            g_cu_solo, results["feedback_associated_flow_ids"], year=y)[0])
        accumulated_matrix, network_labels = compute_feedback_accumulated_emission_flows(
            g_cu_solo, results["feedback_associated_flow_ids"], year=last_year,
        )
        instant_matrix, _ = _instantaneous_matrix_kg(
            results.get("dict_gtot_time_step"), g_instant_solo, results["feedback_associated_flow_ids"],
            results.get("feedback_flow_ids"), results.get("flow_to_feedback"), last_year,
        )
        # Both graphs on one figure, one shared arrow-width scale.
        _save("feedback_networks", diag_dir / f"feedback_networks_{last_year}.png",
              plot_feedback_network_pair, accumulated_matrix, instant_matrix, network_labels, year=last_year)
    else:
        _skip("feedback_networks",
              "results['g_cu_solo'/'g_instant_solo'/'feedback_associated_flow_ids'] not available")

    if results.get("R_track"):
        _save("coupling_condition_estimate", diag_dir / "coupling_condition_estimate.png",
              plot_coupling_condition_estimate, results["R_track"])
    else:
        _skip("coupling_condition_estimate", "results['R_track'] is empty")

    # Last year inside the time horizon: the pipeline plots mark what is still queued after it.
    horizon_last_year = None
    if results.get("first_emission_time_year") is not None and results.get("time_horizon"):
        horizon_last_year = results["first_emission_time_year"] + results["time_horizon"] - 1

    stock_track = results.get("stock_track")
    if stock_track:
        last_time = max(stock_track)
        for feedback_key in results.get("feedback_keys", []):
            name = f"stock_pipeline_{feedback_key}"
            _save(name, diag_dir / f"{name}.png",
                  plot_stock_pipeline, stock_track, feedback_key, last_time,
                  horizon_last_year=horizon_last_year)
    else:
        _skip("stock_pipeline", "results['stock_track'] is empty")

    delayed_demand_track = results.get("delayed_demand_track")
    if delayed_demand_track:
        last_time = max(delayed_demand_track)
        for feedback_key, effects in delayed_demand_track[last_time].items():
            for effect_key, matrix in effects.items():
                target = effect_key[0] if isinstance(effect_key, tuple) else effect_key
                name = f"demand_pipeline_{feedback_key}_{_safe_slug(target)}"
                if not np.any(matrix):
                    _skip(name, "no demand was ever queued by this effect")
                    continue
                _save(name, diag_dir / f"{name}.png",
                      plot_demand_pipeline, delayed_demand_track, feedback_key, effect_key, last_time,
                      horizon_last_year=horizon_last_year)
    else:
        _skip("demand_pipeline", "results['delayed_demand_track'] is empty/None")

    print("Dashboard:")
    _save("propagation_dashboard", dash_dir / "propagation_dashboard.png",
          plot_propagation_dashboard, results)

    if include_animation:
        if results.get("dict_gtot_time_step"):
            ani_path = dash_dir / "propagation_animation.gif"
            animate_propagation(results, save_path=str(ani_path), **(animation_kwargs or {}))
            plt.close("all")
            written["propagation_animation"] = ani_path
            print(f"  [ok]   propagation_animation -> {ani_path}")
        else:
            _skip("propagation_animation", "results['dict_gtot_time_step'] is empty")

    print(f"\nExported {len(written)} file(s) to {output_dir}")
    return written


__all__ = [
    "collect_results_for_plotting",
    "export_analysis_report",
    "plot_feedback_driver_level_trajectories",
    "plot_stock_pipeline",
    "plot_demand_pipeline",
    "plot_emissions_decomposition",
    "plot_emissions_decomposition_by_feedback",
    "compute_feedback_channel_amounts",
    "plot_feedback_flow_emissions",
    "plot_amplification_factor",
    "plot_feedback_network",
    "plot_feedback_network_pair",
    "plot_yearly_inventory",
    "compute_feedback_accumulated_emission_flows",
    "compute_feedback_instantaneous_emission_flows",
    "plot_coupling_condition_estimate",
    "plot_endogenous_vs_exogenous",
    "plot_dynamic_inventory",
    "plot_dynamic_characterized_impact",
    "plot_flow_contribution_summary",
    "plot_static_impact_score",
    "plot_propagation_dashboard",
    "animate_propagation",
    "plot_driver_pattern",
    "plot_driver_pattern_lookup",
    "plot_response_function",
    "plot_exogenous_evolution",
]
