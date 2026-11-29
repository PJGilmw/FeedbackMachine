# -*- coding: utf-8 -*-
"""Unit tests for :mod:`FeedbackMachine.plotting`.

These tests build small synthetic propagation results (the same dict/DataFrame
shapes produced by :class:`FeedbackMachine.FeedbackMachine`) and check that every
plotting function runs and returns a ``(figure, axes)`` pair, without requiring a
Brightway project. They are skipped if matplotlib is not installed.
"""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

mpl = pytest.importorskip("matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from FeedbackMachine import plotting as pl  # noqa: E402
from FeedbackMachine.responses import ExactModel, ModelRegistry, PatternLookup  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic fixtures, matching FeedbackMachine's data shapes.
# ---------------------------------------------------------------------------

@pytest.fixture
def years():
    return [2026, 2027, 2028]


@pytest.fixture
def dict_gtot_time_step(years):
    return {
        2026: {"101": 1.0, "202": 0.0},
        2027: {"101": 0.6, "202": 0.3},
        2028: {"101": 0.4, "202": 0.5},
    }


@pytest.fixture
def dict_gtot_time_step_accu(years):
    return {
        2026: {"101": 1.0, "202": 0.0},
        2027: {"101": 0.5, "202": 0.2},
        2028: {"101": 0.3, "202": 0.35},
    }


@pytest.fixture
def feedback_flow_ids():
    return {"FB1": "101", "FB2": "202"}


@pytest.fixture
def feedback_driver_level_track():
    return {
        datetime(2026, 1, 1): {"FB1": 0.0, "FB2": 0.0},
        datetime(2027, 1, 1): {"FB1": 1.2, "FB2": 0.4},
        datetime(2028, 1, 1): {"FB1": 0.9, "FB2": 0.5},
    }


@pytest.fixture
def stock_track():
    t0 = datetime(2027, 1, 1)
    return {
        t0: {
            "FB1": np.array([[0.1, 0.2, 0.0, 0.0, 0.0], [0.05, 0.1, 0.15, 0.0, 0.0]]),
        }
    }


@pytest.fixture
def dynamic_df():
    return pd.DataFrame({
        "date": pd.to_datetime(["2026-01-01", "2027-01-01", "2028-01-01"]),
        "amount": [1.0, -0.3, 0.5],
        "flow": ["101", "101", "202"],
    })


@pytest.fixture
def coupling_track():
    return {
        2026: {"labels": ["FB1", "FB2"], "matrix": np.array([[0.0, 0.0], [0.0, 0.0]])},
        2027: {"labels": ["FB1", "FB2"], "matrix": np.array([[0.1, 0.4], [0.2, 0.05]])},
        2028: {"labels": ["FB1", "FB2"], "matrix": np.array([[0.15, -0.3], [0.25, 0.1]])},
    }


@pytest.fixture
def lci_positive():
    return pd.DataFrame({
        "flow_name": [101, 101, 202],
        "sum_by_flow": [1.4, 1.4, 0.5],
    })


@pytest.fixture
def lci_negative():
    return pd.DataFrame({
        "flow_name": [101],
        "sum_by_flow": [0.3],
    })


@pytest.fixture
def feedback_associated_flow_ids():
    return {"FB1": ["101"], "FB2": ["202"]}


@pytest.fixture
def flow_to_feedback():
    # FB1's own flow ("101") also feeds FB2's channel (weight 0.5) -- same
    # fan-out mechanism exercised in compute_feedback_accumulated_emission_flows.
    return {"101": {("101", 1), ("202", 0.5)}, "202": {("202", 1)}}


@pytest.fixture
def R_track(years):
    return {
        years[0]: {"condition_estimate": 2.0, "spectral_radius": 0.2},
        years[1]: {"condition_estimate": 5.0, "spectral_radius": 0.4},
        years[2]: {"condition_estimate": 12.0, "spectral_radius": 0.6},
    }


@pytest.fixture
def g_cu_solo(years):
    # Each feedback's own accumulated-effects LCI, per year: FB1's own solo
    # inventory includes both its own flow ("101") and a bit of FB2's flow
    # ("202"); symmetrically for FB2. Nonzero diagonal (own-flow rows) is
    # what makes plot_feedback_network's self-loops meaningful here.
    return {
        "FB1": {y: pd.DataFrame({"date": ["x", "x"], "flow": ["101", "202"], "amount": [0.4, 0.1]}) for y in years},
        "FB2": {y: pd.DataFrame({"date": ["x", "x"], "flow": ["202", "101"], "amount": [0.5, 0.05]}) for y in years},
    }


@pytest.fixture
def g_instant_solo(years):
    # Same shape as g_cu_solo, for the instantaneous-flow network panel:
    # each feedback's own within-year cascade LCI, per year.
    return {
        "FB1": {y: pd.DataFrame({"date": ["x", "x"], "flow": ["101", "202"], "amount": [0.2, 0.05]}) for y in years},
        "FB2": {y: pd.DataFrame({"date": ["x", "x"], "flow": ["202", "101"], "amount": [0.3, 0.02]}) for y in years},
    }


@pytest.fixture
def results_bundle(feedback_driver_level_track, dict_gtot_time_step, dict_gtot_time_step_accu,
                    coupling_track, dynamic_df, lci_positive, lci_negative,
                    feedback_associated_flow_ids, feedback_flow_ids, flow_to_feedback, g_cu_solo,
                    g_instant_solo, R_track):
    return {
        "feedback_driver_level_track": feedback_driver_level_track,
        "exogenous_feedback_driver_level_track": {"FB1": [0.1, 0.2, 0.3], "FB2": [1.0, 1.0, 1.0]},
        "exogenous_demands": {"FB2": {"act2": [20.0, 21.0, 22.0]}},
        "first_emission_time_year": 2026,
        "first_emission_time": datetime(2026, 1, 1),
        "dict_gtot_time_step": dict_gtot_time_step,
        "dict_gtot_time_step_accu": dict_gtot_time_step_accu,
        "coupling_track": coupling_track,
        "feedback_keys": ["FB1", "FB2"],
        "feedback_associated_flow_ids": feedback_associated_flow_ids,
        "feedback_flow_ids": feedback_flow_ids,
        "flow_to_feedback": flow_to_feedback,
        "g_cu_solo": g_cu_solo,
        "g_instant_solo": g_instant_solo,
        "R_track": R_track,
        "FU_perturbation": "101",
        "dfs": dynamic_df,
        "non_charac_dynamic": dynamic_df,
        "LCI_feedback_positive": lci_positive,
        "LCI_feedback_negative": lci_negative,
    }


def _labeled_lines(ax):
    """Data lines only, excluding the unlabeled axhline(0)/axhline(1) reference lines."""
    return [l for l in ax.lines if l.get_label() in ("FB1", "FB2")]


# ---------------------------------------------------------------------------
# Diagnostic plots
# ---------------------------------------------------------------------------

def test_plot_feedback_driver_level_trajectories(feedback_driver_level_track):
    fig, ax = pl.plot_feedback_driver_level_trajectories(feedback_driver_level_track)
    assert len(_labeled_lines(ax)) == 2  # FB1, FB2


def test_plot_feedback_driver_level_trajectories_filters_keys(feedback_driver_level_track):
    fig, ax = pl.plot_feedback_driver_level_trajectories(feedback_driver_level_track, feedback_keys=["FB1"])
    assert len(_labeled_lines(ax)) == 1


def test_plot_feedback_driver_level_trajectories_title_ylabel_override(feedback_driver_level_track):
    fig, ax = pl.plot_feedback_driver_level_trajectories(feedback_driver_level_track, title="Custom", ylabel="Custom axis")
    assert ax.get_title(loc="left") == "Custom"
    assert ax.get_ylabel() == "Custom axis"


def test_plot_stock_pipeline(stock_track):
    at_time = next(iter(stock_track))
    fig, ax = pl.plot_stock_pipeline(stock_track, "FB1", at_time)
    heights = [p.get_height() for p in ax.patches]
    # matrix rows [0.1, 0.2, 0, 0, 0] and [0.05, 0.1, 0.15, 0, 0] summed column-wise
    # (across cohorts, i.e. axis=0) -- not row-wise (axis=1).
    assert heights == pytest.approx([0.15, 0.3, 0.15, 0.0, 0.0])


def test_plot_stock_pipeline_marks_what_is_queued_after_the_horizon(stock_track):
    at_time = next(iter(stock_track))
    # Horizon ends in the snapshot's own year: every later column is after the horizon.
    fig, ax = pl.plot_stock_pipeline(stock_track, "FB1", at_time)
    assert len(ax.lines) == 1 and ax.lines[0].get_xdata()[0] == pytest.approx(0.5)
    # Horizon ends two years later: the divider moves right, and the bars stay the same.
    fig, ax = pl.plot_stock_pipeline(stock_track, "FB1", at_time, horizon_last_year=at_time.year + 2)
    assert ax.lines[0].get_xdata()[0] == pytest.approx(2.5)
    assert [p.get_height() for p in ax.patches] == pytest.approx([0.15, 0.3, 0.15, 0.0, 0.0])


def test_plot_stock_pipeline_without_anything_after_the_horizon_has_no_divider(stock_track):
    at_time = next(iter(stock_track))
    fig, ax = pl.plot_stock_pipeline(stock_track, "FB1", at_time, horizon_last_year=at_time.year + 10)
    assert len(ax.lines) == 0


def test_plot_stock_pipeline_by_cohort_stacks_one_segment_per_emission():
    t0, t1 = datetime(2026, 1, 1), datetime(2027, 1, 1)
    track = {
        t0: {"FB1": np.array([[0.2, 0.1, 0.0]])},
        t1: {"FB1": np.array([[0.1, 0.0, 0.0], [0.3, 0.2, 0.1]])},
    }
    fig, ax = pl.plot_stock_pipeline(track, "FB1", t1, by_cohort=True)
    heights = [p.get_height() for p in ax.patches]
    assert len(heights) == 6  # 2 cohorts x 3 years ahead
    assert heights == pytest.approx([0.1, 0.0, 0.0, 0.3, 0.2, 0.1])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["2026", "2027"]


def test_plot_demand_pipeline_drops_the_placeholder_row():
    t0, t1 = datetime(2026, 1, 1), datetime(2027, 1, 1)
    key = ("cooling", "FB1")
    track = {
        t0: {"FB1": {key: np.array([[0.0, 0.0, 0.0], [5.0, 4.0, 0.0]])}},
        t1: {"FB1": {key: np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [7.0, 6.0, 5.0]])}},
    }
    fig, ax = pl.plot_demand_pipeline(track, "FB1", key, t1)
    assert [p.get_height() for p in ax.patches] == pytest.approx([11.0, 6.0, 5.0])
    fig, ax = pl.plot_demand_pipeline(track, "FB1", key, t1, by_cohort=True)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["2026", "2027"]


def test_plot_emissions_decomposition_all_flows(dict_gtot_time_step, dict_gtot_time_step_accu):
    fig, ax = pl.plot_emissions_decomposition(dict_gtot_time_step, dict_gtot_time_step_accu)
    assert len(ax.patches) == 2 * len(dict_gtot_time_step)  # accu + instant per year


def test_plot_emissions_decomposition_single_flow(dict_gtot_time_step, dict_gtot_time_step_accu):
    fig, ax = pl.plot_emissions_decomposition(dict_gtot_time_step, dict_gtot_time_step_accu, flow="101")
    assert "101" in ax.get_title(loc="left")


def test_plot_feedback_flow_emissions(dict_gtot_time_step, feedback_flow_ids):
    fig, ax = pl.plot_feedback_flow_emissions(dict_gtot_time_step, feedback_flow_ids)
    assert len(_labeled_lines(ax)) == len(feedback_flow_ids)


def test_plot_feedback_flow_emissions_cumulative(dict_gtot_time_step, feedback_flow_ids):
    fig, ax = pl.plot_feedback_flow_emissions(dict_gtot_time_step, feedback_flow_ids, cumulative=True)
    line = next(l for l in ax.lines if l.get_label() == "FB1")
    np.testing.assert_allclose(line.get_ydata(), np.cumsum([1.0, 0.6, 0.4]))


def test_plot_amplification_factor(dict_gtot_time_step):
    fig, ax = pl.plot_amplification_factor(dict_gtot_time_step, "101")
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [1.0, 0.6, 0.4])
    assert ax.get_yscale() == "log"


def test_plot_amplification_factor_linear_scale(dict_gtot_time_step):
    fig, ax = pl.plot_amplification_factor(dict_gtot_time_step, "101", log_scale=False)
    assert ax.get_yscale() == "linear"


def test_plot_endogenous_vs_exogenous_two_panels(results_bundle):
    fig, axes = pl.plot_endogenous_vs_exogenous(results_bundle)
    assert len(axes) == 2
    assert axes[0].get_title(loc="left").startswith("Endogenous")
    assert axes[1].get_title(loc="left").startswith("Exogenous")


def test_plot_endogenous_vs_exogenous_with_demand_panel(results_bundle):
    fig, axes = pl.plot_endogenous_vs_exogenous(results_bundle, demand_selection=[("FB2", "act2")])
    assert len(axes) == 3
    assert axes[2].get_title(loc="left") == "Selected exogenous demands"
    line = next(l for l in axes[2].lines if l.get_label() == "FB2:act2")
    np.testing.assert_allclose(line.get_ydata(), [20.0, 21.0, 22.0])


def test_plot_feedback_network_draws_one_arrow_per_nonzero_off_diagonal():
    matrix = np.array([[0.0, 0.4], [0.2, 0.0]])
    fig, ax = pl.plot_feedback_network(matrix, ["FB1", "FB2"])
    from matplotlib.patches import FancyArrowPatch
    assert sum(isinstance(p, FancyArrowPatch) for p in ax.patches) == 2


def test_plot_feedback_network_skips_diagonal_and_zero_entries():
    matrix = np.array([[0.9, 0.0], [0.3, 0.5]])  # diagonal + one zero off-diagonal
    fig, ax = pl.plot_feedback_network(matrix, ["FB1", "FB2"])
    from matplotlib.patches import FancyArrowPatch
    assert sum(isinstance(p, FancyArrowPatch) for p in ax.patches) == 1


def test_plot_feedback_network_single_feedback_no_edges():
    fig, ax = pl.plot_feedback_network(np.array([[0.0]]), ["FB1"])
    from matplotlib.patches import FancyArrowPatch
    assert sum(isinstance(p, FancyArrowPatch) for p in ax.patches) == 0


def test_plot_feedback_network_width_scales_sqrt_not_linear():
    # A value at 1% of vmax should still be clearly visible (sqrt(0.01) =
    # 0.1 strength, not 0.01) -- this is the "more reactive at every time
    # step" fix: a linear scale leaves everything well below vmax clustered
    # near the thinnest width.
    from matplotlib.patches import FancyArrowPatch
    matrix = np.array([[0.0, 1.0], [0.01, 0.0]])
    fig, ax = pl.plot_feedback_network(matrix, ["FB1", "FB2"])
    widths = sorted(p.get_linewidth() for p in ax.patches if isinstance(p, FancyArrowPatch))
    thinnest, thickest = widths[0], widths[-1]
    linear_thinnest = 0.8 + 2.5 * 0.01
    assert thinnest > linear_thinnest + 0.1


def test_edge_layout_curvature_has_fixed_magnitude():
    labels = ["FB1", "FB2", "FB3", "FB4"]
    positions = pl._feedback_ring_positions(labels)
    for src, dst in [("FB1", "FB3"), ("FB3", "FB1"), ("FB1", "FB2"), ("FB2", "FB1")]:
        _, _, rad = pl._edge_layout(labels, positions, src, dst)
        assert abs(rad) == pytest.approx(pl._NETWORK_RAD)


def test_edge_layout_opposite_directions_get_distinct_anchor_points():
    labels = ["FB1", "FB2"]
    positions = pl._feedback_ring_positions(labels)
    p_src_fwd, p_dst_fwd, rad_fwd = pl._edge_layout(labels, positions, "FB1", "FB2")
    p_src_bwd, p_dst_bwd, rad_bwd = pl._edge_layout(labels, positions, "FB2", "FB1")
    # Same two nodes, opposite direction: curvature sign flips, and the
    # anchor points are nudged to different points on each node's rim (not
    # the bare node centers, and not the same points the reverse edge uses).
    assert rad_fwd == pytest.approx(-rad_bwd)
    assert p_src_fwd != pytest.approx(positions["FB1"])
    assert p_src_fwd != pytest.approx(p_dst_bwd)
    assert p_dst_fwd != pytest.approx(p_src_bwd)


def test_edge_layout_diametric_pair_is_not_degenerate():
    # FB1/FB2 sit at exactly opposite points on the ring (n=2): their chord's
    # midpoint is the origin itself, so the "outward" side is genuinely
    # undefined -- must fall back to a stable rule (label order) instead of
    # collapsing both directions onto the same side.
    labels = ["FB1", "FB2"]
    positions = pl._feedback_ring_positions(labels)
    assert positions["FB1"] == pytest.approx((-positions["FB2"][0], -positions["FB2"][1]))
    p_src_fwd, p_dst_fwd, rad_fwd = pl._edge_layout(labels, positions, "FB1", "FB2")
    p_src_bwd, p_dst_bwd, rad_bwd = pl._edge_layout(labels, positions, "FB2", "FB1")
    assert rad_fwd == pytest.approx(-rad_bwd)
    assert p_src_fwd != pytest.approx(p_dst_bwd)


def test_plot_feedback_network_self_loops():
    # show_self_loops=True draws the diagonal too (as a loop back to the
    # same node), on top of the off-diagonal arrows; default (False) still
    # ignores it, matching test_plot_feedback_network_skips_diagonal_and_zero_entries.
    from matplotlib.patches import FancyArrowPatch
    matrix = np.array([[2.0, 0.5], [0.3, 1.0]])  # nonzero diagonal too
    fig, ax = pl.plot_feedback_network(matrix, ["FB1", "FB2"], show_self_loops=True)
    assert sum(isinstance(p, FancyArrowPatch) for p in ax.patches) == 4  # 2 cross + 2 self-loops

    fig, ax = pl.plot_feedback_network(matrix, ["FB1", "FB2"], show_self_loops=False)
    assert sum(isinstance(p, FancyArrowPatch) for p in ax.patches) == 2  # diagonal still ignored


def test_compute_feedback_accumulated_emission_flows():
    # Each feedback's own accumulated-effects LCI (g_cu_solo) is split by
    # which feedback's own+associated flows each row belongs to -- NOT
    # flow_to_feedback (the declared routing table, empty for feedbacks that
    # only interact through the shared technosphere -- the normal case,
    # confirmed against a real run) and NOT coupling_track's Rnew coefficient
    # (which has no meaningful diagonal). This reads the actual inventory
    # directly and picks up self-loops (rows landing in a feedback's own set)
    # for free.
    g_cu_solo = {
        # FB1's own solo inventory: 5.0 of its own flow (self-loop), 2.0 that
        # happens to be a flow belonging to FB2's set (cross, FB1 -> FB2).
        "FB1": {2026: pd.DataFrame({"date": ["x", "x"], "flow": ["101", "202"], "amount": [5.0, 2.0]})},
        # FB2's own solo inventory: 3.0 of its own flow (self-loop), nothing in FB1's set.
        "FB2": {2026: pd.DataFrame({"date": ["x"], "flow": ["202"], "amount": [3.0]})},
    }
    feedback_associated_flow_ids = {"FB1": ["101"], "FB2": ["202"]}

    matrix, labels = pl.compute_feedback_accumulated_emission_flows(g_cu_solo, feedback_associated_flow_ids)

    assert labels == ["FB1", "FB2"]
    i1, i2 = labels.index("FB1"), labels.index("FB2")
    np.testing.assert_allclose(matrix[i1, i1], 5.0)  # FB1 -> FB1 (reflexive)
    np.testing.assert_allclose(matrix[i2, i1], 2.0)  # FB1 -> FB2 (cross)
    np.testing.assert_allclose(matrix[i2, i2], 3.0)  # FB2 -> FB2 (reflexive)
    np.testing.assert_allclose(matrix[i1, i2], 0.0)  # FB2 -> FB1 (none)


def test_compute_feedback_accumulated_emission_flows_defaults_to_latest_year():
    # Latest year across ALL feedbacks' g_cu_solo, not just one -- FB2 simply
    # contributes nothing in a year it has no entry for.
    g_cu_solo = {
        "FB1": {2026: pd.DataFrame({"date": [], "flow": [], "amount": []}),
                2027: pd.DataFrame({"date": ["x"], "flow": ["101"], "amount": [7.0]})},
        "FB2": {2026: pd.DataFrame({"date": ["x"], "flow": ["202"], "amount": [1.0]})},
    }
    feedback_associated_flow_ids = {"FB1": ["101"], "FB2": ["202"]}

    matrix, labels = pl.compute_feedback_accumulated_emission_flows(g_cu_solo, feedback_associated_flow_ids)
    assert matrix[labels.index("FB1"), labels.index("FB1")] == pytest.approx(7.0)
    assert matrix[labels.index("FB2"), labels.index("FB2")] == pytest.approx(0.0)


def test_compute_feedback_accumulated_emission_flows_empty():
    matrix, labels = pl.compute_feedback_accumulated_emission_flows({}, {"FB1": ["101"], "FB2": ["202"]})
    assert labels == ["FB1", "FB2"]
    np.testing.assert_allclose(matrix, np.zeros((2, 2)))


# ---------------------------------------------------------------------------
# Final-result plots
# ---------------------------------------------------------------------------

def test_plot_dynamic_inventory(dynamic_df):
    fig, ax = pl.plot_dynamic_inventory(dynamic_df)
    assert len(ax.patches) > 0


def test_plot_dynamic_inventory_filters_flows(dynamic_df):
    fig, ax = pl.plot_dynamic_inventory(dynamic_df, flows=["202"])
    heights = [p.get_height() for p in ax.patches if p.get_height() != 0]
    assert heights == pytest.approx([0.5])


def test_plot_dynamic_inventory_has_no_flow_name_legend(dynamic_df):
    # plot_dynamic_inventory no longer takes a flow_labels argument or shows
    # a "Flows included" legend -- flow ids/names are never displayed here.
    fig, ax = pl.plot_dynamic_inventory(dynamic_df, flows=["202"])
    assert ax.get_legend() is None


def test_flow_label_int_str_fallback():
    # _flow_label itself is still used by plot_flow_contribution_summary.
    flow_labels = {101: "Carbon dioxide"}
    assert pl._flow_label(flow_labels, "101") == "Carbon dioxide"
    assert pl._flow_label(flow_labels, 101) == "Carbon dioxide"
    assert pl._flow_label(flow_labels, "999") == "999"
    assert pl._flow_label(None, "101") == "101"
    assert pl._flow_label({}, "101") == "101"


def test_plot_dynamic_inventory_cumulative(dynamic_df):
    fig, ax = pl.plot_dynamic_inventory(dynamic_df, cumulative=True)
    # 2, not 1: the cumulative curve itself, plus the unlabeled axhline(0) reference line.
    assert len(ax.lines) == 2


def test_plot_dynamic_inventory_empty_flow_selection_shows_placeholder(dynamic_df):
    # None of dynamic_df's flows ("101", "202") match -- e.g. a feedback
    # whose flows were pruned by bw_timex's build_timeline cutoff and never
    # reached non_charac_dynamic at all. Must not raise, and must not leave
    # matplotlib's uninitialized default date axis showing (see
    # plot_dynamic_inventory's empty-selection guard).
    fig, ax = pl.plot_dynamic_inventory(dynamic_df, flows=["999"])
    assert len(ax.patches) == 0
    assert len(ax.lines) == 0
    assert "no data" in ax.texts[0].get_text().lower()


def test_plot_dynamic_characterized_impact(dynamic_df):
    fig, ax = pl.plot_dynamic_characterized_impact(dynamic_df, ylabel="GWP100 [kg CO2-eq]")
    assert ax.get_ylabel() == "GWP100 [kg CO2-eq]"


def test_plot_flow_contribution_summary(lci_positive, lci_negative):
    fig, ax = pl.plot_flow_contribution_summary(lci_positive, lci_negative, top_n=5)
    # net for 101 = 1.4 - 0.3 = 1.1 ; net for 202 = 0.5 - 0 = 0.5
    widths = sorted(p.get_width() for p in ax.patches)
    assert widths == pytest.approx([0.5, 1.1])


def test_plot_flow_contribution_summary_top_n(lci_positive, lci_negative):
    fig, ax = pl.plot_flow_contribution_summary(lci_positive, lci_negative, top_n=1)
    assert len(ax.patches) == 1


# ---------------------------------------------------------------------------
# Comprehensive / composite plots
# ---------------------------------------------------------------------------

def test_plot_propagation_dashboard(results_bundle):
    fig, axes = pl.plot_propagation_dashboard(results_bundle)
    # impact, feedback driver level, one panel per feedback (FB1, FB2), amplification,
    # plus two side-by-side network panels (accumulated, instantaneous).
    assert len(axes) == 5 + len(results_bundle["feedback_keys"])
    titles = [ax.get_title(loc="left").lower() for ax in axes]  # _style_axes sets loc="left"
    assert any("characterized" in t for t in titles)
    assert any("feedback driver level" in t for t in titles)
    assert any("dynamic inventory -- fb1" in t for t in titles)
    assert any("dynamic inventory -- fb2" in t for t in titles)
    assert any("amplification" in t for t in titles)
    assert any("accumulated emission flows" in t for t in titles)
    assert any("instantaneous emission flows" in t for t in titles)
    assert not any("conditioning" in t for t in titles)


def test_plot_propagation_dashboard_per_feedback_panels_have_own_data(results_bundle):
    # FB1's panel restricted to flow "101" only, FB2's to "202" only -- each
    # its own bar chart/scale (see plot_dynamic_inventory), not one shared
    # multi-series panel.
    fig, axes = pl.plot_propagation_dashboard(results_bundle)
    titles = [ax.get_title(loc="left").lower() for ax in axes]
    fb1_ax = axes[titles.index("dynamic inventory -- fb1 (own + associated flows)")]
    fb2_ax = axes[titles.index("dynamic inventory -- fb2 (own + associated flows)")]
    assert len(fb1_ax.patches) > 0
    assert len(fb2_ax.patches) > 0


def test_plot_propagation_dashboard_network_panels_side_by_side(results_bundle):
    from matplotlib.patches import FancyArrowPatch
    fig, axes = pl.plot_propagation_dashboard(results_bundle)
    accu_ax, instant_ax = axes[-2], axes[-1]
    assert "accumulated emission flows" in accu_ax.get_title(loc="left").lower()
    assert "instantaneous emission flows" in instant_ax.get_title(loc="left").lower()
    assert sum(isinstance(p, FancyArrowPatch) for p in accu_ax.patches) > 0
    assert sum(isinstance(p, FancyArrowPatch) for p in instant_ax.patches) > 0
    # Side by side, not stacked: same row (bottom of the figure), different x position.
    accu_pos, instant_pos = accu_ax.get_position(), instant_ax.get_position()
    assert accu_pos.y0 == pytest.approx(instant_pos.y0)
    assert accu_pos.x0 < instant_pos.x0


def test_plot_propagation_dashboard_handles_missing_data(feedback_driver_level_track, dict_gtot_time_step,
                                                           dict_gtot_time_step_accu):
    # No "dfs" / no LCI keys / no non_charac_dynamic / no coupling_track / no
    # feedback_keys at all: should degrade gracefully with placeholder
    # panels instead of raising, e.g. right after propagate() but before
    # compute_impact_feedback_dynamic().
    partial_results = {
        "feedback_driver_level_track": feedback_driver_level_track,
        "dict_gtot_time_step": dict_gtot_time_step,
        "dict_gtot_time_step_accu": dict_gtot_time_step_accu,
        "FU_perturbation": "101",
        "dfs": None,
    }
    fig, axes = pl.plot_propagation_dashboard(partial_results)
    assert len(axes) == 6  # 1 placeholder feedback panel (4+1 rows) + split last row
    assert "no inventory data for this feedback" in axes[2].texts[0].get_text().lower()
    assert "no accumulated-flow data" in axes[-2].texts[0].get_text().lower()
    assert "no instantaneous-flow data" in axes[-1].texts[0].get_text().lower()


def test_animate_propagation_saves_gif(results_bundle, tmp_path):
    out = tmp_path / "propagation.gif"
    ani = pl.animate_propagation(results_bundle, save_path=str(out), fps=5, dpi=50)
    assert ani is not None
    assert out.exists()
    assert out.stat().st_size > 0


def test_animate_propagation_requires_data():
    with pytest.raises(ValueError):
        pl.animate_propagation({"dict_gtot_time_step": {}})


# ---------------------------------------------------------------------------
# Input exploration
# ---------------------------------------------------------------------------

def test_plot_driver_pattern_flat_list():
    fig, ax = pl.plot_driver_pattern([1, 0.5, 0.2])
    heights = [p.get_height() for p in ax.patches]
    assert heights == pytest.approx([1, 0.5, 0.2])


def test_plot_driver_pattern_list_of_single_value_lists():
    fig, ax = pl.plot_driver_pattern([[0], [0.5], [0.3], [2]])
    heights = [p.get_height() for p in ax.patches]
    assert heights == pytest.approx([0, 0.5, 0.3, 2])


def test_plot_driver_pattern_lookup():
    lookup = PatternLookup(
        [[1, 0.5, 0.2], [1, 0.3]],
        param_points=[[1, 1], [2, 1]],
        param_names=["FB1", "FB2"],
    )
    fig, ax = pl.plot_driver_pattern_lookup(lookup)
    # 2 data lines + 1 unlabeled axhline(0) reference line.
    sample_lines = [l for l in ax.lines if l.get_label() in ("sample 0", "sample 1")]
    assert len(sample_lines) == 2


def _linear_registry():
    def f(x):
        return 1 + 2 * x["a"] / 10 + 3 * x["b"] / 10

    model = ExactModel(f)
    registry = ModelRegistry()
    registry.register("resp", model, validate_at={"a": 1.0, "b": 1.0}, keys=["a", "b"])
    return registry


def test_plot_response_function_value_only():
    registry = _linear_registry()
    fig, ax = pl.plot_response_function(registry, "resp", "a", (0, 10), fixed_values={"b": 2.0}, n=5)
    xs = ax.lines[0].get_xdata()
    ys = ax.lines[0].get_ydata()
    expected = [1 + 2 * x / 10 + 3 * 2.0 / 10 for x in xs]
    np.testing.assert_allclose(ys, expected)


def test_plot_response_function_with_partial():
    registry = _linear_registry()
    fig, (ax0, ax1) = pl.plot_response_function(
        registry, "resp", "a", (0, 10), fixed_values={"b": 2.0}, n=5, show_partial=True
    )
    dys = ax1.lines[0].get_ydata()
    np.testing.assert_allclose(dys, [0.2] * 5, atol=1e-3)  # d/da = 2/10 = 0.2, constant


def test_plot_response_function_show_partial_rejects_ax():
    registry = _linear_registry()
    fig, ax = plt.subplots()
    try:
        with pytest.raises(ValueError):
            pl.plot_response_function(registry, "resp", "a", (0, 10), fixed_values={"b": 1.0},
                                       show_partial=True, ax=ax)
    finally:
        plt.close(fig)


def test_plot_exogenous_evolution_relative_steps():
    fig, ax = pl.plot_exogenous_evolution(lambda t: 10 + t, n_steps=4)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [10, 11, 12, 13])
    assert ax.get_xlabel() == "Time step"


def test_plot_exogenous_evolution_with_dates():
    fig, ax = pl.plot_exogenous_evolution(lambda t: t, n_steps=3, first_emission_time=datetime(2026, 1, 1))
    assert ax.get_xlabel() == "Date"


# ---------------------------------------------------------------------------
# savefig / dpi
# ---------------------------------------------------------------------------

def test_savefig_writes_file(dynamic_df, tmp_path):
    out = tmp_path / "inventory.jpg"
    fig, ax = pl.plot_dynamic_inventory(dynamic_df, savefig=str(out), dpi=50)
    assert out.exists()
    assert out.stat().st_size > 0


# ---------------------------------------------------------------------------
# collect_results_for_plotting
# ---------------------------------------------------------------------------

class _StubMachine:
    """Minimal stand-in for FeedbackMachine exposing only what the collector reads."""

    def __init__(self):
        self.name_db_feedback_impact = "db_feedback_impact-101"
        self.name_acti_feedback = "acti_feedback101"
        self.database_dates_bg = {"ecoinvent": datetime(2026, 1, 1)}
        self.dfs_dynamic = pd.DataFrame({"date": [], "amount": []})
        self.non_charac_dynamic = pd.DataFrame({"date": [], "amount": [], "flow": []})
        self.first_emission_time = datetime(2026, 1, 1)
        self.time_horizon = 20
        self.dict_gtot_time_step = {2026: {"101": 1.0}}
        self.dict_gtot_time_step_accu = {2026: {"101": 1.0}}
        self.feedback_driver_level_track = {datetime(2026, 1, 1): {"FB1": 0.0}}
        self.stock_track = {datetime(2026, 1, 1): {"FB1": np.zeros((0, 20))}}
        self.FU_perturbation = "101"
        self.feedbacks = {
            "FB1": {
                "flow": ("bio", "101", {}),
                "exogenous_feedback_driver_level_evolution": lambda t: 10.0 + t,
                "exogenous_dict": {"act1": {"values": [20, 21], "type": "exogenous demand"}},
                "feedback_driver_level_pattern": None,
            }
        }
        # Not yet computed for this stub (mimics calling right after propagate()).


def test_collect_results_for_plotting_bundles_expected_keys():
    machine = _StubMachine()
    results = pl.collect_results_for_plotting(machine)

    assert results["feedback_flow_ids"] == {"FB1": "101"}
    assert results["first_emission_time_year"] == 2026
    assert results["first_emission_time"] == datetime(2026, 1, 1)
    assert results["time_horizon"] == 20
    assert results["FU_perturbation"] == "101"
    # Attributes not set on the stub (e.g. produced by
    # prepare_computation_total_feedback_impact) fall back to None.
    assert results["LCI_feedback_positive"] is None
    assert results["LCI_feedback_negative"] is None
    # exogenous_feedback_driver_level_track is sampled over len(dict_gtot_time_step) = 1 step.
    assert results["exogenous_feedback_driver_level_track"] == {"FB1": [10.0]}
    # exogenous_demands carries the full input series (2 pre-defined steps), unlike
    # exogenous_feedback_driver_level_track which is only sampled over the propagated steps.
    assert results["exogenous_demands"] == {"FB1": {"act1": [20.0, 21.0]}}


# ---------------------------------------------------------------------------
# Requested plotting changes: restricted decomposition, paired networks on one
# scale, yearly inventory, full-scale dynamic inventory, export layout.
# ---------------------------------------------------------------------------

def test_emissions_decomposition_flows_restricts_the_sum(dict_gtot_time_step, dict_gtot_time_step_accu):
    # add an unrelated background flow that would dominate an all-flows sum
    gtot = {y: {**row, "999": 1000.0} for y, row in dict_gtot_time_step.items()}
    accu = {y: {**row, "999": 1000.0} for y, row in dict_gtot_time_step_accu.items()}
    fig, ax = pl.plot_emissions_decomposition(gtot, accu, flows=["101", 202])  # ids compared as strings
    heights = [p.get_height() for p in ax.patches]
    assert max(heights) < 10  # the 1000 kg flow is excluded
    fig_all, ax_all = pl.plot_emissions_decomposition(gtot, accu)
    assert max(p.get_height() for p in ax_all.patches) > 900


def test_network_pair_uses_one_arrow_scale():
    from matplotlib.patches import FancyArrowPatch
    accu = np.array([[0.0, 1.0], [0.0, 0.0]])
    instant = np.array([[0.0, 1e-4], [0.0, 0.0]])  # 10^4 times smaller: must be much thinner
    fig, (ax_accu, ax_instant) = pl.plot_feedback_network_pair(accu, instant, ["FB1", "FB2"], year=2030)
    width_accu = [p.get_linewidth() for p in ax_accu.patches if isinstance(p, FancyArrowPatch)]
    width_instant = [p.get_linewidth() for p in ax_instant.patches if isinstance(p, FancyArrowPatch)]
    assert width_accu[0] > width_instant[0] + 1.0
    # an arrow that is the largest of ITS OWN matrix would be full width if each panel were scaled alone
    assert width_instant[0] < 0.8 + 2.5 * 0.5


def test_network_node_disks_contain_the_names():
    fig, ax = pl.plot_feedback_network(np.zeros((2, 2)), ["FB12_cooling_PV", "FB3_arsenic_health"])
    from matplotlib.patches import Circle
    radii = [p.get_radius() for p in ax.patches if isinstance(p, Circle)]
    assert radii and min(radii) > 0.2  # larger than the old fixed 0.20 disk
    texts = [t.get_text() for t in ax.texts]
    assert "FB12\ncooling\nPV" in texts


def test_plot_yearly_inventory_shows_flows_without_timex(dict_gtot_time_step):
    fig, ax = pl.plot_yearly_inventory(dict_gtot_time_step, ["101", "202"],
                                       flow_labels={"101": "Carbon dioxide", "202": "Arsenic ion"})
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["Carbon dioxide", "Arsenic ion"]
    assert len(ax.patches) == 6  # two flows x three years


def test_plot_yearly_inventory_empty_selection(dict_gtot_time_step):
    fig, ax = pl.plot_yearly_inventory(dict_gtot_time_step, ["does-not-exist"])
    assert any("not emitted" in t.get_text() for t in ax.texts)


def test_plot_dynamic_inventory_labels_clipped_bars():
    dates = pd.to_datetime([f"{y}-01-01" for y in range(2026, 2036)])
    amounts = [1.0] + [0.01] * 9  # a huge first emission
    df = pd.DataFrame({"date": dates, "amount": amounts, "flow": 1})
    fig, ax = pl.plot_dynamic_inventory(df)  # zoomed (default)
    assert any("bar cut" in t.get_text() for t in ax.texts + [c for c in ax.get_children() if hasattr(c, "get_text")])
    fig_full, ax_full = pl.plot_dynamic_inventory(df, robust_ylim=False)
    assert ax_full.get_ylim()[1] >= 1.0


def test_export_analysis_report_new_layout(results_bundle, tmp_path):
    written = pl.export_analysis_report(results_bundle, tmp_path)
    assert "feedback_networks" in written
    assert "feedback_network" not in written and "feedback_accumulated_emission_network" not in written
    assert "dynamic_inventory_FB1_full_scale" in written
    assert "yearly_inventory_FB1" in written and "yearly_inventory_FB2" in written
    assert (tmp_path / "diagnostics" / "emissions_decomposition.png").exists()


def test_export_analysis_report_writes_the_pipelines_queued_after_the_horizon(results_bundle, tmp_path):
    t0, t1 = datetime(2026, 1, 1), datetime(2027, 1, 1)
    active, silent = ("cooling", "FB1"), ("health", "FB2")
    zeros = np.zeros((1, 4))
    results_bundle["time_horizon"] = 2
    results_bundle["stock_track"] = {
        t0: {"FB1": np.array([[0.2, 0.1, 0.05, 0.0]]), "FB2": np.zeros((1, 4))},
        t1: {"FB1": np.array([[0.1, 0.05, 0.0, 0.0], [0.3, 0.2, 0.1, 0.0]]), "FB2": np.zeros((2, 4))},
    }
    results_bundle["delayed_demand_track"] = {
        t0: {"FB1": {active: np.vstack([zeros, [[5.0, 4.0, 3.0, 0.0]]])}, "FB2": {silent: zeros}},
        t1: {"FB1": {active: np.vstack([zeros, [[4.0, 3.0, 0.0, 0.0], [7.0, 6.0, 5.0, 0.0]]])},
             "FB2": {silent: np.vstack([zeros, np.zeros((2, 4))])}},
    }
    written = pl.export_analysis_report(results_bundle, tmp_path)
    assert "stock_pipeline_FB1" in written and "stock_pipeline_FB2" in written
    assert "demand_pipeline_FB1_cooling" in written
    assert (tmp_path / "diagnostics" / "demand_pipeline_FB1_cooling.png").exists()
    assert "demand_pipeline_FB2_health" not in written  # an effect that never queued anything is skipped


def test_collect_results_for_plotting_carries_the_demand_pipeline():
    machine = _StubMachine()
    machine.delayed_demand_track = {datetime(2026, 1, 1): {"FB1": {("a", "FB1"): np.zeros((1, 20))}}}
    results = pl.collect_results_for_plotting(machine)
    assert results["delayed_demand_track"] is machine.delayed_demand_track
    # A machine without the attribute (older pickles, stubs) falls back to None.
    assert pl.collect_results_for_plotting(_StubMachine())["delayed_demand_track"] is None


def test_instantaneous_flows_scaled_by_channel_amounts_match_decomposition(
        dict_gtot_time_step, dict_gtot_time_step_accu, feedback_associated_flow_ids, feedback_flow_ids,
        flow_to_feedback, g_instant_solo):
    year = 2027
    channel = pl.compute_feedback_channel_amounts(dict_gtot_time_step, feedback_flow_ids, flow_to_feedback, year)
    # FB1's channel = its own flow ("101", weight 1); FB2's = its own ("202") + "101" at weight 0.5
    assert channel["FB1"] == pytest.approx(0.6)
    assert channel["FB2"] == pytest.approx(0.3 + 0.5 * 0.6)
    per_unit, labels = pl.compute_feedback_instantaneous_emission_flows(
        g_instant_solo, feedback_associated_flow_ids, year=year)
    scaled, _ = pl.compute_feedback_instantaneous_emission_flows(
        g_instant_solo, feedback_associated_flow_ids, year=year, channel_amounts=channel)
    expected = per_unit * np.array([channel[label] for label in labels])[None, :]
    np.testing.assert_allclose(scaled, expected)


def test_decomposition_separate_instant_adds_second_panel(dict_gtot_time_step, dict_gtot_time_step_accu):
    fig, ax = pl.plot_emissions_decomposition(dict_gtot_time_step, dict_gtot_time_step_accu, separate_instant=True)
    assert len(fig.axes) == 2
    assert "instantaneous" in fig.axes[1].get_title(loc="left").lower()


def test_decomposition_by_feedback_one_row_each(dict_gtot_time_step, dict_gtot_time_step_accu,
                                                feedback_associated_flow_ids):
    fig, axes = pl.plot_emissions_decomposition_by_feedback(
        dict_gtot_time_step, dict_gtot_time_step_accu, feedback_associated_flow_ids)
    assert axes.shape == (2, 2)
