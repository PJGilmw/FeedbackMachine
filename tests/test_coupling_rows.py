# -*- coding: utf-8 -*-
"""Unit tests for the coupling-matrix row helpers in :mod:`FeedbackMachine.machine`."""

import pandas as pd
import pytest

machine = pytest.importorskip("FeedbackMachine.machine")


def _pairs(rows):
    return pd.DataFrame(rows, columns=["year", "flow"])


def test_missing_feedback_flow_gets_a_row():
    out = machine._ensure_feedback_flow_rows(_pairs([(2026, 5), (2026, 9)]), 2026, [7])
    assert list(out["flow"]) == [5, 7, 9]


def test_present_flows_leave_pairs_unchanged():
    pairs = _pairs([(2026, 5), (2026, 9)])
    out = machine._ensure_feedback_flow_rows(pairs, 2026, ["5", 9, 5])
    assert out is pairs


def test_duplicate_missing_flows_added_once():
    out = machine._ensure_feedback_flow_rows(_pairs([(2026, 5)]), 2026, [7, 7])
    assert list(out["flow"]) == [5, 7]


def _swap(R, listflows, flows):
    from scipy.sparse import csr_matrix
    pairs = _pairs([(2026, f) for f in flows])
    return machine._swap_feedback_columns(csr_matrix(R), listflows, pairs).toarray()


def test_swap_puts_each_feedback_column_at_its_flow_row():
    import numpy as np
    R = np.zeros((4, 4))
    R[:, 0] = 1  # feedback A, flow 20 (row 1)
    R[:, 1] = 2  # feedback B, flow 10 (row 0)
    out = _swap(R, [20, 10], [10, 20, 30, 40])
    assert list(out[0]) == [2, 1, 0, 0]


def test_swap_with_feedback_flows_beyond_the_first_columns():
    import numpy as np
    R = np.zeros((5, 5))
    R[:, 0] = 1  # flow 40 (row 3)
    R[:, 1] = 2  # flow 50 (row 4)
    out = _swap(R, [40, 50], [10, 20, 30, 40, 50])
    assert list(out[0]) == [0, 0, 0, 1, 2]


def _associate(R, flows, flow_to_feedback):
    from scipy.sparse import csr_matrix
    pairs = _pairs([(2026, f) for f in flows])
    row_ids = [f"2026_{f}" for f in flows]
    return machine._apply_associated_flow_coupling(
        csr_matrix(R), row_ids, pairs, flow_to_feedback, 2026).toarray()


def test_associated_flow_adds_to_its_own_feedback_response():
    import numpy as np
    # Flow 10 is the own flow of FB_B (column b) and an associated flow of FB_A
    # (own flow 20, column a) with weight 0.5: its column must be b + 0.5 a.
    a = np.array([0.1, 0.2, 0.3])
    b = np.array([0.4, 0.5, 0.6])
    R = np.zeros((3, 3))
    R[:, 0], R[:, 1] = b, a  # rows/columns: flows 10, 20, 30
    f2f = {"10": {("10", 1), ("20", 0.5)}, "20": {("20", 1)}}
    out = _associate(R, [10, 20, 30], f2f)
    np.testing.assert_allclose(out[:, 0], b + 0.5 * a)
    np.testing.assert_allclose(out[:, 1], a)
    np.testing.assert_allclose(out[:, 2], 0)


def test_associated_flow_without_own_feedback_gets_weighted_column():
    import numpy as np
    a = np.array([0.1, 0.2, 0.3])
    R = np.zeros((3, 3))
    R[:, 1] = a
    f2f = {"10": {("20", 0.5)}, "20": {("20", 1)}}
    out = _associate(R, [10, 20, 30], f2f)
    np.testing.assert_allclose(out[:, 0], 0.5 * a)
    np.testing.assert_allclose(out[:, 1], a)
