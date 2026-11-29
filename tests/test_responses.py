# -*- coding: utf-8 -*-
"""Unit tests for :mod:`FeedbackMachine.responses`.

These tests use only numpy/scipy and require no Brightway project, so they run
anywhere. They cover the full response/modulation utility surface used to prepare
the inputs of the feedback machine.
"""

import numpy as np
import pytest

from FeedbackMachine import responses as rmf


# ---------------------------------------------------------------------------
# create_curve
# ---------------------------------------------------------------------------

def test_create_curve_interpolates_known_points():
    xs = [0, 1, 2, 3, 4]
    ys = [0, 1, 4, 9, 16]  # y = x**2
    curve = rmf.create_curve(xs, ys, smoothing=0)
    for x, y in zip(xs, ys):
        assert curve(x) == pytest.approx(y, abs=1e-6)


def test_make_derivative_returns_callable():
    curve = rmf.create_curve([0, 1, 2, 3], [0, 2, 4, 6])  # slope 2
    deriv = rmf.make_derivative(curve)
    assert deriv(1.5) == pytest.approx(2.0, abs=1e-6)


# ---------------------------------------------------------------------------
# ExactModel + partial derivatives
# ---------------------------------------------------------------------------

def test_exact_model_value_and_numerical_partial():
    def f(x):
        return 1 + 2 * x["a"] / 1000 + 5 * x["b"] / 1000

    model = rmf.ExactModel(f)
    x = {"a": 6.0, "b": 6.0}

    assert model(x) == pytest.approx(f(x))
    # ∂/∂a = 2/1000, ∂/∂b = 5/1000
    assert model.partial(x, "a") == pytest.approx(2 / 1000, rel=1e-4)
    assert model.partial(x, "b") == pytest.approx(5 / 1000, rel=1e-4)


def test_exact_model_validate_passes_for_smooth_function():
    def f(x):
        return 1 + 3 * x["a"] / 100 + 4 * x["b"] / 100

    model = rmf.ExactModel(f)
    # Should not raise.
    model.validate({"a": 2.0, "b": 3.0}, ["a", "b"])


def test_check_partial_consistency_raises_on_wrong_partial():
    def f(x):
        return x["a"] ** 2

    class Broken:
        def __call__(self, x):
            return f(x)

        def partial(self, x, key):
            return 0.0  # deliberately wrong (true value is 2*a)

    with pytest.raises(AssertionError):
        rmf.check_partial_consistency(Broken(), {"a": 5.0}, ["a"])


# ---------------------------------------------------------------------------
# NDRBFModel
# ---------------------------------------------------------------------------

def test_ndrbf_interpolates_its_own_nodes():
    samples = [
        {"a": 0.0, "b": 0.0},
        {"a": 1.0, "b": 0.0},
        {"a": 0.0, "b": 1.0},
        {"a": 1.0, "b": 1.0},
    ]
    outputs = [1.0, 0.95, 0.97, 0.90]

    model = rmf.build_nd_rbf_from_samples(samples, outputs, epsilon=1.0)

    for s, y in zip(samples, outputs):
        assert model(s) == pytest.approx(y, abs=1e-6)


def test_ndrbf_partial_matches_finite_difference():
    samples = [
        {"a": 0.0, "b": 0.0},
        {"a": 1.0, "b": 0.0},
        {"a": 0.0, "b": 1.0},
        {"a": 1.0, "b": 1.0},
    ]
    outputs = [1.0, 0.95, 0.97, 0.90]

    model = rmf.build_nd_rbf_from_samples(samples, outputs, epsilon=1.0)
    # Analytical vs numerical partial at an interior point.
    x = {"a": 0.5, "b": 0.5}
    rmf.check_partial_consistency(model, x, ["a", "b"], atol=1e-4, rtol=1e-2, eps=1e-6)


# ---------------------------------------------------------------------------
# ModelRegistry
# ---------------------------------------------------------------------------

def test_model_registry_register_call_and_partial():
    def f(x):
        return 1 + 5 * x["b"] / 1000

    registry = rmf.ModelRegistry()
    registry.register("resp", rmf.ExactModel(f), validate_at={"a": 6, "b": 6}, keys=["a", "b"])

    x = {"a": 6.0, "b": 6.0}
    assert registry("resp", x) == pytest.approx(f(x))
    assert registry.partial("resp", x, "b") == pytest.approx(5 / 1000, rel=1e-4)


def test_model_registry_validation_raises_for_non_validatable_model():
    registry = rmf.ModelRegistry()

    class NoValidate:
        def __call__(self, x):
            return 1.0

    with pytest.raises(TypeError):
        registry.register("bad", NoValidate(), validate_at={"a": 1}, keys=["a"])


# ---------------------------------------------------------------------------
# PatternLookup
# ---------------------------------------------------------------------------

def test_lookup_constant_pattern_ignores_drivers():
    pattern = [1, 0.4, 0.3, 0.3, 0.1]
    lookup = rmf.PatternLookup([pattern])

    assert lookup.query({"FB1": 5.1, "FB2": 2.2}) == pattern
    assert lookup.query({"FB1": 2.0, "FB2": 4.0}) == pattern


def test_lookup_nearest_neighbour_matches_notebook_example():
    driver_names = ["FB1", "FB2"]
    driver_points = [
        [1, 1],
        [1, 2],
        [1, 3],
        [1, 5],
        [2, 1],
        [3, 1],
    ]
    patterns = [
        [1, 0.5, 0.2, 0.6, 0.2],
        [1, 0.4, 0.3, 0.3, 0.1],
        [1, 0.7, 0.4],
        [1, 0.2, 0.1],
        [1, 0.6, 0.3],
        [1, 0.8, 0.4],
    ]

    lookup = rmf.PatternLookup(
        patterns, param_points=driver_points, param_names=driver_names
    )

    # Notebook case: {"FB1": 2.3, "FB2": 1} -> nearest is [2, 1] -> [1, 0.6, 0.3]
    assert lookup.query({"FB1": 2.3, "FB2": 1}) == [1, 0.6, 0.3]


def test_lookup_requires_param_names_with_points():
    with pytest.raises(ValueError):
        rmf.PatternLookup([[1], [2]], param_points=[[0], [1]])
