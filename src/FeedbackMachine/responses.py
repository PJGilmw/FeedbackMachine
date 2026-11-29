# -*- coding: utf-8 -*-
"""Response and modulation utilities for :mod:`FeedbackMachine`.

This module gathers the helpers used to prepare the inputs of the feedback
propagation:

* curve fitting (:func:`create_curve`),
* differentiable response/modulation models
  (:class:`ExactModel`, :class:`NDRBFModel`) and their registry
  (:class:`ModelRegistry`),
* a nearest-neighbour lookup for driver/demand time-patterns
  (:class:`PatternLookup`).

The models expose a common interface: they are callable ``model(x)`` where ``x``
is a mapping ``{driver_name: value}``, and provide ``model.partial(x, key)`` for
the partial derivative with respect to one driver. This is what lets the feedback
machine isolate the endogenous contribution of a single feedback among several
interacting ones.
"""

import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.spatial import cKDTree


# ============================================================
# 1. Curve creation utilities
# ============================================================

def create_curve(xs, ys, smoothing=0):
    """Return a callable spline ``f(x)`` fitted through the points ``(xs, ys)``.

    Parameters
    ----------
    xs : array-like
        x-coordinates of known points.
    ys : array-like
        y-coordinates of known points.
    smoothing : float
        Smoothing factor (``0`` forces interpolation through the points).

    Returns
    -------
    scipy.interpolate.UnivariateSpline
        A callable spline evaluable at arbitrary ``x``.
    """
    xs = np.asarray(xs)
    ys = np.asarray(ys)
    spline = UnivariateSpline(xs, ys, s=smoothing)
    return spline


# ============================================================
# 2. Numerical differentiation (universal fallback)
# ============================================================

def numerical_partial(f, x, key, eps=1e-6):
    """Central finite-difference partial derivative of ``f`` w.r.t. ``x[key]``."""
    x_p = x.copy()
    x_m = x.copy()
    x_p[key] += eps
    x_m[key] -= eps
    return (f(x_p) - f(x_m)) / (2 * eps)


# ============================================================
# 3. Consistency checking
# ============================================================

def finite_difference_partial(f, x, key, eps=1e-6):
    """Alias of :func:`numerical_partial` used by the consistency check."""
    return numerical_partial(f, x, key, eps)


def check_partial_consistency(
    model,
    x_ref,
    keys,
    atol=1e-6,
    rtol=1e-3,
    eps=1e-6,
):
    """Assert that ``model.partial`` agrees with a finite-difference estimate.

    Raises
    ------
    AssertionError
        If, for any key in ``keys``, the analytical partial and the finite
        difference differ by more than both ``atol`` and ``rtol``.
    """
    for key in keys:
        dp = model.partial(x_ref, key)
        fd = finite_difference_partial(model, x_ref, key, eps)

        abs_err = abs(dp - fd)
        rel_err = abs_err / (abs(fd) + 1e-12)

        if abs_err > atol and rel_err > rtol:
            raise AssertionError(
                f"Inconsistent ∂/∂{key}\n"
                f"model: {dp}\n"
                f"finite diff: {fd}\n"
                f"abs error: {abs_err}\n"
                f"rel error: {rel_err}"
            )


# ============================================================
# 4. Exact / semi-exact model
# ============================================================

class ExactModel:
    """Response model backed by an explicit Python function.

    Supports:

    * explicit curves with analytical derivatives (passed via ``curves``),
    * equation-only models with numerical derivatives (the default fallback).
    """

    def __init__(self, func, curves=None):
        self.func = func
        self.curves = curves or {}

    def __call__(self, x):
        return self.func(x)

    def partial(self, x, key):
        """Partial derivative w.r.t. ``key`` (analytical if a curve is known)."""
        if key in self.curves:
            curve = self.curves[key]
            if hasattr(curve, "derivative"):
                return curve.derivative()(x[key])
        return numerical_partial(self.func, x, key)

    def validate(self, x_ref, keys):
        """Check analytical vs. numerical partials at ``x_ref`` for ``keys``."""
        check_partial_consistency(self, x_ref, keys)


# ============================================================
# 5. ND-RBF surrogate model
# ============================================================

def gaussian_rbf(r, epsilon):
    """Gaussian radial basis function."""
    return np.exp(-(epsilon * r) ** 2)


def gaussian_rbf_derivative(dx, r, epsilon):
    """Derivative of the Gaussian RBF along one coordinate ``dx``."""
    return -2 * epsilon ** 2 * dx * np.exp(-(epsilon * r) ** 2)


class NDRBFModel:
    """N-dimensional Gaussian radial-basis-function interpolant.

    Interpolates a scalar response over an N-dimensional driver space from a set
    of sample points, and provides analytical partial derivatives.
    """

    def __init__(self, X, y, keys, epsilon=1.0):
        self.X = np.asarray(X, float)
        self.y = np.asarray(y, float)
        self.keys = list(keys)
        self.epsilon = epsilon

        diff = self.X[:, None, :] - self.X[None, :, :]
        R = np.linalg.norm(diff, axis=2)
        A = gaussian_rbf(R, epsilon)

        self.coeff = np.linalg.solve(A, self.y)

    def __call__(self, x):
        xv = np.array([x[k] for k in self.keys])
        dx = xv - self.X
        r = np.linalg.norm(dx, axis=1)
        return np.dot(self.coeff, gaussian_rbf(r, self.epsilon))

    def partial(self, x, key):
        """Analytical partial derivative w.r.t. driver ``key``."""
        axis = self.keys.index(key)
        xv = np.array([x[k] for k in self.keys])
        dx = xv - self.X
        r = np.linalg.norm(dx, axis=1)
        dphi = gaussian_rbf_derivative(dx[:, axis], r, self.epsilon)
        return np.dot(self.coeff, dphi)


# ============================================================
# 6. ND-RBF factory from sampled input space
# ============================================================

def build_nd_rbf_from_samples(samples, outputs, epsilon=1.0):
    """Build an :class:`NDRBFModel` from ``samples`` (list of dicts) and outputs.

    Parameters
    ----------
    samples : list of dict
        Each dict maps driver names to values; all dicts must share the same keys.
    outputs : array-like
        The response value at each sample.
    epsilon : float
        Shape parameter of the Gaussian RBF.
    """
    keys = list(samples[0].keys())
    X = np.array([[s[k] for k in keys] for s in samples])
    y = np.asarray(outputs)
    return NDRBFModel(X, y, keys, epsilon)


# ============================================================
# 7. Model registry
# ============================================================

class ModelRegistry:
    """Named collection of response/modulation models.

    Models are looked up by name during propagation. Registering with
    ``validate_at`` checks the analytical partials against finite differences
    before the model is accepted.
    """

    def __init__(self):
        self.models = {}

    def register(self, name, model, validate_at=None, keys=None):
        """Register ``model`` under ``name``, optionally validating its partials."""
        if validate_at is not None:
            if not hasattr(model, "validate"):
                raise TypeError("Model does not support validation")
            model.validate(validate_at, keys)
        self.models[name] = model

    def __call__(self, name, x):
        return self.models[name](x)

    def partial(self, name, x, key):
        return self.models[name].partial(x, key)


def make_derivative(curve):
    """Return the callable derivative ``f'(x)`` of a spline from :func:`create_curve`."""
    return curve.derivative()


# ============================================================
# 8. Time-pattern lookup (driver and demand patterns)
# ============================================================

class PatternLookup:
    """Nearest-neighbour lookup of a time pattern from driver levels.

    Used for both driver patterns (how a driver value evolves over time after
    an emission, e.g. temperature response to a CO2 pulse) and demand
    patterns (how an induced demand evolves over time after an emission).
    Because a pattern can depend on the current level of all drivers, this
    class stores a set of patterns indexed by driver-level sample points and
    returns, for any query, the pattern of the nearest sample (in normalised
    space).

    When a single pattern is provided, it is returned unconditionally (constant
    pattern, independent of driver levels).

    Parameters
    ----------
    lists : list of list
        The candidate patterns (length ``n_samples``).
    param_points : array-like, optional
        Driver-level sample points, shape ``(n_samples, n_params)``.
    param_names : list of str, optional
        Driver names (length ``n_params``); required with ``param_points``.
    """

    def __init__(self, lists, param_points=None, param_names=None):
        self.lists = lists

        if param_points is not None:
            if param_names is None:
                raise ValueError("param_names must be provided with param_points")

            self.param_names = list(param_names)

            self.X_raw = np.asarray(param_points)

            if self.X_raw.shape[1] != len(self.param_names):
                raise ValueError("param_names length must match param_points columns")

            # normalization (store stats for consistent queries)
            self.mean = self.X_raw.mean(axis=0)
            self.std = self.X_raw.std(axis=0)
            self.std[self.std == 0] = 1  # avoid division by zero

            self.X = (self.X_raw - self.mean) / self.std

            self.tree = cKDTree(self.X)

        else:
            self.param_names = None
            self.tree = None

    def _format_query(self, params):
        """Accept a dict of driver levels and convert to an ordered array."""
        if isinstance(params, dict):
            return np.array([params[name] for name in self.param_names])
        else:
            raise ValueError("Query requires drivers names")

    def query(self, params):
        """Return the pattern for the driver levels in ``params`` (dict).

        If only one pattern was provided it is returned as-is; otherwise the
        pattern of the nearest sample point (normalised Euclidean distance) is
        returned.
        """
        if len(self.lists) == 1:
            return self.lists[0]

        if self.tree is None:
            raise ValueError("No parameter space defined")

        q = self._format_query(params)

        # normalize with training stats
        q = (q - self.mean) / self.std
        dist, idx = self.tree.query(q)

        return self.lists[idx]
