"""Every estimator behind one interface.

``build(product, method, ...)`` returns a Problem whose ``draw(n, rng)`` gives
(raw, control, log_w): weighted discounted payoffs, weighted control samples
(or None) and log likelihood ratios.
"""

from dataclasses import dataclass

import numpy as np

from . import strangle
from .asian import control_coefficient
from .barrier import (down_and_in_adaptive_samples, down_and_in_drift)
from .closed_form import (call_price, down_and_in_call_price,
                          geometric_asian_call_price, put_price)
from .drift import large_deviations_drift
from .models import BlackScholes
from .variational import asian_ld_drift

METHODS = {"european": ["plain", "cv", "is", "is+cv"],
           "asian": ["plain", "cv", "is", "is+cv"],
           "barrier": ["plain", "constant", "two-slope", "adaptive"],
           "strangle": ["plain", "one-drift", "mixture"],
           "two-asset": ["one-drift"]}
CHUNK = 50_000


@dataclass
class Problem:
    key: str
    chunk_draw: object          # (size, rng) -> raw, control, log_w
    drift: np.ndarray           # reference drift of the method
    exact: float = np.nan       # closed-form price, if any
    control_mean: float = np.nan
    use_control: bool = False
    beta: float = 0.0
    dim: int = 1
    values: object = None       # z -> discounted payoff, unweighted

    def draw(self, n, rng):
        raw, log_w = np.empty(n), np.empty(n)
        control = np.empty(n) if self.use_control else None
        for a in range(0, n, CHUNK):
            b = min(a + CHUNK, n)
            x, c, lw = self.chunk_draw(b - a, rng)
            raw[a:b], log_w[a:b] = x, lw
            if control is not None:
                control[a:b] = c
        return raw, control, log_w

    def fit_control(self, rng, n=10_000):
        """Coefficient from an independent pilot, so no bias."""
        if self.use_control:
            raw, c, _ = self.draw(n, rng)
            self.beta = float(control_coefficient(raw, c))

    def final(self, raw, control):
        if not self.use_control:
            return raw
        return raw - self.beta * (control - self.control_mean)


def _shifted_normals(shifts, size, dim, rng):
    """z from the equal-weight mixture of N(shift_k, I) and log phi/mixture."""
    shifts = np.atleast_2d(shifts)
    z = rng.standard_normal((size, dim))
    if len(shifts) == 1:
        s = shifts[0]
        log_w = -z @ s - 0.5 * s @ s
        return z + s, log_w
    z = z + shifts[rng.integers(len(shifts), size=size)]
    exponents = z @ shifts.T - 0.5 * np.sum(shifts**2, axis=1)
    top = exponents.max(axis=1)
    log_mix = top + np.log(np.exp(exponents - top[:, None]).mean(axis=1))
    return z, -log_mix


def _european(model, k, shifts):
    disc = np.exp(-model.r * model.T)

    def chunk(size, rng):
        z, log_w = _shifted_normals(shifts, size, 1, rng)
        s = model.terminal(z[:, 0])
        w = disc * np.exp(log_w)
        return np.maximum(s - k, 0.0) * w, s * w, log_w

    return chunk, call_price(model, k), model.s0


def _asian(model, k, shifts, dim):
    disc = np.exp(-model.r * model.T)
    dt = model.T / dim
    drift = (model.r - 0.5 * model.sigma**2) * dt
    vol = model.sigma * np.sqrt(dt)

    def chunk(size, rng):
        z, log_w = _shifted_normals(shifts, size, dim, rng)
        logs = np.cumsum(drift + vol * z, axis=1)
        logs += np.log(model.s0)
        geo = np.exp(logs.mean(axis=1))
        np.exp(logs, out=logs)
        w = disc * np.exp(log_w)
        return (np.maximum(logs.mean(axis=1) - k, 0.0) * w,
                np.maximum(geo - k, 0.0) * w, log_w)

    return chunk, np.nan, geometric_asian_call_price(model, k, dim)


def _barrier(model, k, barrier, shifts, dim):
    disc = np.exp(-model.r * model.T)
    dt = model.T / dim

    def chunk(size, rng):
        z, log_w = _shifted_normals(shifts, size, dim, rng)
        paths = model.paths(z)
        dist = np.log(paths / barrier)
        prev = np.empty_like(dist)
        prev[:, 0] = np.log(model.s0 / barrier)
        prev[:, 1:] = dist[:, :-1]
        p = np.exp(-2 * np.maximum(prev, 0) * np.maximum(dist, 0)
                   / (model.sigma**2 * dt))
        with np.errstate(divide="ignore"):
            hit = -np.expm1(np.log1p(-p).sum(axis=1))
        vanilla = np.maximum(paths[:, -1] - k, 0.0) * disc * np.exp(log_w)
        return vanilla * hit, vanilla, log_w

    return chunk, down_and_in_call_price(model, k, barrier), call_price(model, k)


def _adaptive(model, k, barrier, dim):
    def chunk(size, rng):
        log_w = np.empty(size)
        x = down_and_in_adaptive_samples(model, k, barrier, dim, size, rng,
                                         log_weights=log_w)
        return x, None, log_w

    return chunk, down_and_in_call_price(model, k, barrier), np.nan


def _strangle(model, k_put, k_call, shifts):
    disc = np.exp(-model.r * model.T)

    def chunk(size, rng):
        z, log_w = _shifted_normals(shifts, size, 1, rng)
        x = disc * strangle.payoff_z(model, k_put, k_call, z[:, 0])
        return x * np.exp(log_w), None, log_w

    exact = call_price(model, k_call) + put_price(model, k_put)
    return chunk, exact, np.nan


def _two_asset(model, k, shifts):
    """(S1 - K)^+ + (S2 - K)^+ with independent assets."""
    disc = np.exp(-model.r * model.T)

    def chunk(size, rng):
        z, log_w = _shifted_normals(shifts, size, 2, rng)
        x = disc * np.maximum(model.terminal(z) - k, 0.0).sum(axis=1)
        return x * np.exp(log_w), None, log_w

    return chunk, 2 * call_price(model, k), np.nan


def _values(product, model, k, barrier, k_put):
    """Discounted payoff of the normals z (shape (n, dim)), without weights."""
    disc = np.exp(-model.r * model.T)

    def values(z):
        if product == "european":
            return disc * np.maximum(model.terminal(z[:, 0]) - k, 0.0)
        if product == "strangle":
            return disc * strangle.payoff_z(model, k_put, k, z[:, 0])
        if product == "two-asset":
            return disc * np.maximum(model.terminal(z) - k, 0.0).sum(axis=1)
        paths = model.paths(z)
        if product == "asian":
            return disc * np.maximum(paths.mean(axis=1) - k, 0.0)
        dist = np.log(paths / barrier)
        prev = np.empty_like(dist)
        prev[:, 0] = np.log(model.s0 / barrier)
        prev[:, 1:] = dist[:, :-1]
        p = np.exp(-2 * np.maximum(prev, 0) * np.maximum(dist, 0)
                   / (model.sigma**2 * model.T / z.shape[1]))
        with np.errstate(divide="ignore"):
            hit = -np.expm1(np.log1p(-p).sum(axis=1))
        return disc * np.maximum(paths[:, -1] - k, 0.0) * hit

    return values


def build(product, method, strike=100.0, model=None, steps=50, barrier=80.0,
          k_put=55.0, shifts=None):
    """Construct a Problem. ``shifts`` overrides the sampling drift(s)."""
    model = model or BlackScholes()
    use_control = method in ("cv", "is+cv")
    if product == "european":
        dim = 1
        drift = np.array([large_deviations_drift(model, strike)])
    elif product == "asian":
        dim = steps
        drift = asian_ld_drift(model, strike, steps)[0]
    elif product == "barrier":
        dim = steps
        drift = down_and_in_drift(model, strike, barrier, steps)[0]
    elif product == "strangle":
        dim = 1
        drift = np.array([large_deviations_drift(model, strike)])
    else:
        dim = 2
        drift = np.array([large_deviations_drift(model, strike), 0.0])

    if shifts is None:
        if method in ("plain", "cv"):
            shifts = np.zeros(dim)
        elif method == "constant":
            shifts = np.full(dim, large_deviations_drift(model, strike)
                             / np.sqrt(dim))
        elif method == "mixture":
            shifts = np.array([drift,
                               [strangle.put_drift(model, k_put)]])
        else:
            shifts = drift

    if method == "adaptive" and product == "barrier" and np.ndim(shifts) == 1:
        chunk, exact, mean = _adaptive(model, strike, barrier, dim)
    elif product == "european":
        chunk, exact, mean = _european(model, strike, shifts)
    elif product == "asian":
        chunk, exact, mean = _asian(model, strike, shifts, dim)
    elif product == "barrier":
        chunk, exact, mean = _barrier(model, strike, barrier, shifts, dim)
    elif product == "strangle":
        chunk, exact, mean = _strangle(model, k_put, strike, shifts)
    else:
        chunk, exact, mean = _two_asset(model, strike, shifts)
    problem = Problem(f"{product}|{method}|K={strike:g}", chunk, drift, exact,
                   mean, use_control, dim=dim)
    problem.values = _values(product, model, strike, barrier, k_put)
    return problem
