"""Arithmetic Asian call with the geometric Asian as control variate."""

import numpy as np

from .closed_form import geometric_asian_call_price
from .payoffs import arithmetic_asian_call, call


def asian_and_control(model, strike, theta, n, rng, chunk=100_000):
    """Weighted arithmetic payoff x and geometric payoff c on the same paths.

    ``theta`` = 0 gives plain sampling.
    """
    x, c = np.empty(n), np.empty(n)
    disc = np.exp(-model.r * model.T)
    for start in range(0, n, chunk):
        y = rng.standard_normal((min(chunk, n - start), theta.size))
        weight = disc * np.exp(-y @ theta - 0.5 * theta @ theta)
        paths = model.paths(y + theta)
        part = slice(start, start + y.shape[0])
        x[part] = arithmetic_asian_call(paths, strike) * weight
        c[part] = call(np.exp(np.log(paths).mean(axis=-1)), strike) * weight
    return x, c


def control_coefficient(x, c):
    """Regression coefficient cov(x, c) / var(c); 0 if c is constant."""
    var = c.var()
    if var == 0.0:
        return 0.0
    return np.mean((x - x.mean()) * (c - c.mean())) / var


def apply_control(model, strike, n_steps, x, c, beta):
    """x - beta (c - E[c]). Unbiased if beta is independent of (x, c)."""
    return x - beta * (c - geometric_asian_call_price(model, strike, n_steps))
