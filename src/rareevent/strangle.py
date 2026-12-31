"""European strangle: a payoff with two important regions."""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

from .closed_form import d1_d2


def payoff_z(model, k_put, k_call, z):
    s = model.terminal(z)
    return np.maximum(s - k_call, 0.0) + np.maximum(k_put - s, 0.0)


def put_drift(model, strike):
    """argmax_z [log (K - S_T(z))^+ - z^2 / 2]."""
    s = model.sigma * np.sqrt(model.T)
    a = -d1_d2(model, strike)[1]          # in the money iff z < a
    return brentq(lambda z: s / np.expm1(-s * (z - a)) + z,
                  min(a, 0.0) - 50.0, a - 1e-12, xtol=1e-12)


def samples(model, k_put, k_call, shifts, n, rng):
    """Importance sampling from the equal-weight mixture of N(shift, 1).

    One shift is ordinary (constant drift) importance sampling.
    """
    shifts = np.asarray(shifts, dtype=float)
    z = rng.standard_normal(n) + shifts[rng.integers(shifts.size, size=n)]
    # density of the mixture divided by phi(z)
    ratio = np.mean([np.exp(t * z - 0.5 * t * t) for t in shifts], axis=0)
    disc = np.exp(-model.r * model.T)
    return disc * payoff_z(model, k_put, k_call, z) / ratio


def relative_std(model, k_put, k_call, shifts, price):
    """sd / price for one sample, by numerical integration."""
    def f(z):
        ratio = np.mean([np.exp(t * z - 0.5 * t * t) for t in shifts])
        x = np.exp(-model.r * model.T) * payoff_z(model, k_put, k_call, z)
        return x**2 / ratio * norm.pdf(z)

    edges = [-40.0, -d1_d2(model, k_put)[1], -d1_d2(model, k_call)[1], 40.0]
    second = sum(quad(f, a, b, epsabs=0, limit=300)[0]
                 for a, b in ((edges[0], edges[1]), (edges[2], edges[3])))
    return np.sqrt(second - price**2) / price
