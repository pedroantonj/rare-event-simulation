"""Constant drifts for importance sampling of a European call.

``theta`` is the mean of the standard normal Z = W_T / sqrt(T) under the
sampling measure; the Brownian drift is theta / sqrt(T).
"""

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from .closed_form import d1_d2, is_call_second_moment


def large_deviations_drift(m, strike):
    """argmax_z [log payoff(z) - z^2 / 2].

    First-order condition: sigma sqrt(T) S_T(z) / (S_T(z) - K) = z, whose left
    side decreases on z > -d2 while the right side increases: one root.
    """
    s = m.sigma * np.sqrt(m.T)
    a = -d1_d2(m, strike)[1]

    def f(z):
        # S_T(z) / K = exp(s (z - a))
        return s / -np.expm1(-s * (z - a)) - z

    return brentq(f, a + 1e-12, max(a, 0.0) + 50.0, xtol=1e-12)


def variance_optimal_drift(m, strike):
    """Minimiser of the exact second moment (strictly convex in theta)."""
    start = large_deviations_drift(m, strike)
    res = minimize_scalar(
        lambda t: np.log(is_call_second_moment(m, strike, t)),
        bounds=(0.0, start + 2.0), method="bounded", options={"xatol": 1e-9})
    return res.x
