"""Time-dependent drifts for Asian calls (discretely monitored).

With m dates, theta[i] is the mean of the i-th standard normal increment and
the Brownian drift on step i is theta[i] / sqrt(dt). Write G(z) = log payoff(z).

Candidate drift (discrete form of the variational problem):
    theta = argmax G(z) - |z|^2 / 2.
Verification (Guasoni-Robertson condition):
    max_z [2 G(z) - |z|^2/2 - theta.z + |theta|^2/2] = 2 G(theta) - |theta|^2.
"""

import numpy as np
from scipy.optimize import brentq, minimize_scalar


def log_payoff(model, strike, z):
    """log(arithmetic average - K), or -inf out of the money."""
    excess = model.paths(z).mean(axis=-1) - strike
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(excess > 0, np.log(np.abs(excess)), -np.inf)


def _shoot(model, strike, y, gain, ref):
    """Solve z + ref = gain * grad G(z) forwards, assuming average - K = y.

    grad G_i = sigma sqrt(dt) sum_{j>=i} S_j / (m y), so it obeys a one-step
    recursion. Returns the path z and the residual average(S) - K - y, which
    vanishes exactly at stationary points. ``y`` may be an array.
    """
    m = ref.size
    dt = model.T / m
    vol = model.sigma * np.sqrt(dt)
    y = np.atleast_1d(np.asarray(y, dtype=float))
    grad = vol * (y + strike) / y
    log_s = np.full(y.shape, np.log(model.s0))
    total = np.zeros(y.shape)
    z = np.empty((y.size, m))
    for i in range(m):
        z[:, i] = gain * grad - ref[i]
        log_s = np.clip(log_s + (model.r - 0.5 * model.sigma**2) * dt
                        + vol * z[:, i], -700.0, 500.0)
        s = np.exp(log_s)
        total += s
        grad = grad - vol * s / (m * y)
    return z, total / m - strike - y


def stationary_points(model, strike, gain, ref, grid=4000):
    """All roots found by scanning y = average - K over a logarithmic grid."""
    ys = strike * np.geomspace(1e-7, 1e3, grid)
    res = _shoot(model, strike, ys, gain, ref)[1]
    points = []
    for i in np.flatnonzero(np.sign(res[:-1]) != np.sign(res[1:])):
        root = brentq(lambda y: _shoot(model, strike, y, gain, ref)[1][0],
                      ys[i], ys[i + 1], xtol=1e-13, rtol=1e-14)
        points.append(_shoot(model, strike, root, gain, ref)[0][0])
    return points


def asian_ld_drift(model, strike, n_steps):
    """Return (theta, number of stationary points found)."""
    points = stationary_points(model, strike, 1.0, np.zeros(n_steps))
    best = max(points, key=lambda z: log_payoff(model, strike, z) - z @ z / 2)
    return best, len(points)


def verification_gap(model, strike, theta):
    """max Phi minus its value at theta; zero means the condition holds.

    Phi(z) = 2 G(z) - |z|^2/2 - theta.z + |theta|^2/2. It tends to -inf at the
    boundary of the domain and at infinity, so its maximum is stationary.
    """
    def phi(z):
        return (2 * log_payoff(model, strike, z) - z @ z / 2
                - theta @ z + theta @ theta / 2)

    points = stationary_points(model, strike, 2.0, theta)
    return float(max(phi(z) for z in points) - phi(theta)), len(points)


def best_constant_drift(model, strike, n_steps):
    """argmax G(z) - |z|^2/2 restricted to z = (c, ..., c)."""
    ones = np.ones(n_steps)

    def loss(c):
        value = log_payoff(model, strike, c * ones) - n_steps * c**2 / 2
        return -float(value) if np.isfinite(value) else 1e10

    scale = 1.0 / np.sqrt(n_steps)
    cs = np.linspace(-2, 15, 3000) * scale
    c0 = cs[np.argmin([loss(c) for c in cs])]
    step = cs[1] - cs[0]
    res = minimize_scalar(loss, bounds=(c0 - step, c0 + step),
                          method="bounded", options={"xatol": 1e-10})
    return res.x * ones


def geometric_asian_ld_drift(model, strike, n_steps):
    """Exact candidate drift for the geometric average: proportional to m-i+1."""
    m = n_steps
    dt = model.T / m
    w = model.sigma * np.sqrt(dt) * np.arange(m, 0, -1) / m
    mean_log = (np.log(model.s0)
                + (model.r - 0.5 * model.sigma**2) * dt * (m + 1) / 2)
    z_min = (np.log(strike) - mean_log) / np.sqrt(w @ w)  # average = K

    # theta = u w/|w| with u = |w| G / (G - K), G = K exp(|w| (u - z_min))
    norm_w = np.sqrt(w @ w)
    u = brentq(lambda u: norm_w / -np.expm1(-norm_w * (u - z_min)) - u,
               z_min + 1e-12, max(z_min, 0.0) + 50.0, xtol=1e-13)
    return u * w / norm_w
