"""Down-and-in call: Brownian bridge, discrete monitoring and drifts."""

from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from .drift import large_deviations_drift


def down_and_in_samples(model, strike, barrier, theta, n, rng, bridge=True,
                        chunk=100_000):
    """Weighted discounted samples on a grid of ``theta.size`` dates.

    bridge=True uses the exact conditional probability of hitting the barrier
    between grid points (unbiased for continuous monitoring). bridge=False
    only looks at the grid dates (discretely monitored contract).
    """
    dt = model.T / theta.size
    out = np.empty(n)
    for start in range(0, n, chunk):
        y = rng.standard_normal((min(chunk, n - start), theta.size))
        weight = np.exp(-y @ theta - 0.5 * theta @ theta)
        paths = model.paths(y + theta)
        dist = np.log(paths / barrier)
        if bridge:
            prev = np.hstack([np.full((y.shape[0], 1),
                                      np.log(model.s0 / barrier)),
                              dist[:, :-1]])
            # P(bridge hits the barrier); equals 1 if an endpoint is below it
            p = np.exp(-2 * np.maximum(prev, 0) * np.maximum(dist, 0)
                       / (model.sigma**2 * dt))
            with np.errstate(divide="ignore"):
                hit = -np.expm1(np.log1p(-p).sum(axis=1))
        else:
            hit = (dist.min(axis=1) <= 0).astype(float)
        payoff = np.maximum(paths[:, -1] - strike, 0.0)
        out[start:start + y.shape[0]] = payoff * hit * weight
    return np.exp(-model.r * model.T) * out


def down_and_in_drift(model, strike, barrier, n_steps):
    """Two-slope drift: down to the barrier at tau, then up.

    Maximises log payoff - energy over tau on the grid and the terminal level.
    Heuristic: the payoff is not continuous in the path, so the hypotheses of
    the asymptotic optimality theorem are not checked here.
    Returns (theta, tau).
    """
    dt = model.T / n_steps
    mu = model.r - 0.5 * model.sigma**2
    best = None
    for j in range(1, n_steps):
        tau = j * dt
        rest = model.T - tau
        low = (np.log(barrier / model.s0) - mu * tau) / model.sigma  # x(tau)

        # up = x(T) - x(tau); S_T / K = exp(sigma (up - up_min))
        up_min = (np.log(strike / barrier) - mu * rest) / model.sigma
        up = brentq(lambda u: model.sigma / -np.expm1(
            -model.sigma * (u - up_min)) - u / rest,
            up_min + 1e-12, max(up_min, 0.0) + 50.0)
        s_t = strike * np.exp(model.sigma * (up - up_min))
        value = (np.log(s_t - strike) - low**2 / (2 * tau)
                 - up**2 / (2 * rest))
        if best is None or value > best[0]:
            theta = np.where(np.arange(n_steps) < j, low / tau, up / rest)
            best = (value, theta * np.sqrt(dt), tau)
    return best[1], best[2]


def down_and_in_adaptive_samples(model, strike, barrier, n_steps, n, rng,
                                 chunk=100_000, log_weights=None):
    """Drift that switches once the path has touched the barrier.

    Before that: the downward slope of the two-slope drift. Afterwards: the
    European large-deviations drift from the barrier over the remaining time.

    Whether the barrier was touched inside a step is sampled from the Brownian
    bridge probability, so the drift sees every touch that the payoff counts.
    It depends only on the past, so the likelihood ratio is still exact and the
    estimator unbiased. Looking only at grid values does not work: paths that
    touch between dates keep being pushed away from the strike.
    """
    dt = model.T / n_steps
    down = down_and_in_drift(model, strike, barrier, n_steps)[0][0]
    up = np.zeros(n_steps + 1)      # up[i]: per-step shift if hit at t_i
    for i in range(1, n_steps):
        rest = model.T - i * dt
        after = replace(model, s0=barrier, T=rest)
        up[i] = large_deviations_drift(after, strike) * np.sqrt(dt / rest)
    mu = (model.r - 0.5 * model.sigma**2) * dt
    vol = model.sigma * np.sqrt(dt)

    out = np.empty(n)
    for start in range(0, n, chunk):
        size = min(chunk, n - start)
        y = rng.standard_normal((size, n_steps))
        dist = np.full(size, np.log(model.s0 / barrier))  # log(S / B)
        hit = np.zeros(size, dtype=bool)
        log_weight = np.zeros(size)
        shift = np.full(size, down)
        for i in range(n_steps):
            log_weight -= shift * y[:, i] + 0.5 * shift**2
            new = dist + mu + vol * (y[:, i] + shift)
            p_touch = np.exp(-2 * np.maximum(dist, 0) * np.maximum(new, 0)
                             / (model.sigma**2 * dt))
            touched = rng.random(size) < p_touch    # certain if new <= 0
            dist = new
            first = ~hit & touched
            shift[first] = up[i + 1]      # held fixed until maturity
            hit |= first
        payoff = np.maximum(barrier * np.exp(dist) - strike, 0.0)
        out[start:start + size] = payoff * hit * np.exp(log_weight)
        if log_weights is not None:
            log_weights[start:start + size] = log_weight
    return np.exp(-model.r * model.T) * out
