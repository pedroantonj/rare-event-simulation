"""Heston model: full-truncation Euler, semi-analytic price and drifts.

    dS = r S dt + sqrt(v) S (rho dW1 + sqrt(1 - rho^2) dW2)
    dv = kappa (theta - v) dt + xi sqrt(v) dW1
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize
from scipy.special import ndtr


@dataclass(frozen=True)
class Heston:
    s0: float = 100.0
    r: float = 0.05
    v0: float = 0.04
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.5
    rho: float = -0.7
    T: float = 1.0

    def conditional(self, z1):
        """Law of S_T given the variance noise z1 of shape (n, m).

        ln S_T is N(ln F - V/2, V). Returns (F, V, weights), where
        weights[:, i] = sqrt(v_i^+ dt) multiply the price noise.
        Full-truncation Euler scheme for v.
        """
        n, m = z1.shape
        dt = self.T / m
        v = np.full(n, self.v0)
        weights = np.empty((n, m))
        integrated = np.zeros(n)
        for i in range(m):
            positive = np.maximum(v, 0.0)
            weights[:, i] = np.sqrt(positive * dt)
            integrated += positive * dt
            v = (v + self.kappa * (self.theta - positive) * dt
                 + self.xi * weights[:, i] * z1[:, i])
        forward = self.s0 * np.exp(
            self.r * self.T + self.rho * np.sum(weights * z1, axis=1)
            - 0.5 * self.rho**2 * integrated)
        return forward, (1 - self.rho**2) * integrated, weights


def call_price(h, strike):
    """Continuous-time European call by Fourier inversion."""
    def cf(u):
        iu = 1j * u
        b = h.kappa - h.rho * h.xi * iu
        d = np.sqrt(b**2 + h.xi**2 * (iu + u**2))
        g = (b - d) / (b + d)
        e = np.exp(-d * h.T)
        c = (iu * (np.log(h.s0) + h.r * h.T)
             + h.kappa * h.theta / h.xi**2
             * ((b - d) * h.T - 2 * np.log((1 - g * e) / (1 - g))))
        cap_d = (b - d) / h.xi**2 * (1 - e) / (1 - g * e)
        return np.exp(c + cap_d * h.v0)

    forward = h.s0 * np.exp(h.r * h.T)

    def integrand(u):
        phase = np.exp(-1j * u * np.log(strike)) / (1j * u)
        return (phase * (cf(u - 1j) - strike * cf(u))).real

    integral = quad(integrand, 1e-10, 400, limit=1000, epsabs=1e-11)[0]
    return np.exp(-h.r * h.T) * ((forward - strike) / 2 + integral / np.pi)


def conditional_price(h, strike, z1):
    """Discounted call price given the variance noise (Black-Scholes)."""
    forward, var, _ = h.conditional(z1)
    d1 = (np.log(forward / strike) + var / 2) / np.sqrt(var)
    return np.exp(-h.r * h.T) * (forward * ndtr(d1)
                                 - strike * ndtr(d1 - np.sqrt(var)))


def _maximise(objective, m, starts):
    """BFGS from several starts with vectorised finite differences."""
    step = 1e-6
    bumps = np.vstack([np.zeros(m), step * np.eye(m), -step * np.eye(m)])

    def loss(z):
        f = objective(z + bumps)
        return -f[0], -(f[1:m + 1] - f[m + 1:]) / (2 * step)

    runs = [minimize(loss, s, jac=True, method="BFGS",
                     options={"gtol": 1e-6, "maxiter": 500}) for s in starts]
    best = min(runs, key=lambda r: r.fun)
    spread = max(np.abs(r.x - best.x).max() for r in runs)
    return best.x, spread


def _starts(m):
    ones = np.ones(m) / np.sqrt(m)
    noise = np.random.default_rng(0).normal(0, 0.3, m)
    return [0 * ones, 2 * ones, -2 * ones, noise]


def drift_full(h, strike, m):
    """argmax log(S_T - K) - |z1|^2/2 - |z2|^2/2.

    Given z1 the best z2 is u * weights / |weights| with a scalar u.
    Returns (shift1, shift2, spread of the maximisers across starts).
    """
    def solve_u(z1):
        forward, var, _ = h.conditional(z1)
        u, value = np.empty(len(z1)), np.empty(len(z1))
        for k, (f, v) in enumerate(zip(forward, var)):
            sd = np.sqrt(v)
            a = (np.log(strike / f) + v / 2) / sd   # S_T = K at u = a
            u[k] = brentq(lambda x: sd / -np.expm1(-sd * (x - a)) - x,
                          a + 1e-12, max(a, 0.0) + 60.0, xtol=1e-13)
            value[k] = np.log(strike * np.expm1(sd * (u[k] - a))) - u[k]**2 / 2
        return u, value

    def objective(z1):
        return solve_u(z1)[1] - 0.5 * np.sum(z1**2, axis=1)

    z1, spread = _maximise(objective, m, _starts(m))
    w = h.conditional(z1[None])[2][0]
    return z1, solve_u(z1[None])[0][0] * w / np.linalg.norm(w), spread


def drift_conditional(h, strike, m):
    """argmax log(conditional price) - |z1|^2/2."""
    def objective(z1):
        return (np.log(conditional_price(h, strike, z1))
                - 0.5 * np.sum(z1**2, axis=1))

    return _maximise(objective, m, _starts(m))


def samples(h, strike, n, rng, shift1, shift2=None, conditional=False,
            chunk=100_000):
    """Weighted discounted samples. Zero shifts give plain sampling."""
    m = shift1.size
    out = np.empty(n)
    for start in range(0, n, chunk):
        size = min(chunk, n - start)
        y1 = rng.standard_normal((size, m))
        log_w = -y1 @ shift1 - 0.5 * shift1 @ shift1
        if conditional:
            x = conditional_price(h, strike, y1 + shift1)
        else:
            s2 = np.zeros(m) if shift2 is None else shift2
            y2 = rng.standard_normal((size, m))
            log_w = log_w - y2 @ s2 - 0.5 * s2 @ s2
            forward, var, w = h.conditional(y1 + shift1)
            scale = np.sqrt(1 - h.rho**2)
            s_t = forward * np.exp(-var / 2
                                   + scale * np.sum(w * (y2 + s2), axis=1))
            x = np.exp(-h.r * h.T) * np.maximum(s_t - strike, 0.0)
        out[start:start + size] = x * np.exp(log_w)
    return out
