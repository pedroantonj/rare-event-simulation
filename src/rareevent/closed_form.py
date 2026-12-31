"""Closed-form quantities used to validate the simulations."""

from dataclasses import replace

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm


def d1_d2(m, strike):
    """Black-Scholes d1 and d2 for model ``m``."""
    s = m.sigma * np.sqrt(m.T)
    d2 = (np.log(m.s0 / strike) + (m.r - 0.5 * m.sigma**2) * m.T) / s
    return d2 + s, d2


def call_price(m, strike):
    """Black-Scholes price of a European call."""
    d1, d2 = d1_d2(m, strike)
    return m.s0 * ndtr(d1) - strike * np.exp(-m.r * m.T) * ndtr(d2)


def call_second_moment(m, strike):
    """E[X^2] for the discounted call payoff X = exp(-rT) (S_T - K)^+."""
    d1, d2 = d1_d2(m, strike)
    s = m.sigma * np.sqrt(m.T)
    disc = np.exp(-m.r * m.T)
    return (
        m.s0**2 * np.exp(m.sigma**2 * m.T) * ndtr(d1 + s)
        - 2.0 * strike * disc * m.s0 * ndtr(d1)
        + (strike * disc) ** 2 * ndtr(d2)
    )


def call_relative_std(m, strike):
    """rho = sd(X) / E[X], the relative error of plain MC with one sample."""
    price = call_price(m, strike)
    return np.sqrt(call_second_moment(m, strike) - price**2) / price


def call_relative_std_asymptotic(m, strike):
    """Leading-order rho ~ sqrt(2a / phi(a)) as K -> infinity, with a = -d2.

    Only defined for a > 0.
    """
    a = -d1_d2(m, strike)[1]
    return np.sqrt(2.0 * a / norm.pdf(a))


def is_call_second_moment(m, strike, theta):
    """E_theta[(X L)^2] for importance sampling with mean shift ``theta``.

    Equals exp(theta^2) E[X(Z - theta)^2], and X(Z - theta) is the same payoff
    with spot s0 exp(-sigma sqrt(T) theta).
    """
    shifted = replace(m, s0=m.s0 * np.exp(-m.sigma * np.sqrt(m.T) * theta))
    return np.exp(theta**2) * call_second_moment(shifted, strike)


def is_call_relative_std(m, strike, theta):
    """sd(X L) / E[X] under the shifted measure."""
    price = call_price(m, strike)
    return np.sqrt(is_call_second_moment(m, strike, theta) - price**2) / price


def put_price(m, strike):
    """Black-Scholes price of a European put."""
    d1, d2 = d1_d2(m, strike)
    return strike * np.exp(-m.r * m.T) * ndtr(-d2) - m.s0 * ndtr(-d1)


def geometric_asian_call_price(m, strike, n_steps):
    """Call on the geometric mean of S at t_i = i T / n_steps (lognormal)."""
    dt = m.T / n_steps
    mean = np.log(m.s0) + (m.r - 0.5 * m.sigma**2) * dt * (n_steps + 1) / 2
    var = (m.sigma**2 * dt * (n_steps + 1) * (2 * n_steps + 1)
           / (6 * n_steps))
    d = (mean - np.log(strike)) / np.sqrt(var)
    return np.exp(-m.r * m.T) * (
        np.exp(mean + var / 2) * ndtr(d + np.sqrt(var)) - strike * ndtr(d))


def down_and_in_call_price(m, strike, barrier):
    """Continuously monitored down-and-in call, for barrier <= min(s0, strike)."""
    if not barrier <= min(m.s0, strike):
        raise ValueError("formula requires barrier <= min(s0, strike)")
    s = m.sigma * np.sqrt(m.T)
    lam = (m.r + 0.5 * m.sigma**2) / m.sigma**2
    y = np.log(barrier**2 / (m.s0 * strike)) / s + lam * s
    ratio = barrier / m.s0
    return (m.s0 * ratio ** (2 * lam) * ndtr(y)
            - strike * np.exp(-m.r * m.T) * ratio ** (2 * lam - 2) * ndtr(y - s))
