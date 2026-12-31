"""Monte Carlo estimators with confidence intervals."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .payoffs import arithmetic_asian_call, call


@dataclass(frozen=True)
class Estimate:
    """Sample-mean estimate with a normal-approximation confidence interval."""

    mean: float
    std_error: float
    ci_low: float
    ci_high: float
    n: int
    hits: int  # number of non-zero samples

    def covers(self, value):
        return self.ci_low <= value <= self.ci_high


def summarise(x, level=0.95):
    """Estimate E[X] from i.i.d. samples ``x``."""
    x = np.asarray(x, dtype=float)
    mean = x.mean()
    se = x.std(ddof=1) / np.sqrt(x.size)
    z = norm.ppf(0.5 + level / 2)
    return Estimate(mean, se, mean - z * se, mean + z * se, x.size,
                    int(np.count_nonzero(x)))


def relative_std(x, level=0.95):
    """Sample sd(X)/mean(X) with a delta-method confidence interval.

    Returns (nan, nan, nan) if every sample is zero. The interval is itself
    unreliable when only a few samples are non-zero.
    """
    x = np.asarray(x, dtype=float)
    m, s = x.mean(), x.std(ddof=1)
    if m == 0.0:
        return np.nan, np.nan, np.nan
    rho = s / m
    c = x - m
    influence = (c**2 - s**2) / (2 * s * m) - s * c / m**2
    half = norm.ppf(0.5 + level / 2) * influence.std(ddof=1) / np.sqrt(x.size)
    return rho, rho - half, rho + half


def wilson_interval(successes, n, level=0.95):
    """Wilson score interval for a binomial proportion."""
    z = norm.ppf(0.5 + level / 2)
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z / (1 + z**2 / n) * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return centre - half, centre + half


def plain_mc_call(model, strike, n, rng):
    """Discounted payoff samples of a European call under plain Monte Carlo."""
    s_t = model.terminal(rng.standard_normal(n))
    return np.exp(-model.r * model.T) * call(s_t, strike)


def is_call(model, strike, theta, n, rng):
    """Weighted samples X(Z) L(Z) with Z ~ N(theta, 1).

    L(Z) = phi(Z) / phi(Z - theta) = exp(-theta Y - theta^2 / 2), Y = Z - theta.
    """
    y = rng.standard_normal(n)
    weight = np.exp(-theta * y - 0.5 * theta**2)
    s_t = model.terminal(y + theta)
    return np.exp(-model.r * model.T) * call(s_t, strike) * weight


def is_asian(model, strike, theta, n, rng, chunk=100_000):
    """Weighted arithmetic-Asian samples with Z ~ N(theta, I).

    ``theta`` has one entry per monitoring date; zeros give plain Monte Carlo.
    The weight exp(-theta.Y - |theta|^2 / 2), Y = Z - theta, is exact in
    discrete time.
    """
    out = np.empty(n)
    for start in range(0, n, chunk):
        y = rng.standard_normal((min(chunk, n - start), theta.size))
        weight = np.exp(-y @ theta - 0.5 * theta @ theta)
        payoff = arithmetic_asian_call(model.paths(y + theta), strike)
        out[start:start + y.shape[0]] = payoff * weight
    return np.exp(-model.r * model.T) * out
