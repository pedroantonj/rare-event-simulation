"""Independent-probe test for regions that the sampling drift misses.

The estimate under test is compared with an independent one drawn from the
equal-weight mixture of N(+drift), N(-drift) and N(0). It cannot detect a
region that the probe does not reach either.
"""

import numpy as np
from scipy.stats import chi2

from .problems import build

Z_THRESHOLD = 3.0
BIAS_LIMIT = 0.50          # in standard errors; see support_test


def probe_problem(product, scale=1.0, **kwargs):
    drift = build(product, "plain" if product != "two-asset" else "one-drift",
                  **kwargs).drift
    shifts = np.array([scale * drift, -scale * drift, 0 * drift])
    return build(product, "plain" if product != "barrier" else "constant",
                 shifts=shifts, **kwargs)


def probe_z(estimate, std_error, probe_raw):
    se = probe_raw.std(ddof=1) / np.sqrt(probe_raw.size)
    total = np.hypot(std_error, se)
    return float((probe_raw.mean() - estimate) / total) if total > 0 else 0.0


def support_test(problem, tested_shifts, n, estimate, std_error, n_probe,
                 rng, shifts):
    """Share of the price lying where the tested sampler practically never goes.

    Probe points are drawn from the equal-weight mixture of N(shift, I). A point
    is "out of reach" of N(theta_k, I) samples if, for every k, its squared
    distance to theta_k exceeds the 1 - 1/n chi-square quantile. Returns
    (share, its standard error, flag). The flag is raised when the share minus
    three standard errors exceeds BIAS_LIMIT relative standard errors of the
    tested estimate: a missing mass of that size already lowers the coverage of
    a 95% interval to 93%. A region within reach but rarely hit is not
    detected.
    """
    z = rng.standard_normal((n_probe, problem.dim))
    z += shifts[rng.integers(len(shifts), size=n_probe)]
    x = problem.values(z)                    # discounted payoff
    exponents = z @ shifts.T - 0.5 * np.sum(shifts**2, axis=1)
    top = exponents.max(axis=1)
    mix = np.exp(top) * np.exp(exponents - top[:, None]).mean(axis=1)
    tested = np.atleast_2d(tested_shifts)
    d2 = np.min([np.sum((z - t)**2, axis=1) for t in tested], axis=0)
    y = np.where(d2 > chi2.isf(1.0 / n, problem.dim), x / mix, 0.0)
    share = y.mean() / estimate
    error = y.std(ddof=1) / np.sqrt(n_probe) / estimate
    flag = share - 3 * error > BIAS_LIMIT * std_error / estimate
    return float(share), float(error), bool(flag)
