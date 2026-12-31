"""Reliability diagnostics for weighted Monte Carlo samples."""

import numpy as np

MIN_HITS_EXPLORATORY = 100
MIN_HITS_STANDARD = 1000
ESS_THRESHOLD = 1e4


def ess(a):
    """(sum |a|)^2 / sum a^2; scale free, safe against under/overflow."""
    a = np.abs(np.asarray(a, dtype=float))
    top = a.max(initial=0.0)
    if top == 0.0:
        return 0.0
    b = a / top
    return float(b.sum() ** 2 / (b @ b))


def ess_from_log(log_w):
    return ess(np.exp(log_w - np.max(log_w)))


def classify(hits):
    if hits < MIN_HITS_EXPLORATORY:
        return "unreliable"
    return "exploratory" if hits < MIN_HITS_STANDARD else "standard"


def hill(values, fraction=0.10, min_tail=50):
    """Hill tail index of the largest ``fraction`` of the positive values.

    Returns (alpha, standard error); nan if the tail is too small. A finite
    value does NOT show that the tail is a power law.
    """
    x = values[values > 0]
    k = int(fraction * values.size)
    if k < min_tail or x.size <= k:
        return np.nan, np.nan
    top = np.partition(x, x.size - k - 1)[x.size - k - 1:]
    threshold = top.min()
    mean_excess = np.log(top / threshold).sum() / k
    if mean_excess == 0:
        return np.nan, np.nan
    alpha = 1.0 / mean_excess
    return float(alpha), float(alpha / np.sqrt(k))


def pareto_k(values, min_tail=50):
    """Generalised Pareto shape of the upper tail (Zhang-Stephens estimator).

    Tail size min(0.2 n, 3 sqrt(n)), as used in Pareto smoothed importance
    sampling. nan if there are too few positive values.
    """
    x = values[values > 0]
    m = int(min(0.2 * values.size, 3 * np.sqrt(values.size)))
    if m < min_tail or x.size <= m:
        return np.nan
    top = np.sort(np.partition(x, x.size - m - 1)[x.size - m - 1:])
    exc = top[1:] - top[0]
    exc = exc[exc > 0]
    n = exc.size
    if n < min_tail:
        return np.nan
    grid = 30 + int(np.sqrt(n))
    j = np.arange(1, grid + 1)
    b = 1 / exc[-1] + (1 - np.sqrt(grid / (j - 0.5))) / (
        3 * exc[int(n / 4 + 0.5) - 1])
    k = np.log1p(-b[:, None] * exc).mean(axis=1)
    loglik = n * (np.log(-b / k) - k - 1)
    with np.errstate(over="ignore"):      # inf here means weight 0
        weights = 1 / np.exp(loglik - loglik[:, None]).sum(axis=1)
    b_hat = np.sum(b * weights)
    return float(np.log1p(-b_hat * exc).mean())


def summarise_sample(raw, final, log_w, tails=False):
    """Diagnostics of one sample.

    raw: weighted payoffs (before any control), final: the values averaged.
    """
    n = final.size
    mean = float(final.mean())
    var = float(final.var(ddof=1))
    se = float(np.sqrt(var / n))
    hits = int(np.count_nonzero(raw))
    out = dict(
        n=n, estimate=mean, std_error=se, variance=var,
        relative_variance=var / mean**2 if mean != 0 else np.nan,
        hits=hits, hit_rate=hits / n,
        mean_weight=float(np.exp(log_w).mean()), ess_w=ess_from_log(log_w),
        ess_wf=ess(raw))
    if tails:
        w = np.exp(log_w - log_w.max())
        flat = np.ptp(log_w) == 0          # plain sampling: no tail to fit
        for frac in (0.05, 0.10, 0.20):
            a, s = (np.nan, np.nan) if flat else hill(w, frac)
            out[f"hill_w_{int(100 * frac)}"] = a
            out[f"hill_w_{int(100 * frac)}_se"] = s
        out["hill_wf_10"] = hill(np.abs(raw), 0.10)[0]
        out["pareto_k_w"] = np.nan if flat else pareto_k(w)
        out["pareto_k_wf"] = pareto_k(np.abs(raw))
    return out
