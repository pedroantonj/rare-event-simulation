"""When does single-drift IS fail on a strangle?

Prediction for a put side that is never sampled: the estimate centres on the
call value C, so coverage of C + P is Phi(z - P/se) - Phi(-z - P/se), where se
is the standard error of the call alone. Valid when the expected number of put
hits N q is much smaller than 1.
"""

import common as c
import numpy as np
from scipy.stats import norm

from rareevent import strangle
from rareevent.closed_form import (call_price, d1_d2, is_call_relative_std,
                                   put_price)
from rareevent.drift import large_deviations_drift
from rareevent.models import BlackScholes

REPS = 200 if c.QUICK else 5_000
SIZES = [1_000, 10_000] if c.QUICK else [1_000, 10_000, 100_000]
K_PUTS = [35, 40, 45, 50, 55, 60, 65, 70, 75, 80]
K_CALLS = [140, 180]
M = BlackScholes()


def one(task):
    k_put, k_call, n = task
    theta = large_deviations_drift(M, k_call)
    C, P = call_price(M, k_call), put_price(M, k_put)
    q = norm.cdf(-d1_d2(M, k_put)[1] - theta)     # P(put side) under the drift
    se = is_call_relative_std(M, k_call, theta) * C / np.sqrt(n)
    predicted = norm.cdf(c.Z95 - P / se) - norm.cdf(-c.Z95 - P / se)
    key = f"Kput={k_put}|Kcall={k_call}|N={n}"
    rng = c.stream("boundary", key)
    covered = put_hits = with_put = 0
    put_part = 0.0
    disc = np.exp(-M.r * M.T)
    for _ in range(REPS):
        z = theta + rng.standard_normal(n)
        w = disc * np.exp(-theta * z + 0.5 * theta**2)
        s = M.terminal(z)
        put = np.maximum(k_put - s, 0.0) * w
        x = np.maximum(s - k_call, 0.0) * w + put
        mean, err = x.mean(), x.std(ddof=1) / np.sqrt(n)
        covered += abs(mean - C - P) <= c.Z95 * err
        hits = np.count_nonzero(put)
        put_hits += hits
        with_put += hits > 0
        put_part += put.mean()
    lo, hi = c.wilson(covered, REPS)
    return dict(
        k_put=k_put, k_call=k_call, N=n, reps=REPS,
        seed_entropy=c.label("boundary", key), theta=theta,
        prob_put_Q=norm.cdf(d1_d2(M, k_put)[1] * -1),
        prob_call_Q=norm.cdf(d1_d2(M, k_call)[1]), prob_put_drift=q,
        expected_put_hits=n * q, put_value=P, call_value=C,
        put_share=P / (C + P), sampled_put_share=put_part / REPS / (C + P),
        fraction_runs_with_put_hit=with_put / REPS,
        share_over_call_se=P / se, predicted_coverage=predicted,
        coverage=covered / REPS, coverage_low=lo, coverage_high=hi,
        drift_gap=theta - strangle.put_drift(M, k_put))


def main():
    tasks = [(p, k, n) for p in K_PUTS for k in K_CALLS for n in SIZES]
    c.write_csv("robustness/strangle_boundary.csv", c.parallel(one, tasks))


if __name__ == "__main__":
    with c.timer("boundary"):
        main()
