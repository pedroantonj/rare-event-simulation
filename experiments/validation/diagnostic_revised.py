"""Revised diagnostic (support test), designed after seeing diagnostic.py.

To limit the effect of that hindsight it is evaluated on fresh seeds, on the
original ("development") cases and on held-out cases that played no part.
"""

import common as c
import numpy as np
from diagnostic import FAIL_UPPER, REPS, SIZES, cases, reference_of

from rareevent.probe import support_test


def holdout():
    return ([c.spec("strangle", "one-drift", k, k_put=kp)
             for kp, k in [(50, 180), (60, 180), (65, 140), (45, 160)]]
            + [c.spec("european", "is", k) for k in (130, 170, 230)]
            + [c.spec("asian", "is", k) for k in (120, 150)]
            + [c.spec("barrier", "adaptive", k) for k in (110, 120)])


def one(task):
    group, s, n = task
    p = c.problem(s)
    ref = p.exact if np.isfinite(p.exact) else reference_of(s)
    theta = p.drift
    shifts = np.array([theta, -theta, 0 * theta])
    tested = theta[None]
    key = f"{c.name(s)}|N={n}"
    rng_base = c.stream("revised-base", key)
    rng_probe = c.stream("revised-probe", key)
    covered = flags = 0
    shares = []
    for _ in range(REPS):
        raw, control, _ = p.draw(n, rng_base)
        x = p.final(raw, control)
        est, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
        covered += abs(est - ref) <= c.Z95 * se
        if est > 0:
            share, _, flag = support_test(p, tested, n, est, se, n,
                                          rng_probe, shifts)
        else:
            share, flag = np.nan, True          # nothing observed: flag
        shares.append(share)
        flags += flag
    lo, hi = c.wilson(covered, REPS)
    flo, fhi = c.wilson(flags, REPS)
    return dict(set=group, config=c.name(s), N=n, reps=REPS,
                coverage=covered / REPS, coverage_high=hi,
                failing=int(hi < FAIL_UPPER), flag_rate=flags / REPS,
                rate_low=flo, rate_high=fhi,
                median_share=float(np.nanmedian(shares)))


def main():
    tasks = ([("development", s, n) for s in cases() for n in SIZES]
             + [("held-out", s, n) for s in holdout() for n in SIZES])
    tasks.sort(key=lambda t: -t[2])
    rows = c.parallel(one, tasks)
    rows.sort(key=lambda r: (r["set"], r["config"], r["N"]))
    c.write_csv("robustness/diagnostic_revised.csv", rows)


if __name__ == "__main__":
    with c.timer("diagnostic-revised"):
        main()
