"""Validate the reliability diagnostics on healthy and failing estimators.

"Failing" is defined beforehand: the Wilson upper bound of the coverage of the
tested estimator, measured in this study, lies below 0.93.
"""

import time

import common as c
import numpy as np
from runs import reference

from rareevent import diagnostics as dg
from rareevent.probe import Z_THRESHOLD, probe_problem, probe_z

REPS = 40 if c.QUICK else 500
SIZES = [1_000, 10_000] if c.QUICK else [1_000, 10_000, 100_000]
SCALES = [0.5, 1.0, 1.5]
FRACTIONS = [0.1, 1.0]
FAIL_UPPER = 0.93


def cases():
    return ([c.spec("strangle", "one-drift", 180)]
            + [c.spec("european", "is", k) for k in (100, 200, 250)]
            + [c.spec("european", "plain", 200)]
            + [c.spec("asian", "is", k) for k in (100, 140, 160)]
            + [c.spec("barrier", "adaptive", k) for k in (100, 130)]
            + [c.spec("barrier", "two-slope", 130),
               c.spec("barrier", "constant", 140),
               c.spec("two-asset", "one-drift", 180)])


def reference_of(s):
    if s[0] == "asian":
        from references import lookup
        return lookup()[(s[2], s[3], s[4])][0]
    return reference(s)[0]


def probes(s):
    product, k = s[0], s[2]
    return {scale: probe_problem(product, scale, strike=k)
            for scale in SCALES}


def one(task):
    s, n = task
    p = c.problem(s)
    ref = reference_of(s)
    by_scale = probes(s)
    key = f"{c.name(s)}|N={n}"
    rng_base = c.stream("diagnostic-base", key)
    rng_probe = c.stream("diagnostic-probe", key)
    rows = []
    for r in range(REPS):
        start = time.perf_counter()
        raw, control, log_w = p.draw(n, rng_base)
        x = p.final(raw, control)
        base_time = time.perf_counter() - start
        d = dg.summarise_sample(raw, x, log_w, tails=True)
        row = dict(config=c.name(s), N=n, replication=r,
                   estimate=d["estimate"], std_error=d["std_error"],
                   reference=ref,
                   covered=int(abs(d["estimate"] - ref)
                               <= c.Z95 * d["std_error"]),
                   hits=d["hits"], ess_w=d["ess_w"], ess_wf=d["ess_wf"],
                   pareto_k_wf=d["pareto_k_wf"], hill_w_10=d["hill_w_10"])
        for scale in SCALES:
            for frac in FRACTIONS:
                if scale != 1.0 and frac != 1.0:
                    continue
                m = max(int(frac * n), 300)
                start = time.perf_counter()
                q = by_scale[scale].draw(m, rng_probe)[0]
                spent = time.perf_counter() - start
                tag = f"probe_s{scale:g}_f{frac:g}"
                row[tag] = probe_z(d["estimate"], d["std_error"], q)
                row[tag + "_overhead"] = spent / base_time
        rows.append(row)
    return rows


FLAGS = {
    "hits<1000": lambda r: r["hits"] < 1000,
    "ess_wf<1e4": lambda r: r["ess_wf"] < 1e4,
    "ess_w<1e4": lambda r: r["ess_w"] < 1e4,
    "pareto_k_wf>0.7": lambda r: r["pareto_k_wf"] > 0.7,
    "hill_w<2": lambda r: r["hill_w_10"] < 2,
}


def main():
    tasks = sorted([(s, n) for s in cases() for n in SIZES],
                   key=lambda t: -t[1])
    out = c.parallel(one, tasks)
    order = sorted(range(len(tasks)),
                   key=lambda i: (c.name(tasks[i][0]), tasks[i][1]))
    raw = [row for i in order for row in out[i]]
    c.write_csv("robustness/diagnostic_replications.csv.gz", raw)
    probe_tags = [k for k in raw[0]
                  if k.startswith("probe_") and not k.endswith("overhead")]
    rows = []
    for i in order:
        block = out[i]
        cov = sum(r["covered"] for r in block)
        lo, hi = c.wilson(cov, len(block))
        base = dict(config=block[0]["config"], N=block[0]["N"],
                    reps=len(block), coverage=cov / len(block),
                    coverage_low=lo, coverage_high=hi,
                    failing=int(hi < FAIL_UPPER))
        tests = {name: [f(r) for r in block] for name, f in FLAGS.items()}
        for tag in probe_tags:
            tests[tag] = [abs(r[tag]) > Z_THRESHOLD for r in block]
        for test, flags in tests.items():
            k = int(np.sum(flags))
            flo, fhi = c.wilson(k, len(flags))
            over = (np.median([r[test + "_overhead"] for r in block])
                    if test.startswith("probe") else 0.0)
            rows.append(dict(**base, test=test, flag_rate=k / len(flags),
                             rate_low=flo, rate_high=fhi, overhead=over))
    c.write_csv("robustness/diagnostic.csv", rows)


if __name__ == "__main__":
    with c.timer("diagnostic"):
        main()
