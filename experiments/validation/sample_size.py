"""Convergence with N, at least 50 independent seeds per configuration."""

import common as c
from runs import replicate

SEEDS = 5 if c.QUICK else 50
SIZES = [1_000, 10_000] if c.QUICK else [1_000, 10_000, 100_000, 1_000_000]


def configs():
    return (
        [c.spec("european", m, 200) for m in ("plain", "cv", "is")]
        + [c.spec("asian", m, 160) for m in ("plain", "cv", "is", "is+cv")]
        + [c.spec("strangle", m, 180)
           for m in ("plain", "one-drift", "mixture")]
        + [c.spec("barrier", m, k) for k in (100, 130)
           for m in ("plain", "constant", "two-slope", "adaptive")])


def main():
    tasks = [("sample-size", s, n, r, 1, True)
             for s in configs() for n in SIZES for r in range(SEEDS)]
    # large samples first, so the workers stay balanced
    tasks.sort(key=lambda t: -t[2])
    rows = [r for block in c.parallel(replicate, tasks) for r in block]
    rows.sort(key=lambda r: (r["config"], r["N"], r["replication"]))
    c.write_csv("sample_size/replications.csv.gz", rows)


if __name__ == "__main__":
    with c.timer("sample-size"):
        main()
