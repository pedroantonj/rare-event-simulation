"""Coverage of the nominal 95% interval, 5000 independent repetitions."""

import common as c
from runs import replicate

REPS = 100 if c.QUICK else 5_000
BLOCK = 100 if c.QUICK else 500
N = 10_000


def configs():
    methods4 = ("plain", "cv", "is", "is+cv")
    return (
        [c.spec("european", m, k) for k in (100, 160, 200, 250)
         for m in methods4]
        + [c.spec("asian", m, k) for k in (100, 140, 160) for m in methods4]
        + [c.spec("barrier", m, k) for k in (100, 130)
           for m in ("plain", "constant", "two-slope", "adaptive")]
        + [c.spec("strangle", m, 180)
           for m in ("plain", "one-drift", "mixture")])


def main():
    tasks = [("coverage", s, N, first, BLOCK, False)
             for s in configs() for first in range(0, REPS, BLOCK)]
    keep = ("config", "N", "replication", "seed", "reference", "reference_se",
            "estimate", "std_error", "hits", "ess_w", "ess_wf", "covered")
    rows = [{k: r[k] for k in keep}
            for block in c.parallel(replicate, tasks) for r in block]
    c.write_csv("coverage/replications.csv.gz", rows)


if __name__ == "__main__":
    with c.timer("coverage"):
        main()
