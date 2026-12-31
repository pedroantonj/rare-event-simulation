"""Run time per path: serial, single thread, 30 measurements after warm-up.

Times cover drawing, payoff, weight and control for N paths. One-off work
(drift optimisation, control pilot) is excluded and reported separately.
"""

import json
import platform
import subprocess
import time

import common as c
import numpy as np
import scipy
from references import MONEY, SIGMAS, TS

from rareevent.problems import METHODS, build

REPEATS = 30
WARMUP = 3
N = 20_000 if c.QUICK else 100_000
N_GRID = 5_000 if c.QUICK else 20_000


def efficiency_specs():
    cells = {"european": [100, 140, 180, 200, 220, 250],
             "asian": [100, 120, 140, 160], "barrier": [100, 130],
             "strangle": [180]}
    return [c.spec(p, m, k) for p, ks in cells.items() for k in ks
            for m in METHODS[p]]


def grid_specs():
    return [c.spec(p, m, 100 * money, sigma, T)
            for p in ("european", "asian") for sigma in SIGMAS for T in TS
            for money in MONEY for m in METHODS[p]]


def measure(s, n):
    p = c.problem(s)

    def run():
        raw, control, _ = p.draw(n, np.random.default_rng(1))
        p.final(raw, control)

    for _ in range(WARMUP):
        run()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    q1, med, q3 = np.percentile(times, [25, 50, 75]) / n
    return dict(config=c.name(s), n=n, repeats=REPEATS,
                median_s_per_path=med, q1=q1, q3=q3)


def setup_times():
    rows = []
    for product, method in [("european", "is"), ("asian", "is"),
                            ("barrier", "two-slope")]:
        times = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            build(product, method, strike=130)
            times.append(time.perf_counter() - start)
        q1, med, q3 = np.percentile(times, [25, 50, 75])
        rows.append(dict(product=product, median_setup_s=med, q1=q1, q3=q3))
    return rows


def sysctl(key):
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def environment():
    return dict(
        cpu=sysctl("machdep.cpu.brand_string") or platform.processor(),
        logical_cores=sysctl("hw.ncpu"),
        performance_cores=sysctl("hw.perflevel0.physicalcpu"),
        ram_bytes=sysctl("hw.memsize"), system=platform.platform(),
        python=platform.python_version(), numpy=np.__version__,
        scipy=scipy.__version__,
        threading="one process, BLAS threads = 1 (environment variables)",
        warmup_runs=WARMUP, repeats=REPEATS)


def main():
    c.RESULTS.mkdir(parents=True, exist_ok=True)
    c.write_csv("timing/efficiency.csv",
                [measure(s, N) for s in efficiency_specs()])
    c.write_csv("timing/grid.csv",
                [measure(s, N_GRID) for s in grid_specs()])
    c.write_csv("timing/setup.csv", setup_times())
    (c.RESULTS / "timing" / "environment.json").write_text(
        json.dumps(environment(), indent=2) + "\n")


if __name__ == "__main__":
    with c.timer("timing"):
        main()
