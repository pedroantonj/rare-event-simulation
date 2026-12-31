"""Shared runner: threading, configurations, parallel map and CSV output.

Import this module before numpy, so that BLAS stays single threaded.
QUICK=1 runs a reduced pilot; WORKERS sets the number of processes.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import gzip
import io
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from rareevent.models import BlackScholes
from rareevent.problems import build
from rareevent.seeds import label, stream  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
QUICK = os.environ.get("QUICK") == "1"
WORKERS = int(os.environ.get("WORKERS", os.cpu_count() or 1))
if QUICK:                                   # never overwrite full results
    RESULTS = ROOT / "results" / "quick"
Z95 = 1.959963984540054


def spec(product, method, strike, sigma=0.2, T=1.0, k_put=55.0):
    return (product, method, float(strike), float(sigma), float(T),
            float(k_put))


def name(s):
    product, method, k, sigma, T, k_put = s
    extra = f"|Kput={k_put:g}" if product == "strangle" else ""
    return f"{product}|{method}|K={k:g}|sigma={sigma:g}|T={T:g}{extra}"


@lru_cache(maxsize=None)
def problem(s):
    """Problem with its control coefficient fitted on an independent pilot."""
    product, method, k, sigma, T, k_put = s
    p = build(product, method, strike=k, k_put=k_put,
              model=BlackScholes(sigma=sigma, T=T))
    p.fit_control(stream("pilot", name(s)))
    return p


def sample(s, n, study, replication=0):
    p = problem(s)
    raw, control, log_w = p.draw(n, stream(study, name(s), replication))
    return raw, p.final(raw, control), log_w


def parallel(function, tasks, workers=None):
    """Ordered map; results do not depend on the number of workers."""
    workers = workers or WORKERS
    if workers == 1:
        return [function(t) for t in tasks]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, tasks))


def write_csv(path, rows):
    """Write rows; .gz paths are compressed reproducibly (no timestamp)."""
    path = RESULTS / path
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    w = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.10g}" if isinstance(v, (float, np.floating))
                        else v) for k, v in r.items()})
    data = buffer.getvalue().encode()
    if path.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    path.write_bytes(data)


def read_csv(path, root=None):
    path = (root or RESULTS) / path
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def wilson(successes, n):
    p = successes / n
    z2 = Z95**2
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 / (1 + z2 / n) * np.sqrt(p * (1 - p) / n + z2 / (4 * n**2))
    return max(centre - half, 0.0), min(centre + half, 1.0)


def timer(label):
    class _T:
        def __enter__(self):
            self.t = time.perf_counter()

        def __exit__(self, *a):
            print(f"[{label}] {time.perf_counter() - self.t:.0f} s", flush=True)
    return _T()
