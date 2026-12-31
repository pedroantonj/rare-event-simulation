"""Phase 1: relative error of plain Monte Carlo as the strike moves away."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rareevent.closed_form import (call_price, call_relative_std,
                                   call_relative_std_asymptotic, d1_d2)
from rareevent.estimators import (plain_mc_call, relative_std, summarise,
                                  wilson_interval)
from rareevent.models import BlackScholes

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261231
MODEL = BlackScholes()
STRIKES = [100, 120, 140, 160, 180, 200, 220, 250]
N = 100_000          # paths per estimate
N_COV = 10_000       # paths per replication in the coverage study
REPS = 2_000


def rng(*key):
    return np.random.default_rng([SEED, *key])


def main():
    rows = []
    for i, k in enumerate(STRIKES):
        exact = call_price(MODEL, k)
        x = plain_mc_call(MODEL, k, N, rng(0, i))
        est = summarise(x)
        rho, rho_lo, rho_hi = relative_std(x)

        gen = rng(1, i)
        covered = empty = 0
        for _ in range(REPS):
            e = summarise(plain_mc_call(MODEL, k, N_COV, gen))
            covered += e.covers(exact)
            empty += e.hits == 0
        cov_lo, cov_hi = wilson_interval(covered, REPS)

        rows.append(dict(
            strike=k, a=-d1_d2(MODEL, k)[1], exact=exact, mc=est.mean,
            ci_low=est.ci_low, ci_high=est.ci_high, hits=est.hits,
            rho_exact=call_relative_std(MODEL, k), rho_hat=rho,
            rho_ci_low=rho_lo, rho_ci_high=rho_hi,
            coverage=covered / REPS, cov_ci_low=cov_lo, cov_ci_high=cov_hi,
            empty_fraction=empty / REPS))

    with open(ROOT / "results" / "phase1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

    plot(rows)
    for r in rows:
        print(" ".join(f"{k}={v:.4g}" for k, v in r.items()))


def plot(rows):
    col = lambda name: np.array([r[name] for r in rows], dtype=float)
    k = col("strike")
    fine = np.linspace(min(STRIKES), max(STRIKES), 300)
    tail = fine[-d1_d2(MODEL, fine)[1] > 1.0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.semilogy(fine, call_relative_std(MODEL, fine) / np.sqrt(N),
                 label="exact")
    ax1.semilogy(tail, call_relative_std_asymptotic(MODEL, tail) / np.sqrt(N),
                 "--", label="leading-order asymptotic")
    y = col("rho_hat") / np.sqrt(N)
    err = np.abs(np.vstack([col("rho_ci_low"), col("rho_ci_high")])
                 / np.sqrt(N) - y)
    ax1.errorbar(k, y, yerr=err, fmt="o", capsize=3,
                 label="simulated (95% CI)")
    ax1.set(xlabel="strike K", ylabel="relative standard error",
            title=f"Plain MC, N = {N:,}")
    ax1.legend()

    c = col("coverage")
    ax2.errorbar(k, c, yerr=[c - col("cov_ci_low"), col("cov_ci_high") - c],
                 fmt="o-", capsize=3, label="observed (95% Wilson CI)")
    ax2.axhline(0.95, color="grey", ls=":", label="nominal 95%")
    ax2.set(xlabel="strike K", ylabel="coverage", ylim=(0, 1.02),
            title=f"Coverage of the CI, N = {N_COV:,}, {REPS:,} reps")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase1_plain_mc.png", dpi=160,
                metadata={"Software": None})


if __name__ == "__main__":
    main()
