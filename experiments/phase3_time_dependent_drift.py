"""Phase 3: time-dependent drift for the arithmetic Asian call."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rareevent.estimators import (is_asian, relative_std, summarise,
                                  wilson_interval)
from rareevent.models import BlackScholes
from rareevent.variational import (asian_ld_drift, best_constant_drift,
                                   geometric_asian_ld_drift, verification_gap)

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261231
MODEL = BlackScholes()
STEPS = 50
STRIKES = [100, 110, 120, 130, 140, 150, 160]
N = 100_000
N_REF = 4_000_000
N_COV = 10_000
REPS = 1_000
K_PLOT = 140


def rng(*key):
    return np.random.default_rng([SEED, 3, *key])


def main():
    rows = []
    for i, k in enumerate(STRIKES):
        theta, n_points = asian_ld_drift(MODEL, k, STEPS)
        gap, n_phi = verification_gap(MODEL, k, theta)
        drifts = {"plain": np.zeros(STEPS),
                  "constant": best_constant_drift(MODEL, k, STEPS),
                  "time": theta}
        ref = summarise(is_asian(MODEL, k, theta, N_REF, rng(0, i)))
        for j, (name, drift) in enumerate(drifts.items()):
            x = is_asian(MODEL, k, drift, N, rng(1, i, j))
            est = summarise(x)
            rho, lo, hi = relative_std(x)
            gen = rng(2, i, j)
            covered = sum(
                summarise(is_asian(MODEL, k, drift, N_COV, gen))
                .covers(ref.mean) for _ in range(REPS))
            cov_lo, cov_hi = wilson_interval(covered, REPS)
            rows.append(dict(
                strike=k, method=name, estimate=est.mean, ci_low=est.ci_low,
                ci_high=est.ci_high, hits=est.hits, rho=rho, rho_ci_low=lo,
                rho_ci_high=hi, coverage=covered / REPS, cov_ci_low=cov_lo,
                cov_ci_high=cov_hi, reference=ref.mean,
                ref_ci_low=ref.ci_low, ref_ci_high=ref.ci_high,
                stationary_points=n_points, phi_points=n_phi,
                verification_gap=gap))
            print(rows[-1]["strike"], name, " ".join(
                f"{a}={b:.4g}" for a, b in rows[-1].items()
                if a not in ("strike", "method")), flush=True)

    with open(ROOT / "results" / "phase3.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    plot(rows)


def plot(rows):
    dt = MODEL.T / STEPS
    t = (np.arange(STEPS) + 0.5) * dt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for drift, label, style in [
            (asian_ld_drift(MODEL, K_PLOT, STEPS)[0], "arithmetic", "-"),
            (geometric_asian_ld_drift(MODEL, K_PLOT, STEPS), "geometric", "--"),
            (best_constant_drift(MODEL, K_PLOT, STEPS), "best constant", ":")]:
        ax1.plot(t, drift / np.sqrt(dt), style, label=label)
    ax1.set(xlabel="time", ylabel="Brownian drift",
            title=f"Candidate drifts, K = {K_PLOT}")
    ax1.legend()

    for name, label in [("plain", "plain MC"), ("constant", "constant drift"),
                        ("time", "time-dependent drift")]:
        sel = [r for r in rows
               if r["method"] == name and np.isfinite(r["rho"])]
        k = [r["strike"] for r in sel]
        y = np.array([r["rho"] for r in sel])
        err = np.abs(np.array([[r["rho_ci_low"] for r in sel],
                               [r["rho_ci_high"] for r in sel]]) - y)
        ax2.errorbar(k, y, yerr=err, fmt="o-", capsize=3, label=label)
    ax2.set(xlabel="strike K", ylabel="sd / price (one sample)", yscale="log",
            title="Arithmetic Asian call (95% CI)")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase3_time_dependent_drift.png", dpi=160,
                metadata={"Software": None})


if __name__ == "__main__":
    main()
