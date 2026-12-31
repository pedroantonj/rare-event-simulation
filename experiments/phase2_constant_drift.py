"""Phase 2: importance sampling with a constant drift (European call)."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rareevent.closed_form import (call_price, call_relative_std,
                                   is_call_relative_std)
from rareevent.drift import large_deviations_drift, variance_optimal_drift
from rareevent.estimators import (is_call, relative_std, summarise,
                                  wilson_interval)
from rareevent.models import BlackScholes

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261231
MODEL = BlackScholes()
STRIKES = [100, 120, 140, 160, 180, 200, 220, 250]
N = 100_000
N_COV = 10_000
REPS = 2_000
K_STUDY = 200
MULTIPLES = [0.0, 0.5, 1.0, 1.5, 2.0]   # of the large-deviations drift


def rng(*key):
    return np.random.default_rng([SEED, 2, *key])


def run(strike, theta, key):
    """One estimate with N paths and a coverage study with N_COV paths."""
    exact = call_price(MODEL, strike)
    x = is_call(MODEL, strike, theta, N, rng(0, *key))
    est = summarise(x)
    rho, lo, hi = relative_std(x)
    gen = rng(1, *key)
    covered = sum(
        summarise(is_call(MODEL, strike, theta, N_COV, gen)).covers(exact)
        for _ in range(REPS))
    cov_lo, cov_hi = wilson_interval(covered, REPS)
    return dict(
        strike=strike, theta=theta, exact=exact, estimate=est.mean,
        ci_low=est.ci_low, ci_high=est.ci_high,
        rho_exact=is_call_relative_std(MODEL, strike, theta), rho_hat=rho,
        rho_ci_low=lo, rho_ci_high=hi, coverage=covered / REPS,
        cov_ci_low=cov_lo, cov_ci_high=cov_hi)


def save(name, rows):
    with open(ROOT / "results" / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(name)
    for r in rows:
        print(" ".join(f"{k}={v:.4g}" for k, v in r.items()))


def main():
    strikes = []
    for i, k in enumerate(STRIKES):
        ld = large_deviations_drift(MODEL, k)
        opt = variance_optimal_drift(MODEL, k)
        row = run(k, ld, (0, i))
        row.update(
            theta_opt=opt,
            rho_opt=is_call_relative_std(MODEL, k, opt),
            rho_plain=call_relative_std(MODEL, k),
            variance_ratio=(call_relative_std(MODEL, k)
                            / row["rho_exact"]) ** 2)
        strikes.append(row)
    save("phase2_strikes.csv", strikes)

    ld = large_deviations_drift(MODEL, K_STUDY)
    drifts = [run(K_STUDY, c * ld, (1, j)) for j, c in enumerate(MULTIPLES)]
    save("phase2_drifts.csv", drifts)
    plot(strikes, drifts)


def plot(strikes, drifts):
    col = lambda rows, name: np.array([r[name] for r in rows], dtype=float)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    k = col(strikes, "strike")
    ax1.semilogy(k, col(strikes, "rho_plain"), ":", label="plain MC (exact)")
    ax1.semilogy(k, col(strikes, "rho_exact"), label="IS, LD drift (exact)")
    ax1.semilogy(k, col(strikes, "rho_opt"), "--",
                 label="IS, variance-optimal drift (exact)")
    y = col(strikes, "rho_hat")
    err = np.abs(np.vstack([col(strikes, "rho_ci_low"),
                            col(strikes, "rho_ci_high")]) - y)
    ax1.errorbar(k, y, yerr=err, fmt="o", capsize=3,
                 label="IS, LD drift (simulated, 95% CI)")
    ax1.set(xlabel="strike K", ylabel="sd / price (one sample)",
            title="Relative error per sample")
    ax1.legend(fontsize=8)

    theta = np.linspace(0, drifts[-1]["theta"], 300)
    ax2.semilogy(theta, is_call_relative_std(MODEL, K_STUDY, theta),
                 label="exact")
    for d in drifts:
        ax2.semilogy(d["theta"], d["rho_exact"], "ko")
        ax2.annotate(f"coverage {d['coverage']:.0%}",
                     (d["theta"], d["rho_exact"]), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=8)
    ax2.set(xlabel="drift theta", ylabel="sd / price (one sample)",
            title=f"Choice of drift, K = {K_STUDY}")
    ax2.margins(x=0.1, y=0.1)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase2_constant_drift.png", dpi=160,
                metadata={"Software": None})


if __name__ == "__main__":
    main()
