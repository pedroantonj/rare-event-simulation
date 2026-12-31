"""Phase 6: importance sampling under Heston."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rareevent import heston
from rareevent.estimators import relative_std, summarise, wilson_interval

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261231
MODEL = heston.Heston()
STEPS = 50
STRIKES = [100, 115, 130, 145, 160]
N = 100_000
N_REF = 2_000_000
N_COV = 10_000
REPS = 500


def rng(*key):
    return np.random.default_rng([SEED, 6, *key])


def main():
    rows = []
    zero = np.zeros(STEPS)
    for i, k in enumerate(STRIKES):
        s1, s2, spread = heston.drift_full(MODEL, k, STEPS)
        c1, c_spread = heston.drift_conditional(MODEL, k, STEPS)
        # reference price of the discretised model (no closed form for it)
        ref = summarise(heston.samples(MODEL, k, N_REF, rng(0, i), c1,
                                       conditional=True))
        exact = heston.call_price(MODEL, k)
        for j, (name, kwargs, gap) in enumerate([
                ("plain", dict(shift1=zero), 0.0),
                ("is", dict(shift1=s1, shift2=s2), spread),
                ("conditional", dict(shift1=zero, conditional=True), 0.0),
                ("conditional+is", dict(shift1=c1, conditional=True),
                 c_spread)]):
            x = heston.samples(MODEL, k, N, rng(1, i, j), **kwargs)
            est = summarise(x)
            rho, lo, hi = relative_std(x)
            gen = rng(2, i, j)
            covered = sum(
                summarise(heston.samples(MODEL, k, N_COV, gen, **kwargs))
                .covers(ref.mean) for _ in range(REPS))
            cov_lo, cov_hi = wilson_interval(covered, REPS)
            rows.append(dict(
                strike=k, method=name, estimate=est.mean, ci_low=est.ci_low,
                ci_high=est.ci_high, rho=rho, rho_ci_low=lo, rho_ci_high=hi,
                coverage=covered / REPS, cov_ci_low=cov_lo,
                cov_ci_high=cov_hi, euler_reference=ref.mean,
                ref_std_error=ref.std_error, fourier_price=exact,
                optimiser_spread=gap))
            print(k, name, " ".join(f"{a}={b:.4g}" for a, b in rows[-1].items()
                                    if a not in ("strike", "method")),
                  flush=True)

    with open(ROOT / "results" / "phase6.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    plot(rows)
    bias()


def bias():
    """Is the gap to the Fourier price a time-discretisation bias?"""
    rows = []
    for i, k in enumerate([130, 160]):
        exact = heston.call_price(MODEL, k)
        for j, m in enumerate([25, 50, 100, 200]):
            c1 = heston.drift_conditional(MODEL, k, m)[0]
            est = summarise(heston.samples(MODEL, k, 1_000_000,
                                           rng(3, i, j), c1,
                                           conditional=True))
            rows.append(dict(
                strike=k, steps=m, fourier_price=exact, estimate=est.mean,
                ci_low=est.ci_low, ci_high=est.ci_high,
                relative_bias=est.mean / exact - 1))
            print(" ".join(f"{a}={b:.4g}" for a, b in rows[-1].items()),
                  flush=True)
    with open(ROOT / "results" / "phase6_bias.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def plot(rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name in ["plain", "is", "conditional", "conditional+is"]:
        sel = [r for r in rows
               if r["method"] == name and np.isfinite(r["rho"])]
        k = [r["strike"] for r in sel]
        for ax, key, low, high in [
                (ax1, "rho", "rho_ci_low", "rho_ci_high"),
                (ax2, "coverage", "cov_ci_low", "cov_ci_high")]:
            y = np.array([r[key] for r in sel])
            err = np.abs(np.array([[r[low] for r in sel],
                                   [r[high] for r in sel]]) - y)
            ax.errorbar(k, y, yerr=err, fmt="o-", capsize=3, label=name)
    ax1.set(xlabel="strike K", ylabel="sd / price (one sample)", yscale="log",
            title="Heston call (95% CI)")
    ax2.axhline(0.95, color="grey", ls=":")
    ax2.set(xlabel="strike K", ylabel="coverage",
            title=f"Coverage, N = {N_COV:,}, {REPS} reps")
    ax1.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase6_heston.png", dpi=160,
                metadata={"Software": None})


if __name__ == "__main__":
    main()
