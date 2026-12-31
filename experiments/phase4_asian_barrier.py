"""Phase 4: Asian control variate, down-and-in barrier, strangle."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rareevent import strangle
from rareevent.asian import (apply_control, asian_and_control,
                             control_coefficient)
from rareevent.barrier import (down_and_in_adaptive_samples,
                               down_and_in_drift, down_and_in_samples)
from rareevent.closed_form import (call_price, down_and_in_call_price,
                                   put_price)
from rareevent.drift import large_deviations_drift
from rareevent.estimators import relative_std, summarise, wilson_interval
from rareevent.models import BlackScholes
from rareevent.variational import asian_ld_drift

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261231
MODEL = BlackScholes()
STEPS = 50
N = 100_000
N_PILOT = 10_000
N_COV = 10_000
REPS = 1_000
ASIAN_STRIKES = [100, 110, 120, 130, 140, 150, 160]
BARRIER = 80.0
BARRIER_STRIKES = [100, 110, 120, 130, 140]
BIAS_STEPS = [12, 25, 50, 100, 200]
N_BIAS = 1_000_000
K_PUT, K_CALL = 55.0, 180.0


def rng(*key):
    return np.random.default_rng([SEED, 4, *key])


def evaluate(sampler, exact, key):
    """One estimate with N samples, then a coverage study."""
    x = sampler(N, rng(*key, 0))
    est = summarise(x)
    rho, lo, hi = relative_std(x)
    gen = rng(*key, 1)
    covered = sum(summarise(sampler(N_COV, gen)).covers(exact)
                  for _ in range(REPS))
    cov_lo, cov_hi = wilson_interval(covered, REPS)
    return dict(exact=exact, estimate=est.mean, ci_low=est.ci_low,
                ci_high=est.ci_high, rho=rho, rho_ci_low=lo, rho_ci_high=hi,
                coverage=covered / REPS, cov_ci_low=cov_lo, cov_ci_high=cov_hi)


def save(name, rows):
    with open(ROOT / "results" / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(name)
    for r in rows:
        print(" ".join(f"{k}={v:.4g}" if not isinstance(v, str) else v
                       for k, v in r.items()), flush=True)


def asian():
    rows = []
    for i, k in enumerate(ASIAN_STRIKES):
        theta = asian_ld_drift(MODEL, k, STEPS)[0]
        x, c = asian_and_control(MODEL, k, theta, 4_000_000, rng(0, i))
        beta = control_coefficient(x, c)
        ref = summarise(apply_control(MODEL, k, STEPS, x, c, beta))
        for j, (name, drift, use_cv) in enumerate([
                ("plain", 0 * theta, False), ("cv", 0 * theta, True),
                ("is", theta, False), ("is+cv", theta, True)]):
            # beta comes from an independent pilot, so no bias
            px, pc = asian_and_control(MODEL, k, drift, N_PILOT, rng(1, i, j))
            beta = control_coefficient(px, pc) if use_cv else 0.0

            def sampler(n, gen, drift=drift, beta=beta):
                x, c = asian_and_control(MODEL, k, drift, n, gen)
                return apply_control(MODEL, k, STEPS, x, c, beta)

            corr = (np.corrcoef(px, pc)[0, 1]
                    if px.std() > 0 and pc.std() > 0 else np.nan)
            rows.append(dict(strike=k, method=name, beta=beta,
                             pilot_corr=corr,
                             **evaluate(sampler, ref.mean, (2, i, j)),
                             ref_std_error=ref.std_error))
    save("phase4_asian.csv", rows)
    return rows


def barrier():
    rows = []
    for i, k in enumerate(BARRIER_STRIKES):
        exact = down_and_in_call_price(MODEL, k, BARRIER)
        theta, tau = down_and_in_drift(MODEL, k, BARRIER, STEPS)
        constant = np.full(STEPS, large_deviations_drift(MODEL, k)
                           / np.sqrt(STEPS))
        for j, (name, drift) in enumerate([
                ("plain", 0 * theta), ("constant", constant),
                ("two-slope", theta)]):
            def sampler(n, gen, drift=drift):
                return down_and_in_samples(MODEL, k, BARRIER, drift, n, gen)

            rows.append(dict(strike=k, method=name, tau=tau,
                             **evaluate(sampler, exact, (3, i, j))))

        # added after the two-slope drift turned out to have poor coverage
        def adaptive(n, gen):
            return down_and_in_adaptive_samples(MODEL, k, BARRIER, STEPS, n,
                                                gen)

        rows.append(dict(strike=k, method="adaptive", tau=tau,
                         **evaluate(adaptive, exact, (3, i, 3))))
    save("phase4_barrier.csv", rows)
    return rows


def diagnose():
    """Which hitting times carry the second moment of the two-slope drift?"""
    rows = []
    for i, k in enumerate([110, 140]):
        theta, tau = down_and_in_drift(MODEL, k, BARRIER, STEPS)
        gen = rng(6, i)
        first = np.zeros(4)
        total = total_sq = 0.0
        for _ in range(40):
            state = gen.bit_generator.state
            y = gen.standard_normal((N, STEPS))   # same draws as the sampler
            gen.bit_generator.state = state
            x = down_and_in_samples(MODEL, k, BARRIER, theta, N, gen)
            below = MODEL.paths(y + theta) <= BARRIER
            time = (below.argmax(axis=1) + 1) * MODEL.T / STEPS
            group = np.select([~below.any(axis=1), time < tau - 0.1,
                               time <= tau + 0.1], [3, 0, 1], 2)
            first += np.bincount(group, weights=x**2, minlength=4)
            total += x.sum()
            total_sq += (x**2).sum()
        n = 40 * N
        price = total / n
        share = first / total_sq
        rows.append(dict(
            strike=k, tau=tau, paths=n,
            rho=np.sqrt(total_sq / n - price**2) / price,
            share_early=share[0], share_near_tau=share[1],
            share_late=share[2], share_not_seen=share[3]))
    save("phase4_barrier_diagnosis.csv", rows)


def bias():
    k = 110
    exact = down_and_in_call_price(MODEL, k, BARRIER)
    rows = []
    for i, m in enumerate(BIAS_STEPS):
        theta = down_and_in_drift(MODEL, k, BARRIER, m)[0]
        est = summarise(down_and_in_samples(
            MODEL, k, BARRIER, theta, N_BIAS, rng(4, i), bridge=False))
        # Broadie-Glasserman-Kou continuity correction (down barrier)
        shifted = BARRIER * np.exp(-0.5826 * MODEL.sigma * np.sqrt(MODEL.T / m))
        rows.append(dict(
            steps=m, continuous=exact, discrete=est.mean, ci_low=est.ci_low,
            ci_high=est.ci_high, bias=est.mean - exact,
            corrected=down_and_in_call_price(MODEL, k, shifted)))
    save("phase4_bias.csv", rows)
    return rows


def two_sided():
    exact = call_price(MODEL, K_CALL) + put_price(MODEL, K_PUT)
    up = large_deviations_drift(MODEL, K_CALL)
    down = strangle.put_drift(MODEL, K_PUT)
    rows = []
    for j, (name, shifts) in enumerate([
            ("plain", [0.0]), ("one drift", [up]),
            ("mixture", [up, down])]):
        def sampler(n, gen, shifts=shifts):
            return strangle.samples(MODEL, K_PUT, K_CALL, shifts, n, gen)

        rows.append(dict(
            method=name, up=up, down=down,
            put_share=put_price(MODEL, K_PUT) / exact,
            rho_exact=strangle.relative_std(MODEL, K_PUT, K_CALL, shifts,
                                            exact),
            **evaluate(sampler, exact, (5, j))))
    save("phase4_strangle.csv", rows)
    return rows


def plot(asian_rows, barrier_rows, bias_rows):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, rows, names, title in [
            (axes[0], asian_rows, ["plain", "cv", "is", "is+cv"],
             "Arithmetic Asian"),
            (axes[1], barrier_rows, ["plain", "constant", "two-slope", "adaptive"],
             f"Down-and-in call, B = {BARRIER:.0f}")]:
        for name in names:
            sel = [r for r in rows
                   if r["method"] == name and np.isfinite(r["rho"])]
            y = np.array([r["rho"] for r in sel])
            err = np.abs(np.array([[r["rho_ci_low"] for r in sel],
                                   [r["rho_ci_high"] for r in sel]]) - y)
            ax.errorbar([r["strike"] for r in sel], y, yerr=err, fmt="o-",
                        capsize=3, label=name)
        ax.set(xlabel="strike K", ylabel="sd / price (one sample)",
               yscale="log", title=title + " (95% CI)")
        ax.legend()
    m = np.array([r["steps"] for r in bias_rows])
    gap = np.array([-r["bias"] for r in bias_rows])
    half = np.array([(r["ci_high"] - r["ci_low"]) / 2 for r in bias_rows])
    axes[2].errorbar(m, gap, yerr=half, fmt="o-", capsize=3,
                     label="continuous - discrete (95% CI)")
    axes[2].plot(m, gap[0] * np.sqrt(m[0] / m), ":", label="order 1/sqrt(m)")
    axes[2].set(xlabel="monitoring dates m", ylabel="price difference",
                xscale="log", yscale="log",
                title="Discrete monitoring, K = 110")
    axes[2].legend()
    axes[2].set_xticks(m, [f"{v:.0f}" for v in m])
    axes[2].minorticks_off()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase4_asian_barrier.png", dpi=160,
                metadata={"Software": None})


def main():
    a, b, c = asian(), barrier(), bias()
    diagnose()
    two_sided()
    plot(a, b, c)


if __name__ == "__main__":
    main()
