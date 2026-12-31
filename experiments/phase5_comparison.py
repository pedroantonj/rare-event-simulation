"""Phase 5: variance, relative error, time and efficiency of every method.

Variances are reproducible (fixed seeds). Times depend on the machine, so the
efficiency figures change slightly from run to run.
"""

import csv
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

from rareevent.asian import asian_and_control, control_coefficient
from rareevent.barrier import (down_and_in_adaptive_samples,
                               down_and_in_samples)
from rareevent.closed_form import (call_price, call_relative_std,
                                   down_and_in_call_price,
                                   geometric_asian_call_price)
from rareevent.drift import large_deviations_drift
from rareevent.estimators import summarise
from rareevent.models import BlackScholes
from rareevent.variational import asian_ld_drift

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261231
MODEL = BlackScholes()
STEPS = 50
BARRIER = 80.0
N = 200_000
N_PILOT = 10_000
REPEATS = 9
MIN_HITS = 100      # below this, the sample variance is flagged as unreliable
STRIKES = {"european": [100, 120, 140, 160, 180, 200, 220, 250],
           "asian": [100, 110, 120, 130, 140, 150, 160],
           "barrier": [100, 110, 120, 130, 140]}


def rng(*key):
    return np.random.default_rng([SEED, 5, *key])


# Each factory returns sample(n, gen) -> (payoff samples, control samples),
# together with the exact mean of the control.

def european(k, theta):
    disc = np.exp(-MODEL.r * MODEL.T)

    def sample(n, gen):
        y = gen.standard_normal(n)
        if theta == 0.0:             # plain MC must not pay for a weight
            weight, z = disc, y
        else:
            weight = disc * np.exp(-theta * y - 0.5 * theta**2)
            z = y + theta
        s = MODEL.terminal(z)
        return np.maximum(s - k, 0.0) * weight, s * weight

    return sample, MODEL.s0          # E[e^{-rT} S_T] = s0


def asian(k, theta):
    def sample(n, gen):
        return asian_and_control(MODEL, k, theta, n, gen)

    return sample, geometric_asian_call_price(MODEL, k, STEPS)


def barrier_plain(k):
    """Control: the vanilla call on the same paths."""
    disc = np.exp(-MODEL.r * MODEL.T)

    def sample(n, gen):
        state = gen.bit_generator.state
        x = down_and_in_samples(MODEL, k, BARRIER, np.zeros(STEPS), n, gen)
        after = gen.bit_generator.state
        gen.bit_generator.state = state          # replay the same normals
        paths = MODEL.paths(gen.standard_normal((n, STEPS)))
        gen.bit_generator.state = after
        return x, disc * np.maximum(paths[:, -1] - k, 0.0)

    return sample, call_price(MODEL, k)


def methods(product, k):
    """(name, sample function, control mean, use control)."""
    if product == "european":
        theta = large_deviations_drift(MODEL, k)
        plain, shifted = european(k, 0.0), european(k, theta)
    elif product == "asian":
        theta = asian_ld_drift(MODEL, k, STEPS)[0]
        plain, shifted = asian(k, 0 * theta), asian(k, theta)
    else:
        plain = barrier_plain(k)

        def adaptive(n, gen):
            return down_and_in_adaptive_samples(MODEL, k, BARRIER, STEPS, n,
                                                gen), None

        def bare(n, gen):
            return down_and_in_samples(MODEL, k, BARRIER, np.zeros(STEPS), n,
                                       gen), None

        # No IS + control: the control pays on paths the adaptive drift avoids.
        return [("plain", bare, 0.0, False), ("cv", *plain, True),
                ("is", adaptive, 0.0, False)]
    return [("plain", *plain, False), ("cv", *plain, True),
            ("is", *shifted, False), ("is+cv", *shifted, True)]


def timed(run):
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    times = np.array(times)
    half = student_t.ppf(0.975, REPEATS - 1) * times.std(ddof=1) / np.sqrt(REPEATS)
    return times.mean(), half


def measure(sample, control_mean, use_cv, key):
    beta = 0.0
    if use_cv:
        beta = control_coefficient(*sample(N_PILOT, rng(*key, 0)))

    def run(gen):
        x, c = sample(N, gen)
        return (x, x - beta * (c - control_mean) if use_cv else x)

    raw, x = run(rng(*key, 1))
    seconds, half = timed(lambda: run(rng(*key, 2)))
    est = summarise(x)
    var = x.var(ddof=1)
    m4 = np.mean((x - x.mean())**4)
    var_se = np.sqrt(max(m4 - var**2, 0.0) / N)
    return dict(
        estimate=est.mean, ci_low=est.ci_low, ci_high=est.ci_high,
        hits=int(np.count_nonzero(raw)), beta=beta, variance=var,
        var_ci_low=var - 1.96 * var_se, var_ci_high=var + 1.96 * var_se,
        var_rel_se=var_se / var if var > 0 else np.nan,
        seconds_per_path=seconds / N, seconds_ci_half=half / N,
        time_rel_se=half / 2.306 / seconds)


def main():
    rows = []
    for p, (product, strikes) in enumerate(STRIKES.items()):
        for i, k in enumerate(strikes):
            results = {}
            for j, (name, sample, mean, use_cv) in enumerate(methods(product, k)):
                results[name] = measure(sample, mean, use_cv, (p, i, j))
            base = dict(results["plain"])
            flagged = base["hits"] < MIN_HITS
            exact = np.nan
            if product == "european":   # plain variance is known exactly
                exact = call_price(MODEL, k)
                base["variance"] = (call_relative_std(MODEL, k) * exact)**2
                base["var_rel_se"] = 0.0
                flagged = False
            elif product == "barrier":
                exact = down_and_in_call_price(MODEL, k, BARRIER)
            for name, r in results.items():
                v = base if name == "plain" else r
                gain = (base["variance"] * base["seconds_per_path"]
                        / (v["variance"] * v["seconds_per_path"])
                        if v["variance"] > 0 else np.nan)
                se = np.sqrt(sum(d[key]**2 for d in (base, v)
                                 for key in ("var_rel_se", "time_rel_se")))
                if name == "plain":
                    gain, se = 1.0, 0.0
                rows.append(dict(
                    product=product, strike=k, method=name, exact=exact,
                    **{**r, "variance": v["variance"]},
                    relative_std=np.sqrt(v["variance"]) / (
                        exact if np.isfinite(exact)
                        else results.get("is+cv", r)["estimate"]),
                    efficiency=v["variance"] * v["seconds_per_path"],
                    gain=gain, gain_ci_low=gain * np.exp(-1.96 * se),
                    gain_ci_high=gain * np.exp(1.96 * se),
                    unreliable=int((name == "plain" and flagged)
                                   or (name == "cv"
                                       and (flagged or r["hits"] < MIN_HITS)))))
                del rows[-1]["var_rel_se"], rows[-1]["time_rel_se"]
            print(product, k, {r["method"]: float(f"{r['gain']:.3g}")
                               for r in rows[-len(results):]},
                  "unreliable baseline" if flagged else "", flush=True)

    with open(ROOT / "results" / "phase5.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print("machine:", platform.machine(), platform.python_version())
    plot(rows)


def plot(rows):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    colors = {"cv": "C1", "is": "C2", "is+cv": "C3"}
    titles = {"european": "European call", "asian": "Arithmetic Asian",
              "barrier": "Down-and-in call"}
    for ax, product in zip(axes, STRIKES):
        for name, color in colors.items():
            sel = [r for r in rows
                   if r["product"] == product and r["method"] == name
                   and np.isfinite(r["gain"])]
            if not sel:
                continue
            k = np.array([r["strike"] for r in sel])
            y = np.array([r["gain"] for r in sel])
            err = np.abs(np.array([[r["gain_ci_low"] for r in sel],
                                   [r["gain_ci_high"] for r in sel]]) - y)
            ax.errorbar(k, y, yerr=err, color=color, marker="o", capsize=3,
                        label=name)
            base_bad = {q["strike"] for q in rows if q["product"] == product
                        and q["method"] == "plain" and q["unreliable"]}
            bad = np.array([r["unreliable"] or r["strike"] in base_bad
                            for r in sel], dtype=bool)
            ax.plot(k[bad], y[bad], "o", color="white", markeredgecolor=color,
                    zorder=3)
        ax.axhline(1.0, color="grey", ls=":")
        ax.set(xlabel="strike K", yscale="log", title=titles[product],
               ylabel="efficiency gain over plain MC")
        ax.legend()
    fig.suptitle("Gain = (variance x time) of plain MC / that of the method; "
                 f"hollow: a variance estimated from fewer than {MIN_HITS} "
                 "non-zero payoffs", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "phase5_efficiency.png", dpi=160,
                metadata={"Software": None})


if __name__ == "__main__":
    main()
