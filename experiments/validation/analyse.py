"""Summaries, figures and LaTeX tables, built from saved CSV files only.

Rules fixed before looking at the results:
- efficiency gain = (variance x seconds/path) of plain / that of the method;
- bootstrap: resample the seeds of the method and of plain MC independently
  with replacement (2000 draws), ratio of mean variances, percentile interval;
- "stable from N": relative RMS error over seeds <= 10% at N and all larger N.
"""

from collections import defaultdict

import common as c
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm

FIG = c.ROOT / ("results/quick/figures" if c.QUICK else "figures")
TAB = c.ROOT / ("results/quick/tables" if c.QUICK else "report/tables")
BOOT = 2000
STABLE_RMS = 0.10


def group(rows, *keys):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def col(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def method_of(config):
    return config.split("|")[1]


def short(config):
    p, m, k = config.split("|")[:3]
    return p, m, float(k[2:])


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160, metadata={"Software": None})
    plt.close(fig)


def table(name, header, rows, align):
    TAB.mkdir(parents=True, exist_ok=True)
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(header) + r"\\", r"\midrule"]
    lines += [" & ".join(str(v) for v in r) + r"\\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / name).write_text("\n".join(lines) + "\n")


def num(x, digits=3):
    if not np.isfinite(x):
        return "--"
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    if -3 <= e < 4:
        return f"{float(f'{x:.{digits}g}'):g}"
    m = x / 10**e
    return rf"${m:.{digits - 1}f}\times10^{{{e}}}$"


def pct(x):
    return "--" if not np.isfinite(x) else rf"{100 * x:.1f}\%"


def nanmed(a):
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else np.nan


def iqr(a):
    a = a[np.isfinite(a)]
    return (float(np.percentile(a, 75) - np.percentile(a, 25))
            if a.size else np.nan)


# ---------------------------------------------------------------- sample size
def sample_size():
    rows = c.read_csv("sample_size/replications.csv.gz")
    times = {r["config"]: r["median_s_per_path"]
             for r in c.read_csv("timing/efficiency.csv")}
    cells = group(rows, "config", "N")
    rng = c.stream("analysis", "bootstrap")
    out = []
    for (config, n), block in sorted(cells.items()):
        product, method, k = short(config)
        base_name = config.replace(f"|{method}|", "|plain|")
        base = cells[(base_name, n)]
        v, vb = col(block, "variance"), col(base, "variance")
        ratio = times[base_name] / times[config]
        gain = low = high = np.nan
        if v.mean() > 0 and vb.mean() > 0:
            gain = vb.mean() / v.mean() * ratio
            if method == "plain":
                gain = low = high = 1.0
            else:
                top = vb[rng.integers(vb.size, size=(BOOT, vb.size))].mean(1)
                bottom = v[rng.integers(v.size, size=(BOOT, v.size))].mean(1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    boot = top / bottom * ratio
                low, high = np.nanpercentile(boot, [2.5, 97.5])
        est, ref = col(block, "estimate"), block[0]["reference"]
        covered = int(col(block, "covered").sum())
        lo, hi = c.wilson(covered, len(block))
        entry = dict(
            config=config, product=product, method=method, strike=k, N=int(n),
            seeds=len(block), reference=ref, mean_estimate=est.mean(),
            sd_across_seeds=est.std(ddof=1),
            relative_rms_error=np.sqrt(np.mean((est - ref)**2)) / ref,
            median_relative_variance=nanmed(col(block, "relative_variance")),
            efficiency_gain=gain, gain_low=low, gain_high=high,
            covered=covered, coverage=covered / len(block), coverage_low=lo,
            coverage_high=hi,
            median_ci_width=np.median(2 * c.Z95 * col(block, "std_error")),
            median_hits=np.median(col(block, "hits")),
            median_ess_w=np.median(col(block, "ess_w")),
            median_ess_wf=np.median(col(block, "ess_wf")),
            median_mean_weight=np.median(col(block, "mean_weight")))
        for key in ("hill_w_5", "hill_w_10", "hill_w_20", "hill_wf_10",
                    "pareto_k_w", "pareto_k_wf"):
            entry[f"median_{key}"] = nanmed(col(block, key))
            entry[f"iqr_{key}"] = iqr(col(block, key))
        out.append(entry)
    c.write_csv("sample_size/summary.csv", out)

    by_config = group(out, "config")
    stable = []
    for (config,), block in by_config.items():
        first = np.nan
        for r in sorted(block, key=lambda r: -r["N"]):
            if r["relative_rms_error"] > STABLE_RMS:
                break
            first = r["N"]
        largest = max(block, key=lambda r: r["N"])
        stable.append(dict(config=config, stable_from_N=first,
                           coverage_at_largest_N=largest["coverage"],
                           rms_at_largest_N=largest["relative_rms_error"]))
    c.write_csv("sample_size/stabilisation.csv", stable)

    panels = [("European K=200", ["european|{}|K=200|sigma=0.2|T=1"],
               ["plain", "cv", "is"]),
              ("Asian K=160", ["asian|{}|K=160|sigma=0.2|T=1"],
               ["plain", "cv", "is", "is+cv"]),
              ("Strangle 55/180",
               ["strangle|{}|K=180|sigma=0.2|T=1|Kput=55"],
               ["plain", "one-drift", "mixture"]),
              ("Down-and-in K=100",
               ["barrier|{}|K=100|sigma=0.2|T=1"],
               ["plain", "constant", "two-slope", "adaptive"]),
              ("Down-and-in K=130",
               ["barrier|{}|K=130|sigma=0.2|T=1"],
               ["plain", "constant", "two-slope", "adaptive"])]
    specs = [("efficiency_gain", "efficiency gain over plain", "v_efficiency_vs_N.png"),
             ("coverage", "coverage (50 seeds, Wilson)", "v_coverage_vs_N.png"),
             ("median_hits", "non-zero payoffs (median)", "v_hits_vs_N.png"),
             ("median_ess_wf", "payoff ESS (solid), weight ESS (dotted)",
              "v_ess_vs_N.png")]
    for key, label, fname in specs:
        fig, axes = plt.subplots(1, 5, figsize=(19, 3.8))
        for ax, (title, templates, methods) in zip(axes, panels):
            for i, m in enumerate(methods):
                block = sorted(by_config[(templates[0].format(m),)],
                               key=lambda r: r["N"])
                n, y = col(block, "N"), col(block, key)
                if key == "efficiency_gain":
                    err = np.abs(np.vstack([col(block, "gain_low"),
                                            col(block, "gain_high")]) - y)
                    shown = m + " (biased)" if m == "one-drift" else m
                    ax.errorbar(n, y, yerr=err, marker="o", capsize=3,
                                label=shown)
                elif key == "coverage":
                    err = np.abs(np.vstack([col(block, "coverage_low"),
                                            col(block, "coverage_high")]) - y)
                    ax.errorbar(n * 1.06**(i - 1.5), y, yerr=err, marker="o",
                                capsize=3, label=m)
                else:
                    line, = ax.plot(n, np.where(y > 0, y, np.nan), "o-", label=m)
                    if key == "median_ess_wf":
                        ax.plot(n, col(block, "median_ess_w"), ":",
                                color=line.get_color())
            ax.set(xscale="log", xlabel="N", title=title)
            if key == "coverage":
                ax.set_ylim(-0.03, 1.03)
                ax.axhline(0.95, color="grey", ls=":")
            else:
                ax.set_yscale("log")
            ax.legend(fontsize=7)
        axes[0].set_ylabel(label)
        save(fig, fname)

    fig, axes = plt.subplots(1, 5, figsize=(19, 3.8))
    for ax, (title, templates, methods) in zip(axes, panels):
        for i, m in enumerate(methods):
            block = cells_for(cells, templates[0].format(m))
            for n, reps in block:
                ratio = col(reps, "estimate") / reps[0]["reference"]
                ax.plot(np.full(ratio.size, n * 1.25**(i - 1.5)), ratio, ".",
                        color=f"C{i}", ms=3, label=m if n == block[0][0] else None)
        ax.axhline(1, color="grey", ls=":")
        ax.set(xscale="log", xlabel="N", title=title, ylim=(-0.1, 3))
        ax.legend(fontsize=7)
    axes[0].set_ylabel("estimate / reference, one point per seed")
    save(fig, "v_stability.png")

    table("stability.tex",
          ["Configuration", "stable from $N$", "RMS error at $10^6$"],
          [[rf"{p} {m} $K={k:g}$", num(r["stable_from_N"], 1),
            pct(r["rms_at_largest_N"])]
           for r in stable for p, m, k in [short(r["config"])]], "lrr")


def cells_for(cells, config):
    return sorted((int(n), v) for (cfg, n), v in cells.items() if cfg == config)


# ------------------------------------------------------------------ coverage
def coverage():
    rows = c.read_csv("coverage/replications.csv.gz")
    out = []
    for (config,), block in group(rows, "config").items():
        product, method, k = short(config)
        est, se = col(block, "estimate"), col(block, "std_error")
        ref, ref_se = block[0]["reference"], block[0]["reference_se"]
        covered = int(col(block, "covered").sum())
        lo, hi = c.wilson(covered, len(block))
        shifted = [np.mean(np.abs(est - (ref + s * 2 * ref_se))
                           <= c.Z95 * se) for s in (-1, 1)]
        out.append(dict(
            config=config, product=product, method=method, strike=k,
            reps=len(block), N=int(block[0]["N"]), covered=covered,
            coverage=covered / len(block), wilson_low=lo, wilson_high=hi,
            nominal=0.95,
            verdict=("consistent with 95%" if lo <= 0.95 <= hi
                     else "95% excluded"),
            reference=ref, reference_se=ref_se,
            coverage_ref_minus_2se=shifted[0],
            coverage_ref_plus_2se=shifted[1],
            median_hits=np.median(col(block, "hits")),
            median_ess_w=np.median(col(block, "ess_w")),
            median_ess_wf=np.median(col(block, "ess_wf"))))
    c.write_csv("coverage/summary.csv", out)
    table("coverage.tex",
          ["Product", "$K$", "method", "coverage", "Wilson 95\\%",
           "95\\% inside"],
          [[r["product"], f"{r['strike']:g}", r["method"], pct(r["coverage"]),
            f"[{100 * r['wilson_low']:.1f}, {100 * r['wilson_high']:.1f}]",
            "yes" if r["verdict"].startswith("consistent") else "no"]
           for r in out], "llllrl")

    # do the ESS and hit thresholds separate good from bad coverage?
    cross = []
    for name, rule in [
            ("hits>=1000", lambda r: r["median_hits"] >= 1000),
            ("payoff ESS>=1e4", lambda r: r["median_ess_wf"] >= 1e4),
            ("weight ESS>=1e4", lambda r: r["median_ess_w"] >= 1e4)]:
        for passes in (True, False):
            sel = [r for r in out if bool(rule(r)) == passes]
            good = sum(r["coverage"] >= 0.93 for r in sel)
            cross.append(dict(rule=name, passes=int(passes),
                              configurations=len(sel), coverage_ge_93=good,
                              coverage_lt_93=len(sel) - good))
    c.write_csv("coverage/threshold_check.csv", cross)
    table("thresholds.tex",
          ["Rule", "passes", "configs", "coverage $\\ge93\\%$", "$<93\\%$"],
          [[r["rule"].replace(">=", r"$\ge$"), "yes" if r["passes"] else "no",
            r["configurations"], r["coverage_ge_93"], r["coverage_lt_93"]]
           for r in cross], "llrrr")


# ---------------------------------------------------------------- efficiency
def efficiency():
    rows = c.read_csv("sample_size/efficiency.csv")
    marks = {"standard": "S", "exploratory": "E", "unreliable": "U",
             "analytic": "A"}
    cov = {r["config"]: r for r in c.read_csv("coverage/summary.csv")}
    body, main_rows = [], []
    shown = {("european", 100), ("european", 200), ("european", 250),
             ("asian", 100), ("asian", 140), ("asian", 160),
             ("barrier", 100), ("barrier", 130), ("strangle", 180)}
    for r in rows:
        refuted = (r["config"] in cov and cov[r["config"]]["wilson_high"] < 0.93)
        r["refuted_by_coverage"] = int(refuted)
        r["headline"] = int(bool(r["headline"]) and not refuted)
        gain = num(r["efficiency_gain"], 2)
        line = [
            r["product"][:4] + ".", f"{r['strike']:g}", r["method"],
            num(r["n"], 1), num(r["hits"], 2), pct(r["hit_rate"]),
            num(r["ess_wf"], 2), num(r["variance"], 2),
            num(r["seconds_per_path"] * r["n"], 2),
            gain if r["headline"] else "(" + gain + ")",
            marks[r["classification"]] + (r"$^\dagger$" if refuted else "")]
        body.append(line)
        if (r["product"], int(r["strike"])) in shown:
            main_rows.append(line)
    c.write_csv("sample_size/efficiency_flagged.csv", rows)
    header = ["Prod.", "$K$", "method", "$N$", "hits", "rate", "ESS$_{wf}$",
              "variance", "time (s)", "gain", "class"]
    table("efficiency.tex", header, body, "llrrrrrrrrl")
    table("efficiency_main.tex", header, main_rows, "llrrrrrrrrl")


# ---------------------------------------------------------------- robustness
def robustness():
    rows = c.read_csv("robustness/summary.csv")
    sigmas = sorted({r["sigma"] for r in rows})
    ts = sorted({r["T"] for r in rows})
    money = sorted({r["moneyness"] for r in rows})
    methods = ["plain", "cv", "is", "is+cv"]
    for r in rows:        # added after IS + control showed 0% coverage
        r["counted_by_hits"] = r["gain_reliable"]
        r["gain_reliable"] = int(bool(r["gain_reliable"])
                                 and r["coverage_high"] >= 0.93)
    c.write_csv("robustness/summary_flagged.csv", rows)
    cell = {(r["product"], r["method"], r["sigma"], r["T"], r["moneyness"]): r
            for r in rows}
    ylabels = [f"s={s:g}, T={t:g}" for s in sigmas for t in ts]

    def grid(product, method, key):
        return np.array([[cell[(product, method, s, t, m)][key]
                          for m in money] for s in sigmas for t in ts])

    for product in ("european", "asian"):
        for key, fname, title in [
                ("gain", "gain", "efficiency gain (x: not reliable; < 1000 hits "
                 "or coverage below 93%)"),
                ("coverage", "coverage", "coverage of nominal 95% interval"),
                ("median_hits", "class", "hits: unreliable < 100 <= "
                 "exploratory < 1000 <= standard")]:
            shown = methods[1:] if key == "gain" else methods
            fig, axes = plt.subplots(1, len(shown), sharey=True,
                                     figsize=(3.9 * len(shown), 4.4))
            for ax, method in zip(axes, shown):
                a = grid(product, method, key).astype(float)
                if key == "gain":
                    im = ax.imshow(np.log10(a), cmap="RdBu_r",
                                   norm=TwoSlopeNorm(0, -2, 8), aspect="auto")
                elif key == "coverage":
                    im = ax.imshow(a, cmap="viridis", vmin=0, vmax=1,
                                   aspect="auto")
                else:
                    cls = (a >= 100).astype(int) + (a >= 1000)
                    im = ax.imshow(cls, cmap="cividis", vmin=0, vmax=2,
                                   aspect="auto")
                ok = (grid(product, method, "gain_reliable")
                      if key == "gain" else None)
                for i in range(a.shape[0]):
                    for j in range(a.shape[1]):
                        if key == "gain":
                            text = (f"{a[i, j]:.1g}"
                                    if np.isfinite(a[i, j]) else "--")
                            if not ok[i, j]:
                                text += " x"
                        elif key == "coverage":
                            text = f"{100 * a[i, j]:.0f}"
                        else:
                            text = "UES"[cls[i, j]]
                        ax.text(j, i, text, ha="center", va="center",
                                fontsize=6, color="black"
                                if key == "gain" else "white",
                                bbox=None if key == "gain" else
                                dict(fc="black", alpha=0.25, lw=0, pad=0.5))
                ax.set_xticks(range(len(money)), [f"{m:g}" for m in money])
                ax.set_yticks(range(len(ylabels)), ylabels, fontsize=7)
                ax.set(title=method, xlabel="K / S0")
            fig.colorbar(im, ax=axes, shrink=0.85,
                         label="log10 gain" if key == "gain" else None)
            fig.suptitle(f"{product}: {title}", fontsize=10)
            FIG.mkdir(parents=True, exist_ok=True)
            fig.savefig(FIG / f"v_heat_{fname}_{product}.png", dpi=160,
                        bbox_inches="tight", metadata={"Software": None})
            plt.close(fig)

    overview = []
    for product in ("european", "asian"):
        for method in methods:
            sel = [r for r in rows
                   if r["product"] == product and r["method"] == method]
            good = [r for r in sel if r["gain_reliable"]]
            g = col(good, "gain") if good else np.array([np.nan])
            overview.append(dict(
                product=product, method=method, cells=len(sel),
                cells_reliable=len(good), median_gain=np.median(g),
                min_gain=g.min(), max_gain=g.max(),
                cells_95_in_wilson=sum(
                    r["coverage_low"] <= 0.95 <= r["coverage_high"]
                    for r in sel),
                cells_coverage_below_93=sum(r["coverage"] < 0.93 for r in sel)))
    c.write_csv("robustness/overview.csv", overview)
    table("robustness.tex",
          ["Product", "method", "cells with reliable gain", "median gain",
           "min", "max", "coverage $<93\\%$"],
          [[r["product"], r["method"], f"{r['cells_reliable']}/{r['cells']}",
            num(r["median_gain"], 2), num(r["min_gain"], 2),
            num(r["max_gain"], 2), f"{r['cells_coverage_below_93']}/{r['cells']}"]
           for r in overview], "llrrrrr")


def boundary():
    rows = c.read_csv("robustness/strangle_boundary.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    markers = {1000: "o", 10000: "s", 100000: "^"}
    for n, block in group(rows, "N").items():
        n = int(n[0])
        ax1.scatter(col(block, "predicted_coverage"), col(block, "coverage"),
                    marker=markers[n], label=f"N = {n:,}", alpha=0.8)
        ax2.scatter(col(block, "expected_put_hits"), col(block, "coverage"),
                    marker=markers[n], label=f"N = {n:,}", alpha=0.8)
    ax1.plot([0, 1], [0, 1], color="grey", ls=":")
    ax1.set(xlabel="predicted coverage (put side never sampled)",
            ylabel="observed coverage", title="One-drift IS on strangles")
    ax2.set(xscale="log", xlabel="expected put-side hits N q",
            ylabel="observed coverage", title="Coverage and hits of the "
            "missing side")
    ax1.legend()
    save(fig, "v_boundary.png")
    error = np.abs(col(rows, "coverage") - col(rows, "predicted_coverage"))
    out = []
    for name, sel in [("N q < 0.1", col(rows, "expected_put_hits") < 0.1),
                      ("0.1 <= N q < 3", (col(rows, "expected_put_hits") >= 0.1)
                       & (col(rows, "expected_put_hits") < 3)),
                      ("N q >= 3", col(rows, "expected_put_hits") >= 3)]:
        out.append(dict(regime=name, cells=int(sel.sum()),
                        mean_abs_error=error[sel].mean() if sel.any() else np.nan,
                        max_abs_error=error[sel].max() if sel.any() else np.nan))
    c.write_csv("robustness/boundary_fit.csv", out)


def heston():
    rows = c.read_csv("robustness/heston_bias.csv")
    orders = c.read_csv("robustness/heston_order.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    body = []
    for i, k in enumerate(sorted({r["strike"] for r in rows})):
        sel = [r for r in rows
               if r["strike"] == k and r["method"] == "conditional+is"]
        m, y = col(sel, "steps"), col(sel, "relative_bias")
        err = np.abs(np.vstack([col(sel, "bias_low"), col(sel, "bias_high")]) - y)
        ax1.errorbar(m, y, yerr=err, marker="o", capsize=3, color=f"C{i}",
                     label=f"K = {k:g}")
        ax1.plot(m, y[0] * m[0] / m, ":", color=f"C{i}")
        cov = [r for r in sel if np.isfinite(r["coverage_fourier"])]
        for key, style in [("fourier", "o-"), ("euler", "s--")]:
            ax2.plot(col(cov, "steps"), col(cov, f"coverage_{key}"), style,
                     color=f"C{i}", label=f"K = {k:g}, vs {key}")
    ax1.set(xscale="log", yscale="log", xlabel="Euler steps",
            ylabel="relative bias", title="Bias (dotted: order 1)")
    ax2.axhline(0.95, color="grey", ls=":")
    ax2.set(xscale="log", xlabel="Euler steps", ylabel="coverage, N = 10,000",
            title="Conditional + IS", ylim=(-0.03, 1.03))
    for ax in (ax1, ax2):
        ax.set_xticks([50, 100, 200, 400], ["50", "100", "200", "400"])
        ax.minorticks_off()
        ax.legend(fontsize=8)
    save(fig, "v_heston_bias.png")
    for r in rows:
        body.append([f"{r['strike']:g}", int(r["steps"]), r["method"],
                     num(r["estimate"], 4), pct(r["relative_bias"]),
                     num(r["std_error"], 2), num(r["variance"], 2),
                     num(r["median_s_per_path"] * 1e6, 2),
                     pct(r["coverage_fourier"]), pct(r["coverage_euler"])])
    table("heston.tex",
          ["$K$", "steps", "method", "price", "bias", "SE", "variance",
           r"$\mu$s/path", "cov. Fourier", "cov. Euler"], body, "rrlrrrrrrr")
    table("heston_order.tex", ["$K$", "fitted order", "95\\% interval"],
          [[f"{r['strike']:g}", f"{r['order']:.2f}",
            f"[{r['low']:.2f}, {r['high']:.2f}]"] for r in orders], "rrr")


def diagnostic():
    rows = c.read_csv("robustness/diagnostic.csv")
    tests = ["probe_s1_f1", "probe_s1_f0.1", "probe_s0.5_f1",
             "probe_s1.5_f1", "hits<1000", "ess_wf<1e4", "ess_w<1e4",
             "pareto_k_wf>0.7", "hill_w<2"]
    names = ["probe", "probe, 10% size", "probe, 0.5 drift",
             "probe, 1.5 drift", "hits < 1000", "payoff ESS < 1e4",
             "weight ESS < 1e4", "Pareto k > 0.7", "Hill (weights) < 2"]
    out = []
    for n in sorted({r["N"] for r in rows}):
        for t, label in zip(tests, names):
            sel = [r for r in rows if r["N"] == n and r["test"] == t]
            if not sel:
                continue
            bad = [r for r in sel if r["failing"]]
            good = [r for r in sel if not r["failing"]]
            two = [r for r in sel if r["config"].startswith("strangle")]
            out.append(dict(
                N=int(n), test=label, failing_cases=len(bad),
                healthy_cases=len(good),
                detection_rate=np.mean(col(bad, "flag_rate")) if bad else np.nan,
                worst_detection=min(col(bad, "flag_rate")) if bad else np.nan,
                false_alarm_rate=(np.mean(col(good, "flag_rate"))
                                  if good else np.nan),
                worst_false_alarm=(max(col(good, "flag_rate"))
                                   if good else np.nan),
                strangle_detection=two[0]["flag_rate"],
                median_overhead=np.median(col(sel, "overhead"))))
    c.write_csv("robustness/diagnostic_overview.csv", out)
    largest = max(r["N"] for r in out)
    table("diagnostic.tex",
          ["$N$", "diagnostic", "strangle", "detection (mean/worst)",
           "false alarm (mean/worst)"],
          [[num(r["N"], 1), r["test"].replace("<", "$<$").replace(">", "$>$")
            .replace("%", r"\%"), pct(r["strangle_detection"]),
            f"{pct(r['detection_rate'])} / {pct(r['worst_detection'])}",
            f"{pct(r['false_alarm_rate'])} / {pct(r['worst_false_alarm'])}"]
           for r in out if r["N"] == largest or r["test"] == "probe"], "rlrrr")

    probe = [r for r in rows if r["test"] == "probe_s1_f1"]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    configs = sorted({r["config"] for r in probe})
    sizes = sorted({r["N"] for r in probe})
    for j, n in enumerate(sizes):
        sel = {r["config"]: r for r in probe if r["N"] == n}
        x = np.arange(len(configs)) + (j - 1) * 0.27
        ax.bar(x, [sel[k]["flag_rate"] for k in configs], 0.26,
               label=f"N = {n:,.0f}")
        for xi, k in zip(x, configs):
            if sel[k]["failing"]:
                ax.text(xi, sel[k]["flag_rate"] + 0.02, "F", ha="center",
                        fontsize=8)
    ax.set_xticks(range(len(configs)),
                  ["{}\n{}\nK={:g}".format(*short(k)) for k in configs],
                  fontsize=7)
    ax.set(ylabel="rate of flags", title="Probe test (F = estimator failing "
           "at that N, by measured coverage)", ylim=(0, 1.12))
    ax.legend()
    save(fig, "v_diagnostic.png")


def revised():
    rows = c.read_csv("robustness/diagnostic_revised.csv")
    out = []
    for name in ("development", "held-out"):
        for n in sorted({r["N"] for r in rows}):
            sel = [r for r in rows if r["set"] == name and r["N"] == n]
            bad = [r for r in sel if r["failing"]]
            good = [r for r in sel if not r["failing"]]
            missing = [r for r in bad if r["config"].startswith("strangle")]
            other = [r for r in bad if not r["config"].startswith("strangle")]
            mean = lambda a: np.mean(col(a, "flag_rate")) if a else np.nan
            out.append(dict(
                set=name, N=int(n), failing_strangles=len(missing),
                detection_strangles=mean(missing),
                other_failing=len(other), detection_other=mean(other),
                healthy=len(good), false_alarm=mean(good),
                worst_false_alarm=(max(col(good, "flag_rate"))
                                   if good else np.nan)))
    c.write_csv("robustness/diagnostic_revised_overview.csv", out)
    table("diagnostic_revised.tex",
          ["cases", "$N$", "failing strangles: detected",
           "other failing: detected", "healthy: false alarms"],
          [[r["set"], num(r["N"], 1),
            f"{pct(r['detection_strangles'])} ({r['failing_strangles']})",
            f"{pct(r['detection_other'])} ({r['other_failing']})",
            f"{pct(r['false_alarm'])} ({r['healthy']})"] for r in out],
          "lrrrr")


def tails():
    rows = [r for r in c.read_csv("sample_size/summary.csv")
            if r["N"] == 1_000_000 and r["method"] not in ("plain", "cv")]
    table("tails.tex",
          ["estimator", r"Hill 5\%", r"Hill 10\%", r"Hill 20\%",
           r"IQR (10\%)", "Pareto $k$, $w$", "Pareto $k$, $wf$", "IQR"],
          [[f"{r['product']} {r['method']} {r['strike']:g}"]
           + [("--" if not np.isfinite(r[k]) else f"{r[k]:.2f}") for k in (
               "median_hill_w_5", "median_hill_w_10", "median_hill_w_20",
               "iqr_hill_w_10", "median_pareto_k_w", "median_pareto_k_wf",
               "iqr_pareto_k_wf")] for r in rows], "lrrrrrrr")


def main():
    sample_size()
    revised()
    tails()
    coverage()
    efficiency()
    robustness()
    boundary()
    heston()
    diagnostic()


if __name__ == "__main__":
    main()
