"""Heston: Euler discretisation bias against the Fourier price."""

import time

import common as c
import numpy as np

from rareevent import heston

H = heston.Heston()
STRIKES = [130, 160]
STEPS = [50, 100] if c.QUICK else [50, 100, 200, 400]
COVERAGE_STEPS = [50, 100, 200]
N = 200_000 if c.QUICK else 8_000_000
BLOCK = 200_000
REPS = 100 if c.QUICK else 5_000
N_COV = 10_000


def shifts(k, m, method):
    zero = np.zeros(m)
    if method == "plain":
        return dict(shift1=zero)
    return dict(shift1=heston.drift_conditional(H, k, m)[0], conditional=True)


def price_task(task):
    k, m, method = task
    kwargs = shifts(k, m, method)
    blocks = max(1, (N if method != "plain" else N // 4) // BLOCK)
    n = blocks * BLOCK
    key = f"K={k}|m={m}|{method}"
    means, variances = [], []
    for b in range(blocks):
        x = heston.samples(H, k, BLOCK, c.stream("heston-price", key, b),
                           **kwargs)
        means.append(x.mean())
        variances.append(x.var(ddof=1))
    mean, var = float(np.mean(means)), float(np.mean(variances))
    se = np.sqrt(var / n)
    exact = heston.call_price(H, k)
    return dict(
        strike=k, steps=m, method=method, n=n, fourier_price=exact,
        estimate=mean, std_error=se, variance=var, bias=mean - exact,
        relative_bias=mean / exact - 1,
        bias_low=(mean - c.Z95 * se) / exact - 1,
        bias_high=(mean + c.Z95 * se) / exact - 1,
        seed_entropy=c.label("heston-price", key))


def timing_task(task):
    k, m, method = task
    kwargs = shifts(k, m, method)
    heston.samples(H, k, 20_000, np.random.default_rng(1), **kwargs)
    times = []
    for _ in range(30):
        start = time.perf_counter()
        heston.samples(H, k, 20_000, np.random.default_rng(1), **kwargs)
        times.append(time.perf_counter() - start)
    q1, med, q3 = np.percentile(times, [25, 50, 75]) / 20_000
    return dict(strike=k, steps=m, method=method, median_s_per_path=med,
                q1=q1, q3=q3)


def coverage_task(task):
    k, m, method, euler = task
    kwargs = shifts(k, m, method)
    key = f"K={k}|m={m}|{method}"
    exact = heston.call_price(H, k)
    rng = c.stream("heston-coverage", key)
    rows = []
    for r in range(REPS):
        x = heston.samples(H, k, N_COV, rng, **kwargs)
        mean, se = x.mean(), x.std(ddof=1) / np.sqrt(N_COV)
        rows.append(dict(
            strike=k, steps=m, method=method, replication=r, estimate=mean,
            std_error=se, fourier_price=exact, euler_reference=euler,
            covers_fourier=int(abs(mean - exact) <= c.Z95 * se),
            covers_euler=int(abs(mean - euler) <= c.Z95 * se)))
    return rows


def main():
    methods = ["plain", "conditional+is"]
    cells = [(k, m, meth) for m in STEPS for k in STRIKES for meth in methods]
    prices = c.parallel(price_task, sorted(cells, key=lambda t: -t[1]))
    prices.sort(key=lambda r: (r["strike"], r["steps"], r["method"]))
    times = {(r["strike"], r["steps"], r["method"]): r
             for r in [timing_task(t) for t in cells]}        # serial
    for r in prices:
        t = times[(r["strike"], r["steps"], r["method"])]
        r.update(median_s_per_path=t["median_s_per_path"], time_q1=t["q1"],
                 time_q3=t["q3"],
                 work_variance=r["variance"] * t["median_s_per_path"])
    # reference for the discretised model: independent seeds (other methods)
    euler = {(r["strike"], r["steps"]): (r["estimate"], r["std_error"])
             for r in prices if r["method"] == "conditional+is"}
    tasks = [(k, m, meth, euler[(k, m)][0]) for k, m, meth in cells
             if m in COVERAGE_STEPS or (c.QUICK and m in STEPS)]
    raw = [row for rows in c.parallel(coverage_task, tasks) for row in rows]
    c.write_csv("robustness/heston_coverage_replications.csv.gz", raw)
    for r in prices:
        sel = [x for x in raw if (x["strike"], x["steps"], x["method"])
               == (r["strike"], r["steps"], r["method"])]
        r["euler_reference_se"] = euler[(r["strike"], r["steps"])][1]
        for target in ("fourier", "euler"):
            cov = sum(x[f"covers_{target}"] for x in sel)
            lo, hi = c.wilson(cov, len(sel)) if sel else (np.nan, np.nan)
            r[f"coverage_{target}"] = cov / len(sel) if sel else np.nan
            r[f"coverage_{target}_low"] = lo
            r[f"coverage_{target}_high"] = hi
    c.write_csv("robustness/heston_bias.csv", prices)

    # empirical order: weighted least squares of log|bias| on log m
    rng = c.stream("heston-order", "bootstrap")
    orders = []
    for k in STRIKES:
        sel = [r for r in prices
               if r["strike"] == k and r["method"] == "conditional+is"]
        x = np.log([r["steps"] for r in sel])
        bias = np.array([r["bias"] for r in sel])
        se = np.array([r["std_error"] for r in sel])
        fit = lambda b: -np.polyfit(x, np.log(np.abs(b)), 1,
                                    w=np.abs(b) / se)[0]
        boot = [fit(bias + se * rng.standard_normal(se.size))
                for _ in range(2000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        orders.append(dict(strike=k, order=fit(bias), low=lo, high=hi,
                           steps=" ".join(str(r["steps"]) for r in sel)))
    c.write_csv("robustness/heston_order.csv", orders)


if __name__ == "__main__":
    with c.timer("heston-bias"):
        main()
