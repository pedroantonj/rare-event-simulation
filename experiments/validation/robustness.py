"""Parameter grid: sigma x T x K/S0, four methods, European and Asian calls.

Needs results/references.csv and results/timing/grid.csv.
"""

import common as c
import numpy as np
from runs import reference
from timing import grid_specs

from rareevent import diagnostics as dg
from rareevent.closed_form import call_relative_std
from rareevent.models import BlackScholes

REPS = 100 if c.QUICK else 5_000
N = 10_000
N_TAIL = 100_000


def one(task):
    config_id, s = task
    p = c.problem(s)
    ref, ref_se = reference(s)
    reps = np.empty((REPS, 4))                     # estimate, se, hits, ess_wf
    root = c.name(s)
    rng = c.stream("robustness", root)             # one stream per cell
    for r in range(REPS):
        raw, control, _ = p.draw(N, rng)
        x = p.final(raw, control)
        reps[r] = (x.mean(), x.std(ddof=1) / np.sqrt(N),
                   np.count_nonzero(raw), dg.ess(raw))
    est, se, hits, ess_wf = reps.T
    covered = int(np.sum(np.abs(est - ref) <= c.Z95 * se))
    # variance per path, computed relative to the price to avoid underflow
    rel = np.sqrt(np.mean((se / ref)**2) * N)
    raw, control, log_w = c.sample(s, N_TAIL, "robustness-tail")
    d = dg.summarise_sample(raw / ref, p.final(raw, control) / ref, log_w,
                            tails=True)
    product, method, k, sigma, T, _ = s
    basis, rel_std = "sample", rel
    if product == "european" and method == "plain":
        rel_std = call_relative_std(BlackScholes(sigma=sigma, T=T), k)
        basis = "analytic"
    lo, hi = c.wilson(covered, REPS)
    row = dict(
        config_id=config_id, config=root, product=product, method=method,
        sigma=sigma, T=T, moneyness=k / 100, N=N, reps=REPS,
        seed_entropy=c.label("robustness", root), reference=ref,
        reference_se=ref_se, price=float(est.mean()),
        relative_std=float(rel_std), variance=float((rel_std * ref)**2),
        variance_basis=basis, covered=covered, coverage=covered / REPS,
        coverage_low=lo, coverage_high=hi, median_hits=float(np.median(hits)),
        median_ess_wf=float(np.median(ess_wf)),
        classification=dg.classify(np.median(hits)), ess_w=d["ess_w"],
        hill_w_10=d["hill_w_10"], hill_wf_10=d["hill_wf_10"],
        pareto_k_w=d["pareto_k_w"], pareto_k_wf=d["pareto_k_wf"])
    raw_rows = [dict(config_id=config_id, replication=r, estimate=est[r],
                     std_error=se[r], hits=int(hits[r]), ess_wf=ess_wf[r])
                for r in range(REPS)]
    return row, raw_rows


def main():
    out = c.parallel(one, list(enumerate(grid_specs())))
    times = {r["config"]: r["median_s_per_path"]
             for r in c.read_csv("timing/grid.csv")}
    rows = [o[0] for o in out]
    plain = {(r["product"], r["sigma"], r["T"], r["moneyness"]): r
             for r in rows if r["method"] == "plain"}
    for r in rows:
        base = plain[(r["product"], r["sigma"], r["T"], r["moneyness"])]
        t, tb = times[r["config"]], times[base["config"]]
        r["seconds_per_path"] = t
        r["work_variance"] = r["variance"] * t
        ok = base["relative_std"] > 0 and r["relative_std"] > 0
        # ratio of relative variances: safe when prices are ~1e-100
        r["gain"] = ((base["relative_std"] / r["relative_std"])**2 * tb / t
                     if ok else np.nan)
        eligible = (base["variance_basis"] == "analytic"
                    or base["classification"] == "standard")
        r["gain_reliable"] = int(eligible and (
            r["method"] == "plain" or r["classification"] == "standard"))
    c.write_csv("robustness/summary.csv", rows)
    for product in ("european", "asian"):
        ids = {r["config_id"] for r in rows if r["product"] == product}
        c.write_csv(f"robustness/replications_{product}.csv.gz",
                    [x for o in out for x in o[1] if x["config_id"] in ids])


if __name__ == "__main__":
    with c.timer("robustness"):
        main()
