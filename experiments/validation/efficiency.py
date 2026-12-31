"""Efficiency table. Each method gets enough paths for >= 1000 hits if it can.

Needs results/timing/efficiency.csv.
"""

import common as c
import numpy as np
from runs import reference
from timing import efficiency_specs

from rareevent import diagnostics as dg
from rareevent.closed_form import call_relative_std
from rareevent.models import BlackScholes

LADDER = [200_000] if c.QUICK else [1_000_000, 4_000_000, 20_000_000]


def one(s):
    pilot = c.sample(s, 100_000, "efficiency-pilot")[0]
    rate = np.count_nonzero(pilot) / pilot.size
    n = next((m for m in LADDER if rate * m >= 1.2 * dg.MIN_HITS_STANDARD),
             LADDER[-1])
    raw, final, log_w = c.sample(s, n, "efficiency")
    d = dg.summarise_sample(raw, final, log_w, tails=True)
    var = d["variance"]
    m4 = np.mean((final - d["estimate"])**4)
    d["variance_rel_se"] = (np.sqrt(max(m4 - var**2, 0) / n) / var
                            if var > 0 else np.nan)
    basis = "sample"
    product, method, k = s[0], s[1], s[2]
    if product == "european" and method == "plain":
        model = BlackScholes()
        price = c.problem(s).exact
        d["variance"] = (call_relative_std(model, k) * price)**2
        d["variance_rel_se"], basis = 0.0, "analytic"
    return dict(config=c.name(s), product=product, method=method, strike=k,
                reference=reference(s)[0], variance_basis=basis,
                minimum_hits=dg.MIN_HITS_STANDARD,
                classification=("analytic" if basis == "analytic"
                                else dg.classify(d["hits"])), **d)


def main():
    rows = c.parallel(one, efficiency_specs(), workers=min(c.WORKERS, 3))
    times = {r["config"]: r for r in c.read_csv("timing/efficiency.csv")}
    plain = {(r["product"], r["strike"]): r for r in rows
             if r["method"] == "plain"}
    for r in rows:
        base = plain[(r["product"], r["strike"])]
        t, tb = times[r["config"]], times[base["config"]]
        r["seconds_per_path"] = t["median_s_per_path"]
        r["work_variance"] = r["variance"] * t["median_s_per_path"]
        r["variance_reduction"] = base["variance"] / r["variance"]
        r["efficiency_gain"] = (r["variance_reduction"]
                                * tb["median_s_per_path"]
                                / t["median_s_per_path"])

        def rel(row, tm):          # standard errors of log variance, log time
            time_se = ((tm["q3"] - tm["q1"]) / 1.349 * 1.253
                       / np.sqrt(tm["repeats"]) / tm["median_s_per_path"])
            return row["variance_rel_se"]**2 + time_se**2

        se = 0.0 if r is base else np.sqrt(rel(r, t) + rel(base, tb))
        r["gain_low"] = r["efficiency_gain"] * np.exp(-c.Z95 * se)
        r["gain_high"] = r["efficiency_gain"] * np.exp(c.Z95 * se)
        ok = ("standard", "analytic")
        r["headline"] = int(r["classification"] in ok
                            and base["classification"] in ok)
    c.write_csv("sample_size/efficiency.csv", rows)


if __name__ == "__main__":
    with c.timer("efficiency"):
        main()
