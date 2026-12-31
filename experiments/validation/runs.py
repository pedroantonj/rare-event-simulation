"""Replication machinery shared by the sample-size and coverage studies."""

import common as c
import numpy as np

from rareevent import diagnostics as dg
from rareevent.seeds import label


def reference(s):
    """(price, standard error of the reference)."""
    p = c.problem(s)
    if np.isfinite(p.exact):
        return p.exact, 0.0
    from references import lookup
    return lookup()[(s[2], s[3], s[4])]


def replicate(task):
    """One replication block: task = (study, spec, n, first, count, tails)."""
    study, s, n, first, count, tails = task
    ref, ref_se = reference(s)
    rows = []
    for rep in range(first, first + count):
        key = f"{c.name(s)}|N={n}"
        p = c.problem(s)
        raw, control, log_w = p.draw(n, c.stream(study, key, rep))
        d = dg.summarise_sample(raw, p.final(raw, control), log_w, tails)
        half = c.Z95 * d["std_error"]
        rows.append(dict(
            config=c.name(s), N=n, replication=rep,
            seed=label(study, key, rep), reference=ref,
            reference_se=ref_se, **d,
            covered=int(abs(d["estimate"] - ref) <= half)))
    return rows
