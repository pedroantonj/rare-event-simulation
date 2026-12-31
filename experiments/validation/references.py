"""Reference prices for payoffs without closed form (arithmetic Asian).

Independent of every study that uses them: own seed hierarchy, IS with the
geometric control, coefficient from a separate pilot.
"""

import common as c
import numpy as np

SIGMAS, TS, MONEY = [0.1, 0.2, 0.4], [0.25, 1.0, 2.0], [0.8, 1.0, 1.2, 1.6, 2.0]
EXTRA = [100, 110, 120, 130, 140, 150, 160]
N = 200_000 if c.QUICK else 4_000_000


def one(s):
    total = total2 = 0.0
    blocks = N // 100_000
    means = []
    for b in range(blocks):                      # chunked to bound memory
        _, x, _ = c.sample(s, 100_000, "reference", b)
        means.append(x.mean())
        total2 += x.var(ddof=1)
    se = float(np.sqrt(total2 / blocks / N))
    return dict(config=c.name(s), strike=s[2], sigma=s[3], T=s[4],
                price=float(np.mean(means)), std_error=se, n=N)


def cells():
    grid = [c.spec("asian", "is+cv", 100 * m, v, t)
            for v in SIGMAS for t in TS for m in MONEY]
    extra = [c.spec("asian", "is+cv", k) for k in EXTRA]
    return list(dict.fromkeys(grid + extra))


def lookup():
    return {(r["strike"], r["sigma"], r["T"]): (r["price"], r["std_error"])
            for r in c.read_csv("references.csv")}


def main():
    c.write_csv("references.csv", c.parallel(one, cells()))


if __name__ == "__main__":
    with c.timer("references"):
        main()
