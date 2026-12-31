# Rare-event simulation via change of measure

**Question.** How much does importance sampling (IS), with a drift chosen by
large deviations, improve the pricing of out-of-the-money options, and when does
it stop working?

**Main results.**
- For European and arithmetic Asian calls under Black-Scholes, the gain in
  variance x time over plain Monte Carlo is about 8x at the money and 10^3-10^5x
  far out of the money.
- IS fails when the sampling measure misses a region that matters. A one-drift
  estimator of a strangle covers the true price **0 times in 5000** while its
  variance, hit count and tail diagnostics look healthy. IS with an S_T control
  variate can fail the same way (0% coverage in extreme cells).
- No diagnostic computed from the sample alone can detect a region that was not
  sampled (proof in the report). An independent probe detects the failing
  strangles, not failures caused by heavy weights.
- Under Heston, variance reduction exposes Euler bias: with 50 steps the 95%
  interval covers the continuous-time price 0% of the time at K = 160.

| Product (S0=100, sigma=0.2, T=1) | K | control | IS | IS + control |
|---|---|---|---|---|
| European | 100 | 6 | 8.5 | 14 |
| European | 200 | 0.94 | 3.0e3 | 3.0e3 |
| Asian | 100 | 1.3e3 | 8.2 | 2.2e3 |
| Asian | 160 | 0.9 | 9.7e3 | 2.1e4 |
| Down-and-in (adaptive IS) | 100 | - | 98 | - |
| Down-and-in (adaptive IS) | 130 | - | 1.7e3 | - |

Efficiency gain over plain Monte Carlo (`results/sample_size/efficiency.csv`).
Measured times vary between runs.

![Coverage against N](figures/v_coverage_vs_N.png)

## Layout

| Path | Content |
|---|---|
| `src/rareevent/` | library: estimators, diagnostics, probe tests, seeds |
| `experiments/validation/` | validation studies and `analyse.py` |
| `experiments/phase*.py` | original experiments (results in `results/baseline/`) |
| `tests/` | pytest suite |
| `results/` | raw replications, summaries, `audit.md` |
| `figures/`, `report/tables/` | generated from saved CSV files |
| `notes/` | derivations |
| `report/report.tex` | the report |

## Reproduce

    make setup
    make test       # seconds
    make studies    # about 75 minutes on an Apple M1, 8 cores
    make figures    # seconds: figures, tables and summaries from the CSVs

Single studies: `references`, `timing`, `sample-size`, `coverage`, `efficiency`,
`robustness`, `heston-bias`, `diagnostic` (inputs, outputs and cost are listed in
the `Makefile`). `make baseline` reruns the original experiments. `make report`
needs latexmk or tectonic. A reduced run that writes to `results/quick/`:

    QUICK=1 make studies figures

Every random stream is derived from (root seed, study, configuration,
replication), so results do not depend on the number of workers. Timings, and
quantities computed from them, depend on the machine.

`report/report.pdf` is compiled from an earlier version of `report.tex` until it
is rebuilt.

## Limitations

Optimality is asymptotic or numerical, not proved; the robustness grid covers
European and Asian calls under Black-Scholes; heavy-weight failures are not
detected by the diagnostics; Heston prices carry discretisation bias. Two cited
articles were not consulted in the original (see `results/audit.md`).
