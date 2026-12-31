# Phase 5: comparison

## Measure
For an unbiased estimator the variance after running for a time budget t is
about Var(one sample) × (time per path) / t. So

    efficiency = variance × time   (lower is better),
    gain = efficiency of plain MC / efficiency of the method.

Times are means of 9 repeats on an Apple M1. They depend on the machine; the
variances do not. Gain intervals use the delta method on the logarithm. Drift
computation is a one-off cost and is not included.

## Results (results/phase5.csv)
| Product | K | control variate | IS | IS + control |
|---|---|---|---|---|
| European | 100 | 6.2 | 6.4 | 11 |
| European | 200 | 0.97 (unreliable) | 2.7·10³ | 2.5·10³ |
| Asian | 100 | 1.3·10³ | 8.2 | 2.3·10³ |
| Asian | 140 | 26 | 3.8·10² | 2.3·10³ |
| Barrier | 100 | 0.64 | 76 | not run |
| Barrier | 130 | 0.78 | 2.3·10³ | not run |

- Near the money a good control variate beats importance sampling.
- Far out of the money the control loses correlation and IS dominates.
- The S_T control does nothing for the European call far out of the money.
- For the barrier, the vanilla-call control costs more than it saves (gain < 1).
- Importance sampling adds essentially no time for the European and Asian calls.
  The adaptive barrier sampler is a little slower per path than plain MC.

## Caveats
- A variance estimated from fewer than 100 non-zero payoffs is flagged
  (hollow markers). Those gains can be wrong by orders of magnitude.
- The huge gains at extreme strikes are relative to a baseline nobody would use.
