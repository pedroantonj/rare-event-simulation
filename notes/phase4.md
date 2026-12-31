# Phase 4: Asian control variate, barrier, strangle

## Control variate
If Y has known mean, X − β(Y − E[Y]) is unbiased for any β independent of the
sample (β comes from a pilot run). With the optimal β the variance is multiplied
by 1 − corr(X, Y)². Under importance sampling the same applies to XL and YL.

The geometric average G of lognormal prices is lognormal:
ln G ~ N(μ, v), μ = ln S0 + (r − σ²/2) dt (m+1)/2,
v = σ² dt (m+1)(2m+1)/(6m), dt = T/m.

Result: at K = 100 the control alone gives ρ = 0.038 (importance sampling: 0.48).
The correlation degrades out of the money and IS wins from about K = 130.
IS + control is the best at every strike.

## Barrier: monitoring bias
Conditionally on the prices at the grid dates, ln S is a Brownian bridge between
them, so a step with both ends above B touches B with probability

    p_i = exp(−2 ln(S_i/B) ln(S_{i+1}/B) / (σ² dt)).

Weighting by 1 − Π(1 − p_i) gives an unbiased estimator of the continuously
monitored price for any number of dates. Looking only at the dates prices a
different contract: a discretely monitored knock-in is cheaper. The gap is of
order 1/√m asymptotically (the observed slope is flatter over m = 12..200). The
Broadie-Glasserman-Kou correction (barrier moved by exp(−0.5826 σ√dt); **VERIFY**
the reference) matches every simulated discrete price within its interval.

## Barrier: drift
The cheapest path goes down to B at a time τ and then up: two slopes.

1. **Fixed switch at τ (fails).** Coverage 77-89%, worse than a constant drift.
   Paths touch the barrier at times other than τ and get very large weights. The
   sample ρ at 10⁵ paths badly understates the truth and does not stabilise
   even at 4·10⁶.
2. **Switch at the first grid date below B (fails).** Paths that touch between
   dates keep being pushed down. At K = 140 with 10 dates, 80% of the price is
   practically never sampled, while the sample ρ is 0.5.
3. **Switch at the first touch, sampled from the bridge (works).** The drift
   depends only on the past, so the estimator is unbiased (Girsanov for adapted
   drifts). ρ between 1.2 and 2.2, nominal coverage.

Versions 2 and 3 were added after seeing version 1 fail. This is a heuristic:
the payoff is discontinuous and no optimality theorem is claimed.

## Strangle (K_put = 55, K_call = 180)
The put side is 7% of the price. One drift towards the call side almost never
samples it: the estimate settles on a wrong value with a narrow interval,
**coverage 0 out of 1000**, sample ρ = 1.1 while the true ρ is 2.6·10⁴. An equal
mixture of two drifts fixes it (ρ = 1.7, coverage 95%).
