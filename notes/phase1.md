# Phase 1: plain Monte Carlo

## Model and estimator
Under Q: S_T = S0 exp((r − σ²/2)T + σ√T Z), Z ~ N(0,1).
X = e^{−rT}(S_T − K)⁺, C = E[X], Ĉ_N = mean of N i.i.d. copies of X.

Ĉ_N is unbiased and Var(Ĉ_N) = Var(X)/N. The relative error is

    RE_N = sd(Ĉ_N)/C = ρ/√N,     ρ = sd(X)/C.

For a relative 95% half-width δ:  N ≈ (1.96 ρ/δ)².

## Closed forms
Let s = σ√T, d2 = [ln(S0/K) + (r − σ²/2)T]/s, d1 = d2 + s, Φ the normal CDF.
The payoff is non-zero if and only if Z > a := −d2.

Completing the square, E[e^{λZ} 1{Z>a}] = e^{λ²/2} Φ(λ − a). With λ = 0, s, 2s:

    C      = S0 Φ(d1) − K e^{−rT} Φ(d2)
    E[X²]  = S0² e^{σ²T} Φ(d1 + s) − 2 K e^{−rT} S0 Φ(d1) + K² e^{−2rT} Φ(d2)

## Asymptotics as K → ∞
Put Z = a + y, so that S_T = K e^{sy} and φ(a+y) = φ(a) e^{−ay} e^{−y²/2}.
The integral concentrates on y = O(1/a), where e^{sy} − 1 ≈ sy (Laplace's method):

    C     ~ e^{−rT} K φ(a) ∫ s y e^{−ay} dy     = e^{−rT} K φ(a) s / a²
    E[X²] ~ e^{−2rT} K² φ(a) ∫ s² y² e^{−ay} dy = e^{−2rT} K² φ(a) 2s² / a³

C² is of order φ(a)², much smaller than E[X²], so Var(X) ≈ E[X²] and

    ρ² ~ 2a / φ(a),   that is,   ρ ~ √(2a) (2π)^{1/4} e^{a²/4}.

Since a ≈ ln(K/S0)/s, the cost N ∝ ρ² grows like e^{a²/2}: faster than any
power of K.

## What the numbers show (results/phase1.csv)
- K = 100: ρ = 1.41. K = 200: ρ = 66. K = 250: ρ = 654.
- For δ = 1%: about 7.6·10⁴ paths at K = 100, 1.7·10⁸ at K = 200 and
  1.6·10¹⁰ at K = 250.
- The confidence interval stops being reliable before the estimator looks bad.
  With N = 10⁴, actual coverage is 80% at K = 200, 46% at K = 220 and 4% at
  K = 250, against a nominal 95%.
- Cause: very few non-zero payoffs. The CLT is asymptotic, and for such a skewed
  variable the normal approximation fails. With no hits the interval is [0, 0].
- At K = 220 the lower end of the interval is negative although C > 0.
