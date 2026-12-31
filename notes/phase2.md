# Phase 2: change of measure with a constant drift

## Girsanov
Let W be a Brownian motion under Q and h a real constant. Define Q_h by

    dQ_h/dQ = exp(h W_T − h² T/2).

Under Q_h, W_t − h t is a Brownian motion (Girsanov; Novikov's condition is
trivial for constant h). The likelihood ratio that corrects the sampling is the
inverse: L = dQ/dQ_h = exp(−h W_T + h² T/2).

With Z = W_T/√T and θ = h√T:  L(Z) = exp(−θZ + θ²/2), Z ~ N(θ,1) under Q_h.
It is the density ratio φ(z)/φ(z−θ): the European call needs only one Gaussian.

## Unbiasedness
    E_θ[X L] = ∫ X(z) [φ(z)/φ(z−θ)] φ(z−θ) dz = ∫ X(z) φ(z) dz = C.
This needs the sampling density to be positive wherever Xφ ≠ 0, which holds on
all of R.

## Second moment
    M(θ) = E_θ[(XL)²] = E[X(Z)² e^{−θZ + θ²/2}].
Since e^{−θz} φ(z) = e^{θ²/2} φ(z+θ),

    M(θ) = e^{θ²} E[X(Z−θ)²],

which is the phase 1 second moment with initial price S0 e^{−σ√T θ}.
The integrand of M is strictly convex in θ, hence so is M, and M → ∞ as
|θ| → ∞: there is a unique minimiser.

## Large-deviations drift
Let F(z) = S_T(z) − K on {F > 0}. Choose

    θ_LD = argmax [ln F(z) − z²/2],   that is,   σ√T S_T/(S_T − K) = θ.

Why (on the exponential scale, Laplace's method):
- C ≈ exp( max [ln F − z²/2] ).
- M(θ) ≈ exp( max_z [2 ln F(z) − θz + θ²/2 − z²/2] ).
- By Jensen, M(θ) ≥ C² for every θ: one cannot go below that.
- At θ = θ_LD the function in the second maximum is strictly concave (ln F is
  concave) and its derivative vanishes at z = θ_LD. Its value there is
  2 ln F(θ) − θ², which attains the bound.

## Gain as K → ∞
With a = −d2 one has θ_LD = a + 1/a + ..., and Laplace as in phase 1 gives

    M(θ_LD)/C² ~ √(2π) a / 4,   so   ρ_IS ≈ √(0.63 a − 1).

Compare ρ_MC ≈ √(2a) (2π)^{1/4} e^{a²/4}. Hence ln M / ln C² → 1 (logarithmic
efficiency), but the relative error is NOT bounded: it grows like √a. The test
`test_ld_variance_asymptotics` checks the constant numerically.

## Results (results/phase2_*.csv)
- Variance ratio MC/IS per sample: 8.7 at K = 100, 2.8·10³ at K = 200, 2.0·10⁵
  at K = 250. It ignores computing time (phase 5).
- θ_LD is nearly optimal: ρ exceeds the optimum by 4% at K = 100 and 0.4% at
  K = 250.
- Coverage with θ_LD is between 94% and 96% at every strike.
- At K = 200 with 2·θ_LD the estimator is still unbiased but ρ = 37 and coverage
  falls to 86%: overshooting the drift also breaks the method.
- Checking that L averages 1 only works for moderate θ: Var(L) = e^{θ²} − 1,
  about 4·10⁵ for θ = 3.6.
