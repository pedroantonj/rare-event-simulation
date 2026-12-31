# Phase 3: time-dependent drift

## Continuous formulation
F(W) ≥ 0 is the payoff as a path functional, G = ln F and H the Cameron-Martin
space (h absolutely continuous, h(0) = 0, ḣ ∈ L²). Sampling with drift ḣ, the
second moment is

    M(h) = E[F² exp(−∫ḣ dW + ½∫ḣ² dt)].

**Schilder:** √ε W satisfies a large deviation principle with rate
I(x) = ½∫ẋ² if x ∈ H, and infinity otherwise.
**Varadhan:** turns exponential expectations into a supremum. Scaling the noise
(W → √ε W, exponents divided by ε):

    lim ε ln M_ε(h) = sup_x { 2G(x) + ½∫(ẋ − ḣ)² − ∫ẋ² }.

The asymptotic problem is to minimise this over h: a min-max.

## Candidate and verification condition
1. Candidate: x̂ = argmax { G(x) − ½∫ẋ² }.
2. By Jensen M ≥ C², so the value cannot go below 2G(x̂) − ∫x̂'².
3. If sup_x Φ(x) = 2G(x̂) − ∫x̂'², where
   Φ(x) = 2G(x) + ½∫(ẋ − x̂')² − ∫ẋ², then h = x̂ attains the bound and is
   asymptotically optimal.

## Hypotheses (**VERIFY** in Guasoni and Robertson 2008; quoted from memory)
- F: C[0,T] → [0, ∞) continuous.
- G(x) ≤ K1 + K2 max|x|^α with α ∈ (0, 2). Asian call: holds with α = 1.
- ḣ of finite variation (so that ∫ḣ dW is continuous in the path). Here ḣ is
  decreasing.

## Discrete version (the one implemented)
With m dates, z ∈ R^m i.i.d. normals and x_i = √dt (z_1 + ... + z_i). The energy
∫ẋ² becomes |z|², and the drift on step i is θ_i/√dt. The weight
exp(−θ·Y − |θ|²/2) is exact: no discretisation bias.

First-order condition: θ = ∇G(θ), that is,

    θ_i = σ√dt Σ_{j≥i} S_j / (m (A − K)),   A = mean of the S_j.

θ_i decreases in i. Fixing y = A − K, θ is computed forwards step by step, and
the problem in R^m reduces to the scalar equation A(y) − K = y (idea attributed
to Glasserman, Heidelberger and Shahabuddin 1999; **VERIFY**).

## The condition is not automatic for the arithmetic average
European and geometric: G is concave, Φ is strictly concave and its critical
point x̂ is the maximum, so the condition holds.

Arithmetic: ∇²G = ∇²A/(A−K) − ∇A∇Aᵀ/(A−K)². In a direction v with ∇A·v = 0 only
vᵀ∇²A v/(A−K) > 0 remains (A is convex). So G is **not** concave.

Numerical check: Φ → −∞ at the boundary of the domain and at infinity, so its
maximum is a critical point, and all of them solve the same recursion with
z + θ = 2∇G(z). We scan its roots in y. For m = 50 and K between 100 and 160
there is only one, z = θ, with zero gap up to rounding. This is a numerical
check on a grid of y, not a proof.

## Results (results/phase3.csv)
| K | ρ plain | ρ constant | ρ time-dependent |
|---|---|---|---|
| 100 | 1.39 | 0.77 | 0.49 |
| 120 | 4.63 | 1.92 | 0.84 |
| 140 | 21.3 | 4.76 | 1.11 |
| 160 | 197 (7 hits, unreliable) | 10.0 | 1.34 |

- Time dependence matters: at K = 140 it cuts the variance about 18 times
  compared with the constant drift.
- At K = 160 coverage is 54% (plain), 88% (constant) and 96% (time-dependent).
  With a constant drift 59% of paths end in the money and the interval still
  fails: having many hits is not enough.
- The constant drift is the best one in the large-deviations sense, not the one
  that minimises variance.
- Optimality is asymptotic (small noise). It says nothing about fixed K.
- The reference price for coverage is estimated with 4·10⁶ paths using the
  time-dependent drift (there is no closed form).
