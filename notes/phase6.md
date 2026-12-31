# Phase 6: Heston (extension)

Parameters fixed beforehand: v0 = θ = 0.04, κ = 2, ξ = 0.5, ρ = −0.7. The Feller
condition 2κθ ≥ ξ² fails (0.16 < 0.25), so v can reach zero: the Euler scheme
uses full truncation (v⁺ in drift and diffusion).

## Conditional Monte Carlo
Given the variance noise z1, ln S_T is Gaussian:

    ln S_T ~ N(ln F − V/2, V),  V = (1 − ρ²) Σ v_i⁺ dt,
    ln F = ln S0 + rT + ρ Σ √(v_i⁺ dt) z1_i − (ρ²/2) Σ v_i⁺ dt.

So the price given z1 is a Black-Scholes formula. Averaging it is unbiased for
the discretised model and never has larger variance than plain sampling.

## Drifts
- Full: maximise ln(S_T − K) − |z1|²/2 − |z2|²/2. Given z1 the best z2 is
  proportional to (√(v_i⁺ dt)), leaving one scalar equation.
- Conditional: maximise ln(conditional price) − |z1|²/2.

Both use BFGS from four starting points, which agree. That does not prove the
maximiser is unique. No optimality is claimed: the square root is not Lipschitz
and the scheme truncates.

## Results (results/phase6*.csv)
| K | plain | IS | conditional | conditional + IS |
|---|---|---|---|---|
| 100 | 1.08 | 0.65 | 0.55 | 0.33 |
| 130 | 5.28 | 1.87 | 0.62 | 0.43 |
| 160 | 42.6 | 3.79 | 1.39 | 0.72 |

(ρ = sd/price per sample.)

- IS alone helps much less than under Black-Scholes.
- Conditioning, which uses the structure of the model, does better than IS.
- Discretisation bias at 50 steps is 1.3% (K = 130) and 3.9% (K = 160), far
  larger than the Monte Carlo error. It roughly halves when steps double.
- Times were not measured here, so these are variance comparisons only.
