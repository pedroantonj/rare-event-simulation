# Audit

Baseline: commit 6718622, 50 tests passing, outputs frozen in `results/baseline/`.
Hardware: Apple M1 (8 cores, 4 performance), 16 GB.

## 1. Independent checks
| Check | Result |
|---|---|
| Strangle, one drift, true sd/price: closed form vs quadrature | 26354.30 both |
| Heston price: two-integral Fourier vs Lewis single integral, K = 100, 130, 160 | agree to 1e-8 relative |
| Likelihood-ratio ESS/N vs exp(-theta^2) | agree for theta <= 1; breaks down for large theta |
| Hill index of the weights vs lognormal theory | agree |

## 2. The ten validation questions
1. **Radon-Nikodym derivative.** For z = y + theta with y ~ N(0, I),
   dQ/dQ_theta = exp(-theta.y - |theta|^2/2). Correct in every sampler. The
   adaptive barrier sampler uses the same product with a predictable theta_i.
2. **Signs.** Positive theta raises S. Checked by unbiasedness tests.
3. **Unbiasedness.** Holds: every sampling density is positive everywhere.
4. **Log space.** Weights are exponentiated once from a log weight. Exception:
   the mixture in `strangle.py` averages exponentials directly (safe for the
   shifts used; `logsumexp` is used in the new code).
5. **Variance.** Computed on the weighted samples (correct).
6. **Control variates.** Coefficients for estimates come from independent
   pilots (unbiased). **Finding A:** the Asian *reference* prices of phases 4
   fitted beta on the same sample, a bias of order 1/N (N = 4e6).
7. **Confidence intervals.** Normal intervals assume the CLT is accurate. It is
   not for rare hits or heavy-tailed contributions; coverage must be measured.
   **Finding B:** coverage against simulated references ignored their error.
8. **Discounting.** Consistent: all payoffs and controls are discounted.
9. **Barrier.** Bridge probability is exact for Black-Scholes at any grid. The
   discretely monitored estimator targets a different contract (documented).
10. **Independence.** Streams were independent, but replications in coverage
    studies shared one generator and their seeds were not recorded
    (**Finding C**).

## 3. Claims in the old report that need correction
- **Finding D (overclaim).** "Four or five orders of magnitude far out of the
  money for European and arithmetic Asian calls." The Asian figure at K = 160
  rests on a plain-MC variance from 27 hits. It must not be a headline.
- **Finding E.** "Optimal on the exponential scale" (European) is a formal
  Laplace calculation, not a proof, and should be worded so.
- **Finding F.** The Asian verification is for the 50-date discrete problem;
  the cited theorem is stated in continuous time.
- **Finding G.** Weight-based diagnostics cannot be used as requested without
  care: under a Gaussian shift the weights are lognormal, all moments are
  finite, and a Hill fit on the top 10% returns about 2.11/theta whatever the
  quality of the estimator. ESS_w/N = exp(-theta^2), tiny for good estimators.

## 4. Estimators
For all: target C = E_Q[X]; estimate = sample mean; variance = sample variance/N.

| Estimator | Sampling law of Z | Likelihood ratio | Main assumption | Failure mode |
|---|---|---|---|---|
| Plain | N(0, I) | 1 | finite variance | too few hits |
| Control variate X - b(Y - EY) | N(0, I) | 1 | known EY, independent b | correlation lost in the tail |
| Constant or time-dependent shift | N(theta, I) | exp(-theta.z + theta^2/2) | one dominant region | missed region, overshoot |
| Mixture of shifts | average of N(theta_k, I) | phi / mean phi(. - theta_k) | a component per region | region not covered |
| Two-slope barrier | N(theta, I) | as above | hit near tau | hits away from tau |
| Adaptive barrier | theta_i depends on past | product over steps | touch sampled from bridge | no optimality result |
| Conditional Monte Carlo (Heston) | variance noise only | 1 or shift | Gaussian S_T given v | discretisation bias |

## 5. References
| Work | Bibliographic data | What was checked | Limitation |
|---|---|---|---|
| Glasserman (2004), Monte Carlo Methods in Financial Engineering, Springer | confirmed | Section 4.6 Importance Sampling; 4.6.2 Path-Dependent Options; eqs. (4.90), (4.91) for the mode condition and the forward recursion (read in a hosted copy) | monitoring correction not located by text search |
| Glasserman, Heidelberger, Shahabuddin (1999), Mathematical Finance 9(2), 117-152 | confirmed (RePEc) | method and recursion as restated in the book, which attributes them to this paper | article itself not read; no theorem numbers cited |
| Guasoni, Robertson (2008), Finance and Stochastics 12(1), 1-19 | confirmed (RePEc) | secondary restatement of their Varadhan lemma (arXiv 1809.06153, Thm 3.7): continuous phi into R or -inf with a moment condition | article not read; its theorem hypotheses remain unverified |
| Broadie, Glasserman, Kou (1997), Mathematical Finance 7(4), 325-349 | confirmed (RePEc) | correction exp(+-beta sigma sqrt(T/m)), beta = -zeta(1/2)/sqrt(2 pi) = 0.5826, as restated by Howison and Steinberg (2005) | article itself not read |

## 6. Resolution of the findings
| Finding | Action |
|---|---|
| A, beta fitted on the reference sample | new references use an independent pilot (`references.py`) |
| B, reference error ignored | reference SE stored; coverage also reported at reference +/- 2 SE |
| C, seeds not recorded | seed hierarchy in `seeds.py`, recorded in the CSVs |
| D, overclaim for the Asian call | recomputed with a 2e7-path baseline: gain 9.7e3 (not 1.6e4) |
| E, F, wording | report now states formal / numerical status |
| G, weight diagnostics | reported and rejected, with the lognormal explanation |

## 7. Results that changed the previous conclusions
- IS + S_T control has 0% coverage in extreme European cells (new failure).
- Asian K=160: control-only gain 0.9 (previously 0.016, from unreliable data).
- European K=250: control gain 0.8 (previously 21, unreliable).
- Heston bias does not exactly halve per step doubling: order 1.29 (K=130),
  1.10 (K=160).
- The thresholds ESS >= 1e4 are not usable; >= 1000 hits is neither sufficient
  nor necessary.
- The first probe diagnostic did not meet its aim; the revised one was designed
  after seeing results and evaluated on held-out cases as well.
The original outputs are preserved in `results/baseline/`.

## 8. Rules changed after seeing results (disclosed)
1. Adaptive barrier drift (in the previous version).
2. A gain is reliable only if measured coverage is not below 93%.
3. The support test and its threshold of 0.5 standard errors (derived from the
   93% line; a first threshold of 1.96 failed a unit test).

## 9. Not done / limits
- Guasoni-Robertson and Broadie-Glasserman-Kou were not read in the original;
  no theorem numbers are cited for them.
- Full suite takes about 75 minutes, above the one-hour target; sample sizes
  were not reduced. The robustness grid and Heston dominate.
- The report has not been compiled after the rewrite (no LaTeX available).
- No bridge sampling; no variance-minimising drift for the barrier; the
  robustness grid does not include barrier or strangle payoffs.
