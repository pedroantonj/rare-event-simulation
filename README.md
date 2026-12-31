# Rare-event simulation via change of measure

**Question.** How much does importance sampling, with a drift chosen by large
deviations, improve the pricing of far out-of-the-money options, and when does
it stop working?

**Main result.** Under Black-Scholes the gain in efficiency (variance x time)
over plain Monte Carlo grows from about 10x at the money to 10^3-10^5 far out of
the money. It stops working when the sampling measure misses a region that
matters, and then it can fail silently: for a strangle priced with a single
drift, the 95% confidence interval covered the true price **0 times out of
1000**, while the sample variance looked small.

| Product | K | control variate | importance sampling | both |
|---|---|---|---|---|
| European call | 100 | 6.2 | 6.4 | 11 |
| European call | 200 | 1.0* | 2.7e3 | 2.5e3 |
| Arithmetic Asian | 100 | 1.3e3 | 8.2 | 2.3e3 |
| Arithmetic Asian | 140 | 26 | 3.8e2 | 2.3e3 |
| Down-and-in call | 100 | 0.64 | 76 | not run |
| Down-and-in call | 130 | 0.78 | 2.3e3 | not run |

Efficiency gain over plain Monte Carlo. \* fewer than 100 non-zero payoffs.
S0 = 100, r = 0.05, sigma = 0.2, T = 1. Gains include measured times and vary
by about 10% between runs.

![Efficiency](figures/phase5_efficiency.png)

## Findings

1. **Plain Monte Carlo** fails twice far from the money: the cost explodes and
   the confidence interval becomes wrong (4% coverage at K = 250).
2. **Constant drift** (Girsanov) keeps sd/price between 0.5 and 1.5 for the
   European call. Doubling the drift destroys the gain.
3. **Time-dependent drift** beats the best constant one about 18x in variance for
   an Asian call at K = 140. Its optimality condition is checked numerically,
   not proved.
4. **Controls** win near the money, importance sampling far from it, and the
   combination is best.
5. **Barrier:** a drift that switches at a fixed time fails; one that switches
   when the barrier is touched works.
6. **Heston:** importance sampling helps less, conditional Monte Carlo does
   better, and Euler discretisation bias (3.9% at K = 160 with 50 steps)
   dominates the Monte Carlo error.

## Layout

| Path | Content |
|---|---|
| `src/rareevent/` | library |
| `experiments/` | one script per phase |
| `tests/` | pytest suite |
| `results/`, `figures/` | generated tables and figures |
| `notes/` | derivations, phase by phase |
| `report/report.tex` | the report |

## Reproduce

    make setup
    make test
    make figures    # about 20 minutes

Seeds are fixed. Timings, and therefore efficiency figures, depend on the
machine.

## Limitations

Optimality is asymptotic; one parameter set per model; Heston prices carry
discretisation bias. See the last
section of the report. References in the report still have to be verified.
