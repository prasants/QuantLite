# The Ruin Calculator

An investor lives one path through time, not the average across many
parallel ones. Leverage raises the average return in proportion, but it
raises volatility drag with the square, so past a certain leverage the
average keeps rising while the path any one investor actually lives
shrinks. That is Ole Peters' point about ergodicity, and `ruin_check`
turns it into a number you can put in a memo.

```python
from quantlite import ruin_check

report = ruin_check(returns, leverage=2.0)
print(report.explain())
```

It answers three questions:

- **Does the typical path grow?** The time-average (geometric) growth
  rate at this leverage, next to the ensemble (arithmetic) growth rate
  that a textbook would quote.
- **Where does leverage stop helping?** The growth-optimal leverage
  (Kelly) and the leverage above which growth turns negative, both
  computed from your own returns.
- **How likely is ruin?** The chance of falling to a floor you choose
  (half of starting capital by default) at any point within the horizon,
  with a 95% interval, and a normal model's answer beside it.

## The arithmetic, checkable by hand

Take a return that is +20% or -10% with equal frequency. At leverage L,
the growth per period is

> g(L) = ½ log(1 + 0.2L) + ½ log(1 − 0.1L)

It is highest where 0.1 / (1 + 0.2L) = 0.05 / (1 − 0.1L), which is
**L = 2.5**, and it falls to zero where (1 + 0.2L)(1 − 0.1L) = 1, which
is **L = 5**. `ruin_check` recovers both to six decimal places, and the
test suite holds it to them. Notice the symmetry: 1x and 4x grow at
exactly the same rate, because both sit 1.5 either side of the optimum.
Past 2.5x, every extra unit of leverage adds risk and removes growth;
past 5x, the average return is still positive and the typical path
shrinks.

## Where normal models go wrong

Consider the return pattern of selling insurance: steady small gains,
and rare crashes that arrive in clusters.

```python
import numpy as np
from quantlite import ruin_check

rng = np.random.default_rng(5)
r = np.full(2520, 0.0012) + rng.normal(0, 0.002, 2520)
for d in rng.choice(np.arange(20, 2500), 12, replace=False):
    r[d:d + 3] = [-0.08, -0.05, -0.04]      # a three-day crash

ruin_check(r, leverage=1.0, ruin_level=0.7, seed=3)
```

The chance of losing 30% of the account within a year:

| Leverage | Typical path, per year | Chance of losing 30% | Normal model says |
|---|---|---|---|
| 1x | +10.2% | 7.7% | 0.0% |
| 2x | +19.6% | 21.6% | 3.3% |
| 3x | +27.5% | 36.3% | 12.7% |

A normal model with exactly the same mean and volatility says the
unlevered position essentially cannot lose 30% in a year. The position's
own history says it does so about one year in thirteen. The difference
is the shape of the tail and the clustering of bad days, which is why
the paths are drawn from the history itself, in blocks, rather than from
a bell curve.

## Growth that is not growth

On the bundled synthetic panel (labelled synthetic; it has no history
behind it), the crypto-like asset shows the other failure: a positive
average return and a shrinking typical path.

| Leverage | Typical path, per year | Average return, per year | Chance of losing half |
|---|---|---|---|
| 0.5x | +5.6% | +13.0% | 4.2% |
| 1x | -2.8% | +27.7% | 34.9% |
| 2x | -47.5% | +63.0% | 74.2% |

Growth is highest at 0.45x and turns negative above 0.90x. Holding the
asset unlevered is already past the point where growth stops. The
average return of +27.7% is real in the sense that it is the mean of the
returns; it is simply not something any single holder earns.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `leverage` | 1.0 | Exposure as a multiple of capital. Positive only. |
| `horizon` | 252 | Periods to simulate. |
| `ruin_level` | 0.5 | The floor, as a fraction of starting capital. Touching it once counts. |
| `borrow_rate` | 0.0 | Annual cost of borrowing, charged on the levered part only. |
| `freq` | 252 | Periods per year, for annualising. |
| `n_paths` | 10,000 | Bootstrap paths. |
| `block_size` | √n, at least 5 | Block length; longer blocks keep more of the clustering. |
| `seed` | None | For reproducible paths. |

## How to read it honestly

- **Ruin is a first passage.** Touching the floor once counts, because
  that is where the margin call, the redemption, or the loss of nerve
  arrives, whatever happens afterwards.
- **The paths can only contain the history you give them.** A block
  bootstrap keeps the fat tails and clustering in your sample; it cannot
  invent a crash your sample never saw. If the history is calm, the
  answer will be too.
- **No ruin in the paths is not zero.** When no path reaches the floor,
  the report says the probability is below the top of the interval, not
  that it is nil.
- **A normal model's answer is shown for comparison, not as a second
  opinion.** It is what a tool assuming normality would have said.

## What it refuses

Fewer than 60 observations; NaN unless `dropna=True`; non-finite or
constant returns; a leverage that is not positive; a floor outside
(0, 1); a block longer than the sample.
