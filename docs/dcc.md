# Dynamic Conditional Correlation

Diversification is a promise made in calm markets and tested in bad
ones. A correlation estimated over a whole sample averages the two, and
understates how much assets move together exactly when it matters.
`fit_dcc` lets correlations move through time, using the dynamic
conditional correlation model of Engle (2002).

```python
from quantlite.volatility import fit_dcc

fit = fit_dcc(returns)           # a DataFrame, one column per asset
print(fit.explain())
```

## How it works

Two steps, the standard way:

1. Each asset gets its own GARCH-family volatility model, Student-t by
   default, from the same engine as `fit_garch`. Its returns are
   standardised by that volatility.
2. The standardised returns drive a correlation recursion. Yesterday's
   shock moves today's correlation with weight `a`; the effect fades at
   rate `b`; in between shocks, correlation drifts back towards its
   long-run level.

The correlation step uses the Gaussian quasi-likelihood, which stays
consistent when the innovations are fat-tailed, as they are here. The
fit runs in about a second for a few assets and ten years of daily
data.

## An example where correlation changes

The data below are synthetic and labelled as such: ten years of daily
returns for two assets that are 0.2 correlated in calm markets, with
three sixty-day crises in which correlation jumps to 0.8 and volatility
rises two and a half times.

```python
import numpy as np
import pandas as pd
from quantlite.volatility import fit_dcc

rng = np.random.default_rng(11)
crisis = np.zeros(2520, bool)
for start in (600, 1500, 2200):
    crisis[start:start + 60] = True
rows = [rng.multivariate_normal([0.0003, 0.0003], np.array([[1, r], [r, 1]]) * v**2)
        for r, v in ((0.8, 0.025) if c else (0.2, 0.01) for c in crisis)]
df = pd.DataFrame(rows, columns=["equities", "credit"],
                  index=pd.bdate_range("2016-01-04", periods=2520))

fit = fit_dcc(df)
print(fit.explain())
```

> DCC fitted to 2 assets over 2,520 observations. Correlations move: a
> shock lifts them with weight 0.040 and the effect halves in about 24
> periods (constant correlation rejected, likelihood-ratio p = 2.23e-18,
> approximate). Average correlation between the two assets: 0.29; on the
> worst 5% of days for an equal-weight portfolio, 0.39; in the latest
> period, 0.32.

```python
from quantlite.viz.volatility import plot_conditional_correlation

plot_conditional_correlation(fit)   # dates come from the DataFrame's index
```

![Conditional correlation](images/dcc_correlation.png)

The three crises stand out. The two reference lines carry the lesson:
the grey one is the path's average, 0.29; the red one is its average on
the worst 5% of days for the portfolio, 0.39. The gap between them is
diversification that was there on average and gone when it was needed.

## What it costs to ignore

```python
w = {"equities": 0.5, "credit": 0.5}
dynamic = fit.portfolio_volatility(w)                          # each day's correlation
constant = fit.portfolio_volatility(w, correlation="constant")  # held at the long-run level
```

Both use each asset's own GARCH volatility, day by day; only the
correlation differs, so the gap is what correlation dynamics alone are
worth. Because the data are simulated, the truth is known, and the
equal-weight portfolio's annualised volatility can be checked against
it:

| Correlation used | Calm days | Crisis days | First five days of a crisis |
|---|---|---|---|
| Each day's own, from DCC | 13.8% | 29.3% | 17.8% |
| A plain correlation of the raw returns (0.43) | 14.6% | 27.4% | 18.0% |
| Constant at the long-run level (0.31) | 14.0% | 26.2% | 17.2% |
| The truth | 12.3% | 37.6% | 37.6% |

A single correlation is wrong in both directions: too high for calm
markets and too low for crises, right on no day at all. DCC is the
closest of the three in both. None of them is close on the first days of
a crisis, and the next section is about why.

## An honest limitation: DCC learns from shocks

DCC does not see a crisis coming; it learns about it from the returns.
In this example the true crisis correlation is 0.8. Over the first five
days of each crisis, DCC's estimate averages 0.38; over the last thirty
days, 0.68. The model catches up, but the first days of a crisis, which
are usually the worst days, are exactly when its correlation is furthest
below the truth.

That lag is one of two reasons the "worst 5% of days" figure (0.39)
sits well below the crisis correlation itself (0.63 across the crisis
days). The other is that bad days happen in calm markets too: 78 of the
126 worst days here fall outside the crises, when correlation really is
low. Read DCC's stress correlation as a lower bound on how correlated
things get, not an estimate of it.

The volatilities lag for the same reason: GARCH also learns about a
crisis from the crisis. On the first five days, every row of the table
above shows about half the true volatility, and the choice of
correlation model barely matters. A model fitted to history cannot warn
of the first day of something it has not seen; for that, use
scenarios and stress tests alongside it.

## When correlations do not move

A model with a parameter for time variation will find some if you let
it. DCC here does not: when the data give no evidence that correlations
move, `a` sits at or near zero and the summary says so plainly.

> The data give little evidence that correlations move: a
> constant-correlation model fits about as well (likelihood-ratio
> p = 1.00, approximate).

The p-value is approximate, and the summary says so when it matters:
when `a` is zero, `b` is not identified, so the test statistic's
reference distribution is not exactly chi-square. Near the usual
thresholds, read it as a guide rather than a verdict.

## Forecasts

```python
fc = fit.forecast(60)
fc["correlation"]   # [60, n, n]: reverting from tomorrow's value to the long-run level
fc["volatility"]    # [60, n]: each asset's own GARCH forecast, annualised
```

Correlation forecasts revert from the next period's value towards
`long_run_correlation` at rate `a + b` (Engle and Sheppard, 2001). In
the example, 0.34 tomorrow, 0.33 in twenty days, 0.31 in sixty. That
long-run level (0.31) is the correlation of the standardised returns,
which is not the time average of the correlation path (0.29): the path
spends its calm spells below the long-run level and its crises above
it, and the calm spells are longer. Nor is it the plain correlation of
the raw returns (0.43), which the loud crisis days dominate.

## What else is on the fit

| Attribute or method | What it gives |
|---|---|
| `a`, `b`, `persistence`, `half_life` | The correlation dynamics |
| `long_run_correlation` | The matrix correlations revert to |
| `constant_correlation_pvalue`, `lr_statistic` | The test of whether correlations move at all |
| `correlation(first, second)` | One pair's correlation path, by name or index |
| `correlation_matrix(t=-1)` | The whole matrix at one period |
| `conditional_volatility` | Each asset's annualised volatility path |
| `stress_periods(quantile, weights)` | Which periods were the worst for a portfolio |
| `stress_correlation(quantile, weights)` | Average correlation overall and on those periods |
| `marginals` | Each asset's own `GARCHFit` |
| `dates` | The DataFrame's index, so `fit.dates[fit.stress_periods()]` names the worst days |

The `.ql` accessor fits it too: `returns_df.ql.dcc()`.

## What it refuses

One asset (use `fit_garch`); more than 30 (a single pair of dynamics
parameters governing every correlation is a poor model at that size);
fewer than 100 observations, with a caveat below 500 because
correlation dynamics need more data than volatility; NaN unless
`dropna=True`; a constant column, named; repeated column names; and two
columns so nearly identical that their correlation matrix is singular,
both named.
