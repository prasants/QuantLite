# Versus Gaussian

Most risk tools assume returns are normally distributed because the
arithmetic is convenient. Markets are not. The gap between what a
normal model says about your tail and what the data says is not a
footnote; it is the risk. `versus_gaussian` puts the two numbers side
by side, on every call, with the ratio between them.

```python
from quantlite.risk import versus_gaussian

result = versus_gaussian(returns, alpha=0.01, metric="cvar")
print(result.explain())
```

On 999 days of BTC daily returns (December 2023 to September 2026, from
a public exchange endpoint, checked in under `tests/fixtures`):

> Your 99% CVaR (expected shortfall) is -7.91% per period. A normal
> model would have told you -6.49%. The normal model understates your
> tail by 1.2x. Sample: 999 observations, volatility 2.47% per period,
> skew +0.30, excess kurtosis 3.37. 95% bootstrap interval on the data's
> number: [-9.51%, -6.31%].

That is the whole library in three sentences: the data's number, the
convenient number, and how far apart they are.

## Four comparisons

All four use the same mean and volatility a normal model would use.
Nothing is fitted to the tail on the Gaussian side; that is the point.

| `metric` | The data says | The normal model says |
|---|---|---|
| `"var"` | Historical quantile at `alpha` (extreme-value estimate when fewer than 10 observations sit in the tail) | mean + volatility x z(alpha) |
| `"cvar"` | Mean of the observations beyond the historical quantile | mean minus volatility x pdf(z)/alpha |
| `"sigma_move"` | Share of periods at least `k` standard deviations from the mean | 2 x (1 minus Phi(k)) |
| `"worst_loss"` | Average of the worst single-period return in each non-overlapping `horizon`-length window | mean minus volatility x E[max of `horizon` standard normals] |

The same BTC sample, all four:

| Comparison | Data | Normal | Ratio |
|---|---|---|---|
| 99% VaR | -6.93% | -5.65% | 1.2x |
| 99% CVaR | -7.91% | -6.49% | 1.2x |
| Days moving 3 sigma or more | 1.50% of days (15 of 999) | 0.27% | 5.6x |
| Worst day in a 252-day window | -9.95% | -6.88% | 1.5x |

Notice the third row. A 1.2x gap on CVaR sounds modest. The frequency of
three-sigma days does not: they happen five and a half times as often
as the normal model allows. Which comparison matters depends on what
you are protecting against; the library gives you all four and lets you
decide.

## The ratio is reported as found

- **Above one:** the normal model understates the tail. This is the
  usual case.
- **Below one:** the sample is thinner-tailed than normal. That is
  reported honestly, with a note, and is never clamped to one. A uniform
  sample, for instance, comes back around 0.6.
- **Unresolved:** a sample with no k-sigma move cannot say the frequency
  is zero; it can only say it is below one in n. The ratio comes back
  NaN and the note says why.

## The error bar

```python
result = versus_gaussian(returns, with_ci=True, confidence=0.95, seed=7)
result.ci_lower, result.ci_upper
```

A block bootstrap (which preserves the autocorrelation a plain
bootstrap would destroy) puts an interval on the data's number. The
interval appears in `explain()` when requested. For `"var"` on small
samples the interval is slow, because every resample refits a
generalised Pareto tail; the docstring says so.

## What it refuses

- Fewer than 30 observations. The comparison only becomes informative
  well beyond that, but below 30 it is not a comparison at all.
- Constant returns: no tail to compare.
- NaN, unless `dropna=True` is passed explicitly. Non-finite values
  always raise.
- `alpha` outside (0, 0.5); a `horizon` longer than the sample.

## Results that explain themselves

`VersusGaussian` is the first result to use the `Explainable` mixin:
`.summary()` gives the core sentences, `.explain()` appends the
computation's own caveats (a thin tail, a boundary case). `GARCHFit`,
`HedgeCarryResult`, and `HedgeCostResult` now do the same, and the
tearsheet carries a "versus Gaussian" line by default.

## The chart

```python
from quantlite.viz.gaussian import plot_versus_gaussian

fig, ax = plot_versus_gaussian(returns, alpha=0.01, metric="cvar")
```

![Versus Gaussian](images/versus_gaussian.png)

The histogram and the normal curve are grey. The two thresholds are
direct-labelled. The gap between them is the only colour on the page.
`"worst_loss"` is not charted: it is a statement about windows, not
about a single distribution.

## Reading it honestly

The Gaussian side is deliberately naive: the mean and standard deviation
of the sample, nothing else. That is what a tool assuming normality
would have used, and the comparison is against that tool, not against a
straw man. Volatility clustering, regime shifts, and the fact that the
sample itself may not contain the tail you will meet next year are all
reasons the data's number can also be too kind. `versus_gaussian` tells
you how wrong the convenient model is; it does not tell you the data's
number is right.
