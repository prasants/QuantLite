# Strategy Forensics

## Overview

Most reported Sharpe ratios are lies.

Not because anyone is deliberately dishonest, but because the standard Sharpe ratio calculation ignores three inconvenient truths: **multiple testing** (you tried 100 strategies and reported the winner), **non-normality** (returns are skewed and fat-tailed), and **insufficient track records** (two years of data proves nothing).

The `quantlite.forensics` module implements Lopez de Prado's framework for honest backtesting. It provides five tools that every quantitative analyst should run before trusting a backtest result:

1. **Deflated Sharpe Ratio** corrects for the number of strategies tested
2. **Probabilistic Sharpe Ratio** accounts for estimation error and non-normality
3. **Haircut Sharpe Ratio** applies conservative adjustments
4. **Minimum Track Record Length** tells you how much data you actually need
5. **Signal Decay** measures how quickly alpha disappears

## API Reference


!!! note "Per period or annualised"
    These functions work in per-period Sharpe ratios, as the formulas are
    defined. People quote Sharpe ratios annualised. Pass
    `periods_per_year` (252 for daily data, 52 weekly, 12 monthly) and an
    annualised figure is converted for you. Passing an annualised figure
    without it is the most common way to get a flattering answer, so a
    per-period Sharpe above 1 over 100 or more observations draws a warning.

### `deflated_sharpe_ratio`

```python
deflated_sharpe_ratio(
    observed_sharpe: float,
    n_trials: int,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float
```

Adjusts the observed Sharpe ratio for the number of strategies tried (multiple testing bias). Returns the probability that the best strategy's Sharpe is genuine after accounting for how many strategies were tested.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `observed_sharpe` | float | Best observed Sharpe ratio among all trials |
| `n_trials` | int | Number of independent strategy trials conducted |
| `n_obs` | int | Number of return observations per trial |
| `skewness` | float | Skewness of returns (default 0) |
| `kurtosis` | float | Kurtosis of returns (default 3, i.e. normal) |

**Returns:** Probability in [0, 1] that the observed Sharpe is genuine.

**Example:**

```python
from quantlite.forensics import deflated_sharpe_ratio

# You tried 50 strategies on a year of daily data; the best had an
# annualised Sharpe of 1.8.
dsr = deflated_sharpe_ratio(
    observed_sharpe=1.8,
    n_trials=50,
    n_obs=252,
    periods_per_year=252,
)
print(f"Probability Sharpe is genuine: {dsr:.2%}")
# Probability Sharpe is genuine: 31.62%
# Below 95%: the "best" of fifty is most likely the luckiest of fifty.
```

![Deflated Sharpe](images/deflated_sharpe.png)

### `probabilistic_sharpe_ratio`

```python
probabilistic_sharpe_ratio(
    observed_sharpe: float,
    benchmark_sharpe: float,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float
```

Computes the probability that the true Sharpe ratio exceeds a given benchmark, accounting for estimation error and non-normality of returns.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `observed_sharpe` | float | Observed (in-sample) Sharpe ratio |
| `benchmark_sharpe` | float | Benchmark Sharpe ratio to test against |
| `n_obs` | int | Number of return observations |
| `skewness` | float | Skewness of returns (default 0) |
| `kurtosis` | float | Kurtosis of returns (default 3) |

**Returns:** Probability in [0, 1] that the true Sharpe exceeds the benchmark.

**Example:**

```python
from quantlite.forensics import probabilistic_sharpe_ratio

# Two years of daily returns, annualised Sharpe 1.2. Is it genuinely above 0.5?
psr = probabilistic_sharpe_ratio(
    observed_sharpe=1.2,
    benchmark_sharpe=0.5,
    n_obs=504,
    skewness=-0.3,
    kurtosis=4.5,
    periods_per_year=252,
)
print(f"P(true Sharpe > 0.5): {psr:.2%}")
# P(true Sharpe > 0.5): 83.54%
```

### `haircut_sharpe_ratio`

```python
haircut_sharpe_ratio(
    observed_sharpe: float,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    method: str = "holm",
    *,
    n_trials: int | None = None,
    trial_sharpes: array-like | None = None,
    periods_per_year: float | None = None,
) -> float
```

The Sharpe ratio left after accounting for the search, by the method of
Harvey and Liu (2015). The Sharpe ratio becomes a t-statistic and a
two-sided p-value; the p-value is adjusted for the number of strategies
tried; the adjusted p-value is turned back into the Sharpe ratio that
would have earned it. The haircut is the difference.

Three adjustments are offered. Bonferroni multiplies the p-value by the
number of trials. Holm (1979) does the same for the best strategy and
less for the others. Benjamini, Hochberg and Yekutieli (2001) control the
share of false discoveries rather than the chance of any, so they are
lenient when many trials are genuinely good and strict when one stands
alone among noise.

Give the search as a count, `n_trials`, or as every strategy's Sharpe
ratio, `trial_sharpes`. With only a count, the strategy is taken to be
the best of trials that were otherwise noise: Holm then equals
Bonferroni, and BHY is its conservative bound.

```python
from quantlite.forensics import haircut_sharpe_ratio

# An annualised Sharpe of 1.5 over five years of daily data, the best of 50 tried
for method in ["bonferroni", "holm", "bhy"]:
    h = haircut_sharpe_ratio(1.5, 1260, method=method, n_trials=50, periods_per_year=252)
    print(f"{method:>10}: 1.50 -> {h:.2f}")
#  bonferroni: 1.50 -> 0.91
#        holm: 1.50 -> 0.91
#         bhy: 1.50 -> 0.59
```

The haircut grows with the search. The same 1.5, as the best of 1, 10,
100 and 1,000 strategies, is worth 1.50, 1.18, 0.78 and 0.10.

The methods part company when the trials are known. Suppose all fifty
were genuinely good, with Sharpe ratios spread from 1.2 to 1.6, and the
question is the weakest of them:

| Method | Haircut Sharpe of the 1.2 |
|---|---|
| Bonferroni | 0.40 |
| Holm | 0.87 |
| BHY | 0.95 |

Bonferroni treats every trial as a possible false alarm and cuts the
weakest by two thirds. Holm and BHY let a crowd of good strategies vouch
for each other.

The standard error is the one the rest of this module uses (Mertens,
2002), so fat tails and negative skew cut deeper, and the haircut agrees
with the probabilistic and deflated Sharpe ratios. Harvey and Liu use
`SR * sqrt(T)` for the t-statistic, which omits the `SR^2 / 2` term; the
two differ noticeably only for large per-period Sharpe ratios.

Called without `n_trials` or `trial_sharpes`, the function still returns
what earlier versions returned, fixed multiples of the Sharpe ratio
(0.50, 0.65 and 0.80), and warns: those factors were not Harvey and
Liu's method and ignored how many strategies were tried. They will be
removed.

### `min_track_record_length`

```python
min_track_record_length(
    observed_sharpe: float,
    benchmark_sharpe: float = 0.0,
    confidence: float = 0.95,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float
```

Computes the minimum number of observations required for the observed Sharpe ratio to be statistically significant at the given confidence level.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `observed_sharpe` | float | Observed Sharpe ratio |
| `benchmark_sharpe` | float | Benchmark to test against (default 0) |
| `confidence` | float | Confidence level (default 0.95) |
| `skewness` | float | Skewness of returns (default 0) |
| `kurtosis` | float | Kurtosis of returns (default 3) |

**Returns:** Minimum number of observations (float).

**Example:**

```python
from quantlite.forensics import min_track_record_length

# How many days of data do you need to trust an annualised Sharpe of 1.5?
n_min = min_track_record_length(observed_sharpe=1.5, periods_per_year=252)
years = n_min / 252
print(f"Minimum track record: {n_min:.0f} observations ({years:.1f} years)")
# Minimum track record: 305 observations (1.2 years)
```

![Minimum Track Record](images/min_track_record.png)

### `signal_decay`

```python
signal_decay(
    returns: array-like,
    signal: array-like,
    lags: sequence of int | None = None,
) -> dict
```

Analyses how alpha decays over time by computing the correlation between a trading signal and forward returns at increasing lags.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `returns` | array-like | Array of asset returns |
| `signal` | array-like | Array of signal values, same length as returns |
| `lags` | sequence of int | Lag values to test (default [1, 2, 3, 5, 10, 20]) |

**Returns:** Dictionary with keys:
- `half_life`: estimated half-life in periods (float or None)
- `decay_curve`: list of (lag, correlation) tuples
- `r_squared_curve`: list of (lag, r_squared) tuples

**Example:**

```python
import numpy as np
from quantlite.forensics import signal_decay

rng = np.random.default_rng(42)
returns = rng.normal(0.0005, 0.01, 500)
signal = np.roll(returns, 1) + rng.normal(0, 0.005, 500)

result = signal_decay(returns, signal)
print(f"Half-life: {result['half_life']:.1f} periods")
for lag, corr in result["decay_curve"]:
    print(f"  Lag {lag:2d}: correlation = {corr:.4f}")
```

![Signal Decay](images/signal_decay.png)

## Interpretation Guide

### Deflated Sharpe Ratio

| DSR Value | Interpretation |
|-----------|----------------|
| > 0.95 | Strong evidence the Sharpe is genuine |
| 0.80 - 0.95 | Moderate evidence; proceed with caution |
| 0.50 - 0.80 | Weak evidence; likely inflated by multiple testing |
| < 0.50 | The "best" strategy is almost certainly noise |

### When to Trust a Track Record

A track record deserves trust when **all** of the following hold:

1. **Sufficient length.** The track record exceeds `min_track_record_length` at 95% confidence.
2. **Deflation-robust.** The DSR remains above 0.95 after accounting for all strategies tested.
3. **Non-normality adjusted.** The PSR uses realistic skewness and kurtosis, not Gaussian defaults.
4. **Signal persistence.** `signal_decay` shows the alpha half-life exceeds the rebalancing frequency.

If any of these fail, the reported Sharpe is not evidence of skill.
