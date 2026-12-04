# Overfitting Detection

## Overview

The more strategies you test, the more likely your best one is a fluke.

This is not a philosophical concern. It is a mathematical certainty. If you test 100 random strategies on the same data, the best one will have a Sharpe ratio of roughly 2.0 purely by chance. The `quantlite.overfit` module provides rigorous tools to detect, quantify, and defend against backtest overfitting:

1. **TrialTracker** logs every strategy you test and estimates overfitting probability
2. **Probability of Backtest Overfitting (PBO)** via Combinatorially Symmetric Cross-Validation (CSCV)
3. **Multiple testing correction** adjusts p-values for the number of hypotheses tested
4. **Minimum backtest length** tells you how much data you need
5. **Walk-forward validation** tests strategies on genuinely out-of-sample data

## TrialTracker

The `TrialTracker` context manager logs every backtest trial and provides overfitting diagnostics. Use it to wrap any strategy search process.

```python
import numpy as np
from quantlite.overfit import TrialTracker

rng = np.random.default_rng(42)

with TrialTracker("momentum_search") as tracker:
    for lookback in [10, 20, 40, 60, 120]:
        returns = rng.normal(0.0003, 0.01, 500)  # simulated strategy returns
        sharpe = float(np.mean(returns) / np.std(returns) * np.sqrt(252))
        tracker.log(
            params={"lookback": lookback},
            sharpe=sharpe,
            returns=returns,
        )

    best = tracker.best_trial
    pbo = tracker.overfitting_probability()
    print(f"Best Sharpe: {best['sharpe']:.2f} (lookback={best['params']['lookback']})")
    print(f"Overfitting probability: {pbo:.2%}")
```

### TrialTracker API

**`TrialTracker(name: str = "unnamed")`**

- `log(params=None, sharpe=0.0, returns=None)` - Log a single trial
- `overfitting_probability(n_splits=10)` - PBO by CSCV, from the logged return series. Without return series there is nothing to compute; the old fallback, `1 - 1/n`, is still returned for compatibility but warns that it is a heuristic about the number of trials, not a probability
- `best_trial` - Property returning the trial with highest Sharpe

## Probability of Backtest Overfitting (CSCV)

```python
probability_of_backtest_overfitting(
    trial_returns: array-like,  # shape (n_trials, n_obs)
    n_splits: int = 10,
) -> dict
```

The combinatorially symmetric cross-validation of Bailey, Borwein, Lopez de Prado and Zhu (2017). The observations are cut into S consecutive blocks, and every way of choosing half of them as the training set is tried: C(10, 5) = 252 splits by default. In each split, the strategy with the best in-sample Sharpe ratio is found, and its Sharpe ratio on the other half is ranked among all the strategies'. PBO is the share of splits in which that out-of-sample rank is at or below the median: how often picking the in-sample winner did no better than a coin.

**Returns:** a dict, which also explains itself (`result.explain()`), with keys:
- `pbo`: probability of backtest overfitting, in [0, 1]
- `n_combinations`: number of train/test splits
- `n_trials`: number of strategies
- `logits`: per split, the logit of the in-sample winner's out-of-sample relative rank; at or below zero means the bottom half
- `rank_correlations`: per split, the Spearman correlation between in-sample and out-of-sample Sharpe ratios across all strategies, a diagnostic

**Changed in 1.12.** Earlier versions reported as `pbo` the share of splits in which the rank correlation across all strategies was negative. That is a different statistic, and it overstated overfitting when a few genuinely good strategies sat among many poor ones: with one real edge among 49 strategies of noise it averaged 0.27, against about 0.10 for the published PBO. `rank_correlations` is still returned.

**One sample is noisy.** PBO is estimated from one history, and the splits all share it. Across 200 samples of 50 strategies of pure noise, 500 observations each, PBO averaged 51%, as it should; but one sample in ten came in below 28% and one in ten above 76%. Read it alongside the deflated Sharpe ratio, not instead of it.

**Example:**

```python
import numpy as np
from quantlite.overfit import probability_of_backtest_overfitting

rng = np.random.default_rng(42)
# 20 random strategies, 1000 observations each
trial_returns = rng.normal(0, 0.01, (20, 1000))

result = probability_of_backtest_overfitting(trial_returns, n_splits=10)
print(f"PBO: {result['pbo']:.2%}")
print(f"Combinations tested: {result['n_combinations']}")
```

![Overfitting Trials](images/overfitting_trials.png)

## Multiple Testing Correction

```python
multiple_testing_correction(
    p_values: array-like,
    method: str = "bhy",
) -> numpy.ndarray
```

Adjusts p-values for the number of hypotheses tested. Supports three methods:

| Method | Description | Conservatism |
|--------|-------------|--------------|
| `"bonferroni"` | Multiply by number of tests | Most conservative |
| `"holm"` | Step-down procedure | Moderate |
| `"bhy"` | Benjamini-Hochberg-Yekutieli | Least conservative |

**Example:**

```python
from quantlite.overfit import multiple_testing_correction

raw_p = [0.01, 0.04, 0.03, 0.15, 0.005]
adjusted = multiple_testing_correction(raw_p, method="bhy")
print("Raw p-values:     ", [f"{p:.3f}" for p in raw_p])
print("Adjusted p-values:", [f"{p:.3f}" for p in adjusted])
```

## Minimum Backtest Length

```python
min_backtest_length(
    sharpe: float,
    confidence: float = 0.95,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    *,
    periods_per_year: float | None = None,
) -> float
```

Computes the minimum number of observations needed for a given Sharpe ratio to be above zero at the stated confidence. It is `min_track_record_length` against a zero benchmark (Bailey and Lopez de Prado, 2012, eq. 13). The Sharpe ratio is per period unless `periods_per_year` is given, in which case it is treated as annualised and converted. Before QuantLite 1.13 the formula used excess kurtosis over 4 and omitted the leading 1, so at a per-period Sharpe of 1.0 it returned 2.71 where 5.06 is right.

**Example:**

```python
from quantlite.overfit import min_backtest_length

n_min = min_backtest_length(sharpe=1.0, confidence=0.95, periods_per_year=252)
print(f"Need at least {n_min:.0f} observations ({n_min/252:.1f} years)")
```

## Walk-Forward Validation

```python
walk_forward_validate(
    returns: array-like,
    strategy_fn: callable,
    window: int,
    step: int,
    expanding: bool = False,
) -> dict
```

Iterates through the return series using a rolling (or expanding) window, calling `strategy_fn` on the training window to obtain weights, then evaluating performance on the subsequent test window.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `returns` | array-like | 1D array of asset returns |
| `strategy_fn` | callable | Takes training returns, returns a scalar (applied to every test period) or one weight per test period (applied period by period). Any other length raises `ValueError` |
| `window` | int | Training window size |
| `step` | int | Test window size (step forward per fold) |
| `expanding` | bool | If True, use expanding window (default False) |

**Returns:** Dictionary with keys:
- `folds`: list of per-fold dicts with train/test indices, test_return, weight
- `aggregate_return`: total return across all test folds
- `n_folds`: number of folds evaluated
- `mean_fold_return`: mean return per fold

**Example:**

```python
import numpy as np
from quantlite.overfit import walk_forward_validate

rng = np.random.default_rng(42)
returns = rng.normal(0.0003, 0.01, 1000)

def momentum_strategy(train_returns):
    """Go long if recent trend is positive, else flat."""
    return 1.0 if np.mean(train_returns) > 0 else 0.0

result = walk_forward_validate(
    returns, momentum_strategy, window=200, step=50,
)
print(f"Folds: {result['n_folds']}")
print(f"Mean fold return: {result['mean_fold_return']:.4f}")
```

![Walk-Forward Validation](images/walk_forward.png)

## Interpretation Guide

### PBO Values

| PBO | Interpretation |
|-----|----------------|
| < 0.10 | Low overfitting risk; strategy selection appears robust |
| 0.10 - 0.30 | Moderate risk; further validation recommended |
| 0.30 - 0.50 | High risk; in-sample performance is likely inflated |
| > 0.50 | The best in-sample strategy is more likely to underperform than outperform out-of-sample |

### Red Flags

Watch for these warning signs:

- **PBO > 0.50**: Your strategy selection process is worse than random. The "best" strategy in-sample is more likely to be the worst out-of-sample.
- **Many trials, few observations**: Testing 100 strategies on 2 years of daily data is almost guaranteed to produce a spurious winner.
- **Walk-forward folds mostly negative**: If out-of-sample performance is consistently poor across folds, the in-sample result is not predictive.
- **Rank correlations mostly negative**: CSCV rank correlations below zero across most combinations indicate severe overfitting.
