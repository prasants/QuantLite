# Tearsheet Reports

QuantLite's tearsheet engine generates professional portfolio reports from backtest results, with embedded charts and clean, print-friendly layouts following Stephen Few's visual design principles.

## Overview

![Tearsheet Preview](images/tearsheet_preview.png)

## Quick Start

```python
from quantlite import run_backtest
from quantlite.report import tearsheet

result = run_backtest(prices, allocator, config)
tearsheet(result, save="portfolio_report.html")
```

## API Reference

### `tearsheet(backtest_result, save, sections, title, commentary, *, freq=252)`

Generate a complete tearsheet report.

**Args:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `backtest_result` | `BacktestResult` | required | Backtest result with `portfolio_value` and optional `regime_labels` |
| `save` | `str` | `"tearsheet.html"` | Output path. Use `.html` for HTML, `.pdf` for PDF |
| `sections` | `list[str] \| None` | `None` (all but `factors`) | Sections to include |
| `title` | `str` | `"Portfolio Tearsheet"` | Report title |
| `commentary` | `str \| None` | `None` | Optional commentary paragraph |
| `freq` | `int` | `252` | Periods per year of the backtest (12 for monthly data). Every annualised figure uses it, and the report states it beside them |

**Returns:** HTML content as a string.

**Available sections:** `summary`, `risk`, `drawdown`, `monthly`, `rolling`, `regimes`, `factors`, `stress`

## Sections

### Executive Summary (`summary`)

Key metrics table: total return, annualised return, annualised volatility, Sharpe ratio, Sortino ratio, Calmar ratio, maximum drawdown, VaR (95%), and CVaR (95%).

```python
tearsheet(result, sections=["summary"], save="summary.html")
```

### Risk Metrics (`risk`)

VaR/CVaR comparison table at 95% and 99% confidence levels, plus a return distribution histogram with VaR and CVaR overlays.

```python
tearsheet(result, sections=["risk"], save="risk.html")
```

### Drawdown Analysis (`drawdown`)

Underwater chart showing drawdown over time, plus a table of the top 5 drawdowns ranked by depth with duration and recovery information.

```python
tearsheet(result, sections=["drawdown"], save="drawdown.html")
```

### Monthly Returns (`monthly`)

Heatmap of monthly returns by year and month, each column headed with its calendar month. A month's return is the period returns dated in it, compounded. The first month counts from the first value of the series, so the cells compound to the total return in the summary. Requires a `DatetimeIndex` on the portfolio value series and at least two calendar months.

```python
tearsheet(result, sections=["monthly"], save="monthly.html")
```

### Rolling Statistics (`rolling`)

Rolling Sharpe ratio and rolling annualised volatility charts. Default window is 63 periods (approximately one quarter).

```python
tearsheet(result, sections=["rolling"], save="rolling.html")
```

### Regime Analysis (`regimes`)

Per-regime metrics table showing the arithmetic mean return (annualised as mean times `freq`), volatility, and Sharpe ratio for each regime. This is not the compound annual return the summary prints, and the column is headed to say so. A return is paired with the label of the date it ends on: pass one label per portfolio value (the first is dropped) or one per return. Any other length raises `ValueError`. Requires `regime_labels` on the backtest result.

```python
tearsheet(result, sections=["regimes"], save="regimes.html")
```

### Historical Crises (`stress`)

The backtest replayed through every historical crisis its dates cover,
with the worst-fall chart and a table of return, worst fall and time to
recover. See [Historical Crises](historical_scenarios.md).

### Factor Exposure (`factors`)

Not in the default report. Factor exposure is a regression on factor
returns, which a backtest result does not carry; the section says so and
points to `quantlite.factors`.

## Customisation

### Custom Title and Commentary

```python
tearsheet(
    result,
    title="Momentum Strategy Q4 2025",
    commentary="Outperformed during the high-volatility regime.",
    save="report.html",
)
```

### Select Specific Sections

```python
tearsheet(
    result,
    sections=["summary", "risk", "drawdown", "monthly"],
    save="brief.html",
)
```

## HTML vs PDF

| Feature | HTML | PDF |
|---------|------|-----|
| Charts | Embedded matplotlib images | Embedded matplotlib images |
| File size | Larger (embedded charts) | Smaller |
| Print-friendly | Yes (via CSS) | Native |
| Dependencies | matplotlib | matplotlib (weasyprint optional) |

### PDF Generation

PDF output uses weasyprint when available for full-fidelity rendering. Without weasyprint, or without its system library (pango), a one-page placeholder PDF is written, a `UserWarning` says so, and the same sentence is printed on the page. Saving with an `.html` name gives the full report.

```bash
# Full PDF support (HTML reports need nothing extra)
pip install quantlite[pdf]
```

## Integration with Backtesting

```python
import numpy as np
import pandas as pd
from quantlite import run_backtest, BacktestConfig
from quantlite.report import tearsheet
from quantlite.data_generation import correlated_gbm

# Generate synthetic data: three uncorrelated assets, two years of daily prices
vols = np.array([0.15, 0.25, 0.10])
prices = correlated_gbm(
    S0_list=[100, 100, 100],
    mu_list=[0.08, 0.12, 0.06],
    cov_matrix=np.diag(vols**2),
    steps=504,
    rng_seed=1,
)
prices.index = pd.bdate_range("2023-01-02", periods=len(prices))

# Run backtest
config = BacktestConfig(initial_capital=100_000)

def equal_weight(ctx):
    names = list(ctx.current_prices.index)
    return {name: 1.0 / len(names) for name in names}

result = run_backtest(prices, equal_weight, config)

# Generate tearsheet
tearsheet(result, save="portfolio_report.html", title="Equal Weight Strategy")
```
