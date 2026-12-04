# Benchmarking Suite

## Overview

The benchmarking suite answers one question: when a model states a loss
that should be exceeded one day in a thousand, how often is it exceeded?
Three VaR models are estimated on the same sample, scored on the same later
days, and compared at 95%, 99% and 99.9%. At 95% their breach rates are
within a third of the stated rate of one another. At 99.9% the Gaussian
model is breached five to seven times as often as it says and the other two
no more than 1.5 times, so that is where the choice of model matters.

Three suites are provided:

1. **Head-to-Head Comparisons**: breaches against the stated rate for a
   Gaussian, a historical and an EVT VaR on two simulated return series,
   plus a four-method portfolio comparison (Sharpe ratio, drawdown, VaR).
2. **Tail Event Backtesting**: the same three models estimated on the
   years before five real crises and counted against the crisis days. See
   [Tail Event Analysis](tail_event_analysis.md).
3. **Speed Benchmarks**: computation time across data sizes from 100 to
   100K observations.

## How To Run

### Quick Start

```python
import quantlite as ql

# Run all benchmarks (200 simulations per dataset and per crisis; about 20 seconds)
report = ql.benchmark.run_benchmarks()

# Save results as JSON
report.to_json("benchmark_results.json")
```

### Selective Benchmarks

```python
from quantlite.benchmark import run_benchmarks

# Only speed benchmarks at specific sizes
report = run_benchmarks(
    include=["speed"],
    sizes=[1_000, 10_000, 50_000],
)
```

### Fewer Simulations

`n_trials` sets the number of independent simulations behind every
coverage figure. Fewer trials run faster and move the figures by their
sampling error.

```python
from quantlite.benchmark import run_comparison

result = run_comparison(["sp500"], n_trials=50)[0]
for row in result.coverage:
    print("{method:<34} {confidence:>6.1%}  {breach_ratio:5.2f}x".format(**row))
```

### Generate Charts

```bash
python examples/run_benchmarks.py
```

This runs every suite with its defaults, prints the coverage tables, and
writes the charts and `benchmark_results.json` to `docs/images/`.

## Methodology

### Datasets

All comparisons use simulated data with controlled statistical properties:

- **S&P 500 style daily returns**: stationary Student-t with 5 degrees of
  freedom, scaled to a daily standard deviation of 1% (about 16% a year),
  plus a drift of 0.03% a day.
- **Emerging market style daily returns**: stationary Student-t with 3
  degrees of freedom, scaled to a daily standard deviation of 1.5%, plus the
  same drift. The tails are heavier.
- **Multi-asset portfolio**: correlated equity, bond, gold and crypto
  returns, with stress days mixed in at 8% of the sample.

Each Student-t series is scaled by the standard deviation of its own
distribution, `sqrt(df / (df - 2))`, so the stated daily volatility is the
volatility of the series.

### Protocol

For each single-series dataset the suite runs 200 independent trials. A
trial simulates 5,040 days from its own seed, estimates every method on the
first 2,520 days and counts breaches in the last 2,520 days, which no method
has seen. A breach is a day with a return below the VaR. Breaches are pooled
over the trials, and the figure reported is the pooled breach rate divided by
the stated rate (the tail probability, 0.05, 0.01 or 0.001). A ratio of 1 is
a model that is exceeded exactly as often as it says.

The multi-asset comparison is one split: the first half of the data trains,
the second half scores, at 95%.

An unknown dataset name raises `ValueError`.

### Models

All three VaR models use the whole 2,520-day estimation sample:

- **Gaussian VaR**: the sample mean plus the sample standard deviation times
  the normal quantile.
- **Historical VaR**: the empirical quantile of the sample,
  `value_at_risk(returns, alpha, "historical")`.
- **QuantLite EVT VaR**: peaks over threshold. A Generalised Pareto
  distribution is fitted to the losses beyond the 90th percentile and VaR is
  read from the fitted tail, `value_at_risk(returns, alpha, "evt")`.

### Portfolio Methods

Baseline methods are implemented within the benchmark module (no external
dependencies required):

- **Gaussian MVO** (PyPortfolioOpt-style): mean-variance optimisation
  assuming normal returns, long only.
- **Inverse Volatility**: weights proportional to one over each asset's
  volatility.
- **Simple Risk Parity** (Riskfolio-Lib-style): equal risk contribution, from
  `quantlite.portfolio.optimisation.risk_parity_weights`.
- **QuantLite Inverse CVaR**: weights proportional to one over each asset's
  own historical CVaR.

## Results

### VaR Accuracy

Breaches as a multiple of the stated rate, pooled over 200 simulations of
2,520 test days. A ratio of 1.0 is exact; above 1 the model understates
risk.

| Dataset | Method | 95% | 99% | 99.9% |
|---|---|---|---|---|
| S&P 500 style | Gaussian | 0.87 | 1.49 | 5.09 |
| S&P 500 style | Historical | 1.01 | 1.02 | 1.18 |
| S&P 500 style | EVT | 1.01 | 0.95 | 1.08 |
| Emerging market style | Gaussian | 0.69 | 1.50 | 6.94 |
| Emerging market style | Historical | 1.00 | 1.04 | 1.46 |
| Emerging market style | EVT | 1.00 | 1.01 | 1.27 |

![VaR Accuracy](images/var_accuracy.png)

At 95% the historical and EVT models are at the stated rate and the
Gaussian model is breached less often than it says (0.87 and 0.69). At 99%
the Gaussian model is breached about 1.5 times as often as it says. At
99.9% it is breached five to seven times as often, while the historical and
EVT models stay within 1.5. The EVT model is closest to the stated rate in
both series at 99.9%. With 2,520 days the 99.9% historical quantile rests on
the worst two or three days, which is why it runs above the EVT figure.

The table is one seed (42), so anyone can reproduce it. A 99.9% ratio from
200 simulations moves with the seed, with a standard deviation of about 0.1
(measured over 12 seeds). Over 1,000 simulations the 99.9% ratios are 5.3
and 6.8 for the Gaussian model, about 1.35 on both series for the
historical, and 1.2 on both for the EVT: the seed-42 figure of 1.08 for the EVT model on the first
series is at the low end of that spread.

### Portfolio Methods

One split of the multi-asset data, scored on the second half.

| Method | Sharpe ratio | Maximum drawdown | 95% VaR breach rate |
|---|---|---|---|
| Gaussian MVO | 0.58 | -28.2% | 1.5% |
| Inverse Volatility | 1.05 | -15.0% | 1.5% |
| Simple Risk Parity | 1.12 | -14.3% | 1.5% |
| QuantLite Inverse CVaR | 1.02 | -16.1% | 4.9% |

![Method Comparison](images/method_comparison.png)

The three baselines state a Gaussian 95% VaR. The QuantLite portfolio
states an EVT VaR and is breached 4.9% of the days against the 5% it says.

### Risk Estimation Scatter

Each point is a method at the 95% level. The x value is the stated loss,
`|VaR|`. The y value is `|VaR|` multiplied by the observed breach rate over
the stated rate. Points on the 45-degree line are exceeded exactly as often
as stated; points below the line are exceeded less often than stated (the
method is cautious), and points above are exceeded more often.

![Risk Estimate Scatter](images/risk_estimate_scatter.png)

### Speed

On 10,000 observations QuantLite's VaR and CVaR functions take one and a half
to two times as long as the bare numpy calls (they check their input first),
well under a millisecond either way, and its EVT fit takes the same time as
a direct scipy fit, about 5 ms. The timings behind the charts are in
`benchmark_results.json` and depend on the machine.

![Speed Comparison](images/speed_comparison.png)

![Scaling](images/scaling.png)

### Summary

![Benchmark Summary](images/benchmark_summary.png)

## Limits

The data are simulated. The two series are Student-t draws
with the stated degrees of freedom, and the crisis paths are simulated to the
measured moments of real windows (see [Tail Event Analysis](tail_event_analysis.md)).
They show how the models behave when the tail is as heavy as stated. The
replay of real windows is `quantlite.scenarios`, described in
[Historical Scenarios](historical_scenarios.md). The speed figures depend on
the machine.

## What You Can Do With The Result

- Choose the far-tail model by its breach ratio: at 99% and 99.9% the
  Gaussian VaR understates risk by a factor of 1.5 to 7, and the EVT VaR
  states a loss that is exceeded about 1.2 times as often as it says at
  99.9% and as often as it says at 99%.
- Read a Gaussian 99.9% VaR as a loss exceeded five to seven times more often
  than the label says, and size limits and capital from the EVT VaR instead.
- Test your own estimator the same way: simulate, estimate on one window,
  count breaches on the next, and compare the ratio with 1.

## API Reference

::: quantlite.benchmark.runner.run_benchmarks
::: quantlite.benchmark.runner.BenchmarkReport
::: quantlite.benchmark.compare.run_comparison
::: quantlite.benchmark.compare.ComparisonResult

## Example Usage

```python
import quantlite as ql
from quantlite.viz.benchmark import plot_var_accuracy, plot_benchmark_summary

# Run everything
report = ql.benchmark.run_benchmarks(seed=42)

# Print the VaR accuracy rows: breaches over the stated rate at each level
for row in report.summary:
    if row["category"] == "VaR Accuracy":
        print("{dataset}: {method}, {alpha:.1%} tail, ratio={value:.2f}".format(**row))

# Draw the coverage chart and the summary dashboard
fig = plot_var_accuracy(report.comparison_results)
fig.savefig("var_accuracy.png", bbox_inches="tight", dpi=150)

fig = plot_benchmark_summary(
    report.comparison_results,
    report.crisis_results,
    report.speed_results,
)
fig.savefig("benchmark_summary.png", bbox_inches="tight", dpi=150)
```
