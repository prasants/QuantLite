# Tail Event Analysis

## Overview

The tail event analysis sets VaR models, fitted to the years before a
crisis, against the crisis itself. The question it answers: **how far beyond
each model's stated worst case did the crisis go?**

Each crisis is specified by figures measured from the daily closes of one
index over one window, so its volatility, skewness, kurtosis and worst day
come from one real sample and hold together. The three years before the
window are measured the same way and give the pre-crisis sample. For each
crisis the analysis runs 200 independent trials. A trial simulates a
pre-crisis sample and a crisis path, estimates three models on the whole
pre-crisis sample, and counts the crisis days that fall below each model's
VaR. Every model sees the same sample and the same days, at 95%, 99% and
99.9%.

## Crisis Periods

Each section gives the source, the window (from the last close before the
crisis to the trough close), the number of daily returns, and the measured
figures: annualised volatility, mean daily return, worst day, skewness and
excess kurtosis. Run `python examples/measure_crisis_specifications.py` to
recompute them from the sources and print them beside the figures held in
`quantlite.benchmark.tail_events.CRISES`.

### Global Financial Crisis (2008)

- **Source**: S&P 500, unadjusted daily closes
- **Window**: 2007-10-09 to 2009-03-09, 355 returns, 252 periods a year
- **Annualised volatility**: 38.01%
- **Mean daily return**: -0.207%
- **Worst day**: -9.03% (2008-10-15)
- **Skewness**: 0.16; **excess kurtosis**: 4.01

Lehman Brothers' collapse triggered a global credit freeze. The pre-crisis
sample (756 returns before 2007-10-09) has 11.40% volatility, so the crisis
volatility is more than three times what the models were estimated on.

To check these figures, run `python examples/measure_crisis_specifications.py`; it
prints them beside the figures measured from the source.

### Taper Tantrum (2013)

- **Source**: iShares MSCI Emerging Markets ETF (EEM), unadjusted daily closes
- **Window**: 2013-05-21 to 2013-06-24, 23 returns, 252 periods a year
- **Annualised volatility**: 24.69%
- **Mean daily return**: -0.725%
- **Worst day**: -4.48% (2013-06-20)
- **Skewness**: -0.22; **excess kurtosis**: -0.01

The Fed's signal to taper quantitative easing caused a sharp sell-off in
emerging markets. The pre-crisis sample has 24.91% volatility, the same as the
window, so this was a bad month inside the same regime.

To check these figures, run `python examples/measure_crisis_specifications.py`; it
prints them beside the figures measured from the source.

### COVID Crash (2020)

- **Source**: S&P 500, unadjusted daily closes
- **Window**: 2020-02-19 to 2020-03-23, 23 returns, 252 periods a year
- **Annualised volatility**: 79.84%
- **Mean daily return**: -1.663%
- **Worst day**: -11.98% (2020-03-16)
- **Skewness**: 0.22; **excess kurtosis**: -0.08

The fastest fall into a bear market in the S&P 500's history. The pre-crisis sample has 12.94%
volatility, so the window is six times as volatile as the years before it.

To check these figures, run `python examples/measure_crisis_specifications.py`; it
prints them beside the figures measured from the source.

### Crypto Winter (2022)

- **Source**: Bitcoin, Coinbase daily close (FRED CBBTCUSD)
- **Window**: 2021-11-08 to 2022-11-21, 378 returns, 365 periods a year
- **Annualised volatility**: 65.92%
- **Mean daily return**: -0.324%
- **Worst day**: -16.15% (2022-06-13)
- **Skewness**: -0.31; **excess kurtosis**: 3.50

The collapse of Terra-Luna and then of FTX spread across the crypto
market. The pre-crisis sample (1,095 returns, three calendar
years) has 77.62% volatility, higher than the window, so the models were
estimated on a market that was already more volatile than the crisis.

To check these figures, run `python examples/measure_crisis_specifications.py`; it
prints them beside the figures measured from the source.

### SVB Collapse (2023)

- **Source**: SPDR S&P Regional Banking ETF (KRE), unadjusted daily closes
- **Window**: 2023-03-08 to 2023-05-04, 40 returns, 252 periods a year
- **Annualised volatility**: 56.21%
- **Mean daily return**: -1.104%
- **Worst day**: -12.31% (2023-03-13)
- **Skewness**: -0.83; **excess kurtosis**: 1.15

Silicon Valley Bank's failure triggered a regional banking crisis. The
pre-crisis sample has 41.81% volatility.

To check these figures, run `python examples/measure_crisis_specifications.py`; it
prints them beside the figures measured from the source.

### Pre-Crisis Samples

| Crisis | Returns | Annualised volatility | Mean daily return | Skewness | Excess kurtosis |
|---|---|---|---|---|---|
| GFC 2008 | 756 | 11.40% | 0.046% | -0.26 | 2.01 |
| Taper 2013 | 756 | 24.91% | 0.030% | -0.26 | 3.17 |
| COVID 2020 | 756 | 12.94% | 0.052% | -0.61 | 5.12 |
| Crypto 2022 | 1,095 | 77.62% | 0.299% | -0.43 | 8.71 |
| SVB 2023 | 756 | 41.81% | 0.071% | 0.07 | 5.69 |

## Methodology

For each crisis and each of 200 trials:

1. **Pre-crisis sample**: a Fleishman power-method sample of the
   pre-crisis length with the pre-crisis mean, volatility, skewness and
   excess kurtosis. These are population moments; the sample moments differ by
   sampling error, as a real three-year sample would.
2. **Crisis path**: a path of the window's length with exactly the
   specified mean and volatility (sample standard deviation, `ddof=1`, equal
   to the annualised volatility over the square root of the periods per year),
   and exactly the named worst day as its minimum. Skewness and kurtosis come
   from the same power method and are matched approximately; over 300 seeds
   the 10th to 90th percentile band of the simulated skewness and excess
   kurtosis holds the specified value in every crisis:

   | Crisis | Skewness band | Excess kurtosis band |
   |---|---|---|
   | GFC 2008 | -0.09 to 0.86 | 1.48 to 5.53 |
   | Taper 2013 | -0.82 to -0.13 | -0.27 to 0.55 |
   | COVID 2020 | -0.35 to 0.42 | -0.80 to 0.48 |
   | Crypto 2022 | -0.71 to 0.08 | 1.85 to 4.36 |
   | SVB 2023 | -1.33 to -0.70 | 0.85 to 2.02 |

3. **Three models**, each estimated on the whole pre-crisis sample: the
   Gaussian (mean plus standard deviation times the normal quantile), the
   historical (empirical quantile) and the EVT (peaks over threshold, a
   Generalised Pareto tail fitted beyond the 90th percentile).
4. **Counting**: a breach is a crisis day below the VaR. Breaches are pooled
   over the trials, so the 2008 figures rest on 200 times 355 days.
5. **Pass or fail**: a model passes if its pooled breach rate is at most
   `alpha * tolerance` (the default tolerance is 2, so 0.2% at 99.9%). A
   23-day window gives 4,600 crisis days over 200 trials and 4.6 breaches
   at the stated rate, so a flag near its threshold (the Gaussian model in
   2013) changes with the seed; raise `n_trials` for a firmer answer.

`crises` takes keys of `CRISES`, `CrisisSpec` objects of your own, or both.
An unknown key raises `KeyError` and lists the valid keys; a specification
that cannot be simulated raises `ValueError` naming the field.

## Results

### Breaches Against The Stated Rate

Breaches as a multiple of the stated rate, Gaussian / historical / EVT,
pooled over 200 trials. A ratio of 1 is a model exceeded as often as it
says.

| Crisis | 95% | 99% | 99.9% |
|---|---|---|---|
| GFC 2008 | 6.27 / 6.24 / 6.21 | 23.11 / 19.43 / 19.09 | 160.14 / 105.51 / 95.99 |
| Taper 2013 | 2.31 / 2.31 / 2.33 | 5.24 / 3.30 / 3.33 | 1.09 / 0.00 / 0.00 |
| COVID 2020 | 10.56 / 10.54 / 10.50 | 48.11 / 43.57 / 43.48 | 430.43 / 329.13 / 302.17 |
| Crypto 2022 | 0.85 / 0.97 / 0.96 | 1.51 / 0.65 / 0.65 | 6.04 / 0.20 / 0.05 |
| SVB 2023 | 3.19 / 3.54 / 3.47 | 8.71 / 6.35 / 5.97 | 45.88 / 18.38 / 12.87 |

At 95% the three models are within about 15% of one another in every
crisis. They part at 99.9%.

The order of the models at 99.9% follows from how they are built and is the
same in every crisis. All three are fitted to the same pre-crisis sample.
That sample has fat tails, so the EVT model, which fits the tail, states a
deeper 99.9% loss than the Gaussian model: 1.3 to 1.9 times deeper in these
five crises. A deeper loss is breached less often on the same days. Whether
the deeper figure is the right one is settled by the coverage study in
[Benchmarks](benchmarks.md), on data where the true tail is known: there
the Gaussian 99.9% VaR is breached five to seven times as often as it
states and the EVT VaR about 1.2 times. This page shows what that
difference was worth in five crises.

### The Worst Day Against The 99.9% VaR

The median 99.9% VaR across trials, and the named worst day as a multiple of
it (how many times the model's stated loss the worst day was).

| Crisis | Worst day | Gaussian VaR | Historical VaR | EVT VaR | Worst day / Gaussian | Worst day / historical | Worst day / EVT |
|---|---|---|---|---|---|---|---|
| GFC 2008 | -9.03% | -2.18% | -2.80% | -2.94% | 4.14 | 3.23 | 3.07 |
| Taper 2013 | -4.48% | -4.77% | -6.49% | -6.92% | 0.94 | 0.69 | 0.65 |
| COVID 2020 | -11.98% | -2.45% | -3.77% | -4.20% | 4.88 | 3.18 | 2.85 |
| Crypto 2022 | -16.15% | -12.31% | -21.12% | -23.52% | 1.31 | 0.76 | 0.69 |
| SVB 2023 | -12.31% | -8.05% | -11.62% | -12.67% | 1.53 | 1.06 | 0.97 |

![Crisis VaR Comparison](images/crisis_var_comparison.png)

### Reading The Table

**The worst day stayed inside the EVT model's 99.9% loss in three crises of
five, and inside the Gaussian model's in one.** In 2013, 2022 and 2023 the
worst day was 0.65, 0.69 and 0.97 times the EVT figure. Against the
Gaussian figure it was 0.94, 1.31 and 1.53 times: the 2022 fall of 16.2% in
a day was a third beyond a 99.9% loss that the Gaussian model put at 12.3%,
when the 99.9% quantile of the three years before was 21%.

**A change of regime breaches every model.** In 2008 and 2020 volatility
rose to 3.3 and 6.2 times its level of the three years before. The worst
day was 3.1 and 2.9 times the EVT 99.9% loss and 4.1 and 4.9 times the
Gaussian one, and every model was breached on tens to hundreds of times
its stated rate. No model fitted to calm years states the loss of a regime
it has not seen; the EVT figure was the nearer of the two.

**A breach ratio below 1 is not a prize.** In 2022 the EVT model was
breached at 0.05 times its stated rate. Bitcoin was less volatile in the
fall (65.9%) than in the three years before it (77.6%), so a model fitted
to those years is breached less often than it states. A model is judged on
whether it is breached as often as it says, which the coverage study
measures; the crisis table shows the size of the surprise.

### VaR Violations

One simulated path (the first trial's) against the Gaussian and EVT VaR at
99.9%. Each line is the median VaR across the 200 trials, and each dot is a
day of this path below a line; the pooled counts over all trials are in the
table above.

![VaR violations in the 2008 GFC](images/var_violations_gfc_2008.png)

![VaR violations in the 2020 COVID crash](images/var_violations_covid_2020.png)

### Crisis Timelines

Cumulative loss paths with VaR envelopes (the daily VaR times the square root
of the number of days):

![Crisis Timelines](images/crisis_timeline.png)

## Limits

The data are simulated to the measured moments of the named windows. The
replay of real windows day by day is `quantlite.scenarios`, described in
[Historical Scenarios](historical_scenarios.md). A simulated path has the
window's mean, volatility and worst day exactly and its skewness and
kurtosis approximately. The figures are pooled over 200 trials from one
seed; a 99.9% ratio for a 23-day window rests on a handful of breaches and
moves with the seed.

## What You Can Do With The Result

- Take the 99.9% loss from the EVT model. Fitted to the same data it is 1.3
  to 1.9 times the Gaussian figure, the coverage study shows it is the one
  breached about as often as stated, and in three of these five crises the
  worst day stayed inside it.
- Treat any 99.9% VaR estimated on calm years as a floor. In 2008 and 2020
  the worst day was 2.9 to 4.9 times that figure, so size stress limits from
  scenarios (`quantlite.scenarios`) as well.
- Read `worst_over_var` in each coverage row as the multiple of its stated loss
  that the worst day reached. A value above 1 means the model's stated loss
  was smaller than the worst day.
- Run the backtest on your own window: build a `CrisisSpec` from your own
  measured figures and pass it in `crises`.

```python
from quantlite.benchmark.tail_events import CrisisSpec, run_tail_event_analysis

mine = CrisisSpec(
    name="My Window", key="my_window", year=2024, duration_days=30,
    annualised_vol=0.40, worst_daily_loss=-0.08, skewness=-0.2,
    kurtosis_excess=1.0, description="Thirty days measured from my own closes.",
    mean_daily_return=-0.004, pre_crisis_vol=0.18,
)
result = run_tail_event_analysis([mine], n_trials=50)[0]
for row in result.coverage:
    if row["alpha"] == 0.001:
        print("{:<10} 99.9% VaR {:.2%}; worst day {:.2f} times it".format(
            row["method"], row["var"], row["worst_over_var"]))
```

## API Reference

::: quantlite.benchmark.tail_events.run_tail_event_analysis
::: quantlite.benchmark.tail_events.CrisisResult
::: quantlite.benchmark.tail_events.CrisisSpec

## Example Usage

```python
from quantlite.benchmark.tail_events import run_tail_event_analysis

# Analyse specific crises at the default 99.9% level (50 trials for speed)
results = run_tail_event_analysis(
    crises=["gfc_2008", "covid_2020"],
    n_trials=50,
)

for r in results:
    print("{} ({}), {:.1%} VaR, {} trials:".format(
        r.crisis_name, r.year, 1 - r.alpha, r.n_trials))
    print("  Gaussian violation rate:   {:.1%}".format(r.gaussian_violation_rate))
    print("  Historical violation rate: {:.1%}".format(r.historical_violation_rate))
    print("  EVT violation rate:        {:.1%}".format(r.evt_violation_rate))
    print("  Gaussian pass: {}, EVT pass: {}".format(r.gaussian_pass, r.evt_pass))
    for row in r.coverage:
        if row["alpha"] == 0.01:
            print("  {:<10} 99% breaches {:6.2f}x the stated rate; worst day {:.2f}x its VaR".format(
                row["method"], row["breach_ratio"], row["worst_over_var"]))
```

## Key Takeaways

1. **At 95% the models differ little.** In every crisis the three breach
   ratios are within about 15% of one another (6.27, 6.24 and 6.21 in 2008).
   Once every model shares one estimation sample, the choice shows in the far
   tail.
2. **The worst day stayed inside the EVT 99.9% loss in three crises of
   five, and inside the Gaussian one in one.** Fitted to the same years, the
   EVT model states a loss 1.3 to 1.9 times deeper.
3. **A change of regime breaches every model.** The 2008 and 2020 worst days
   were 2.9 to 4.9 times the 99.9% VaR of every model.
