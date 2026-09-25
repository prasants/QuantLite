# Changelog

All notable changes to QuantLite are documented here.

---

## v1.12: Numbers You Can Check

This release checks QuantLite's numbers against their published
definitions, and fixes what did not match. Every fix that changes a
number was shown with evidence first; where removing old behaviour would
break callers, it remains, with a warning. Alongside the fixes: historical
crises replayed on your own data, dynamic correlation, a ruin calculator,
and results that explain themselves.

### Behaviour changes at a glance

Numbers that change, and why; details in the sections below.

- The probabilistic and deflated Sharpe ratios and the minimum track
  record use Mertens' standard error, which is larger: significance was
  overstated, required track records understated.
- `probability_of_backtest_overfitting` is now the published CSCV
  statistic, and `honesty_check`'s verdict with it.
- `correlation_breakdown_test` accounts for the selection effect; the old
  test found breakdowns under constant correlation.
- `regime_filtered_backtest` uses a one-period lag, removing look-ahead;
  `lag=0` restores the old timing.
- `regime_integration.regime_transition_risk` gives the chance of
  entering a worse regime within k steps, not of being in one at step k.
- `simulation_summary`'s `probability_of_ruin` counts paths that touched
  each loss, not only those that ended there (the old figure is
  `probability_of_terminal_loss`).
- Maximum drawdown counts a loss in the first period.
- `lindy_estimate`'s `lower_bound` is the lower bound (the old value is
  `upper_bound`); `fourth_quadrant` judges its tail ratio against the
  normal value.
- `backtest(rebalance="weekly" | "monthly")` rebalances as named; the
  default is now `"daily"`, which is what every call already got.
- `ql.fetch` keeps every Monday for equities next to bitcoin, and keeps
  Tokyo closes on their Tokyo dates.
- `stress_test(..., returns=...)` no longer inflates shocks.
- Old numbers kept, with a warning: `haircut_sharpe_ratio` without a
  trial count, `trade_analysis` without prices,
  `TrialTracker.overfitting_probability` without returns.
- Unchanged: the QLS-1.0 Score, so issued scores still verify.

### Reference results (`quantlite.reference_check`)

- Reproduces 19 published results in about a second, offline, with the
  same public functions users call: the worked example of the deflated
  Sharpe ratio paper, the probabilistic Sharpe and minimum track record
  examples of the Sharpe ratio frontier paper, exact order statistics,
  normal tail constants, Kelly (1956), and Parkinson (1980). Shows the
  published value, QuantLite's value, and the difference; agreement is
  judged to one unit of the last printed digit. `python -m
  quantlite.reference` exits non-zero on any failure, for use in CI.

### Historical crises (`quantlite.scenarios.replay`)

- Twelve named crises, from the dot-com bust to the 2025 tariff shock,
  each defined by exact dates checked against closing levels: the
  S&P 500's peak and trough for the broad sell-offs, bitcoin's for Terra
  and FTX, the Nikkei's for the yen carry unwind.
- `replay` runs any of them, or a window of your own, on your returns or
  prices: return, worst fall, worst day, recovery in calendar days,
  correlation over the year before against during, and each holding's
  part. `replay_all` runs every crisis your data covers.
- Built for real data: a dict of fetched frames keeps each market on its
  own date and time zone; `prices=True` computes each asset's returns on
  its own calendar; returns that have lost their Mondays to a
  misalignment are detected and named. Holdings that did not exist yet
  are rescaled, held as cash or refused, and `replay_all` skips such
  crises by default rather than rank a 60/40 portfolio replayed without
  its bonds beside the real one.
- `plot_replay_summary` and `plot_replay` in `quantlite.viz.scenarios`.
- The tearsheet's stress section, a placeholder since v0.6, now replays
  the backtest through the crises its dates cover. The factor section,
  also a placeholder, left the default tearsheet and says what it needs.

### Dynamic conditional correlation (`quantlite.volatility.fit_dcc`)

- Correlations that move through time: the DCC model of Engle (2002) on
  top of each asset's own Student-t GARCH volatility. Correlation paths
  by pair, the correlation on the worst days of a portfolio against the
  average, portfolio volatility with each period's correlations against
  a constant correlation, and forecasts that revert towards the
  long-run level (Engle and Sheppard, 2001).
- When correlations do not move, it says so: `a` sits at or near zero,
  and a likelihood-ratio test against constant correlation is reported,
  flagged as approximate near the usual thresholds.
- Recovers known parameters on simulated data (a = 0.05, b = 0.93 to
  within 0.02 and 0.03), runs in about a second for a few assets and ten
  years of daily data, and names the asset or pair behind any refusal
  (a constant column, near-duplicate columns).
- `plot_conditional_correlation` draws the path with two direct-labelled
  references: the average, and the correlation on the worst 5% of days.
- The docs state its limitation plainly, checked against simulated data
  whose truth is known: DCC learns from shocks, so its correlation lags
  an abrupt crisis and its stress figure is a lower bound. On a crisis's
  first days every model tested sits at about half the true volatility.

### The ruin calculator (`quantlite.ruin_check`)

- What leverage does to the path an investor actually lives, not to the
  average across many. The time-average growth rate beside the average
  return; the growth-optimal leverage and the leverage above which growth
  turns negative, both from the sample; and the chance of falling to a
  chosen floor within the horizon, from a moving-block bootstrap of the
  returns themselves, with a Wilson interval and a normal model's answer
  alongside. A one-line verdict leads `explain()`.
- Checked against closed forms: for returns of +20% or -10%, the growth-
  optimal leverage is 2.5 and growth turns negative at 5, recovered to
  six decimal places.
- On a short-volatility return pattern (steady gains, clustered
  crashes), the unlevered chance of losing 30% in a year is 7.7%; a
  normal model with the same mean and volatility says 0.0%.
- Available from the root package, from `quantlite.ergodicity`, and as
  `series.ql.ruin_check()`.

### The front door

- `ql.replay`, `ql.replay_all`, `ql.historical_scenarios` and
  `ql.fit_dcc` join the root namespace, beside `honesty_check`,
  `versus_gaussian`, `ruin_check` and `reference_check`.
- The README opens on the Dream API and four one-call questions. Its
  forensics example passed an annualised Sharpe ratio as a per-period
  one, the mistake the library now warns about, and printed a 100%
  probability of skill where the answer is 32%; fixed. Its stress
  heatmap promised the taper tantrum and a dozen other crises the
  illustrative library did not have; it now shows the historical replay
  on real prices.

### Results that explain themselves, everywhere

- The 27 functions that returned bundles of results as bare dicts now
  return `ResultDict`s: still dicts in every respect (indexing,
  iteration, JSON, equality, `isinstance(result, dict)`, mutation,
  pickling), plus attribute access (`result.pbo`), `.explain()` in plain
  English, `.to_dict()` and a notebook table. Among them: `backtest`,
  `tearsheet`, the bootstrap intervals, PBO, walk-forward validation,
  `stress_test`, the correlation breakdown test, signal decay, the
  antifragility and ergodicity measures, trade analysis, regime risk,
  and the simulation results.
- Some gained keys, listed in the sections below. Code that asserts a
  result's exact key set, or unpacks its values by position, will see
  them; code that reads keys by name will not.
- Notebook tables no longer show private fields.

### Fixes: the Sharpe ratio's standard error

- The standard error behind the probabilistic Sharpe ratio, the deflated
  Sharpe ratio, and the minimum track record length omitted the SR^2/2
  term Mertens (2002) derived for normal returns, and divided by n rather
  than n - 1. The error always ran the flattering way: significance was
  overstated and required track records understated, by about a sixth for
  monthly data (2.71 years where the published answer is 3.24). The old
  formula also returned the same years at every data frequency. The
  corrected formulas reproduce every published number above.
- The QuantLite Score keeps its frozen QLS-1.0 arithmetic, so scores
  already issued still verify bit for bit; a corrected methodology would
  be a new version.
- `honesty_check` with `trial_returns` now takes the luck benchmark from
  how widely the trials' own Sharpe ratios spread, as the paper
  prescribes, and says which basis it used (`luck_basis`).
- `deflated_sharpe_ratio` and `expected_max_sharpe` accept
  `sharpe_variance`, the variance of the trials' Sharpe ratios.

### Sharpe ratios in the units people use

- `probabilistic_sharpe_ratio`, `deflated_sharpe_ratio`,
  `expected_max_sharpe`, and `min_track_record_length` accept
  `periods_per_year`: pass an annualised Sharpe and it is converted.
- A per-period Sharpe above 1 over 100 or more observations (about 16
  annualised on daily data) draws a warning naming the fix, because it
  is almost always an annualised figure passed by mistake.
- The forensics docs examples and both forensics charts made exactly that
  mistake: the minimum track record chart showed about five days for an
  annualised Sharpe of 1, where the answer is 2.7 years, and the deflated
  Sharpe example printed 100% for a strategy that is 32% likely to be
  genuine. Both are corrected, and the chart now shows daily and monthly
  data side by side.

### Probability of backtest overfitting, by the published definition

- `probability_of_backtest_overfitting` now computes the CSCV statistic of
  Bailey, Borwein, Lopez de Prado and Zhu (2017): the share of train/test
  splits in which the in-sample winner's out-of-sample Sharpe ratio ranks
  at or below the median. It used to report the share of splits with a
  negative rank correlation across all strategies, a different statistic
  that overstated overfitting when a few real edges sat among noise (0.27
  against 0.10 with one real edge among 49 noise strategies). Checked
  against a direct recomputation of the definition. `honesty_check`'s
  verdict inherits the fix.
- The result is still a dict, with two new keys (`logits`, `n_trials`),
  and now explains itself.
- `TrialTracker.overfitting_probability` without logged returns still
  returns `1 - 1/n`, and now warns that it is a heuristic, not a
  probability.

### Haircut Sharpe ratio, by the published method

- `haircut_sharpe_ratio` now follows Harvey and Liu (2015): the Sharpe
  ratio's p-value is adjusted for the search by Bonferroni, Holm or
  Benjamini-Hochberg-Yekutieli, then turned back into a Sharpe ratio.
  Give the search as `n_trials` or as every trial's Sharpe ratio
  (`trial_sharpes`), which makes Holm and BHY exact. The adjusted
  p-values match statsmodels' to machine precision over 2,000 random
  sets.
- Earlier versions multiplied the Sharpe ratio by fixed factors (0.50,
  0.65, 0.80) that ignored how many strategies were tried. Called without
  a count, the function still does, and warns; that will be removed.

### Fixes: the correlation breakdown test

- `correlation_breakdown_test` compared stress-day and calm-day
  correlation with a Fisher z-test, ignoring that choosing days by
  portfolio losses lowers measured correlation by itself. With
  correlation held constant it rejected at the 5% level 82% to 100% of
  the time, reporting correlation falling in stress when nothing had
  changed. It now compares the gap with the gap the same selection
  produces in simulated normal data with the sample's own correlation:
  3% false alarms at 5% on normal data, and it finds a genuine breakdown
  98% of the time. Same keys, plus `expected_gap` and `excess_gap`, and
  the result explains itself.

### Fixes: regime transition risk and look-ahead

- `regime_filtered_backtest` applied the weights chosen from a period's
  regime to that same period's return: look-ahead, since a regime label
  is known only at the end of its period. With labels that mark down
  days, it turned a buy-and-hold loss of 28% into a gain of 4,011%.
  Weights now earn the next period's return; `lag=0` restores the old
  timing for regimes known in advance, such as calendar effects.

- `regime_integration.regime_transition_risk` documented the probability
  of entering a worse regime within 1, 5 and 21 steps, but computed the
  probability of being in one at exactly that step, which understates
  the risk: a path can enter a crisis and leave before step 21. It now
  computes first-passage probabilities, checked against simulation.
- `regimes.regime_transition_risk` adds the chance of reaching the crisis
  regime from calm within 5, 21 and 63 steps, and explains itself.

### Fixes: drawdowns and simulations

- Maximum drawdown ignored a loss in the first period: the running peak
  started at the first period's value, not the starting value. A path
  that fell 10% twice and rose 5% reported a 10% worst fall instead of
  19%. Fixed in `metrics.max_drawdown`, `max_drawdown_duration`, the
  pipeline and regime backtests, the bootstrap, the simulations, the
  what-if analysis, the walk-forward scores and the drawdown charts. The
  QLS-1.0 Score keeps its published arithmetic, so issued scores still
  verify.
- `simulation_summary`'s `probability_of_ruin` counted only paths that
  ended below each loss level; it now counts paths that touched it, as
  ruin means, which over a year of daily steps can double it. The old
  figure is `probability_of_terminal_loss`.
- `reverse_stress_test` adds the probability of a loss at least as large
  as the target, says when no simulated path came close, and refuses
  fewer than 100 scenarios.
- `joint_tail_probability` adds the probability under independence, so
  a joint crash can be read as so many times likelier than independence
  implies, and raises on a threshold count that does not match.
- `regime_switching_simulation` starts every path in regime 0, as before,
  and now says so; `start_regime="stationary"` draws each start from the
  long-run distribution.
- The simulation results, stylised stress scenarios and fan charts
  explain themselves; the stylised scenarios say they are one
  illustrative path, not an estimate.

### Fixes: trade analysis

- `trade_analysis` took a trade's change in weight as its profit, so every
  purchase counted as a win and every sale as a loss; its `win_rate` was
  the share of trades that bought. Given the prices the backtest ran on,
  it now measures each position's real profit, net of cost, from the
  trade that opened it to the next trade in that asset; the positions'
  profits reconcile exactly with the backtest's total. It adds
  `n_trades`, `n_positions` and `turnover`. Without prices, the old
  numbers remain, with a warning.

### Fixes: the front door

- `quantlite.backtest` accepted `rebalance` and ignored it: every
  backtest rebalanced daily, although the documented default was monthly.
  Daily, weekly and monthly now work, with holdings drifting between
  rebalances. The default is now `"daily"`, so calls that did not set it
  return exactly what they did.
- `quantlite.backtest` silently gave zero weight to an asset misspelt in
  the weights; it now raises, naming it. Empty returns and NaN raise too.
- The bootstrap Sharpe interval assumed daily data; it now takes `freq`.
  An unknown bootstrap method used to fall back silently to the block
  bootstrap; it now raises. The block bootstrap's docstring called it
  non-overlapping; it is the moving-block bootstrap, and says so.

### Fixes: data alignment and stress tests

- `quantlite.fetch` lost every Monday for equities fetched alongside
  bitcoin under pandas 3 (and showed flat weekends under pandas 2),
  because it differenced prices after aligning calendars. It now aligns
  prices on the dates every asset traded, then differences.
- `quantlite.fetch` moved Tokyo closes to the previous day by converting
  to UTC before taking the date. Each market now keeps its local date.
- `stress_test` scaled shocks up by volatility when given `returns`, by as
  much as 1.5 times, so a specified -40% could become -60%. A shock is now
  the move you specify; `returns` is ignored with a FutureWarning, as it
  is in `fragility_heatmap`.

### Fixes: antifragility, ergodicity and signal decay

- `lindy_estimate`'s `lower_bound` was the upper bound: for an age of 10
  at 95% it promised 190 more, a span the model's own survival curve
  gives a 5% chance. It is now the true lower bound (0.53), the old value
  is `upper_bound`, and `median_remaining` is added. The docs no longer
  call the median an expectation: under the model the mean is infinite.
- `fourth_quadrant` required a tail-to-body ratio above 2, which normal
  returns exceed threefold, so it tested kurtosis alone. The ratio is now
  judged against its normal value (6.3), and the explanation says plainly
  that returns cannot show how complex a payoff is.
- `geometric_mean_dominance` declared a winner on any difference in point
  estimates. It now adds a paired test on per-period log growth
  (`t_statistic`, `p_value`) and counts the periods each was ahead.
- `signal_decay` explains itself, including how many standard errors the
  first-lag correlation is from zero, and says when there is no edge to
  decay.
- `barbell_allocation` notes when its two legs had different lengths and
  were truncated, which it used to do silently.

### Removed: the Plotly backend

- The Plotly backend covered four of the ten chart modules. Half an
  interactive layer was worse than none, so it goes; every chart is drawn
  with matplotlib in the house style.
- Eight charts existed only in Plotly and were ported to matplotlib
  before the removal, so none was lost: `plot_var_comparison`, `plot_qq`,
  `plot_gpd_fit`, `plot_hill`, and `plot_risk_bullet` in `viz.risk`;
  `plot_weight_comparison` and `plot_hrp_dendrogram` in `viz.portfolio`;
  `plot_changepoints` in `viz.regimes`. They keep their names; code that
  imported them from `viz.plotly_backend` changes only the import path.
- The ports fix what they inherited. The VaR comparison no longer repeats
  one CVaR as though it varied by method; it is drawn once, as a
  reference line. The dendrogram uses the library's own HRP clustering
  (single linkage), so the tree drawn is the tree the weights come from.
  Weight comparison is small multiples rather than a grouped bar chart
  with a legend.
- `backend="plotly"` now raises a `ValueError` naming this release.
  `backend="matplotlib"` keeps working, so code that passed it explicitly
  is unaffected. The `plotly` and `report` extras remain, empty, so
  existing install commands still succeed.
- `bullet_graph` no longer draws a horizontal gridline through its bars.

### Quality

- Tests for the four chart modules that had none (`viz.explain`,
  `viz.allocation`, `viz.benchmark`, `viz.online_regimes`): 34 plotting
  functions, run on the library's own result objects and held to the
  house rules that can be checked mechanically.
- Independent validation of the GARCH engine against the `arch`
  package: on 5,000 simulated observations the two agree on every
  parameter to within 0.0004 and on the volatility path to a
  correlation above 0.9997. `arch` joins the dev extra.
- The whole package is type-clean and mypy is a blocking CI check: 203
  errors to none across 126 files. The largest single cause was
  `few_figure` promising a list of axes where matplotlib returns an
  array; it is now overloaded to say exactly what it returns. Most of
  the rest were pandas values read with `.values`, which the stubs type
  as possibly an extension array; they now use `.to_numpy(dtype=float)`,
  which says what the arithmetic needs.

### Fixes: charts

- `plot_speed_comparison` placed its speed-up labels half a millisecond
  past each bar, which on sub-millisecond timings put them far outside
  the axes. Labels are now offset in proportion to the data.

---

## v1.11: The First Five Minutes

### Bundled datasets (`quantlite.datasets`)

- Four real, public-domain Federal Reserve series retrieved through FRED
  (10-year and 2-year Treasury yields, the effective federal funds rate,
  the broad dollar index), trimmed to 2000 onward, with the citation
  FRED asks for. Levels in percent; asking for returns on a yield raises.
- A seeded synthetic four-asset daily panel (equity, gold, bonds, crypto
  with jump-driven fat tails), labelled synthetic everywhere it appears,
  so the Dream API runs end to end offline via `source="datasets"`.
- Exchange data is deliberately not bundled; venue terms restrict
  redistribution.
- The quickstart, index, pipeline page, and README examples now run
  offline by default, with the live call shown as the alternative.

### `doctor()`

- Which optional extras are installed, what each unlocks, and the one
  line that installs it. Checks importability without importing, so a
  broken native install is reported rather than crashing the check.

### The `.ql` accessor (`quantlite.accessor`)

- `returns.ql.var()`, `.cvar()`, `.sharpe()`, `.versus_gaussian()`,
  `.honesty_check()`, `.garch()`; `frame.ql.hrp()`, `.regimes()`, and
  per-column `.versus_gaussian()` and `.honesty_check()`. Thin
  delegation only; registered by importing the module, never by the
  root package, so the score path stays pandas-free.

### Results that read like a briefing

- Every `Explainable` result renders itself in a notebook: a quiet
  table of fields, then the explanation. NaN reads as n/a, arrays are
  summarised by shape, and the HTML is escaped.

### Docs

- "The First Five Minutes" and "Recipes" pages.

---

## v1.10: Honest by Default

The library's argument, on every call, in one line.

### Versus Gaussian (`quantlite.risk.gaussian`)

- `versus_gaussian(returns, alpha, metric)`: the data's tail number
  beside what a normal model with the same mean and volatility would
  have said, and the ratio between them. "Your 99% CVaR is -6.8%. A
  normal model would have told you -3.1%. The normal model understates
  your tail by 2.2x." Four comparisons: VaR, CVaR, the frequency of
  k-sigma moves, and the average worst loss across windows.
- The data's number is never adjusted or clamped. Thin samples fall
  back to an extreme-value estimate and say so; a sample with no
  k-sigma move reports the ratio as unresolved, not zero; a sample
  thinner-tailed than normal reports a ratio below one.
- `with_ci=True` attaches a block-bootstrap interval, so the number
  never travels without its error bar.
- Imports no pandas; it sits on the score path.

### Results that explain themselves

- `Explainable` mixin in `core.types`: `.explain()` returns a
  plain-English paragraph built from the result's fields and its own
  caveats. Adopted by `VersusGaussian`, `GARCHFit`, `HedgeCarryResult`,
  and `HedgeCostResult`.
- The tearsheet carries a "versus Gaussian" line.

### Visualisation

- `quantlite.viz.gaussian.plot_versus_gaussian`: the return histogram
  with the normal curve, both tail thresholds direct-labelled, and the
  gap between them the only colour on the page.

### The honesty check (`quantlite.honesty_check`)

- One call, one verdict. Probabilistic Sharpe ratio, the expected best
  Sharpe that luck alone would produce from the number of trials, the
  deflated Sharpe ratio, the minimum track record for significance (and
  how many more years that is), a block-bootstrap interval on the
  Sharpe, and the probability of backtest overfitting when the trials
  are supplied. Sharpe ratios are annualised at the boundary; the
  statistics underneath stay per period, as the formulas require.
- Accepts a return series, a `BacktestResult`, or the pipeline's
  backtest dict. The tearsheet carries the verdict.
- `forensics.expected_max_sharpe` exposes the luck benchmark that was
  buried inside `deflated_sharpe_ratio`.

### Fixes

- `deflated_sharpe_ratio` with `n_trials=1` evaluated the normal
  quantile at zero (minus infinity) and returned a probability of 1.0
  for any strategy. A single trial now deflates against a benchmark of
  zero, which is to say it does not deflate, as it should not.

### Trust signals

- `py.typed` shipped; downstream type checkers now see the annotations.
- Coverage measured on every CI run.
- mypy is blocking for `volatility`, `core.types`, the funding modules,
  and the Gaussian modules, and advisory for the rest until the list is
  the whole package.

---

## v1.9: Funding Analytics

Perpetual futures never expire; funding is what tethers them to spot.
Anyone hedged across two venues pays or receives funding on both legs,
and when the venues' rates diverge the hedge bleeds a recurring cost
that naive hedge P/L arithmetic omits. `quantlite.crypto.funding`
computes it.

### Perp funding analytics (`quantlite.crypto.funding`)

- `funding_leg_cost`: per-settlement cashflows of one position. The sign
  convention is stated once and used everywhere: a positive rate means
  longs pay shorts; a positive cashflow means you pay.
- `funding_differential`: the per-hour-normalised gap between two
  venues, because an 8-hour rate and a 1-hour rate are not comparable
  raw.
- `hedge_carry`: net funding P/L of an internalised book plus its
  opposite-side hedge. Both legs' per-settlement cashflows are kept for
  audit, and the daily dispersion is reported next to the mean, because
  a mean without dispersion is a half-truth.
- `cumulative_hedge_cost`: funding plus round-trip taker fees plus
  slippage, in money and in annualised basis points of notional.
- `annualise_rate`: the one computation everyone fumbles, standardised.
  0.01% per 8-hour settlement is 10.95% per year, not the 3.65% that
  treating it as a daily rate would suggest.
- Accrual arithmetic is fencepost-exact: a settlement at time t pays for
  the interval ending at t, so n settlements at an 8-hour cadence cover
  n x 8 hours. With a constant rate, the annualised all-in cost agrees
  exactly with `annualise_rate`.
- Validation raises rather than papering over: NaN (dropping is an
  explicit opt-in), unsorted or duplicate timestamps, non-finite values,
  and inputs whose magnitude says percentages were passed where decimals
  belong. Interval inference tolerates real settlement gaps and venue
  timestamp jitter, but refuses irregular grids. Linear contracts only;
  coin-margined inverse perps are refused rather than mispriced.

### Funding data (`quantlite.data.funding`)

- `fetch_funding_history` via CCXT: settled rates with timestamps
  rounded to the second, because venue APIs stamp settlements with
  millisecond jitter that silently breaks cross-venue joins.
- `fetch_current_funding`: the venue's predicted next rate, marked
  `predicted=True` and kept out of history by construction.

### Visualisation

- `quantlite.viz.funding.plot_funding_carry`: both venues' funding in
  annualised terms with direct labels, and the hedged pair's cumulative
  net carry in money beneath. The chart calls `hedge_carry` for its
  arithmetic, so it cannot disagree with the numbers.

### Fixes

- PDF export treats a weasyprint install with missing native libraries
  (pango, cairo) as unavailable, so the matplotlib fallback engages as
  documented instead of crashing.

---

## v1.8: Conditional Volatility

Volatility clusters, and a library about fat tails should model it without
assuming the tails away. `quantlite.volatility` adds both halves of the job:
measuring what volatility was, and modelling what it is becoming.

### Realised volatility from OHLC bars (`quantlite.volatility.realised`)

Close-to-close volatility uses one of the four prices in every bar you paid
for. The range-based estimators use the rest:

- **Parkinson (1980):** high-low range; roughly five times more efficient
  than close-to-close on the same sample.
- **Garman-Klass (1980):** adds the open and close.
- **Rogers-Satchell (1991):** unbiased when the market trends.
- **Yang-Zhang (2000):** overnight plus intraday components; handles drift
  and gaps, and is the default.

```python
from quantlite.volatility import realised_volatility

vol = realised_volatility(ohlc_df)                 # full sample, Yang-Zhang
rolling = realised_volatility(ohlc_df, window=21)  # rolling Series
```

The DataFrame front end matches OHLC columns case-insensitively. Validation
is strict: inconsistent bars, non-positive prices, and NaN raise with
specifics rather than flowing into a confident number.

### GARCH with Student-t innovations (`quantlite.volatility.garch`)

GARCH(1,1), GJR-GARCH(1,1) with leverage asymmetry, and EGARCH(1,1), all
with fat-tailed innovations by default; the Gaussian is available, but you
must ask for it.

```python
from quantlite.volatility import arch_lm_test, fit_garch

stat, pvalue = arch_lm_test(returns)    # is there clustering at all?
fit = fit_garch(returns, model="gjr")   # Student-t by default
fit.forecast(horizon=20)                # annualised vol path
fit.forecast_var(0.05)                  # one-step conditional VaR
fit.simulate(n_periods=252, n_paths=1000, seed=7)
```

- A fitting engine built for convergence: internal scaling, transforms that
  enforce stationarity by construction, variance targeting by default,
  multi-start optimisation, and a variance path that runs as a single
  filter pass rather than a Python loop.
- A frozen `GARCHFit` result carrying parameters, information criteria,
  persistence, half-life, annualised conditional and unconditional
  volatility, standardised residuals, and honest notes: short samples,
  boundary parameters, and residuals the model cannot explain. Fits that
  fail to converge say so.
- Closed-form multi-step forecasts for GARCH and GJR; seeded
  simulation-based forecasts for EGARCH, which has no closed form.
- Self-contained diagnostics: Engle's ARCH-LM test and Ljung-Box.

### Chart and housekeeping

- `quantlite.viz.volatility.plot_conditional_volatility`: absolute returns
  as a grey backdrop, conditional volatility as the story, the long-run
  level as a dashed reference, and an optional forecast continuation.
  Direct labels, no legend.
- The test suite is green everywhere: the six HMM-dependent pipeline tests
  now skip cleanly when `hmmlearn` is absent, and `hmmlearn` joined the dev
  extras so CI exercises them.
- `requires-python` is now 3.10, matching the CI matrix and classifiers;
  Development Status moved from Alpha to Beta.
- The Firewall and Continuous Monitoring pages joined the docs navigation.
- 61 new tests; the suite stands at 876 passing.

---

## v1.7.1

### Lazy imports and a leaner core

- **Lazy package imports (PEP 562):** `quantlite/__init__.py` now imports
  submodules and public names on first access. Importing `quantlite.score` no
  longer pulls in pandas or matplotlib, so lightweight uses stay small (the
  score path needs only numpy and scipy), and `import quantlite` is faster. The
  full `from quantlite import X` and `quantlite.X` API is unchanged.
- **Annotation-only pandas imports** in `metrics`, `risk.metrics`, and
  `core.types` moved under `TYPE_CHECKING`, so the score path is pandas-free.
- Fixed `quantlite.__version__` (was stale at `1.6.0`).

---

## v1.7: The Firewall and Continuous Monitoring

### Continuous monitoring and early warning (`quantlite.score.monitoring`)

A point-in-time score says how good a record is today; monitoring says whether
it is deteriorating, early enough to act. Runs the scoring machinery forward
through time and raises alerts when a record turns.

```python
from quantlite.score import Monitor, Cadence, DataSource

monitor = Monitor(
    cadence=Cadence.DAILY,
    source=DataSource.EXCHANGE_CUSTODY,
    attester="exchange:quantmarket",
    account_ref="acct-7a3f",
)
for returns, as_of in venue_periods:
    for alert in monitor.observe(returns, as_of=as_of):
        notify(alert)
assert monitor.history.is_chain_valid()
```

- **Dual-window scoring:** an expanding window is the authoritative published
  number; a trailing window compared against the preceding equal-length window
  is the early-warning signal. Equal lengths make the comparison length-fair,
  and the divergence is measured on annualised Sharpe (uncapped, sensitive on
  short windows) rather than the integrity-capped composite.
- **Cadences:** daily, weekly, monthly, yearly.
- **Alerts:** `TRAILING_DIVERGENCE` (pre-emptive), `NEW_CRITICAL_FLAG`
  (manipulation emerging over time), `GRADE_DROP`, `SCORE_DROP`. Each alert
  references the triggering snapshot.
- **Auditable history:** every observation appends a hash-chained
  `ScoreSnapshot`; `ScoreHistory.is_chain_valid()` proves the record was not
  reordered or back-edited, and each snapshot stays firewall-verifiable.
- Thresholds are operator-tunable parameters; delivery (webhook, dashboard,
  polling) is a hosted adapter over the emitted data structures.
- Full specification in `docs/monitoring.md`.

### The firewall: provenance-aware scoring (`quantlite.score.provenance`)

A score is only as trustworthy as the data behind it, and the most dangerous
data is data supplied by the party being rated. The firewall makes the
QuantLite Score independent of who pays, enforced in code rather than policy.

```python
from quantlite.score import (
    compute_score, DataSource, SourceAttestation, AttestedScore,
)

result = compute_score(returns, n_trials=20)
attestation = SourceAttestation.create(
    source=DataSource.EXCHANGE_CUSTODY,
    account_ref="acct-7a3f",
    period_start="2024-01-01", period_end="2024-12-31",
    ingested_at="2025-01-04T09:00:00Z",
    returns=returns, attester="exchange:quantmarket",
)
report = AttestedScore(result.artifact, attestation).verify(returns)
assert report.ok and report.firewall_clean
```

- **`DataSource` / `is_independent`:** classifies a return series' origin.
  Exchange custody, fund administrator, prime broker, and allocator-supplied
  data are independent of the rated manager; manager-submitted data is not.
- **`SourceAttestation`:** binds an `input_digest` to a named source, period,
  and attester, sealed with its own SHA-256 hash under QLS-1.0
  canonicalisation. Tamper-evident and stable across re-serialisation.
- **`AttestedScore` / `FirewallReport`:** verifies a score and its provenance
  in one pass: artifact consistency, attestation consistency, digest
  agreement, score reproduction, and source independence. A manager-submitted
  score still reproduces; it simply is not firewall-clean.
- **`assert_firewall`:** hard gate raising `FirewallError` for tampered or
  non-independent attestations.
- Full specification and the marketplace-operator integration in
  `docs/firewall.md`.

---

## v1.6: The QuantLite Score

An open, versioned, verifiable rating for trading track records (`quantlite.score`), built on the forensics and resampling stack.

```python
from quantlite.score import compute_score, verify_artifact

result = compute_score(returns, n_trials=20)
print(result.score, result.grade)          # e.g. 72.4 B
payload = result.artifact.to_json()        # publish or store this
assert verify_artifact(payload, returns)   # anyone can reproduce it
```

- **Composite 0-100 score (methodology QLS-1.0):** Deflated Sharpe Ratio skill (35%), bootstrap robustness (20%), tail risk (20%), consistency (15%), track record sufficiency (10%). Letter grades A+ through F.
- **Integrity checks:** return smoothing, outlier dependence, the short-volatility signature, cherry-picked start dates, short records. Critical flags cap the score at 40, warnings at 70, and every flag travels with the result.
- **Verifiable artifacts:** every score ships as canonical JSON with a SHA-256 input digest and content hash. `verify_artifact()` recomputes the score from the original returns and confirms it bit for bit.
- **Deterministic by construction:** seeded bootstrap, platform-independent canonicalisation, frozen calibration constants per methodology version.
- Full specification in `docs/score.md`.

---

## v1.0: The Dream API

QuantLite v1.0 introduces the **Dream API**, a five-function pipeline that chains the entire quant workflow:

```python
import quantlite as ql

data = ql.fetch(["AAPL", "BTC-USD", "GLD", "TLT"], period="5y")
regimes = ql.detect_regimes(data, n_regimes=3)
weights = ql.construct_portfolio(data, regime_aware=True, regimes=regimes)
result = ql.backtest(data, weights)
ql.tearsheet(result, regimes=regimes, save="portfolio.txt")
```

### Regime-Aware Portfolio Construction

Weights automatically tilt defensive during crisis regimes, increasing allocations to bonds and gold while reducing equity exposure:

![Pipeline Equity Curve](https://raw.githubusercontent.com/prasants/QuantLite/main/docs/images/pipeline_equity_curve.png)

### Regime Risk Analysis

VaR, CVaR, volatility, skewness, and kurtosis computed separately for each market regime:

![Regime Risk Summary](https://raw.githubusercontent.com/prasants/QuantLite/main/docs/images/regime_risk_summary.png)

### Regime-Filtered Backtesting

Different weight sets applied per regime, with full performance attribution:

![Regime Filtered Backtest](https://raw.githubusercontent.com/prasants/QuantLite/main/docs/images/regime_filtered_backtest.png)

### v1.0 Module Reference

| Module | Description |
|--------|-------------|
| `quantlite.pipeline` | Dream API: `fetch`, `detect_regimes`, `construct_portfolio`, `backtest`, `tearsheet` |
| `quantlite.regime_integration` | Regime-conditional risk, defensive portfolio tilting, filtered backtesting, tearsheets |
| `quantlite.regimes` | HMM regime detection, Bayesian changepoint detection, conditional metrics |
| `quantlite.portfolio` | Markowitz, CVaR, risk parity, HRP, Black-Litterman, Kelly optimisation |
| `quantlite.backtesting` | Multi-asset engine with circuit breakers, slippage, regime-aware signals |
| `quantlite.risk` | VaR, CVaR, Sortino, Calmar, omega ratio, tail ratio, drawdown analysis |
| `quantlite.data` | Unified fetching: Yahoo Finance, CCXT, FRED, local files |
| `quantlite.distributions` | Student-t, stable, GPD, GEV fitting and simulation |
| `quantlite.simulation` | Fat-tail Monte Carlo: EVT-based, copula-based engines |
| `quantlite.viz` | Stephen Few-inspired charts: regimes, portfolios, risk dashboards |
| `quantlite.factors` | Classical factors, custom factors, tail risk factors |
| `quantlite.ergodicity` | Time-average vs ensemble-average growth, Kelly sizing |
| `quantlite.antifragile` | Barbell metrics, convexity scores, stress testing |
| `quantlite.scenarios` | Historical, hypothetical, and Monte Carlo scenario analysis |
| `quantlite.forensics` | Overfitting detection, data snooping tests, walk-forward analysis |
| `quantlite.contagion` | CoVaR, Delta CoVaR, MES, Granger causality |
| `quantlite.network` | Correlation networks, centrality, cascade simulation |
| `quantlite.diversification` | Effective Number of Bets, entropy, tail diversification |
| `quantlite.crypto` | On-chain risk, stablecoin depeg, exchange risk scoring |

---

## v0.9: Fat-Tail Monte Carlo

Three simulation families that go beyond naive Monte Carlo. Standard MC assumes returns are Gaussian and independent. QuantLite's fat-tail MC uses EVT for realistic tails, copulas for joint dependence, and regime switching for structural breaks.

### EVT Tail Simulation

Generate scenarios with GPD-fitted tails that respect the true shape of financial returns.

```python
import numpy as np
from quantlite.simulation import evt_tail_simulation, scenario_fan

rng = np.random.default_rng(42)
returns = np.concatenate([
    rng.normal(0.0003, 0.01, 900),
    rng.standard_t(3, 100) * 0.03,
])

# EVT-based scenario generation
simulated = evt_tail_simulation(returns, n_scenarios=20000, seed=42)
print(f"Historical 1st pctl: {np.percentile(returns, 1):.4f}")
print(f"Simulated 1st pctl:  {np.percentile(simulated, 1):.4f}")

# Fan chart across multiple horizons
fan = scenario_fan(returns, horizons=[1, 5, 21, 63, 252])
for h in fan["horizons"]:
    p5, p95 = fan["fans"][h]["5"], fan["fans"][h]["95"]
    print(f"  {h:>3}d: [{p5:+.2%}, {p95:+.2%}]")
```

![EVT Tail Simulation](docs/images/evt_tail_simulation.png)

![Scenario Fan](docs/images/scenario_fan.png)

### Copula Monte Carlo

Multivariate simulation that preserves fat-tailed marginals and captures tail dependence.

```python
import numpy as np
from quantlite.simulation import t_copula_mc, joint_tail_probability

rng = np.random.default_rng(42)
fund_a = np.concatenate([rng.normal(0.0005, 0.012, 900), rng.standard_t(3, 100) * 0.03])
fund_b = np.concatenate([rng.normal(0.0003, 0.015, 900), rng.standard_t(4, 100) * 0.025])
corr = np.array([[1.0, 0.6], [0.6, 1.0]])

# t-copula captures tail dependence that Gaussian copula misses
simulated = t_copula_mc([fund_a, fund_b], corr, df=4, n_scenarios=50000)

result = joint_tail_probability(simulated, thresholds=[-0.03, -0.03])
print(f"Joint crash probability: {result['joint_probability']:.4f}")
print(f"Marginal probabilities:  {result['marginal_probabilities']}")
```

![Copula Comparison](docs/images/copula_comparison.png)

![Stressed Correlations](docs/images/stressed_correlations.png)

### Regime-Switching Simulation

Paths that switch between calm, volatile, and crisis regimes via a Markov chain.

```python
import numpy as np
from quantlite.simulation import (
    regime_switching_simulation,
    reverse_stress_test,
    simulation_summary,
)

regimes = [
    {"mu": 0.0004, "sigma": 0.008},   # Calm
    {"mu": 0.0001, "sigma": 0.020},   # Volatile
    {"mu": -0.002, "sigma": 0.035},   # Crisis
]
transition = np.array([
    [0.95, 0.04, 0.01],
    [0.10, 0.80, 0.10],
    [0.05, 0.15, 0.80],
])

sim = regime_switching_simulation(regimes, transition, n_steps=252, n_scenarios=5000)
stats = simulation_summary(sim["returns"])
print(f"VaR 95%: {stats['var']['95%']:.2%}")
print(f"CVaR 95%: {stats['cvar']['95%']:.2%}")
print(f"P(loss > 20%): {stats['probability_of_ruin']['20%']:.2%}")
```

![Regime Simulation](docs/images/regime_simulation.png)

![Reverse Stress Test](docs/images/reverse_stress_test.png)

See [docs/simulation_evt.md](docs/simulation_evt.md), [docs/simulation_copula.md](docs/simulation_copula.md), and [docs/simulation_regime.md](docs/simulation_regime.md) for the full API reference.

---

## v0.8: Factor Models

Three modules for comprehensive factor analysis: classical academic models, custom factor tools, and tail-risk-aware factor decomposition.

### Classical Factor Models

Decompose returns into systematic factor exposures and genuine alpha.

```python
from quantlite.factors import fama_french_three, factor_summary

# Fama-French three-factor regression
result = fama_french_three(fund_returns, market, smb, hml)
print(f"Alpha: {result['alpha']:.5f} (t={result['t_stats']['alpha']:.2f})")
print(f"Market beta: {result['betas']['market']:.3f}")
print(f"R-squared: {result['r_squared']:.3f}")
```

![Factor Betas](docs/images/factor_betas.png)

### Custom Factor Tools

Build, test, and analyse proprietary factors.

```python
from quantlite.factors import CustomFactor, factor_portfolio, factor_decay

# Test factor decay
decay = factor_decay(returns, momentum_signal, max_lag=20)
print(f"Half-life: {decay['half_life']:.1f} periods")

# Build long-short portfolios
result = factor_portfolio(stock_returns, factor_values, n_quantiles=5)
print(f"Long-short spread: {result['spread'] * 252:.2%} annualised")
```

![Factor Quintiles](docs/images/factor_quintiles.png)

### Tail Risk Factor Analysis

Understand how factor exposures behave in the tails and across regimes.

```python
from quantlite.factors import tail_factor_beta, factor_crowding_score

# Tail betas: how exposures amplify in crises
result = tail_factor_beta(returns, [market, value], ["Market", "Value"])
for name in ["Market", "Value"]:
    print(f"{name}: full={result['full_betas'][name]:.2f}, "
          f"tail={result['tail_betas'][name]:.2f}")

# Factor crowding detection
crowd = factor_crowding_score([value_rets, momentum_rets])
print(f"Crowding score: {crowd['current_score']:.3f}")
```

![Factor Crowding](docs/images/factor_crowding.png)

See [docs/factors_classical.md](docs/factors_classical.md), [docs/factors_custom.md](docs/factors_custom.md), and [docs/factors_tail_risk.md](docs/factors_tail_risk.md) for the full API reference.

---

## v0.6: Systemic Risk and Diversification

Three new modules for understanding how risk propagates through portfolios and markets: contagion analysis, financial network modelling, and diversification diagnostics.

### Contagion and Systemic Risk

When one asset crashes, how much does it drag down the rest? CoVaR and Marginal Expected Shortfall measure the contagion channels that standard correlation misses.

```python
from quantlite.contagion import covar, systemic_risk_contributions

result = covar(market_returns, bank_returns, alpha=0.05)
print(f"Unconditional VaR: {result['var_b']:.4f}")
print(f"CoVaR (market stress): {result['covar']:.4f}")

contributions = systemic_risk_contributions(returns_df, alpha=0.05)
for asset, mes in contributions.items():
    print(f"{asset:15s} MES: {mes:+.4f}")
```

![CoVaR Comparison](docs/images/covar_comparison.png)

![Systemic Risk Contributions](docs/images/systemic_risk_contributions.png)

![Granger Causality](docs/images/granger_causality.png)

[Documentation: docs/contagion.md](docs/contagion.md)

### Financial Network Analysis

Model markets as networks. Find the most systemically important assets, simulate shock cascades, and detect communities of co-moving assets.

```python
from quantlite.network import network_summary, cascade_simulation

summary = network_summary(returns_df, threshold=0.4)
for i, name in enumerate(summary["nodes"]):
    print(f"{name:10s} centrality: {summary['centrality'][i]:.4f}")

cascade = cascade_simulation(
    summary["network"]["adjacency_matrix"],
    shock_node=0,
    shock_magnitude=-0.50,
)
```

![Correlation Network](docs/images/correlation_network.png)

![Cascade Simulation](docs/images/cascade_simulation.png)

![Eigenvector Centrality](docs/images/eigenvector_centrality.png)

[Documentation: docs/network.md](docs/network.md)

### Diversification Analysis

You think you are diversified. These six metrics tell you whether that is actually true, and whether your diversification survives crises.

```python
from quantlite.diversification import (
    effective_number_of_bets,
    tail_diversification,
)

enb = effective_number_of_bets(weights, cov)
print(f"Assets: 10, Effective bets: {enb:.1f}")

td = tail_diversification(returns_df, weights, alpha=0.05)
print(f"Normal diversification: {td['normal_diversification']:.3f}")
print(f"Tail diversification:   {td['tail_diversification']:.3f}")
```

![Diversification Metrics](docs/images/diversification_metrics.png)

![Tail Diversification](docs/images/tail_diversification.png)

![Marginal Tail Risk](docs/images/marginal_tail_risk.png)

[Documentation: docs/diversification.md](docs/diversification.md)

---

## v0.5: Honest Backtesting

Three new modules that answer the question every quant should ask but rarely does: "Is this backtest result real, or did I just get lucky?"

### Strategy Forensics

Most reported Sharpe ratios are inflated by multiple testing. The `quantlite.forensics` module implements Lopez de Prado's Deflated Sharpe Ratio framework to separate signal from noise.

```python
from quantlite.forensics import deflated_sharpe_ratio

# You tried 50 strategies and the best had Sharpe 1.8
dsr = deflated_sharpe_ratio(observed_sharpe=1.8, n_trials=50, n_obs=252)
print(f"Probability Sharpe is genuine: {dsr:.2%}")
```

![Deflated Sharpe](docs/images/deflated_sharpe.png)

![Minimum Track Record](docs/images/min_track_record.png)

![Signal Decay](docs/images/signal_decay.png)

[Documentation: docs/forensics.md](docs/forensics.md)

### Overfitting Detection

The more strategies you test, the more likely your best one is a fluke. Detect and quantify backtest overfitting with CSCV, walk-forward validation, and the TrialTracker.

```python
from quantlite.overfit import TrialTracker

with TrialTracker("momentum_search") as tracker:
    for lookback in [10, 20, 40, 60, 120]:
        tracker.log(params={"lookback": lookback}, sharpe=1.2, returns=returns)
    print(f"Overfitting probability: {tracker.overfitting_probability():.2%}")
```

![Overfitting Trials](docs/images/overfitting_trials.png)

![Walk-Forward Validation](docs/images/walk_forward.png)

[Documentation: docs/overfitting.md](docs/overfitting.md)

### Resampled Backtesting

A single backtest is a single draw from a distribution. Bootstrap methods build honest confidence intervals around any performance metric.

```python
from quantlite.resample import bootstrap_sharpe_distribution

result = bootstrap_sharpe_distribution(returns, n_samples=2000, seed=42)
print(f"Sharpe: {result['point_estimate']:.2f}")
print(f"95% CI: [{result['ci_lower']:.2f}, {result['ci_upper']:.2f}]")
```

![Sharpe Distribution](docs/images/sharpe_distribution.png)

![Drawdown CI](docs/images/drawdown_ci.png)

![Block vs Stationary](docs/images/block_vs_stationary.png)

[Documentation: docs/resampling.md](docs/resampling.md)

---

## v0.4: The Taleb Stack

Three new modules bringing Nassim Taleb's key ideas into quantitative practice: ergodicity economics, antifragility measurement, and scenario stress testing.

### Ergodicity Economics

The ensemble average lies. The time average tells the truth. Measure the gap and find the optimal Kelly leverage.

```python
from quantlite.ergodicity import time_average, ensemble_average, ergodicity_gap

returns = [0.50, -0.40, 0.50, -0.40, 0.50, -0.40]
print(f"Ensemble average: {ensemble_average(returns):+.4f}")   # +0.0500 (looks great)
print(f"Time average:     {time_average(returns):+.4f}")        # -0.0513 (you go broke)
print(f"Ergodicity gap:   {ergodicity_gap(returns):+.4f}")      # +0.1013 (the lie)
```

![Leverage vs Growth](https://raw.githubusercontent.com/prasants/QuantLite/main/examples/ergodicity_leverage.png)

[Documentation: docs/ergodicity.md](docs/ergodicity.md)

### Antifragility Measurement

Quantify whether your portfolio gains from disorder or breaks under it.

```python
from quantlite.antifragile import antifragility_score

fragile_score = antifragility_score(short_vol_returns)     # Negative: fragile
robust_score = antifragility_score(index_returns)           # Near zero: robust
antifragile_score_ = antifragility_score(long_vol_returns)  # Positive: antifragile
```

![Antifragility Scores](https://raw.githubusercontent.com/prasants/QuantLite/main/examples/antifragility_scores.png)

[Documentation: docs/antifragility.md](docs/antifragility.md)

### Scenario Stress Testing

Build crisis scenarios with a fluent API and stress-test your portfolio against historical and hypothetical crises.

```python
from quantlite.scenarios import stress_test, SCENARIO_LIBRARY

weights = {"SPX": 0.30, "BTC": 0.15, "ETH": 0.10, "BONDS_10Y": 0.30, "GLD": 0.15}
result = stress_test(weights, SCENARIO_LIBRARY["2008 GFC"])
print(f"Portfolio impact: {result['portfolio_impact']:.2%}")
print(f"Survives: {result['survival']}")
```

![Scenario Heatmap](https://raw.githubusercontent.com/prasants/QuantLite/main/examples/scenario_heatmap.png)

[Documentation: docs/scenarios.md](docs/scenarios.md)

---

## v0.3: Core Modules

Initial release of risk metrics, EVT, fat-tailed distributions, copulas, correlation analysis, HRP, regime detection, portfolio optimisation, rebalancing, backtesting engine, data connectors, data generation, instruments, and visualisation modules.

---

## v0.2: Foundation

Project scaffolding, basic risk metrics, and initial test suite.
