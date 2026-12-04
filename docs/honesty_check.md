# The Honesty Check

Most backtesting tools help you fool yourself. `honesty_check` does the
opposite, in one call. It takes a return series, or a backtest result,
and answers the questions an honest allocator asks before believing a
Sharpe ratio. The pieces already existed in `forensics`, `overfit`, and
`resample`; what is new is that they arrive together, in the right
units, one sentence each, with a verdict on top.

```python
from quantlite import honesty_check

report = honesty_check(returns)
print(report.explain())
```

On 999 days of BTC buy-and-hold (December 2023 to September 2026, the
same fixture the Versus Gaussian page uses):

> Verdict: not yet significant; 3.0 more years of this performance are
> needed. Sharpe 0.62 annualised over 4.0 years (999 observations).
> Probability the true Sharpe beats 0.00: 89%. Minimum track record for
> significance at 95%: 7.0 years, 3.0 more than you have. 95% bootstrap
> interval on the Sharpe: [-0.43, 1.55].
>
> Caveats: Kurtosis is 6.4 (normal is 3). The Sharpe's standard error
> already accounts for it, which is why the track record requirement is
> longer than a normal-returns rule of thumb would say.

A Sharpe of 0.62 over four years, and an 89% probability it is
positive, sounds like a case. The interval says the truth could be
anywhere from -0.43 to 1.55, and the track record needed to settle the
question is nearly twice as long as the one you have. That is what a
Sharpe ratio looks like when it is allowed to carry its own uncertainty.

## What it computes

| Question | Statistic | Field |
|---|---|---|
| Given this few observations, how likely is the true Sharpe above the benchmark? | Probabilistic Sharpe ratio | `psr` |
| Given how many strategies were tried, how good would the best one look by luck alone? | Expected maximum Sharpe under the null | `luck_sharpe` |
| After that deflation, how likely is this one genuine? | Deflated Sharpe ratio | `dsr` |
| How long a track record makes this Sharpe significant, and how much more is that? | Minimum track record length | `min_track_record_years`, `years_more_needed` |
| What is the error bar on the Sharpe itself? | Block bootstrap | `sharpe_ci_lower`, `sharpe_ci_upper` |
| If the trials are supplied: how often is the in-sample winner an out-of-sample loser? | Probability of backtest overfitting (CSCV) | `pbo` |

Sharpe ratios are annualised in the report because that is how people
think about them. The statistics underneath are computed per period,
because that is how the formulas are defined; the conversion happens
once, at the boundary, using `freq`.

## The number of trials

The single most common way a backtest lies is by not mentioning how
many others were run first. Tell the check:

```python
report = honesty_check(returns, n_trials=20)
```

The same BTC series, had it been the best of twenty ideas tried:

> Verdict: more likely luck than skill, given how many strategies were
> tried. ... Across 20 trials, luck alone would put the best Sharpe near
> 0.96 if none of them had any skill; the probability yours is genuine
> after that deflation is 25%.

Nothing about the returns changed. What changed is the honesty of the
question.

With more than one trial, the whole verdict is judged against that luck
benchmark. The minimum track record, the years still needed and the
verdict "supports" all ask whether the Sharpe beats what the best of
that many no-skill strategies would show, not whether it beats zero;
the bar is reported as `hurdle_sharpe`. Before 1.13 only the "more
likely luck" verdict used it: the best of 20 strategies of pure noise
was told its track record "supports the Sharpe at 95% confidence" 40%
of the time. It is now told so 0.5% of the time, while one strategy
with a Sharpe of 2 among twenty is recognised in about two cases in
three after four years.

## The trials themselves

If you still have every trial's return series, supply them and the
check adds the probability of backtest overfitting: the fraction of
train/test splits in which the in-sample best ranks below the
out-of-sample median. `n_trials` is then taken from the data, not from
you.

```python
report = honesty_check(best_returns, trial_returns=all_trial_returns)
report.pbo, report.pbo_combinations
report.luck_basis   # "trials"
```

With the trials in hand, the luck benchmark also changes basis. Without
them it assumes the textbook case: independent trials with no skill,
whose Sharpe ratios scatter only as much as sampling noise allows. With
them, it measures how widely your trials' Sharpe ratios actually spread,
which is what Bailey and Lopez de Prado prescribe. Correlated variations
of one idea spread less, and are charged less luck; genuinely different
ideas spread more, and are charged more. The report says which basis it
used.

The trials must share one observation grid; unequal lengths raise. One
trial raises too: cross-validation compares a population, and a
population of one is an anecdote.

## The verdict, in order of severity

1. **Nothing to defend.** The Sharpe does not beat the benchmark.
2. **Likely overfit.** PBO at or above one half.
3. **More likely luck than skill.** Deflated probability below one half,
   given the trials.
4. **Not yet significant.** Real, perhaps, but the track record is too
   short to say; the verdict states how many more years.
5. **Supported.** The track record supports the Sharpe at the requested
   confidence.

The verdict is the first sentence of `explain()`; the evidence follows,
one sentence per statistic.

## Inputs

A NumPy array or pandas Series of periodic returns; a `BacktestResult`
(read through its `portfolio_value`); or the dict returned by the
pipeline's `backtest` (read through `"returns"`). Fewer than 30
observations, NaN without `dropna=True`, non-finite values, and constant
returns all raise. The tearsheet carries the verdict by default, without
the bootstrap, for speed; call `honesty_check` directly for the
interval.

## A note on `expected_max_sharpe`

The luck benchmark was buried inside `deflated_sharpe_ratio`. It is now
`forensics.expected_max_sharpe(n_trials, n_obs, skewness, kurtosis)`,
in per-period units, and it returns zero for a single trial: one trial
has nothing to be the best of. That also fixes a bug: the old code
evaluated the normal quantile at zero for a single trial, which is minus
infinity, and returned a probability of 1.0 for any strategy.
