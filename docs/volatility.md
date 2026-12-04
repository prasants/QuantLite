# Volatility

Volatility is the one thing about markets that everybody measures and
almost nobody measures well. Two habits do most of the damage. The
first is measuring it from closing prices alone, which discards the
high, the low, and the open of every bar you paid for. The second is
treating it as a constant, when the defining fact about volatility is
that it arrives in clusters: quiet weeks breed quiet weeks, and panic
breeds panic.

`quantlite.volatility` addresses both habits. The realised estimators
measure what volatility was, using the whole bar. The GARCH family
models what it is becoming, with fat-tailed innovations as the
default rather than an afterthought.

---

## Realised volatility from OHLC bars

A daily bar contains four prices; the close-to-close estimator uses
one of them. The range-based estimators use the rest, and the gain is
not subtle: on the same sample, Parkinson's estimator is roughly five
times more efficient than close-to-close, and Garman-Klass roughly
seven times. Sceptics should note what this is not: it is not a free
lunch, it is simply information you already own being put to work.

| Estimator | Uses | Handles drift | Handles gaps |
|---|---|---|---|
| `close_to_close` | C | yes (demeaned) | yes |
| `parkinson` (1980) | H, L | no | no |
| `garman_klass` (1980) | O, H, L, C | no | no |
| `rogers_satchell` (1991) | O, H, L, C | yes | no |
| `yang_zhang` (2000) | O, H, L, C, prior C | yes | yes |

Yang-Zhang is the default because it is the only one of the four that
handles both a trending market and an overnight gap, which is to say,
the only one that handles markets as they are.

```python
from quantlite.volatility import realised_volatility, yang_zhang

vol = realised_volatility(ohlc_df)                    # full sample
rolling = realised_volatility(ohlc_df, window=21)     # rolling Series
vol = yang_zhang(open_, high, low, close)             # plain arrays
```

The DataFrame front end matches OHLC columns case-insensitively, so a
frame straight from a data vendor works without renaming.

### What the validation refuses to do

Vendors ship broken bars: a high below the low, a close outside the
range, a negative price. These functions raise, with a count of the
offending rows, rather than folding bad bars into a confident number.
NaN also raises unless you say `dropna=True` yourself; silently dropped
rows are how bad numbers acquire good reputations. Samples too short
for an estimator raise as well. If you want a number regardless of
whether it means anything, you will need a different library.

---

## GARCH with fat tails as the default

A GARCH model says tomorrow's variance is a weighted blend of a
long-run level, today's surprise, and today's variance. That simple
recursion captures volatility clustering well enough that, four
decades on, it remains the workhorse of conditional risk.

Three models are provided:

- **GARCH(1,1)** (Bollerslev, 1986): the baseline.
- **GJR-GARCH(1,1)** (Glosten, Jagannathan, and Runkle, 1993): lets
  bad news move volatility more than good news, which in equity
  markets it reliably does.
- **EGARCH(1,1)** (Nelson, 1991): models log variance, so no
  positivity constraints are needed and asymmetry is built in.

Innovations are Student-t unless you ask otherwise. Standardised
residuals of real returns are fat-tailed; a Gaussian GARCH fit does
not remove those tails, it launders them into the other parameters.

```python
from quantlite.volatility import arch_lm_test, fit_garch

stat, pvalue = arch_lm_test(returns)   # is there clustering at all?

fit = fit_garch(returns)               # GARCH(1,1), Student-t
fit = fit_garch(returns, model="gjr")  # with leverage asymmetry

fit.persistence          # how long shocks linger
fit.half_life            # in periods
fit.unconditional_vol    # the long-run level, annualised
fit.conditional_volatility  # the in-sample path, annualised
fit.forecast(horizon=20)    # annualised vol, twenty periods ahead
fit.forecast_var(0.05)      # one-day conditional VaR at 95%
fit.simulate(n_periods=252, n_paths=1000, seed=7)
```

### The parts you should not skip

**`fit.converged`.** A GARCH likelihood has flat ridges, and
optimisers sometimes stop on one. If this flag is False, the fit
warns you and the parameters are the best failure available, not an
estimate. The machinery works to make that rare: returns are scaled
internally so the optimiser is well conditioned, parameters are
estimated through transforms that enforce stationarity by
construction, variance targeting pins the long-run level by default,
and every fit starts from several points and keeps the best.

**`fit.notes`.** The fit tells you when it deserves suspicion: fewer
than 250 observations, persistence at the stationarity boundary,
degrees of freedom pinned at a bound, or a standardised residual so
large that the model plainly did not explain that day. Read them. A
model that flags its own weak spots is worth more than one that does
not know it has any.

**Diagnostics.** `fit.diagnostics()` runs a Ljung-Box test on the
squared standardised residuals; a small p-value means clustering the
model failed to capture. Run `arch_lm_test` before fitting at all: if
there is no conditional heteroskedasticity in the data, a GARCH fit
is an exercise in decorating noise.

### Forecasting

GARCH and GJR forecasts use the closed-form variance recursion and
revert geometrically to the long-run level. EGARCH with Gaussian
innovations is exact too: the expected variance at each horizon
follows a closed form that includes the Jensen term, and it tends to
`unconditional_vol`. EGARCH with Student-t innovations has no finite
long-run variance (the mean of `exp(c |z|)` is infinite for a t
variable), so its forecast is simulation-based and sits above
`unconditional_vol`, which there is the level of the mean log
variance. The simulated forecast uses `seed=0` by default so that it
repeats; pass `seed=None` to draw fresh numbers.

`GARCHFit.loglik` is the log-likelihood of returns in percent (the
returns times 100), so it is lower than the log-likelihood in return
units by `n * ln(100)`. AIC and BIC carry the same shift, which does
not change any comparison between fits to the same data.

---

## The chart

```python
from quantlite.viz.volatility import plot_conditional_volatility

fig, ax = plot_conditional_volatility(returns, fit, forecast_horizon=60)
```

![Conditional Volatility](https://raw.githubusercontent.com/prasants/QuantLite/main/examples/conditional_volatility.png)

Absolute returns form the grey backdrop, the conditional volatility
line carries the story, the long-run level is a dashed reference, and
the forecast continues past the sample's edge. Direct labels, no
legend, no chartjunk.

---

## References

- Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *Journal of Business*, 53(1).
- Garman, M. B., and Klass, M. J. (1980). On the estimation of security price volatilities from historical data. *Journal of Business*, 53(1).
- Rogers, L. C. G., and Satchell, S. E. (1991). Estimating variance from high, low and closing prices. *Annals of Applied Probability*, 1(4).
- Yang, D., and Zhang, Q. (2000). Drift-independent volatility estimation based on high, low, open, and close prices. *Journal of Business*, 73(3).
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3).
- Glosten, L. R., Jagannathan, R., and Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance*, 48(5).
- Nelson, D. B. (1991). Conditional heteroskedasticity in asset returns: a new approach. *Econometrica*, 59(2).
- Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4).
