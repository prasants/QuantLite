# Recipes

Ten questions, ten short answers. Everything below runs offline on the
bundled data unless it says otherwise.

```python
import quantlite as ql
import quantlite.accessor            # registers .ql
from quantlite.datasets import load

returns = load("four_assets", returns=True)
```

## 1. How wrong is a normal model about my tail?

```python
returns["crypto"].ql.versus_gaussian(alpha=0.01, metric="cvar").explain()
```

The data's 99% CVaR next to what a normal model would have said, with
the ratio. Try `metric="sigma_move"` for how often three-sigma days
actually happen; that ratio is usually the one that changes minds.

## 2. Is my Sharpe ratio significant yet?

```python
report = returns["equity"].ql.honesty_check()
report.verdict, report.years_more_needed
```

The minimum track record for significance at 95%, and how many more
years of this performance that is.

## 3. Is my strategy overfit?

```python
best = trials[best_index]            # your chosen strategy's returns
report = ql.honesty_check(best, trial_returns=trials)
report.pbo, report.dsr, report.verdict
```

Supply every trial you ran. The probability of backtest overfitting
comes from combinatorially symmetric cross-validation; the deflated
Sharpe accounts for the number of trials. If you no longer have the
trials, at least pass `n_trials=` and let the deflation happen.

## 4. How much volatility is coming?

```python
fit = returns["crypto"].ql.garch(model="gjr")
fit.forecast(horizon=20)             # annualised vol path
print(fit.explain())
```

Student-t innovations by default. The fit says whether it converged and
how long a shock takes to fade.

## 5. What would my worst day in a typical year look like?

```python
returns["equity"].ql.versus_gaussian(metric="worst_loss", horizon=252).explain()
```

The average worst single day across 252-day windows, next to the normal
model's expectation of it.

## 6. Which allocation respects the correlation structure?

```python
weights = returns.ql.hrp().weights
```

Hierarchical risk parity: no expected returns to get wrong, no matrix
inversion to blow up.

## 7. What is my tail risk in a bad regime?

```python
regimes = returns.ql.regimes(n_regimes=3, rng_seed=1)   # needs quantlite[all]
worst = min(set(regimes), key=lambda k: returns["equity"][regimes == k].mean())
returns["equity"][regimes == worst].ql.cvar(0.01)
```

Condition the tail on the regime the model finds. The unconditional
number is an average over regimes you are not in.

## 8. What does my hedge really cost?

```python
from quantlite.crypto.funding import hedge_carry
from quantlite.data.funding import fetch_funding_history   # needs quantlite[crypto]

house = fetch_funding_history("BTC/USDT:USDT", exchange="binance")["rate"]
hedge = fetch_funding_history("BTC/USDT:USDT", exchange="bybit")["rate"]
hedge_carry(house, hedge, notional=1_000_000, house_side="short").explain()
```

Both legs' funding, netted, with the daily dispersion. See
[Funding Analytics](funding.md) for the sign convention and the trap.

## 9. Where do rates sit against history?

```python
dgs10 = load("dgs10")
dgs2 = load("dgs2")
(dgs10 - dgs2).tail()                 # the 2s10s curve, percent
(dgs10 - dgs2).rank(pct=True).iloc[-1]
```

Real Federal Reserve series, bundled. Levels in percent, not returns.

## 10. Run the whole pipeline without a network

```python
data = ql.fetch(["equity", "gold", "bonds", "crypto"], source="datasets", period="5y")
weights = ql.construct_portfolio(data, regime_aware=False)
result = ql.backtest(data, weights)
ts = ql.tearsheet(result)
print(ts["versus_gaussian"])
print(ts["honesty"])
```

Fetch, allocate, test, report. The tearsheet tells you how wrong a
normal model would have been and whether the track record supports its
own Sharpe. `ql.doctor()` says what else is installed.
