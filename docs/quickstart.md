# Quickstart: 10-Minute Tour

This walkthrough covers the main modules in QuantLite. By the end you will have generated market data with jumps, measured its tail risk, found its regimes, built a portfolio, backtested it with costs, and asked how far to trust the result. Every block runs as written, in order.

## 1. Generate Market Data With Fat Tails

QuantLite includes stochastic process generators that produce jumps and correlated assets:

```python
import numpy as np
import pandas as pd
import quantlite as ql

# A jump-diffusion price path: five years of daily prices, three jumps a year
prices = ql.merton_jump_diffusion(
    S0=100, mu=0.08, sigma=0.20,
    lamb=3, jump_mean=-0.02, jump_std=0.04,
    steps=1260, rng_seed=42,
)
returns = np.diff(prices) / prices[:-1]

# Three correlated assets from annual volatilities and a correlation matrix
vols = np.array([0.20, 0.08, 0.15])
corr = np.array([[1.0, 0.2, 0.1],
                 [0.2, 1.0, 0.1],
                 [0.1, 0.1, 1.0]])
multi_prices = ql.correlated_gbm(
    S0_list=[100, 50, 30],
    mu_list=[0.08, 0.03, 0.05],
    cov_matrix=np.outer(vols, vols) * corr,
    steps=1260, rng_seed=42,
)
multi_prices.columns = ["Equity", "Bond", "Gold"]
multi_prices.index = pd.bdate_range("2020-01-01", periods=len(multi_prices))
```

## 2. Measure Tail Risk

A normal distribution understates the losses in the tail. Compare the historical figures with a tail fitted by extreme value theory:

```python
from quantlite.risk.evt import hill_estimator
from quantlite.risk.metrics import cvar, value_at_risk

var_95 = value_at_risk(returns, alpha=0.05)                  # historical
var_99 = value_at_risk(returns, alpha=0.01, method="evt")    # peaks over threshold
cvar_99 = cvar(returns, alpha=0.01)                          # mean loss beyond the 1% VaR

tail = hill_estimator(returns)
print(f"95% VaR {var_95:.2%}, 99% VaR {var_99:.2%}, 99% CVaR {cvar_99:.2%}")
print(f"Tail index: {tail.tail_index:.2f}")   # lower means a fatter tail; equities are often 2 to 4
```

## 3. Detect Market Regimes

Markets move between calm and turbulent states. A hidden Markov model labels each period:

```python
from quantlite.regimes.hmm import fit_regime_model, predict_regimes

model = fit_regime_model(returns, n_regimes=2, rng_seed=0)
labels = predict_regimes(model, returns)

# Regime 0 is the state with the lowest mean return
print(f"Periods in each regime: {np.bincount(labels)}")
print(f"Daily volatility by regime: {np.sqrt(np.ravel(model.variances)).round(4)}")
```

## 4. Fit The Tail

Fit a generalised Pareto distribution to the losses beyond a threshold:

```python
from quantlite.risk.evt import fit_gpd

gpd = fit_gpd(returns)
print(f"Shape (xi): {gpd.shape:.3f}")
print(f"Scale (sigma): {gpd.scale:.4f}")
print(f"{gpd.n_exceedances} of {gpd.n_total} losses lie beyond the threshold")
```

A positive shape means a fat tail. Values above 0.2 are very heavy.

## 5. Build A Portfolio

```python
from quantlite.portfolio.optimisation import mean_cvar_weights

ret_df = multi_prices.pct_change().dropna()

# Minimise the expected loss in the worst 5% of periods, not the variance
portfolio = mean_cvar_weights(ret_df, alpha=0.05)
weights = portfolio.weights
print({name: round(w, 3) for name, w in weights.items()})
```

## 6. Backtest With Costs

The backtesting engine charges fees and slippage on every trade and enforces risk limits:

```python
config = ql.BacktestConfig(
    initial_capital=1_000_000,
    slippage_model=ql.SlippageModel(kind="fixed", spread_bps=5),
    risk_limits=ql.RiskLimits(
        max_drawdown=-0.25,       # stop trading at a 25% drawdown
        max_position_pct=0.80,    # no position above 80%
    ),
    rebalance_freq="monthly",
)

result = ql.run_backtest(multi_prices, lambda ctx: weights, config)

m = result.metrics
print(f"Sharpe: {m['sharpe_ratio']:.2f}")
print(f"Max drawdown: {m['max_drawdown']:.1%}")
print(f"Final value: {m['final_value']:,.0f}")
```

## 7. Check For Overfitting

Was the backtest lucky? `honesty_check` judges the track record against the best result luck alone would give across the strategies you tried:

```python
strategy_returns = result.portfolio_value.pct_change().dropna()

report = ql.honesty_check(strategy_returns, n_trials=50)   # 50 strategies were tried
print(report.explain())
```

## 8. Watch For A Change Of Regime

The online detector takes one return at a time and uses only what it has seen. Here it replays the last year of returns; with a live feed the loop body is the same (see [Streaming](streaming.md)):

```python
from quantlite.alerts import AlertManager
from quantlite.regimes.online import OnlineRegimeDetector

detector = OnlineRegimeDetector(n_regimes=2, rng_seed=0)
detector.fit(returns[:-252])          # train on the history before the last year

alerts = AlertManager()
alerts.add_rule("portfolio", condition="regime_change",
                callback=lambda alert: print(alert.message), cooldown_s=0)

previous = None
for r in returns[-252:]:
    update = detector.update(float(r))
    alerts.check("portfolio", regime=update.regime, previous_regime=previous)
    previous = update.regime
```

## What Next?

- **Deep dive into any module**: every section in the sidebar covers one capability in detail
- **API Reference**: see [API Reference](api.md) for every public function
- **Architecture**: see [Architecture](architecture.md) for design philosophy and contributing guidelines
