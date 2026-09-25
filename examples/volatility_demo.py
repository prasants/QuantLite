"""Conditional and realised volatility demo.

Simulates two years of daily returns with volatility clustering and a
leverage effect, measures realised volatility from OHLC bars, fits a
GJR-GARCH model with Student-t innovations, and draws the conditional
volatility with a 60-day forecast.

Run from the repository root:

    python examples/volatility_demo.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlite.viz.volatility import plot_conditional_volatility
from quantlite.volatility import arch_lm_test, fit_garch, realised_volatility

# ---------------------------------------------------------------------------
# Simulate a market with clustering and leverage (GJR-GARCH, t innovations)
# ---------------------------------------------------------------------------

rng = np.random.RandomState(42)
n = 504  # two years of daily bars
omega, alpha, gamma, beta, nu = 0.02, 0.03, 0.10, 0.88, 7.0

z = rng.standard_t(nu, n) * np.sqrt((nu - 2.0) / nu)
returns_pct = np.empty(n)
s2 = omega / (1.0 - alpha - beta - gamma / 2.0)
for t in range(n):
    eps = np.sqrt(s2) * z[t]
    returns_pct[t] = eps
    s2 = omega + (alpha + (gamma if eps < 0 else 0.0)) * eps**2 + beta * s2
returns = pd.Series(
    returns_pct / 100.0,
    index=pd.date_range("2023-01-02", periods=n, freq="B"),
    name="returns",
)

# Build OHLC bars from the daily returns for the realised estimators.
close = 100.0 * np.exp(np.cumsum(np.log1p(returns.to_numpy())))
intraday_range = np.abs(returns.to_numpy()) + 0.002
ohlc = pd.DataFrame(
    {
        "Open": np.roll(close, 1),
        "High": close * (1.0 + intraday_range / 2.0),
        "Low": close * (1.0 - intraday_range / 2.0),
        "Close": close,
    },
    index=returns.index,
)
ohlc.iloc[0, 0] = 100.0
ohlc["High"] = ohlc[["Open", "High", "Close"]].max(axis=1)
ohlc["Low"] = ohlc[["Open", "Low", "Close"]].min(axis=1)

# ---------------------------------------------------------------------------
# Measure, test, fit, forecast
# ---------------------------------------------------------------------------

yz = realised_volatility(ohlc)
rolling = realised_volatility(ohlc, window=21)
print(f"Yang-Zhang realised volatility (full sample): {yz:.1%}")
print(f"Latest 21-day rolling:                        {rolling.iloc[-1]:.1%}")

lm_stat, lm_pvalue = arch_lm_test(returns)
print(f"ARCH-LM p-value: {lm_pvalue:.2g} (clustering is worth modelling)")

fit = fit_garch(returns, model="gjr", dist="t")
print(f"Fitted GJR-GARCH: persistence {fit.persistence:.3f}, "
      f"half-life {fit.half_life:.0f} days, nu {fit.params['nu']:.1f}")
print(f"Long-run volatility: {fit.unconditional_vol:.1%}")
print(f"One-day 95% VaR: {fit.forecast_var(0.05):.2%}")
for note in fit.notes:
    print(f"Note: {note}")

# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------

fig, ax = plot_conditional_volatility(returns, fit, forecast_horizon=60)
fig.savefig("examples/conditional_volatility.png")
print("Saved examples/conditional_volatility.png")
