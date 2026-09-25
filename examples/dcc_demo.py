"""Dynamic conditional correlation demo.

Simulates ten years of daily returns for two assets that are 0.2
correlated in calm markets, with three sixty-day crises in which
correlation jumps to 0.8 and volatility rises two and a half times. The
data are synthetic, so the truth is known and the model can be checked
against it. Fits DCC, prints the numbers quoted in docs/dcc.md, and
draws the correlation chart.

Run from the repository root:

    python examples/dcc_demo.py
"""

from __future__ import annotations

import math
import os

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from quantlite.viz.volatility import plot_conditional_correlation
from quantlite.volatility import fit_dcc

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "images")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# Synthetic data with known crises
# ---------------------------------------------------------------------------

rng = np.random.default_rng(11)
crisis = np.zeros(2520, bool)
for start in (600, 1500, 2200):
    crisis[start:start + 60] = True
rows = [rng.multivariate_normal([0.0003, 0.0003], np.array([[1, r], [r, 1]]) * v**2)
        for r, v in ((0.8, 0.025) if c else (0.2, 0.01) for c in crisis)]
df = pd.DataFrame(rows, columns=["equities", "credit"],
                  index=pd.bdate_range("2016-01-04", periods=2520))

# ---------------------------------------------------------------------------
# Fit and read
# ---------------------------------------------------------------------------

fit = fit_dcc(df)
print(fit.explain())
print()

path = fit.correlation("equities", "credit")
first_days = np.zeros(len(df), bool)
for start in (600, 1500, 2200):
    first_days[start:start + 5] = True
late_days = np.zeros(len(df), bool)
for start in (600, 1500, 2200):
    late_days[start + 30:start + 60] = True
print(f"Correlation, calm days {path[~crisis].mean():.2f}, crisis days {path[crisis].mean():.2f}")
print(f"Correlation, first five crisis days {path[first_days].mean():.2f}, "
      f"last thirty {path[late_days].mean():.2f} (truth 0.80)")
print(f"Long-run correlation {fit.long_run_correlation[0, 1]:.2f}, "
      f"plain correlation of the raw returns {df.corr().iloc[0, 1]:.2f}")

# ---------------------------------------------------------------------------
# What ignoring the dynamics costs, against the known truth
# ---------------------------------------------------------------------------

w = {"equities": 0.5, "credit": 0.5}
dynamic = fit.portfolio_volatility(w)
constant = fit.portfolio_volatility(w, correlation="constant")
raw = df.corr().iloc[0, 1]
wv = fit.conditional_volatility * 0.5
plain = np.sqrt(wv[:, 0] ** 2 + wv[:, 1] ** 2 + 2 * raw * wv[:, 0] * wv[:, 1])


def truth(rho: float, vol: float) -> float:
    return math.sqrt(0.25 * vol**2 * (2 + 2 * rho) * 252)


print()
print(f"{'Correlation used':<34}{'calm':>8}{'crisis':>8}{'first 5':>9}")
for name, series in (("each day's own, from DCC", dynamic),
                     (f"plain, raw returns ({raw:.2f})", plain),
                     (f"constant, long run ({fit.long_run_correlation[0, 1]:.2f})", constant)):
    print(f"{name:<34}{series[~crisis].mean():>8.1%}{series[crisis].mean():>8.1%}"
          f"{series[first_days].mean():>9.1%}")
print(f"{'the truth':<34}{truth(0.2, 0.01):>8.1%}{truth(0.8, 0.025):>8.1%}{truth(0.8, 0.025):>9.1%}")

fc = fit.forecast(60)["correlation"][:, 0, 1]
print()
print(f"Forecast correlation: tomorrow {fc[0]:.2f}, day 20 {fc[19]:.2f}, day 60 {fc[59]:.2f}")
worst = fit.stress_periods()
print(f"{(worst & crisis).sum()} of the {worst.sum()} worst days fall in the crises; "
      f"the latest is {fit.dates[worst][-1].date()}")

# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------

fig, ax = plot_conditional_correlation(fit)
fig.savefig(os.path.join(OUT, "dcc_correlation.png"), dpi=150, bbox_inches="tight")
print("Saved docs/images/dcc_correlation.png")
