"""Historical crisis replay demo.

Fetches daily prices for SPY (US stocks), TLT (long Treasuries), GLD
(gold) and bitcoin from Yahoo Finance, then asks what a 60/40 portfolio,
and one with a little gold and bitcoin, did in every crisis in the
catalogue. Prints the figures quoted in docs/historical_scenarios.md and
draws its two charts.

Needs a network connection and yfinance (pip install quantlite[yahoo]).
Run from the repository root:

    python examples/historical_replay_demo.py
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from quantlite.data import fetch
from quantlite.scenarios import historical_scenarios, replay, replay_all
from quantlite.viz.scenarios import plot_replay, plot_replay_summary

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "images")
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 120)

print(historical_scenarios()[["name", "start", "end", "anchor", "anchor_move"]].to_string())
print()

# Each market arrives on its own calendar and time zone; replay aligns
# them itself when given the fetched frames and prices=True.
data = fetch(["SPY", "TLT", "GLD", "BTC-USD"], source="yahoo", period="max", cache=False)
print("Data through", max(frame.index[-1] for frame in data.values()).date())
print()

balanced = {"SPY": 0.6, "TLT": 0.4}
summary = replay_all(data, balanced, prices=True)
print(summary.explain())
print(summary.table()[["portfolio_return", "max_drawdown", "worst_period", "recovery_days"]].round(3).to_string())
print()

for key in ("gfc_2008", "covid_2020", "inflation_2022"):
    print(summary[key].explain())
    print()

mixed = {"SPY": 0.5, "TLT": 0.3, "GLD": 0.1, "BTC-USD": 0.1}
for key in ("covid_2020", "ftx_2022"):
    print(replay(data, key, mixed, prices=True).explain())
    print()

fig, _ = plot_replay_summary(summary, title="Worst fall in each crisis: 60% SPY, 40% TLT")
fig.savefig(os.path.join(OUT, "replay_summary.png"), dpi=150, bbox_inches="tight")
fig, _ = plot_replay(summary["inflation_2022"], title="2022: stocks and bonds fell together, 60% SPY, 40% TLT")
fig.savefig(os.path.join(OUT, "replay_inflation_2022.png"), dpi=150, bbox_inches="tight")
print("Saved docs/images/replay_summary.png and docs/images/replay_inflation_2022.png")
