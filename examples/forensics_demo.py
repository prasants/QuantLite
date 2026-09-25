"""Forensics demonstration: Deflated Sharpe, minimum track record, and signal decay.

Generates three charts for the v0.5 documentation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from quantlite.forensics import (
    deflated_sharpe_ratio,
    min_track_record_length,
    signal_decay,
)
from quantlite.viz.theme import FEW_PALETTE, apply_few_theme, direct_label

apply_few_theme()

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Chart 1: Deflated Sharpe Ratio vs number of trials
# ---------------------------------------------------------------------------
# Sharpe ratios are quoted annualised; the forensics functions take them
# per period, so divide by the square root of periods per year.
FREQ = 252
N_OBS = 2 * FREQ  # two years of daily returns
trials = [1, 5, 10, 25, 50, 100, 200]
annual_sharpes = [1.0, 1.5, 2.0]
colours = [FEW_PALETTE["primary"], FEW_PALETTE["secondary"], FEW_PALETTE["positive"]]

fig, ax = plt.subplots(figsize=(10, 5))
for annual, colour in zip(annual_sharpes, colours):
    per_period = annual / np.sqrt(FREQ)
    dsr_vals = [deflated_sharpe_ratio(per_period, t, N_OBS) for t in trials]
    ax.plot(trials, dsr_vals, color=colour, linewidth=2, marker="o", markersize=4)
    direct_label(ax, trials[-1], dsr_vals[-1], f"  Sharpe {annual:.1f}", colour=colour, fontsize=9)

ax.set_xscale("log")
ax.set_xticks(trials)
ax.set_xticklabels([str(t) for t in trials])
ax.set_xlabel("Number of strategies tried (two years of daily returns each)")
ax.set_ylabel("Probability the Sharpe is genuine")
ax.set_title("The more you try, the less you should believe", loc="left")
ax.axhline(y=0.95, color=FEW_PALETTE["grey_mid"], linewidth=1.0, linestyle="--")
direct_label(ax, trials[-1], 0.96, "95% confidence", colour=FEW_PALETTE["grey_mid"], fontsize=9, ha="right", va="bottom")
ax.set_ylim(0, 1.05)
fig.savefig(OUT / "deflated_sharpe.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved {OUT / 'deflated_sharpe.png'}")

# ---------------------------------------------------------------------------
# Chart 2: Minimum Track Record Length
# ---------------------------------------------------------------------------
sharpe_range = np.linspace(0.5, 3.0, 60)
fig, ax = plt.subplots(figsize=(10, 5))
for freq, label, colour in ((252, "daily data", FEW_PALETTE["primary"]),
                            (12, "monthly data", FEW_PALETTE["secondary"])):
    years = [min_track_record_length(s / np.sqrt(freq)) / freq for s in sharpe_range]
    ax.plot(sharpe_range, years, color=colour, linewidth=2)
    direct_label(ax, sharpe_range[-1], years[-1], f"  {label}", colour=colour, fontsize=10)

ax.set_yscale("log")
ax.set_yticks([0.5, 1, 2, 5, 10, 20])
ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
ax.set_xlabel("Observed Sharpe ratio, annualised")
ax.set_ylabel("Years of track record needed (95%)")
ax.set_title("How long before a Sharpe ratio can be trusted", loc="left")
ax.set_xlim(0.5, 3.45)
fig.savefig(OUT / "min_track_record.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved {OUT / 'min_track_record.png'}")

# ---------------------------------------------------------------------------
# Chart 3: Signal Decay
# ---------------------------------------------------------------------------
rng = np.random.default_rng(42)
n = 500
returns = rng.normal(0.0005, 0.01, n)
# Signal = lagged returns + increasing noise
signal_vals = np.roll(returns, 1) + rng.normal(0, 0.003, n)
signal_vals[0] = 0.0

lags = [1, 2, 3, 5, 7, 10, 15, 20]
result = signal_decay(returns, signal_vals, lags=lags)

decay_lags = [x[0] for x in result["decay_curve"]]
decay_corrs = [x[1] for x in result["decay_curve"]]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(
    decay_lags,
    decay_corrs,
    color=FEW_PALETTE["primary"],
    linewidth=2,
    marker="o",
    markersize=5,
)

# Direct labels
for i in range(len(decay_lags)):
    lg = decay_lags[i]
    corr = decay_corrs[i]
    va = "bottom" if i % 2 == 0 else "top"
    offset = 0.01 if va == "bottom" else -0.01
    direct_label(
        ax,
        lg,
        corr + offset,
        f"{corr:.3f}",
        ha="center",
        va=va,
        fontsize=9,
    )

# Mark half-life
if result["half_life"] is not None:
    hl = result["half_life"]
    ax.axvline(
        x=hl,
        color=FEW_PALETTE["secondary"],
        linewidth=1.5,
        linestyle="--",
    )
    ax.annotate(
        f"Half-life: {hl:.0f} periods",
        xy=(hl, max(decay_corrs) * 0.7),
        fontsize=10,
        color=FEW_PALETTE["secondary"],
        ha="left",
        bbox={
            "boxstyle": "round,pad=0.2",
            "fc": "white",
            "ec": "none",
            "alpha": 0.9,
        },
    )

ax.set_xlabel("Lag (periods)")
ax.set_ylabel("Correlation")
ax.set_title("Signal Decay: How Fast Does Alpha Disappear?")
fig.savefig(OUT / "signal_decay.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved {OUT / 'signal_decay.png'}")
