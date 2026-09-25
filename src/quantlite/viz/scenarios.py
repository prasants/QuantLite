"""Historical crisis charts, Stephen Few style.

Two charts. One compares crises: how far this portfolio fell in each,
one bar per crisis, the worst in red and the rest in grey. The other
follows one crisis: the portfolio's value from the day before the
stress through its recovery, with the crisis window shaded.
"""

from __future__ import annotations

from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .theme import FEW_PALETTE, apply_few_theme, direct_label

__all__ = ["plot_replay", "plot_replay_summary"]


def _day(ts: Any) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts.day} {ts.strftime('%b %Y')}"


def plot_replay_summary(
    summary: Any, figsize: tuple[float, float] | None = None, title: str | None = None,
) -> tuple[Figure, Axes]:
    """How far the portfolio fell in each crisis, oldest at the top.

    Args:
        summary: The result of :func:`quantlite.scenarios.replay_all`.
        figsize: Figure size in inches; by default it grows with the
            number of crises.
        title: Chart title; by default "Worst fall in each crisis".

    Returns:
        Tuple of (Figure, Axes).
    """
    replays = list(summary.replays)
    if not replays:
        raise ValueError("nothing was replayed, so there is nothing to plot; see summary.skipped.")
    apply_few_theme()
    n = len(replays)
    fig, ax = plt.subplots(1, 1, figsize=figsize or (9, 0.42 * n + 1.3))
    falls = np.array([-r.max_drawdown for r in replays])
    worst = int(np.argmax(falls))
    y = np.arange(n)[::-1]
    colours = [FEW_PALETTE["negative"] if i == worst else FEW_PALETTE["grey_mid"] for i in range(n)]
    ax.barh(y, falls, color=colours, height=0.62)
    for yi, fall, colour in zip(y, falls, colours):
        direct_label(ax, float(fall), float(yi), f"  {fall:.1%}", colour=colour)
    ax.set_yticks(y)
    ax.set_yticklabels([
        f"{r.scenario.name}, {r.scenario.year}" + (f" (without {', '.join(r.excluded)})" if r.excluded else "")
        for r in replays
    ])
    ax.grid(False)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, float(falls.max()) * 1.18 or 1.0)
    ax.set_title(title or "Worst fall in each crisis", loc="left")
    fig.tight_layout()
    return fig, ax


def plot_replay(
    replay: Any, figsize: tuple[float, float] = (10, 4.5), title: str | None = None,
) -> tuple[Figure, Axes]:
    """The portfolio's value through one crisis and after it.

    The path starts at 1 on the close before the crisis. The window is
    shaded; the starting value is a dashed reference; the lowest point
    and, if it came, the recovery are labelled directly.

    Args:
        replay: The result of :func:`quantlite.scenarios.replay`.
        figsize: Figure size in inches.
        title: Chart title; by default the crisis name.

    Returns:
        Tuple of (Figure, Axes).
    """
    apply_few_theme()
    sc = replay.scenario
    path: pd.Series = replay.path
    start, end = sc.start_date, sc.end_date
    window_len = end - start
    if replay.recovery_date is not None:
        stop = replay.recovery_date + max(window_len * 0.25, pd.Timedelta(days=20))
    else:
        stop = end + max(window_len, pd.Timedelta(days=60))
    shown = path.loc[:stop]

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.axvspan(start, end, color=FEW_PALETTE["grey_light"], linewidth=0)
    ax.plot(shown.index, shown.to_numpy(), color=FEW_PALETTE["grey_dark"], linewidth=1.4)
    ax.axhline(1.0, color=FEW_PALETTE["grey_mid"], linewidth=1.0, linestyle=(0, (4, 3)))
    direct_label(ax, shown.index[0], 1.0, " starting value", colour=FEW_PALETTE["grey_mid"],
                 ha="left", va="bottom")

    low_i = int(np.argmin(shown.to_numpy()))
    low_at = pd.DatetimeIndex(shown.index)[low_i]
    low = float(shown.iloc[low_i])
    low_x = float(mdates.date2num(low_at))
    ax.plot([low_x], [low], "o", color=FEW_PALETTE["negative"], markersize=5)
    direct_label(ax, low_x, low, f"  lowest {low - 1:+.1%}, {_day(low_at)}",
                 colour=FEW_PALETTE["negative"], va="top")
    if replay.recovery_date is not None:
        ax.plot([replay.recovery_date], [float(path.loc[replay.recovery_date])], "o",
                color=FEW_PALETTE["positive"], markersize=5)
        direct_label(ax, replay.recovery_date, float(path.loc[replay.recovery_date]),
                     f"recovered {_day(replay.recovery_date)}  ",
                     colour=FEW_PALETTE["positive"], ha="right", va="bottom")
    locator = mdates.AutoDateLocator(minticks=3, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_ylabel("value of 1 invested at the start")
    ax.set_title(title or f"{sc.name}: the crisis shaded, then the way back", loc="left")
    fig.tight_layout()
    return fig, ax
