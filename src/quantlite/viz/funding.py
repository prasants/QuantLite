"""Funding carry charts, Stephen Few style.

One chart, one message: what two venues charge for the same exposure,
and what the gap did to a hedged book's P/L. The top panel shows both
venues' funding in annualised terms with direct labels; the bottom
panel shows the cumulative net carry of the hedged pair in money. If
the bottom line drifts down while the top lines look similar, that
drift is the cost the position screen never itemises.
"""

from __future__ import annotations

from typing import Literal

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..crypto.funding import HOURS_PER_YEAR, _infer_interval_hours, hedge_carry
from .theme import FEW_PALETTE, apply_few_theme, direct_label

__all__ = ["plot_funding_carry"]


def plot_funding_carry(
    house_rates: pd.Series,
    hedge_rates: pd.Series,
    notional: float,
    house_side: Literal["long", "short"],
    house_label: str = "house venue",
    hedge_label: str = "hedge venue",
    figsize: tuple[float, float] = (10, 6.5),
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Plot two venues' annualised funding and the hedged pair's carry.

    The carry arithmetic is :func:`quantlite.crypto.funding.hedge_carry`,
    not a reimplementation, so the chart can never disagree with the
    numbers.

    Args:
        house_rates: Settled funding rates on the house venue.
        hedge_rates: Settled funding rates on the hedge venue.
        notional: Position notional in quote currency.
        house_side: The house's net exposure side, ``"long"`` or
            ``"short"``; the hedge is the opposite by construction.
        house_label: Direct label for the house venue's line.
        hedge_label: Direct label for the hedge venue's line.
        figsize: Figure size in inches.

    Returns:
        Tuple of (Figure, (top Axes, bottom Axes)).
    """
    apply_few_theme()
    result = hedge_carry(house_rates, hedge_rates, notional, house_side)

    fig, (ax_rates, ax_carry) = plt.subplots(
        2, 1, figsize=figsize, sharex=True, height_ratios=[2, 1.4]
    )

    # Top panel: annualised funding per venue, stepped because a
    # funding rate is constant within its settlement interval.
    ends = []
    lo, hi = float("inf"), float("-inf")
    for rates, label, colour in (
        (house_rates, house_label, FEW_PALETTE["primary"]),
        (hedge_rates, hedge_label, FEW_PALETTE["secondary"]),
    ):
        hours = _infer_interval_hours(rates, label, None)
        annualised = rates * (HOURS_PER_YEAR / hours) * 100.0
        ax_rates.step(annualised.index, annualised.values, where="post", color=colour, linewidth=1.4)
        ends.append((annualised.index[-1], float(annualised.iloc[-1]), label, colour))
        lo, hi = min(lo, float(annualised.min())), max(hi, float(annualised.max()))

    # Direct labels, nudged apart when the two series end close
    # together; overlapping labels defeat the point of direct labels.
    min_gap = 0.06 * (hi - lo) if hi > lo else 1.0
    (x0, y0, l0, c0), (x1, y1, l1, c1) = ends
    if abs(y0 - y1) < min_gap:
        mid = (y0 + y1) / 2.0
        y0 = mid + min_gap / 2.0 if y0 >= y1 else mid - min_gap / 2.0
        y1 = 2.0 * mid - y0
    direct_label(ax_rates, x0, y0, f"  {l0}", colour=c0)
    direct_label(ax_rates, x1, y1, f"  {l1}", colour=c1)
    ax_rates.axhline(0, color=FEW_PALETTE["grey_mid"], linewidth=0.8)
    ax_rates.set_ylabel("funding, % per year")
    ax_rates.set_title("Funding on the two legs, and what the gap cost", loc="left")

    # Bottom panel: cumulative net carry of the hedged pair, in money.
    contributions = pd.concat([-result.house_leg, -result.hedge_leg]).sort_index()
    cumulative = contributions.cumsum()
    final = float(cumulative.iloc[-1])
    line_colour = FEW_PALETTE["negative"] if final < 0 else FEW_PALETTE["positive"]
    ax_carry.step(cumulative.index, cumulative.values, where="post", color=line_colour, linewidth=1.4)
    ax_carry.axhline(0, color=FEW_PALETTE["grey_mid"], linewidth=0.8)
    direct_label(
        ax_carry,
        cumulative.index[-1],
        final,
        f"  {final:+,.0f}",
        colour=line_colour,
    )
    ax_carry.set_ylabel("cumulative net carry")
    ax_carry.set_xlabel("")

    # Date ticks: few, and never colliding.
    locator = mdates.AutoDateLocator(maxticks=6)
    ax_carry.xaxis.set_major_locator(locator)
    ax_carry.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    fig.tight_layout()
    return fig, (ax_rates, ax_carry)
