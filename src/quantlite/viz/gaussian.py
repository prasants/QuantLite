"""The tail versus the normal model, Stephen Few style.

One chart, one message: where the normal model puts your tail
threshold, where the data puts it, and the gap between them. The
histogram and the normal curve are quiet grey; the two thresholds get
direct labels; the gap is the only thing on the page with a colour.
"""

from __future__ import annotations

import math
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from scipy import stats

from ..risk.gaussian import versus_gaussian
from .theme import FEW_PALETTE, apply_few_theme, direct_label

__all__ = ["plot_versus_gaussian"]


def plot_versus_gaussian(
    returns: np.ndarray | Any,
    alpha: float = 0.01,
    metric: str = "cvar",
    k: float = 3.0,
    bins: int = 80,
    figsize: tuple[float, float] = (10, 5),
) -> tuple[Figure, Axes]:
    """Plot the return distribution with the normal and data thresholds.

    The arithmetic is :func:`quantlite.risk.gaussian.versus_gaussian`,
    not a reimplementation, so the chart cannot disagree with the
    numbers. ``worst_loss`` is not charted; it is a statement about
    windows, not about a single distribution.

    Args:
        returns: Simple periodic returns. NaN raises, as in the
            underlying comparison.
        alpha: Tail probability for ``var`` and ``cvar``.
        metric: ``"var"``, ``"cvar"``, or ``"sigma_move"``.
        k: Threshold in standard deviations for ``sigma_move``.
        bins: Histogram bins.
        figsize: Figure size in inches.

    Returns:
        Tuple of (Figure, Axes).

    Notes:
        Before QuantLite 1.13 the title rounded the level to a whole percent, so
        ``alpha=0.025`` (a 97.5% level) was titled "98% CVAR". The title now
        shows the level with the decimals it needs.
    """
    if metric not in ("var", "cvar", "sigma_move"):
        raise ValueError(
            f"plot_versus_gaussian charts 'var', 'cvar', or 'sigma_move', got {metric!r}."
        )
    apply_few_theme()
    arr = np.asarray(returns, dtype=float).ravel()
    result = versus_gaussian(arr, alpha=alpha, metric=metric, k=k)

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.hist(
        arr, bins=bins, density=True, alpha=0.5,
        color=FEW_PALETTE["grey_light"], edgecolor=FEW_PALETTE["grey_mid"],
    )
    x = np.linspace(arr.min(), arr.max(), 400)
    pdf = stats.norm.pdf(x, result.mean, result.volatility)
    ax.plot(x, pdf, color=FEW_PALETTE["grey_mid"], linewidth=1.3, linestyle="--")
    direct_label(ax, x[-1], pdf[-1], "  normal", colour=FEW_PALETTE["grey_mid"])

    top = ax.get_ylim()[1]

    if metric in ("var", "cvar"):
        gauss, fat = result.gaussian, result.fat_tail
        ax.axvline(gauss, color=FEW_PALETTE["grey_mid"], linewidth=1.2, linestyle="--")
        ax.axvline(fat, color=FEW_PALETTE["negative"], linewidth=1.6)
        ax.axvspan(min(gauss, fat), max(gauss, fat), color=FEW_PALETTE["negative"], alpha=0.12)

        left_is_fat = fat <= gauss
        left_x, right_x = min(gauss, fat), max(gauss, fat)
        left_text = f"data {fat:.2%}  " if left_is_fat else f"normal {gauss:.2%}  "
        right_text = f"  normal {gauss:.2%}" if left_is_fat else f"  data {fat:.2%}"
        left_colour = FEW_PALETTE["negative"] if left_is_fat else FEW_PALETTE["grey_mid"]
        right_colour = FEW_PALETTE["grey_mid"] if left_is_fat else FEW_PALETTE["negative"]
        direct_label(ax, left_x, top * 0.92, left_text, colour=left_colour, ha="right")
        direct_label(ax, right_x, top * 0.92, right_text, colour=right_colour, ha="left")

        if math.isnan(result.ratio):
            gap_text = "unresolved"
        elif result.ratio >= 1.0:
            gap_text = f"understated {result.ratio:.1f}x"
        else:
            gap_text = f"overstated {1.0 / result.ratio:.1f}x"
        direct_label(
            ax, (left_x + right_x) / 2.0, top * 0.80, gap_text,
            colour=FEW_PALETTE["negative"], ha="center",
        )
        level = f"{(1.0 - alpha) * 100:g}% {metric.upper()}"
    else:
        lo = result.mean - k * result.volatility
        hi = result.mean + k * result.volatility
        for edge in (lo, hi):
            ax.axvline(edge, color=FEW_PALETTE["grey_mid"], linewidth=1.2, linestyle="--")
        ax.axvspan(arr.min(), lo, color=FEW_PALETTE["negative"], alpha=0.12)
        ax.axvspan(hi, arr.max(), color=FEW_PALETTE["negative"], alpha=0.12)
        count = int(round(result.fat_tail * result.n_obs))
        expected = result.gaussian * result.n_obs
        direct_label(
            ax, lo, top * 0.92, f"{count} moves beyond {k:g} sigma  ",
            colour=FEW_PALETTE["negative"], ha="right",
        )
        direct_label(
            ax, hi, top * 0.92, f"  normal expects {expected:.1f}",
            colour=FEW_PALETTE["grey_mid"], ha="left",
        )
        level = f"{k:g}-sigma moves"

    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.set_xlabel("return per period")
    ax.set_ylabel("density")
    ax.set_title(f"Your tail versus the normal model: {level}", loc="left")
    fig.tight_layout()
    return fig, ax
