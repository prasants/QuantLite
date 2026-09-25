"""Conditional volatility charts, Stephen Few style.

One chart, one message: what the market's volatility has been doing,
what the model believes it is now, and where it is heading. Absolute
returns form the quiet grey backdrop; the conditional volatility line
carries the story; the long-run level and the forecast get direct
labels, not a legend.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .theme import FEW_PALETTE, apply_few_theme, direct_label

__all__ = ["plot_conditional_volatility"]


def plot_conditional_volatility(
    returns: np.ndarray | Any,
    fit: Any,
    forecast_horizon: int = 0,
    figsize: tuple[float, float] = (10, 5),
) -> tuple[Figure, Axes]:
    """Plot annualised conditional volatility over a return series.

    Shows annualised absolute returns as a grey backdrop, the fitted
    conditional volatility as the primary line, the unconditional
    (long-run) level as a dashed reference, and, if requested, the
    forecast path continuing beyond the sample.

    Args:
        returns: The return series the model was fitted on. A pandas
            Series with a DatetimeIndex gets proper dates on the x axis;
            plain arrays get observation numbers.
        fit: A fitted model from :func:`quantlite.volatility.fit_garch`.
        forecast_horizon: Periods of forecast to append after the
            sample (default 0, meaning no forecast).
        figsize: Figure size in inches.

    Returns:
        Tuple of (Figure, Axes).
    """
    if forecast_horizon < 0:
        raise ValueError(f"forecast_horizon must be non-negative, got {forecast_horizon}.")

    apply_few_theme()
    arr = np.asarray(returns, dtype=float)
    n = len(arr)
    if n != len(fit.conditional_volatility):
        raise ValueError(
            "returns and the fitted conditional volatility disagree on length "
            f"({n} versus {len(fit.conditional_volatility)}); pass the series "
            "the model was fitted on."
        )

    index = getattr(returns, "index", None)
    x = np.asarray(index) if index is not None else np.arange(n)

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # Backdrop: annualised absolute returns, the raw material of the fit.
    abs_ann = np.abs(arr - fit.mean) * np.sqrt(fit.freq)
    ax.plot(x, abs_ann, color=FEW_PALETTE["grey_light"], linewidth=0.7)

    # The story: conditional volatility. When a forecast follows, the
    # label sits above the line so the two end labels cannot collide.
    ax.plot(x, fit.conditional_volatility, color=FEW_PALETTE["primary"], linewidth=1.6)
    direct_label(
        ax, x[-1], float(fit.conditional_volatility[-1]),
        f" conditional {fit.conditional_volatility[-1]:.1%}",
        colour=FEW_PALETTE["primary"],
        va="bottom" if forecast_horizon > 0 else "center",
    )

    # Reference: the long-run level the forecast reverts to.
    if np.isfinite(fit.unconditional_vol):
        ax.axhline(
            fit.unconditional_vol, color=FEW_PALETTE["grey_mid"],
            linewidth=1.0, linestyle=(0, (4, 3)),
        )
        direct_label(
            ax, x[0], fit.unconditional_vol,
            f"long run {fit.unconditional_vol:.1%} ",
            colour=FEW_PALETTE["grey_mid"], ha="left", va="bottom",
        )

    if forecast_horizon > 0:
        vols = fit.forecast(horizon=forecast_horizon)
        fx: np.ndarray
        if index is not None and len(index) >= 2:
            # Extend a datetime index by its own spacing; fall back to
            # observation numbers if the index will not extend cleanly.
            try:
                step = index[-1] - index[-2]
                fx = np.asarray([index[-1] + step * (h + 1) for h in range(forecast_horizon)])
            except TypeError:
                fx = np.arange(n, n + forecast_horizon)
        else:
            fx = np.arange(n, n + forecast_horizon)
        ax.plot(fx, vols, color=FEW_PALETTE["secondary"], linewidth=1.6)
        direct_label(
            ax, fx[-1], float(vols[-1]),
            f" forecast {vols[-1]:.1%}",
            colour=FEW_PALETTE["secondary"],
        )

    ax.set_ylabel("Annualised volatility")
    ax.set_ylim(bottom=0)
    model_name = {"garch": "GARCH(1,1)", "gjr": "GJR-GARCH(1,1)", "egarch": "EGARCH(1,1)"}.get(
        fit.model, fit.model,
    )
    dist_name = "Student-t" if fit.dist == "t" else "Gaussian"
    ax.set_title(f"Conditional volatility: {model_name}, {dist_name} innovations")
    fig.tight_layout()
    return fig, ax
