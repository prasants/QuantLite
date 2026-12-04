"""Basic performance metrics for return series."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "annualised_return",
    "annualised_volatility",
    "sharpe_ratio",
    "max_drawdown",
]


def annualised_return(returns: np.ndarray | pd.Series | list[float], freq: int = 252) -> float:
    """Compute annualised return from a series of periodic returns.

    Args:
        returns: Simple periodic returns.
        freq: Periods per year (252 for daily, 12 for monthly).

    Returns:
        Annualised return as a float.
    """
    arr = np.asarray(returns, dtype=float)
    if len(arr) == 0:
        return 0.0
    cumulative = (1 + arr).prod()
    return float(cumulative ** (freq / len(arr)) - 1)


def annualised_volatility(returns: np.ndarray | pd.Series | list[float], freq: int = 252) -> float:
    """Compute annualised volatility (standard deviation) of returns.

    Args:
        returns: Simple periodic returns.
        freq: Periods per year.

    Returns:
        Annualised volatility as a float.
    """
    arr = np.asarray(returns, dtype=float)
    if len(arr) == 0:
        return 0.0
    return float(np.std(arr, ddof=1) * np.sqrt(freq))


def sharpe_ratio(
    returns: np.ndarray | pd.Series | list[float],
    risk_free_rate: float = 0.0,
    freq: int = 252,
) -> float:
    """Compute the annualised Sharpe ratio.

    The mean excess return per period over the standard deviation of the
    excess return, scaled by the square root of the periods per year
    (Sharpe, 1966, 1994). This is the same ratio ``honesty_check``, the
    bootstrap interval and the probabilistic and deflated Sharpe ratios
    are built on.

    Args:
        returns: Simple periodic returns.
        risk_free_rate: Annualised risk-free rate; one ``freq``-th of it is
            subtracted from each period's return.
        freq: Periods per year.

    Returns:
        Sharpe ratio, or ``nan`` with fewer than two observations or zero
        volatility.

    Notes:
        Before QuantLite 1.13 this divided the compounded annual return
        (:func:`annualised_return`) by the volatility. Compounding loses
        about half the variance each year, so the old figure fell further
        below the Sharpe ratio the more volatile the series: 0.06 where
        the Sharpe ratio is 0.46 on a series with 80% annual volatility.
    """
    arr = np.asarray(returns, dtype=float)
    if len(arr) < 2:
        return float("nan")
    excess = arr - risk_free_rate / freq
    sd = float(np.std(excess, ddof=1))
    if sd == 0:
        return float("nan")
    return float(np.mean(excess) / sd * np.sqrt(freq))


def max_drawdown(returns: np.ndarray | pd.Series | list[float]) -> float:
    """Compute maximum drawdown from a return series.

    Args:
        returns: Simple periodic returns.

    Returns:
        Maximum drawdown as a negative float (e.g. -0.25 for a 25% drawdown).
    """
    arr = np.asarray(returns, dtype=float)
    if len(arr) == 0:
        return 0.0
    cum = np.cumprod(1 + arr)
    # The starting value is the first peak, so a loss in the first period counts.
    roll_max = np.maximum(np.maximum.accumulate(cum), 1.0)
    drawdown = (cum - roll_max) / roll_max
    return float(min(drawdown.min(), 0.0))
