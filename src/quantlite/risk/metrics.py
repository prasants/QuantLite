"""Risk metrics: VaR, CVaR, Sortino, Calmar, and more.

All functions accept NumPy arrays or pandas Series of simple returns.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd
from scipy import stats

from ..core.types import DrawdownInfo, ReturnMoments

__all__ = [
    "value_at_risk",
    "cvar",
    "sortino_ratio",
    "calmar_ratio",
    "max_drawdown_duration",
    "return_moments",
    "omega_ratio",
    "tail_ratio",
]


def _to_array(returns: np.ndarray | pd.Series | list[float]) -> np.ndarray:
    """Coerce returns to a clean float64 array, dropping NaNs."""
    arr = np.asarray(returns, dtype=float)
    return arr[~np.isnan(arr)]


def value_at_risk(
    returns: np.ndarray | pd.Series | list[float],
    alpha: float = 0.05,
    method: str = "historical",
) -> float:
    """Compute Value at Risk at a given confidence level.

    Args:
        returns: Simple periodic returns.
        alpha: Significance level (0.05 = 95% VaR).
        method: One of ``"historical"``, ``"parametric"``, or ``"cornish-fisher"``.

    Returns:
        VaR as a negative float (loss).

    Raises:
        ValueError: On unknown method or insufficient data.
    """
    arr = _to_array(returns)
    if len(arr) < 2:
        raise ValueError("Need at least 2 observations for VaR")

    if method == "historical":
        return float(np.percentile(arr, alpha * 100))

    mu, sigma = float(np.mean(arr)), float(np.std(arr, ddof=1))
    z = stats.norm.ppf(alpha)

    if method == "parametric":
        return float(mu + sigma * z)

    if method == "cornish-fisher":
        s = float(stats.skew(arr))
        k = float(stats.kurtosis(arr))  # excess kurtosis
        z_cf = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
        return float(mu + sigma * z_cf)

    if method == "evt":
        return _evt_gpd_var(arr, alpha)

    raise ValueError(
        f"Unknown method: {method}. Use 'historical', 'parametric', 'cornish-fisher', or 'evt'."
    )


def _evt_gpd_var(
    returns: np.ndarray,
    alpha: float = 0.05,
    threshold_quantile: float = 0.10,
) -> float:
    """EVT VaR using Student-t fitting with GPD fallback.

    Fits a Student-t distribution to capture heavy tails, which
    produces wider (more conservative) VaR than a Gaussian assumption
    when excess kurtosis is present. Falls back to GPD Peaks Over
    Threshold if the t-fit fails.

    Args:
        returns: Return series.
        alpha: Significance level.
        threshold_quantile: Quantile of losses used as the GPD threshold
            (used only in fallback).

    Returns:
        VaR estimate (negative float).
    """
    # Primary: fit Student-t distribution (captures heavy tails)
    try:
        df, loc, scale = stats.t.fit(returns)
        if df > 2 and scale > 0:
            return float(stats.t.ppf(alpha, df, loc=loc, scale=scale))
    except Exception:
        pass

    # Fallback: GPD Peaks Over Threshold
    losses = -returns
    threshold = float(np.percentile(losses, (1 - threshold_quantile) * 100))
    exceedances = losses[losses > threshold] - threshold

    if len(exceedances) < 10:
        return float(np.percentile(returns, alpha * 100))

    shape, _, gpd_scale = stats.genpareto.fit(exceedances, floc=0)
    n = len(losses)
    n_exceed = len(exceedances)
    var_loss = threshold + (gpd_scale / shape) * ((n / n_exceed * alpha) ** (-shape) - 1)
    return float(-var_loss)


def cvar(
    returns: np.ndarray | pd.Series | list[float],
    alpha: float = 0.05,
) -> float:
    """Compute Conditional VaR (Expected Shortfall).

    The average loss in the worst ``alpha`` fraction of outcomes.

    Args:
        returns: Simple periodic returns.
        alpha: Significance level.

    Returns:
        CVaR as a negative float.
    """
    arr = _to_array(returns)
    if len(arr) < 2:
        raise ValueError("Need at least 2 observations for CVaR")
    var = value_at_risk(arr, alpha=alpha, method="historical")
    tail = arr[arr <= var]
    if len(tail) == 0:
        return float(var)
    return float(np.mean(tail))


def sortino_ratio(
    returns: np.ndarray | pd.Series | list[float],
    risk_free_rate: float = 0.0,
    freq: int = 252,
) -> float:
    """Compute the annualised Sortino ratio (downside deviation only).

    Args:
        returns: Simple periodic returns.
        risk_free_rate: Annualised risk-free rate.
        freq: Periods per year.

    Returns:
        Sortino ratio, or ``nan`` if downside deviation is zero.
    """
    arr = _to_array(returns)
    if len(arr) == 0:
        return float("nan")

    excess = arr - risk_free_rate / freq
    downside = excess[excess < 0]
    if len(downside) == 0:
        return float("inf")

    downside_dev = float(np.sqrt(np.mean(downside**2)) * np.sqrt(freq))
    ann_return = float((1 + np.mean(arr)) ** freq - 1)
    return (ann_return - risk_free_rate) / downside_dev


def calmar_ratio(
    returns: np.ndarray | pd.Series | list[float],
    freq: int = 252,
) -> float:
    """Compute the Calmar ratio (annualised return / max drawdown).

    Args:
        returns: Simple periodic returns.
        freq: Periods per year.

    Returns:
        Calmar ratio. Returns ``inf`` if no drawdown occurred.
    """
    arr = _to_array(returns)
    if len(arr) == 0:
        return float("nan")

    ann_return = float((1 + np.mean(arr)) ** freq - 1)
    dd_info = max_drawdown_duration(arr)
    if dd_info.max_drawdown == 0:
        return float("inf")
    return ann_return / abs(dd_info.max_drawdown)


def max_drawdown_duration(
    returns: np.ndarray | pd.Series | list[float],
) -> DrawdownInfo:
    """Compute maximum drawdown and its duration in periods.

    Args:
        returns: Simple periodic returns.

    Returns:
        A ``DrawdownInfo`` dataclass with max drawdown, duration,
        start index, and end index.
    """
    arr = _to_array(returns)
    if len(arr) == 0:
        return DrawdownInfo(max_drawdown=0.0, duration=0, start_idx=0, end_idx=0)

    # Wealth path with the starting value as position 0, so a loss in the
    # first period counts; position k is the value after return k - 1.
    path = np.concatenate([[1.0], np.cumprod(1 + arr)])
    roll_max = np.maximum.accumulate(path)
    drawdowns = (path - roll_max) / roll_max

    trough_pos = int(np.argmin(drawdowns))
    max_dd = float(drawdowns[trough_pos])
    if max_dd == 0.0:
        return DrawdownInfo(max_drawdown=0.0, duration=0, start_idx=0, end_idx=0)

    peak_pos = int(np.argmax(path[: trough_pos + 1]))
    return DrawdownInfo(
        max_drawdown=max_dd,
        duration=trough_pos - peak_pos,
        start_idx=max(peak_pos - 1, 0),
        end_idx=trough_pos - 1,
    )


def return_moments(
    returns: np.ndarray | pd.Series | list[float],
) -> ReturnMoments:
    """Compute descriptive statistics of a return series.

    Args:
        returns: Simple periodic returns.

    Returns:
        A ``ReturnMoments`` dataclass (mean, volatility, skewness, kurtosis).
    """
    arr = _to_array(returns)
    if len(arr) < 4:
        raise ValueError("Need at least 4 observations for moment estimation")

    return ReturnMoments(
        mean=float(np.mean(arr)),
        volatility=float(np.std(arr, ddof=1)),
        skewness=float(stats.skew(arr)),
        kurtosis=float(stats.kurtosis(arr)),  # excess kurtosis
    )


def omega_ratio(
    returns: np.ndarray | pd.Series | list[float],
    threshold: float = 0.0,
) -> float:
    """Compute the Omega ratio: probability-weighted gains over losses.

    Args:
        returns: Simple periodic returns.
        threshold: Minimum acceptable return.

    Returns:
        Omega ratio. Returns ``inf`` if no losses below threshold.
    """
    arr = _to_array(returns)
    if len(arr) == 0:
        return float("nan")

    gains = np.sum(np.maximum(arr - threshold, 0.0))
    losses = np.sum(np.maximum(threshold - arr, 0.0))

    if losses == 0:
        return float("inf")
    return float(gains / losses)


def tail_ratio(
    returns: np.ndarray | pd.Series | list[float],
    alpha: float = 0.05,
) -> float:
    """Compute the tail ratio: right tail magnitude over left tail magnitude.

    A ratio > 1 indicates fatter right tails (more upside extremes).

    Args:
        returns: Simple periodic returns.
        alpha: Percentile for tail measurement.

    Returns:
        Tail ratio as a positive float.
    """
    arr = _to_array(returns)
    if len(arr) < 2:
        return float("nan")

    right_tail = float(np.percentile(arr, 100 - alpha * 100))
    left_tail = float(np.percentile(arr, alpha * 100))

    if left_tail == 0:
        return float("inf")
    return float(abs(right_tail / left_tail))
