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
        method: One of five estimators:

            * ``"historical"``: the empirical ``alpha`` quantile.
            * ``"parametric"``: ``mean + sd * z``, with the sample mean and
              the ddof=1 standard deviation.
            * ``"cornish-fisher"``: the parametric quantile with the
              Cornish-Fisher adjustment for skewness and excess kurtosis.
            * ``"evt"``: the peaks-over-threshold estimate. A Generalised
              Pareto Distribution is fitted to the losses above the 90th
              percentile of losses, and VaR is
              ``u + (sigma / xi) * ((n / N_u * alpha) ** -xi - 1)``
              (McNeil, Frey and Embrechts, 2005), with the ``xi -> 0``
              limit ``u - sigma * ln(n / N_u * alpha)``. It always uses
              this estimator, whatever the data.
            * ``"student-t"``: the ``alpha`` quantile of a Student-t
              distribution fitted to the whole sample by maximum
              likelihood.

    Returns:
        VaR as a negative float (loss).

    Raises:
        ValueError: On unknown method or insufficient data. For ``"evt"``,
            also when fewer than 10 losses exceed the threshold, or when
            ``alpha`` is too large for the threshold (the quantile lies in
            the body of the distribution, below the threshold). For
            ``"student-t"``, also when the fit fails.

    Notes:
        Before QuantLite 1.13 ``method="evt"`` fitted a Student-t
        distribution and used a peaks-over-threshold estimate only when
        that fit failed, so the method changed with the data and was
        usually not extreme value theory. For 5,000 draws from a
        Generalised Pareto loss with xi = 0.05 the 0.1% VaR was -0.115
        against -0.074 from peaks over threshold (the true value is
        -0.0825). The Student-t estimate is now ``method="student-t"``.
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

    if method == "student-t":
        return _student_t_var(arr, alpha)

    raise ValueError(
        f"Unknown method: {method}. Use 'historical', 'parametric', 'cornish-fisher', "
        "'evt', or 'student-t'."
    )


def _student_t_var(returns: np.ndarray, alpha: float) -> float:
    """VaR from a Student-t distribution fitted to the whole sample by maximum likelihood."""
    df, loc, scale = stats.t.fit(returns)
    if not (np.isfinite(df) and np.isfinite(loc) and np.isfinite(scale) and scale > 0):
        raise ValueError(
            f"The Student-t fit failed (df={df}, loc={loc}, scale={scale}). "
            "Use method='historical' or method='evt' for this sample."
        )
    return float(stats.t.ppf(alpha, df, loc=loc, scale=scale))


def _evt_gpd_var(
    returns: np.ndarray,
    alpha: float = 0.05,
    threshold_quantile: float = 0.10,
) -> float:
    """Peaks-over-threshold VaR from a Generalised Pareto fit to the tail.

    The threshold ``u`` is the ``1 - threshold_quantile`` percentile of the
    losses. A GPD is fitted to the excesses over ``u`` and VaR is
    ``u + (sigma / xi) * ((n / N_u * alpha) ** -xi - 1)`` (McNeil, Frey and
    Embrechts, 2005), with the limit ``u - sigma * ln(n / N_u * alpha)``
    for ``xi`` near zero.

    Args:
        returns: Return series.
        alpha: Significance level.
        threshold_quantile: Fraction of the losses that lie above the
            threshold (0.10 puts the threshold at the 90th percentile).

    Returns:
        VaR estimate (negative float).

    Raises:
        ValueError: If fewer than 10 losses exceed the threshold, or if
            ``alpha`` is at least ``N_u / n``, which puts the quantile at or
            below the threshold, where the GPD does not apply.
    """
    losses = -returns
    threshold = float(np.percentile(losses, (1 - threshold_quantile) * 100))
    exceedances = losses[losses > threshold] - threshold
    n = len(losses)
    n_exceed = len(exceedances)

    if n_exceed < 10:
        raise ValueError(
            f"Only {n_exceed} losses exceed the threshold ({n} observations); the "
            "peaks-over-threshold estimate needs at least 10. Supply more data, or use "
            "method='historical' or method='student-t'."
        )
    ratio = n / n_exceed * alpha
    if ratio >= 1.0:
        raise ValueError(
            f"alpha={alpha} is too large for the peaks-over-threshold estimate: the "
            f"quantile lies in the body of the distribution, below the threshold (only "
            f"{n_exceed / n:.1%} of losses exceed it). Use alpha below {n_exceed / n:.3f}, "
            "or method='historical'."
        )

    shape, _, gpd_scale = stats.genpareto.fit(exceedances, floc=0)
    if abs(shape) < 1e-10:
        var_loss = threshold - gpd_scale * np.log(ratio)
    else:
        var_loss = threshold + (gpd_scale / shape) * (ratio ** (-shape) - 1)
    return float(-var_loss)


def cvar(
    returns: np.ndarray | pd.Series | list[float],
    alpha: float = 0.05,
) -> float:
    """Compute Conditional VaR (Expected Shortfall).

    The average loss in the worst ``alpha`` fraction of outcomes. It
    averages every observation at or below the interpolated historical
    VaR (``np.percentile`` at ``alpha``), so with ties at the VaR the
    count can exceed ``alpha * n``.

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
    """Compute the annualised Sortino ratio.

    The mean excess return over the target downside deviation (Sortino
    and van der Meer, 1991; Sortino and Price, 1994), with the risk-free
    rate as the target. The downside deviation is the root of the mean
    squared shortfall below the target taken over every observation:
    periods at or above the target count as zero shortfall, they are not
    left out.

    Args:
        returns: Simple periodic returns.
        risk_free_rate: Annualised risk-free rate; also the target.
        freq: Periods per year.

    Returns:
        Sortino ratio; ``inf`` if no period falls below the target and
        the mean excess return is positive; ``nan`` with no observations.

    Notes:
        Before QuantLite 1.13 the squared shortfalls were averaged over
        the losing periods only, which inflates the downside deviation by
        the root of (all periods / losing periods), about 1.4 for a
        symmetric series, and the numerator compounded the mean return.
        The ratio came out about a quarter below this definition.
    """
    arr = _to_array(returns)
    if len(arr) == 0:
        return float("nan")
    excess = arr - risk_free_rate / freq
    shortfall = np.minimum(excess, 0.0)
    downside_dev = float(np.sqrt(np.mean(shortfall**2)))
    mean_excess = float(np.mean(excess))
    if downside_dev == 0:
        if mean_excess == 0:
            return float("nan")
        return float("inf") if mean_excess > 0 else float("-inf")
    return mean_excess / downside_dev * float(np.sqrt(freq))


def calmar_ratio(
    returns: np.ndarray | pd.Series | list[float],
    freq: int = 252,
) -> float:
    """Compute the Calmar ratio (compound annual return / maximum drawdown).

    The annual return is the compound growth rate,
    ``prod(1 + r) ** (freq / n) - 1`` (Young, 1991), taken over the
    absolute maximum drawdown of the same series.

    Args:
        returns: Simple periodic returns.
        freq: Periods per year.

    Returns:
        Calmar ratio. Returns ``inf`` if no drawdown occurred.

    Notes:
        Before QuantLite 1.13 the annual return was
        ``(1 + mean(r)) ** freq - 1``, which ignores volatility drag. On
        500 daily returns with mean 0.05% and standard deviation 1% it gave
        0.154 where the compound annual return is 0.109, so the Calmar
        ratio was overstated by about 40%.
    """
    arr = _to_array(returns)
    if len(arr) == 0:
        return float("nan")

    growth = float(np.prod(1 + arr))
    ann_return = growth ** (freq / len(arr)) - 1 if growth > 0 else -1.0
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

    Volatility uses ``ddof=1`` (the sample standard deviation). Skewness
    and kurtosis are population moments (``scipy.stats`` defaults, no bias
    correction), and kurtosis is excess kurtosis, so a normal sample is
    near 0.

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
