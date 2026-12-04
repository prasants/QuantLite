"""Portfolio rebalancing strategies: calendar, threshold, and tactical.

All rebalancing functions accept a weights function and a returns DataFrame,
returning a ``RebalanceResult`` with portfolio returns, weight history,
rebalance dates, and turnover statistics.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd

__all__ = [
    "RebalanceResult",
    "rebalance_calendar",
    "rebalance_threshold",
    "rebalance_tactical",
]


@dataclass(frozen=True)
class RebalanceResult:
    """Result container for a rebalancing strategy.

    Attributes:
        portfolio_returns: Daily portfolio return series.
        weights_over_time: DataFrame of weights at each date.
        rebalance_dates: List of dates when rebalancing occurred.
        turnover: Total turnover (sum of absolute weight changes).
        n_rebalances: Number of rebalance events.
    """

    portfolio_returns: pd.Series
    weights_over_time: pd.DataFrame
    rebalance_dates: list
    turnover: float
    n_rebalances: int

    def __repr__(self) -> str:
        return (
            f"RebalanceResult(rebalances={self.n_rebalances}, "
            f"turnover={self.turnover:.4f}, periods={len(self.portfolio_returns)})"
        )


def _drift_weights(
    current_weights: np.ndarray,
    returns_row: np.ndarray,
) -> np.ndarray:
    """Drift weights forward by one period's returns."""
    new_values = current_weights * (1 + returns_row)
    total = new_values.sum()
    if total < 1e-12:
        return current_weights
    return np.asarray(new_values / total)


def _normalise_target(
    target: dict[str, float],
    names: list[str],
) -> np.ndarray:
    """Turn a weights dict into a normalised array in column order."""
    target_w = np.array([target.get(name, 0.0) for name in names], dtype=float)
    s = target_w.sum()
    if s > 1e-12:
        target_w = target_w / s
    return target_w


def _check_lag(lag: int, initial_weights: dict[str, float] | None) -> None:
    """Validate the timing arguments shared by all three strategies."""
    if not isinstance(lag, (int, np.integer)) or lag < 0:
        raise ValueError(f"lag must be a non-negative integer, got {lag!r}")
    if initial_weights is not None and lag == 0:
        raise ValueError(
            "initial_weights applies only when lag >= 1; with lag=0 the weights "
            "function sets the weights for the first period itself"
        )


def _run_rebalance_loop(
    returns_df: pd.DataFrame,
    weights_func: Callable[[pd.DataFrame], dict[str, float]],
    should_rebalance: Callable[[int, pd.DatetimeIndex, np.ndarray, np.ndarray | None], bool],
    regime_labels: np.ndarray | None = None,
    *,
    lag: int = 1,
    initial_weights: dict[str, float] | None = None,
) -> RebalanceResult:
    """Core rebalancing loop shared by all strategies.

    A rebalance decided at period ``i`` uses returns up to and including
    period ``i``, and the weights it chooses earn from period ``i + lag``.

    Args:
        returns_df: Asset returns DataFrame.
        weights_func: Callable that returns target weights dict.
        should_rebalance: Callable(idx, dates, current_weights, regime_labels) -> bool.
            It is called once for every period, in order. With ``lag >= 1`` the
            current weights it receives are those at the close of period ``idx``.
        regime_labels: Optional regime label array.
        lag: Periods between the data a rebalance uses and the first period the
            new weights earn. ``0`` applies the weights to the same period.
        initial_weights: Weights held in period 0 when ``lag >= 1``. Without them
            the portfolio is in cash (earns zero) until the first rebalance lands.

    Returns:
        ``RebalanceResult`` with full history.
    """
    _check_lag(lag, initial_weights)
    names = list(returns_df.columns)
    n_assets = len(names)
    dates = cast(pd.DatetimeIndex, returns_df.index)
    n_periods = len(dates)

    weights_history = np.zeros((n_periods, n_assets))
    portfolio_rets = np.zeros(n_periods)
    rebalance_dates: list = []
    total_turnover = 0.0

    current_weights = np.zeros(n_assets)
    pending: dict[int, np.ndarray] = {}

    def apply(period: int, target_w: np.ndarray) -> None:
        nonlocal current_weights, total_turnover
        total_turnover += float(np.sum(np.abs(target_w - current_weights)))
        current_weights = target_w
        rebalance_dates.append(dates[period])

    def decide(i: int) -> None:
        triggered = should_rebalance(i, dates, current_weights, regime_labels)
        if i == 0:
            triggered = initial_weights is None
        if not triggered or i + lag >= n_periods:
            return
        target_w = _normalise_target(weights_func(returns_df.iloc[: i + 1]), names)
        if lag == 0:
            apply(i, target_w)
        else:
            pending[i + lag] = target_w

    if initial_weights is not None:
        apply(0, _normalise_target(initial_weights, names))

    for i in range(n_periods):
        returns_row = returns_df.iloc[i].to_numpy(dtype=float)

        if i in pending:
            apply(i, pending.pop(i))
        if lag == 0:
            decide(i)

        # Portfolio return for this period
        portfolio_rets[i] = float(current_weights @ returns_row)
        weights_history[i] = current_weights

        # Drift weights
        current_weights = _drift_weights(current_weights, returns_row)

        if lag > 0:
            decide(i)

    return RebalanceResult(
        portfolio_returns=pd.Series(portfolio_rets, index=dates),
        weights_over_time=pd.DataFrame(weights_history, index=dates, columns=names),
        rebalance_dates=rebalance_dates,
        turnover=total_turnover,
        n_rebalances=len(rebalance_dates),
    )


def rebalance_calendar(
    returns_df: pd.DataFrame,
    weights_func: Callable[[pd.DataFrame], dict[str, float]],
    freq: str = "monthly",
    *,
    lag: int = 1,
    initial_weights: dict[str, float] | None = None,
) -> RebalanceResult:
    """Rebalance at fixed calendar intervals.

    The weights function is called at the first observation of each calendar
    period (and at the first observation overall) with the returns up to and
    including that observation.

    Args:
        returns_df: Asset returns DataFrame with DatetimeIndex.
        weights_func: Callable returning target weights dict.
        freq: One of ``"daily"``, ``"weekly"``, ``"monthly"``, ``"quarterly"``.
            Weeks run Monday to Sunday and may span a year end.
        lag: Periods between the data the weights function sees and the first
            period the weights earn. Default 1.
        initial_weights: Weights held in period 0 (needs ``lag >= 1``). Without
            them period 0 is spent in cash.

    Returns:
        ``RebalanceResult`` with periodic rebalancing. ``rebalance_dates`` are the
        dates the new weights took effect.

    Raises:
        ValueError: If ``freq`` is not one of the four names, the index is not a
            ``DatetimeIndex``, or ``lag`` or ``initial_weights`` is invalid.

    Notes:
        Before QuantLite 1.13 the weights function saw the return of the
        period its weights then earned (what ``lag=0`` still does). A rule
        that picked each day's best asset earned 0.28% a day on data where
        acting a day later earns 0.08%. With the default ``lag=1`` the
        weights chosen at the close of one period earn from the next, so
        period 0 is spent in cash unless ``initial_weights`` is given.
    """
    periods = {"weekly": "W", "monthly": "M", "quarterly": "Q"}
    if freq != "daily" and freq not in periods:
        raise ValueError(
            f"Unknown freq {freq!r}; use 'daily', 'weekly', 'monthly' or 'quarterly'"
        )
    if not isinstance(returns_df.index, pd.DatetimeIndex):
        raise ValueError(
            "Calendar rebalancing needs dates: returns_df must have a DatetimeIndex "
            f"(got {type(returns_df.index).__name__})"
        )
    keys: np.ndarray | None = None
    if freq != "daily":
        naive = returns_df.index.tz_localize(None) if returns_df.index.tz else returns_df.index
        keys = np.asarray(naive.to_period(periods[freq]).asi8)

    def should_rebalance(
        idx: int,
        _dates: pd.DatetimeIndex,
        _w: np.ndarray,
        _r: np.ndarray | None,
    ) -> bool:
        if idx == 0 or keys is None:
            return True
        return bool(keys[idx] != keys[idx - 1])

    return _run_rebalance_loop(
        returns_df, weights_func, should_rebalance, lag=lag, initial_weights=initial_weights
    )


def rebalance_threshold(
    returns_df: pd.DataFrame,
    weights_func: Callable[[pd.DataFrame], dict[str, float]],
    threshold: float = 0.05,
    *,
    lag: int = 1,
    initial_weights: dict[str, float] | None = None,
) -> RebalanceResult:
    """Rebalance when any weight drifts beyond the threshold.

    Args:
        returns_df: Asset returns DataFrame.
        weights_func: Callable returning target weights dict.
        threshold: Maximum allowed drift from target for any asset.
        lag: Periods between the data the weights function sees and the first
            period the weights earn. Default 1. With ``lag >= 1`` drift is
            measured at the close of each period.
        initial_weights: Weights held in period 0 (needs ``lag >= 1``), also the
            first target. Without them period 0 is spent in cash.

    Returns:
        ``RebalanceResult`` with threshold-triggered rebalancing.

    Notes:
        Before QuantLite 1.13 the weights function saw the return of the
        period its weights then earned (what ``lag=0`` still does). A rule
        that picked each day's best asset earned 0.28% a day on data where
        acting a day later earns 0.08%. With the default ``lag=1`` the
        weights chosen at the close of one period earn from the next, so
        period 0 is spent in cash unless ``initial_weights`` is given.
    """
    _check_lag(lag, initial_weights)
    names = list(returns_df.columns)
    last_target: np.ndarray | None = None
    if initial_weights is not None:
        last_target = _normalise_target(initial_weights, names)
    lands_at = -1  # period in which the latest order takes effect

    def should_rebalance(
        idx: int,
        _dates: pd.DatetimeIndex,
        current_weights: np.ndarray,
        _r: np.ndarray | None,
    ) -> bool:
        if last_target is None:
            return True
        if idx < lands_at:
            return False  # an order is on its way; the drift it answers is still showing
        if current_weights.sum() < 1e-12:
            return False  # still in cash, waiting for a rebalance to land
        drift = np.max(np.abs(current_weights - last_target))
        return bool(drift > threshold)

    original_func = weights_func

    def tracking_func(df: pd.DataFrame) -> dict[str, float]:
        nonlocal last_target, lands_at
        result = original_func(df)
        last_target = _normalise_target(result, names)
        lands_at = len(df) - 1 + lag
        return result

    return _run_rebalance_loop(
        returns_df, tracking_func, should_rebalance, lag=lag, initial_weights=initial_weights
    )


def rebalance_tactical(
    returns_df: pd.DataFrame,
    weights_func: Callable[[pd.DataFrame], dict[str, float]],
    regime_labels: np.ndarray | pd.Series,
    *,
    lag: int = 1,
    initial_weights: dict[str, float] | None = None,
) -> RebalanceResult:
    """Rebalance when the market regime changes.

    Triggers a rebalance whenever the regime label differs from the
    previous period, enabling tactical allocation shifts. The label for
    period ``i`` is taken as known at the close of period ``i``, so a change
    seen there sets weights that earn from period ``i + lag``.

    Args:
        returns_df: Asset returns DataFrame.
        weights_func: Callable returning target weights dict.
        regime_labels: Array of regime labels (one per period in returns_df).
        lag: Periods between the data and label a rebalance uses and the first
            period the weights earn. Default 1.
        initial_weights: Weights held in period 0 (needs ``lag >= 1``). Without
            them period 0 is spent in cash.

    Returns:
        ``RebalanceResult`` with regime-triggered rebalancing.

    Notes:
        Before QuantLite 1.13 the weights function saw the return of the
        period its weights then earned (what ``lag=0`` still does). A rule
        that picked each day's best asset earned 0.28% a day on data where
        acting a day later earns 0.08%. With the default ``lag=1`` the
        weights chosen at the close of one period earn from the next, so
        period 0 is spent in cash unless ``initial_weights`` is given.
    """
    labels = np.asarray(regime_labels)
    if len(labels) != len(returns_df):
        raise ValueError(
            f"regime_labels length ({len(labels)}) must match "
            f"returns_df length ({len(returns_df)})"
        )

    def should_rebalance(
        idx: int,
        _dates: pd.DatetimeIndex,
        _w: np.ndarray,
        _r: np.ndarray | None,
    ) -> bool:
        if idx == 0:
            return True
        return bool(labels[idx] != labels[idx - 1])

    return _run_rebalance_loop(
        returns_df,
        weights_func,
        should_rebalance,
        labels,
        lag=lag,
        initial_weights=initial_weights,
    )

