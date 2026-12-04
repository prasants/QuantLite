"""Regime-aware portfolio construction and backtesting.

Provides weight computation that tilts defensively during crisis regimes,
regime transition detection for rebalancing signals, and a filtered
backtester that applies different weight sets per regime.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..core.types import ResultDict

__all__ = [
    "regime_aware_weights",
    "regime_rebalance_signals",
    "regime_filtered_backtest",
]


def regime_aware_weights(
    returns_df: pd.DataFrame,
    regimes: np.ndarray | pd.Series | list[Any],
    method: str = "hrp",
    defensive_tilt: float = 0.3,
    defensive_assets: list[str] | None = None,
) -> dict[str, float]:
    """Compute portfolio weights with automatic defensive tilting in crisis.

    During the most recent regime, if it is identified as crisis (the
    regime with the lowest mean return), weights are tilted towards
    defensive assets.

    Args:
        returns_df: DataFrame of asset returns (assets as columns).
        regimes: Array of regime labels, same length as *returns_df*.
        method: Weight method: ``"hrp"`` (Hierarchical Risk Parity, from
            :func:`quantlite.portfolio.optimisation.hrp_weights`),
            ``"min_variance"`` (long-only minimum variance, from
            :func:`quantlite.portfolio.optimisation.min_variance_weights`),
            or ``"equal_weight"``. The base weights are fitted on every
            row of *returns_df*.
        defensive_tilt: Fraction by which to increase defensive asset
            weights during crisis (0.0 to 1.0).
        defensive_assets: Column names to treat as defensive. If ``None``,
            heuristically selects assets with names containing "GLD",
            "TLT", "bond", or "gold" (case-insensitive).

    Returns:
        Dictionary mapping asset names to weights (summing to 1.0). No
        weight is negative: the tilt is capped so that the offensive assets
        lose at most all of their weight, and the defensive assets gain
        what the offensive ones give up.

    Raises:
        ValueError: On unknown method or empty DataFrame.

    Notes:
        Before QuantLite 1.13 ``method="hrp"`` was inverse volatility, not
        HRP: volatilities of 1% and 2% gave weights of 0.667 and 0.333,
        where HRP gives 0.8 and 0.2. ``method="min_variance"`` clipped
        negative weights to zero and renormalised, which is not the
        long-only optimum: for correlations of 0.9, 0.1 and 0.5 it returned
        variance 5.95e-5 against 5.50e-5 at the optimum. The defensive tilt
        could also push an offensive weight below zero (three defensive
        assets, one offensive, tilt 0.5 gave -0.125 for the offensive one).
    """
    if returns_df.empty:
        raise ValueError("returns_df must be non-empty")

    reg = np.asarray(regimes)
    assets = list(returns_df.columns)
    n = len(assets)

    # Determine current regime
    current_regime = reg[-1] if len(reg) > 0 else None

    # Compute base weights
    if method == "equal_weight":
        base_weights = {a: 1.0 / n for a in assets}
    elif method == "min_variance":
        from ..portfolio.optimisation import min_variance_weights

        base_weights = dict(min_variance_weights(returns_df, long_only=True).weights)
    elif method == "hrp":
        from ..portfolio.optimisation import hrp_weights

        base_weights = dict(hrp_weights(returns_df).weights)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'hrp', 'min_variance', or 'equal_weight'.")

    # Identify crisis regime (lowest mean return)
    unique_regimes = np.unique(reg)
    regime_means = {}
    for label in unique_regimes:
        mask = reg == label
        if mask.sum() > 0:
            regime_means[label] = float(returns_df.iloc[mask.nonzero()[0]].mean().mean())
    crisis_regime = min(regime_means, key=lambda k: regime_means[k]) if regime_means else None

    # Apply defensive tilt if in crisis
    if current_regime is not None and current_regime == crisis_regime and defensive_tilt > 0:
        if defensive_assets is None:
            defensive_keywords = ["gld", "tlt", "bond", "gold", "treasury", "ief", "shy"]
            defensive_assets = [
                a for a in assets
                if any(kw in a.lower() for kw in defensive_keywords)
            ]

        if defensive_assets:
            offensive_assets = [a for a in assets if a not in defensive_assets]
            for a in defensive_assets:
                if a in base_weights:
                    base_weights[a] *= (1.0 + defensive_tilt)
            for a in offensive_assets:
                if a in base_weights:
                    ratio = len(defensive_assets) / max(len(offensive_assets), 1)
                    # Capped at zero: a large tilt empties the offensive
                    # assets but never sells them short.
                    base_weights[a] *= max(0.0, 1.0 - defensive_tilt * ratio)

            # Renormalise
            total = sum(base_weights.values())
            if total > 0:
                base_weights = {k: v / total for k, v in base_weights.items()}

    return base_weights


def regime_rebalance_signals(
    regimes: np.ndarray | pd.Series | list[Any],
    lookback: int = 5,
) -> list[dict[str, Any]]:
    """Detect regime transitions and emit rebalance signals.

    A signal is emitted whenever the regime changes, confirmed by
    *lookback* consecutive observations in the new regime to avoid
    whipsaw.

    Args:
        regimes: Array of regime labels.
        lookback: Number of consecutive observations in the new regime
            required before emitting a signal.

    Returns:
        List of signal dictionaries with keys ``"index"``,
        ``"from_regime"``, ``"to_regime"``.
    """
    reg = np.asarray(regimes)
    if len(reg) < 2:
        return []

    signals: list[dict[str, Any]] = []
    prev_regime = reg[0]
    consecutive = 0
    pending_regime = None

    for i in range(1, len(reg)):
        if reg[i] != prev_regime:
            if pending_regime == reg[i]:
                consecutive += 1
            else:
                pending_regime = reg[i]
                consecutive = 1

            if consecutive >= lookback:
                signals.append({
                    "index": i,
                    "from_regime": prev_regime,
                    "to_regime": reg[i],
                })
                prev_regime = reg[i]
                pending_regime = None
                consecutive = 0
        else:
            pending_regime = None
            consecutive = 0

    return signals


class RegimeBacktestResult(ResultDict):
    """The result of :func:`regime_filtered_backtest`, which explains itself."""

    def summary(self) -> str:
        lag = self.get("lag", 1)
        timing = (
            "each period's weights set from the regime known at the end of the period before"
            if lag else "each period's weights set from that same period's regime, which assumes it was known in advance"
        )
        attribution = ", ".join(f"regime {k} {v:+.1%}" for k, v in self["regime_attribution"].items())
        return (
            f"Switching weights by regime, with {timing}, the portfolio returned "
            f"{self['total_return']:+.1f}% in total over {len(self['equity_curve']):,} periods, with "
            f"{len(self['weights_history']):,} weight changes. Summed period returns by regime: {attribution}."
        )


def regime_filtered_backtest(
    returns_df: pd.DataFrame,
    weights_by_regime: dict[Any, dict[str, float]],
    regimes: np.ndarray | pd.Series | list[Any],
    rebalance: str = "monthly",
    initial_capital: float = 10000.0,
    lag: int = 1,
) -> RegimeBacktestResult:
    """Backtest with different weight sets per regime.

    Applies the weight dictionary corresponding to the current regime
    at each rebalance point. A regime label is known at the end of its
    period, so by default the weights chosen from it apply from the next
    period on.

    Args:
        returns_df: DataFrame of asset returns (assets as columns,
            DatetimeIndex).
        weights_by_regime: Mapping of regime label to weight dictionary.
        regimes: Array of regime labels, same length as *returns_df*.
        rebalance: Rebalance frequency: ``"daily"``, ``"weekly"``, or
            ``"monthly"``.
        initial_capital: Starting portfolio value.
        lag: Periods between a regime label and the returns its weights
            earn. 1 (the default): weights chosen at the end of a period
            earn the next period's return. 0 applies them to the same
            period, as versions before 1.12 did; that is look-ahead unless
            the regime was known before the period began, as a calendar
            regime would be.

    Returns:
        Dictionary with keys:
        - ``"equity_curve"``: pandas Series of portfolio values.
        - ``"regime_attribution"``: dict mapping regimes to cumulative
            return contributed.
        - ``"total_return"``: total percentage return.
        - ``"weights_history"``: list of (index, regime, weights) tuples:
            the period at which the weights were chosen.
        - ``"lag"``: the lag used.

    Raises:
        ValueError: If ``lag`` is not 0 or 1, ``rebalance`` is not one of
            the three options, or ``regimes`` and ``returns_df`` differ in
            length.

    Notes:
        Before QuantLite 1.12 the weights chosen from a period's regime
        earned that same period's return. With labels that mark down
        days, that turned a buy-and-hold loss of 28% into a gain of
        4,011%. The default is now a one-period lag.

        Before QuantLite 1.13, weekly and monthly rebalancing did not
        record the period of the first observation, so the second one
        rebalanced again; with ``lag=0`` the first period's return was
        dropped (returns of 0.1 and 0.0, fully invested, gave 10,000 and
        10,000 where 11,000 and 11,000 is right); and an unknown
        ``rebalance`` such as ``"quarterly"`` was accepted and held the
        first weights throughout. Periods are now keyed by (year, month)
        and ISO (year, week), so a gap of a whole year cannot match.
    """
    if lag not in (0, 1):
        raise ValueError(f"lag must be 0 or 1, got {lag!r}.")
    if rebalance not in ("daily", "weekly", "monthly"):
        raise ValueError(
            f"Unknown rebalance: {rebalance!r}. Use 'daily', 'weekly' or 'monthly'."
        )
    reg = np.asarray(regimes)
    if len(reg) != len(returns_df):
        raise ValueError("regimes must have same length as returns_df")

    assets = list(returns_df.columns)
    n = len(returns_df)

    portfolio_values = np.zeros(n)
    pv = initial_capital
    current_weights = None
    last_rebalance_month: tuple[int, int] | None = None
    last_rebalance_week: tuple[int, int] | None = None
    weights_history: list[Any] = []
    regime_returns: dict[str, float] = {str(r): 0.0 for r in np.unique(reg)}

    for i in range(n):
        current_regime = reg[i]

        # With a one-period lag, this period's return is earned on the
        # weights chosen at the end of the last one, before any change now.
        if lag == 1 and current_weights is not None and i > 0:
            period_return = sum(current_weights.get(a, 0.0) * returns_df.iloc[i][a] for a in assets)
            pv *= (1.0 + period_return)
            regime_returns[str(current_regime)] += period_return

        should_rebalance = i == 0 or rebalance == "daily"

        if rebalance == "weekly":
            if isinstance(returns_df.index, pd.DatetimeIndex):
                iso = returns_df.index[i].isocalendar()
                week_key: tuple[int, int] | None = (int(iso[0]), int(iso[1]))
                if week_key != last_rebalance_week:
                    should_rebalance = True
                last_rebalance_week = week_key
            elif i % 5 == 0:
                should_rebalance = True
        elif rebalance == "monthly":
            if isinstance(returns_df.index, pd.DatetimeIndex):
                stamp = returns_df.index[i]
                month_key: tuple[int, int] | None = (int(stamp.year), int(stamp.month))
                if month_key != last_rebalance_month:
                    should_rebalance = True
                last_rebalance_month = month_key
            elif i % 21 == 0:
                should_rebalance = True

        if should_rebalance:
            w = weights_by_regime.get(current_regime)
            if w is None:
                # Fall back to equal weight
                w = {a: 1.0 / len(assets) for a in assets}
            current_weights = w
            weights_history.append((i, current_regime, dict(w)))

        if lag == 0 and current_weights is not None:
            period_return = sum(current_weights.get(a, 0.0) * returns_df.iloc[i][a] for a in assets)
            pv *= (1.0 + period_return)
            regime_returns[str(current_regime)] += period_return

        portfolio_values[i] = pv

    equity_curve = pd.Series(portfolio_values, index=returns_df.index)
    total_return = (pv / initial_capital - 1.0) * 100

    return RegimeBacktestResult(
        equity_curve=equity_curve,
        regime_attribution=regime_returns,
        total_return=total_return,
        weights_history=weights_history,
        lag=lag,
    )
