"""Multi-asset production backtesting engine.

Supports fractional or whole shares, configurable slippage models, risk
limits with circuit breakers, and regime-aware allocation functions.
Holdings drift with prices between rebalances, so every trade is the gap
between the weights actually held and the new targets.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from ..metrics import annualised_return, sharpe_ratio
from ..risk.metrics import (
    cvar,
    max_drawdown_duration,
    omega_ratio,
    return_moments,
    sortino_ratio,
    tail_ratio,
    value_at_risk,
)

__all__ = [
    "BacktestConfig",
    "BacktestContext",
    "BacktestResult",
    "RiskLimits",
    "SlippageModel",
    "run_backtest",
]


_SLIPPAGE_KINDS = ("fixed", "volume_impact", "orderbook")
_REBALANCE_FREQS = ("daily", "weekly", "monthly")


@dataclass
class SlippageModel:
    """Transaction cost and slippage model.

    Attributes:
        kind: Slippage type: ``"fixed"``, ``"volume_impact"``, or ``"orderbook"``.
            ``"orderbook"`` is the fixed spread: no order book is modelled, and
            it charges ``spread_bps`` exactly as ``"fixed"`` does.
        spread_bps: Fixed spread in basis points (used for ``"fixed"`` and
            ``"orderbook"``).
        impact_coeff: Market impact coefficient (used for ``"volume_impact"``).
        daily_volume: Average daily traded volume of an asset, in currency.
            Required, and positive, for ``"volume_impact"``.

    Notes:
        ``"volume_impact"`` follows the square-root impact law: a trade costs
        ``trade_value * impact_coeff * sqrt(trade_value / daily_volume)``.
        Before QuantLite 1.13 it charged ``trade_value * impact_coeff *
        sqrt(trade_value)``, which has no volume in it and is not a fraction of
        the trade: a 100,000 trade at a coefficient of 0.1 cost 3.16 million, 31
        times its own value, and the portfolio value went negative.
    """

    kind: str = "fixed"
    spread_bps: float = 10.0
    impact_coeff: float = 0.1
    daily_volume: float | None = None


@dataclass
class RiskLimits:
    """Portfolio-level risk constraints.

    Attributes:
        max_drawdown: Circuit breaker threshold (e.g. -0.20 for 20% drawdown).
        max_position_pct: Maximum weight for any single position.
        max_leverage: Maximum gross exposure (1.0 = no leverage).
        daily_loss_limit: Maximum loss within a calendar day before halting,
            measured from the value at the previous day's last bar (the
            initial capital on the first day). On a non-datetime index every
            bar counts as its own day.
    """

    max_drawdown: float = -0.20
    max_position_pct: float = 0.25
    max_leverage: float = 1.0
    daily_loss_limit: float = -0.05


@dataclass
class BacktestConfig:
    """Configuration for a backtest run.

    Attributes:
        initial_capital: Starting portfolio value.
        fractional_shares: Allow fractional share positions (critical for
            crypto). With ``False``, each target position is rounded down to a
            whole number of shares at the price of the rebalance bar and the
            remainder stays in cash.
        slippage_model: Slippage/transaction cost model.
        risk_limits: Portfolio risk constraints.
        rebalance_freq: Rebalance frequency: ``"daily"``, ``"weekly"``
            (first bar of each calendar week) or ``"monthly"`` (first bar of
            each calendar month). Anything else raises ``ValueError``.
        fee_per_trade_pct: Transaction fee as a fraction (0.001 = 10bps).
        periods_per_year: Bars per year, used to annualise the metrics
            (252 daily, 52 weekly, 12 monthly).
    """

    initial_capital: float = 100_000.0
    fractional_shares: bool = True
    slippage_model: SlippageModel | None = None
    risk_limits: RiskLimits | None = None
    rebalance_freq: str = "daily"
    fee_per_trade_pct: float = 0.001
    periods_per_year: int = 252


@dataclass(frozen=True)
class BacktestContext:
    """State passed to the allocation function at each rebalance.

    Attributes:
        current_prices: Most recent price per asset.
        historical_returns: Returns up to the current date.
        current_weights: Current portfolio weight per asset.
        current_drawdown: Current drawdown from peak.
        current_regime: Current regime label, if a regime model is active.
        portfolio_value: Current total portfolio value.
        date: Current date.
    """

    current_prices: pd.Series
    historical_returns: pd.DataFrame
    current_weights: dict[str, float]
    current_drawdown: float
    current_regime: int | None
    portfolio_value: float
    date: object


@dataclass(frozen=True)
class BacktestResult:
    """Complete backtest output.

    Attributes:
        portfolio_value: Time series of portfolio value.
        weights_over_time: DataFrame of weights at each date.
        trades: List of trade records (date, asset, delta_weight, cost).
        metrics: Dict of risk/return metrics computed via risk.metrics.
        drawdown_series: Drawdown time series.
        regime_labels: Regime labels per period, if provided.
    """

    portfolio_value: pd.Series
    weights_over_time: pd.DataFrame
    trades: list[dict[str, Any]]
    metrics: dict[str, float]
    drawdown_series: pd.Series
    regime_labels: np.ndarray | None = None

    def __repr__(self) -> str:
        final = self.portfolio_value.iloc[-1] if len(self.portfolio_value) > 0 else 0
        n_trades = len(self.trades)
        return (
            f"BacktestResult(final_value={final:,.2f}, trades={n_trades}, "
            f"periods={len(self.portfolio_value)})"
        )


def _compute_slippage(
    trade_value: float,
    model: SlippageModel | None,
) -> float:
    """Compute slippage cost for a trade.

    Args:
        trade_value: Absolute value of the trade.
        model: Slippage model configuration.

    Returns:
        Slippage cost (always positive).
    """
    if model is None:
        return 0.0
    if model.kind == "volume_impact":
        volume = cast(float, model.daily_volume)
        return float(trade_value * model.impact_coeff * np.sqrt(trade_value / volume))
    return trade_value * model.spread_bps / 10_000


def _validate_config(config: BacktestConfig, dates: pd.Index) -> None:
    """Raise ``ValueError`` for options the engine does not implement."""
    model = config.slippage_model
    if model is not None:
        if model.kind not in _SLIPPAGE_KINDS:
            raise ValueError(
                f"Unknown slippage kind {model.kind!r}; use one of {list(_SLIPPAGE_KINDS)}."
            )
        if model.kind == "volume_impact" and not (
            model.daily_volume is not None and model.daily_volume > 0
        ):
            raise ValueError(
                "SlippageModel(kind='volume_impact') needs daily_volume, the average daily "
                f"volume in currency, above zero; got {model.daily_volume!r}."
            )
    if config.rebalance_freq not in _REBALANCE_FREQS:
        raise ValueError(
            f"Unknown rebalance_freq {config.rebalance_freq!r}; use one of "
            f"{list(_REBALANCE_FREQS)}."
        )
    if config.rebalance_freq != "daily" and not isinstance(dates, pd.DatetimeIndex):
        raise ValueError(
            f"rebalance_freq={config.rebalance_freq!r} needs a DatetimeIndex on price_data; "
            "convert the index with pd.to_datetime or use rebalance_freq='daily'."
        )
    if int(config.periods_per_year) != config.periods_per_year or config.periods_per_year < 1:
        raise ValueError(
            f"periods_per_year must be a whole number of at least 1, got "
            f"{config.periods_per_year!r}."
        )


def _should_rebalance(idx: int, dates: pd.DatetimeIndex, freq: str) -> bool:
    """Determine whether to rebalance at this index."""
    if idx == 0 or freq == "daily":
        return True
    if freq == "weekly":
        return bool(dates[idx].to_period("W") != dates[idx - 1].to_period("W"))
    return bool(dates[idx].to_period("M") != dates[idx - 1].to_period("M"))


def _clip_weights(
    weights: dict[str, float],
    risk_limits: RiskLimits | None,
) -> dict[str, float]:
    """Enforce position size and leverage limits."""
    if risk_limits is None:
        return weights

    clipped = {}
    for asset, w in weights.items():
        clipped[asset] = max(-risk_limits.max_position_pct, min(w, risk_limits.max_position_pct))

    gross = sum(abs(v) for v in clipped.values())
    if gross > risk_limits.max_leverage and gross > 0:
        scale = risk_limits.max_leverage / gross
        clipped = {k: v * scale for k, v in clipped.items()}

    return clipped


def _whole_share_weights(
    weights: dict[str, float],
    prices: pd.Series,
    value: float,
    budget: float | None = None,
) -> dict[str, float]:
    """Round each target position towards zero to a whole number of shares.

    ``budget`` is the money the positions are sized on (the value left once
    trading costs are paid); the weights returned are fractions of ``value``.
    """
    if budget is None:
        budget = value
    out: dict[str, float] = {}
    for name, w in weights.items():
        price = float(prices[name])
        if not price > 0:
            raise ValueError(
                f"fractional_shares=False needs a positive price for {name!r}, got {price!r}."
            )
        shares = np.floor(abs(w) * max(budget, 0.0) / price + 1e-9)
        out[name] = float(np.sign(w) * shares * price / value) if value > 0 else 0.0
    return out


def _compute_metrics(
    returns_arr: np.ndarray,
    full_returns: np.ndarray,
    periods_per_year: int,
) -> dict[str, float]:
    """Compute comprehensive metrics from portfolio returns.

    Args:
        returns_arr: One return per bar after the first. The first of them
            runs from the initial capital, so it carries the cost of the
            opening trades, and the series compounds to the total return.
        full_returns: Bar-to-bar returns with the step from initial capital
            to the first bar in front, which places the trough of an entry
            cost on the first bar. Drawdown is measured on this.
        periods_per_year: Bars per year, for annualising.

    Returns:
        Metrics by name. A metric that needs more observations than there
        are (four returns for the moments and risk ratios) is NaN.
    """
    nan = float("nan")
    metrics: dict[str, float] = {}
    enough = len(returns_arr) >= 4

    if enough:
        moments = return_moments(returns_arr)
        metrics["mean_return"] = moments.mean
        metrics["volatility"] = moments.volatility
        metrics["skewness"] = moments.skewness
        metrics["kurtosis"] = moments.kurtosis
        # One definition each, shared with the rest of the library: the
        # compound annual return, and the Sharpe ratio on per-period returns.
        metrics["annualised_return"] = annualised_return(returns_arr, freq=periods_per_year)
        metrics["annualised_volatility"] = float(
            np.std(returns_arr, ddof=1) * np.sqrt(periods_per_year)
        )
        metrics["sharpe_ratio"] = sharpe_ratio(returns_arr, freq=periods_per_year)
        metrics["var_95"] = value_at_risk(returns_arr, alpha=0.05)
        metrics["cvar_95"] = cvar(returns_arr, alpha=0.05)
        metrics["sortino_ratio"] = sortino_ratio(returns_arr, freq=periods_per_year)
        metrics["omega_ratio"] = omega_ratio(returns_arr)
        metrics["tail_ratio"] = tail_ratio(returns_arr)
    else:
        for key in (
            "mean_return", "volatility", "skewness", "kurtosis", "annualised_return",
            "annualised_volatility", "sharpe_ratio", "var_95", "cvar_95", "sortino_ratio",
            "omega_ratio", "tail_ratio",
        ):
            metrics[key] = nan

    dd = max_drawdown_duration(full_returns)
    metrics["max_drawdown"] = dd.max_drawdown
    metrics["max_drawdown_duration"] = float(dd.duration)
    # Calmar from the two figures reported above, so the three always agree.
    if not enough:
        metrics["calmar_ratio"] = nan
    elif dd.max_drawdown == 0:
        metrics["calmar_ratio"] = float("inf")
    else:
        metrics["calmar_ratio"] = metrics["annualised_return"] / abs(dd.max_drawdown)
    return metrics


def run_backtest(
    price_data: pd.DataFrame,
    allocation_func: Callable[[BacktestContext], dict[str, float]],
    config: BacktestConfig | None = None,
    regime_labels: np.ndarray | None = None,
) -> BacktestResult:
    """Run a multi-asset backtest.

    A decision at the close of bar ``t`` is traded at that close and earns the
    return of bar ``t + 1`` onwards. Between rebalances the holdings drift
    with prices: each weight becomes ``w_i (1 + r_i) / (1 + portfolio
    return)``. At a rebalance the trades are the gaps between the drifted
    weights and the new targets, and fees and slippage are charged on those
    gaps. ``weights_over_time`` records the weights held after each bar's
    trades. Drawdowns are measured from the initial capital, after costs.

    Args:
        price_data: DataFrame of asset prices (assets as columns, DatetimeIndex).
        allocation_func: Callable that receives a ``BacktestContext`` and returns
            target weights as ``dict[str, float]``.
        config: Backtest configuration. Uses defaults if None.
        regime_labels: Optional array of regime labels (one per period).

    Returns:
        ``BacktestResult`` with full portfolio history and metrics.

    Raises:
        ValueError: If price_data is empty or not a DataFrame, if the slippage
            kind or rebalance frequency is unknown, if ``volume_impact``
            slippage has no positive ``daily_volume``, or if
            ``periods_per_year`` is not a whole number of at least 1.

    Notes:
        Before QuantLite 1.13 the target weights were held fixed between
        rebalances, which rebalanced to target on every bar for nothing
        whatever ``rebalance_freq`` said. With a 1% fee, a 50/50 mix and one
        asset going 100, 110, 100, 110, only the two opening trades were
        charged (final value 1041.89); trading back to target each bar costs
        about 0.5 a bar, giving 1040.40. The drawdown series and
        ``max_drawdown`` also ignored the cost of the first trade: a 5% entry
        fee showed a drawdown of 0.0 against a total return of -5%. They now
        read -0.05. The daily loss limit compared each bar with the one
        before, so on hourly bars a 7% loss within a day never tripped a 5%
        limit; it now measures from the previous day's last bar. The metrics
        annualised with 252 whatever the bar size: 40 monthly bars reported a
        volatility of 0.605 where 0.132 is right. Set
        ``BacktestConfig.periods_per_year``.
    """
    if not isinstance(price_data, pd.DataFrame) or price_data.empty:
        raise ValueError("price_data must be a non-empty DataFrame")

    if config is None:
        config = BacktestConfig()

    price_data = price_data.sort_index()
    _validate_config(config, price_data.index)
    returns_df = price_data.pct_change().fillna(0.0)
    dates = cast(pd.DatetimeIndex, price_data.index)
    names = list(price_data.columns)
    n_assets = len(names)
    n_periods = len(dates)
    intraday_dates = dates if isinstance(dates, pd.DatetimeIndex) else None

    # State
    portfolio_value = config.initial_capital
    peak_value = portfolio_value
    weights = np.zeros(n_assets)
    day_start_value = portfolio_value

    # Output arrays
    pv_history = np.zeros(n_periods)
    weights_history = np.zeros((n_periods, n_assets))
    trades: list[dict[str, Any]] = []
    circuit_breaker_active = False

    for i in range(n_periods):
        date = dates[i]
        prices = price_data.iloc[i]
        returns_row = returns_df.iloc[i].to_numpy(dtype=float)

        # Apply returns to portfolio, and let the holdings drift with prices
        if i > 0:
            growth = 1.0 + float(weights @ returns_row)
            if growth > 0:
                weights = weights * (1.0 + returns_row) / growth
                portfolio_value *= growth
            else:
                portfolio_value = 0.0
                weights = np.zeros(n_assets)

        # Drawdown before this bar's trades, from the peak of recorded values
        current_dd = (
            min(0.0, (portfolio_value - peak_value) / peak_value) if peak_value > 0 else 0.0
        )

        # Daily loss check: the day starts at the previous day's last bar
        if i > 0:
            if intraday_dates is None:
                new_day = True
            else:
                new_day = intraday_dates[i].normalize() != intraday_dates[i - 1].normalize()
            if new_day:
                day_start_value = pv_history[i - 1]
        daily_pnl = (
            (portfolio_value - day_start_value) / day_start_value if day_start_value > 0 else 0.0
        )

        # Risk limit enforcement
        if config.risk_limits is not None:
            if current_dd <= config.risk_limits.max_drawdown:
                circuit_breaker_active = True
            if daily_pnl <= config.risk_limits.daily_loss_limit:
                circuit_breaker_active = True

        # Rebalance decision
        if circuit_breaker_active:
            # Liquidate everything
            for j, name in enumerate(names):
                if abs(weights[j]) > 1e-10:
                    trade_val = abs(weights[j]) * portfolio_value
                    slip = _compute_slippage(trade_val, config.slippage_model)
                    fee = trade_val * config.fee_per_trade_pct
                    portfolio_value -= (slip + fee)
                    trades.append({
                        "date": date,
                        "asset": name,
                        "old_weight": float(weights[j]),
                        "new_weight": 0.0,
                        "cost": slip + fee,
                    })
            weights = np.zeros(n_assets)
        elif _should_rebalance(i, dates, config.rebalance_freq):
            hist_returns = returns_df.iloc[:i + 1] if i > 0 else returns_df.iloc[:1]
            regime = int(regime_labels[i]) if regime_labels is not None else None

            ctx = BacktestContext(
                current_prices=prices,
                historical_returns=hist_returns,
                current_weights={name: float(weights[j]) for j, name in enumerate(names)},
                current_drawdown=current_dd,
                current_regime=regime,
                portfolio_value=portfolio_value,
                date=date,
            )

            target_weights = allocation_func(ctx)
            target_weights = _clip_weights(target_weights, config.risk_limits)
            target_weights = {name: target_weights.get(name, 0.0) for name in names}
            value_before_trades = portfolio_value
            if not config.fractional_shares:
                # Size on the value before costs, price that trade, then size
                # again on what is left, so the shares bought are affordable
                # and stay whole once the costs are paid.
                wanted = target_weights
                target_weights = _whole_share_weights(wanted, prices, portfolio_value)
                first_cost = 0.0
                for j, name in enumerate(names):
                    gap = abs(target_weights[name] - float(weights[j])) * portfolio_value
                    if gap > 1e-8 * portfolio_value:
                        first_cost += (
                            _compute_slippage(gap, config.slippage_model)
                            + gap * config.fee_per_trade_pct
                        )
                target_weights = _whole_share_weights(
                    wanted, prices, portfolio_value, budget=portfolio_value - first_cost,
                )

            # Execute trades: the gap between the weights held and the targets
            for j, name in enumerate(names):
                old_w = float(weights[j])
                new_w = target_weights[name]
                delta = abs(new_w - old_w)

                if delta > 1e-8:
                    trade_val = delta * portfolio_value
                    slip = _compute_slippage(trade_val, config.slippage_model)
                    fee = trade_val * config.fee_per_trade_pct
                    portfolio_value -= (slip + fee)
                    trades.append({
                        "date": date,
                        "asset": name,
                        "old_weight": old_w,
                        "new_weight": new_w,
                        "cost": slip + fee,
                    })

            weights = np.array([target_weights[name] for name in names])
            if not config.fractional_shares and portfolio_value > 0:
                # The costs came out of cash, not out of the shares held.
                weights = weights * value_before_trades / portfolio_value

        peak_value = max(peak_value, portfolio_value)
        pv_history[i] = portfolio_value
        weights_history[i] = weights

    # Portfolio returns from the value series; the first runs from the capital
    pv_series = pd.Series(pv_history, index=dates)
    start_values = np.concatenate([[config.initial_capital], pv_history[:-1]])
    # Once the value has reached zero there is nothing left to earn a return.
    safe_starts = np.where(start_values > 0, start_values, 1.0)
    full_returns = np.where(start_values > 0, pv_history / safe_starts - 1.0, 0.0)
    running_peak = np.maximum.accumulate(np.concatenate([[config.initial_capital], pv_history]))[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        dd_history = np.where(running_peak > 0, pv_history / running_peak - 1.0, 0.0)

    # One return per bar after the first; the first runs from the capital, so
    # the opening costs are in it and the series compounds to the total return.
    period_returns = full_returns[1:].copy()
    if len(period_returns) > 0:
        period_returns[0] = pv_history[1] / config.initial_capital - 1.0
    metrics = _compute_metrics(period_returns, full_returns, config.periods_per_year)
    metrics["initial_capital"] = config.initial_capital
    metrics["final_value"] = float(pv_history[-1])
    metrics["total_return"] = (metrics["final_value"] / config.initial_capital) - 1
    metrics["n_trades"] = float(len(trades))

    return BacktestResult(
        portfolio_value=pv_series,
        weights_over_time=pd.DataFrame(weights_history, index=dates, columns=names),
        trades=trades,
        metrics=metrics,
        drawdown_series=pd.Series(dd_history, index=dates),
        regime_labels=regime_labels,
    )
