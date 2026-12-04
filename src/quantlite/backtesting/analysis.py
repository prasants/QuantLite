"""Post-backtest analysis: performance summaries, monthly tables, rolling metrics.

All functions accept a ``BacktestResult`` and return DataFrames or dicts
suitable for display and further analysis.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd

from ..core.types import ResultDict

__all__ = [
    "performance_summary",
    "monthly_returns_table",
    "rolling_metrics",
    "trade_analysis",
    "regime_attribution",
]


def performance_summary(result: Any) -> pd.DataFrame:
    """Produce a comprehensive performance metrics table.

    Args:
        result: A ``BacktestResult`` from the backtesting engine.

    Returns:
        Single-column DataFrame with metric names as the index. A metric
        the backtest did not compute is NaN, not 0.

    Notes:
        Before QuantLite 1.13 a missing metric showed as 0: a 4-bar backtest
        with a 10% drawdown reported Max Drawdown 0.0.
    """
    m = result.metrics
    nan = float("nan")
    rows = {
        "Initial Capital": m.get("initial_capital", nan),
        "Final Value": m.get("final_value", nan),
        "Total Return": m.get("total_return", nan),
        "Annualised Return": m.get("annualised_return", nan),
        "Annualised Volatility": m.get("annualised_volatility", nan),
        "Sharpe Ratio": m.get("sharpe_ratio", nan),
        "Sortino Ratio": m.get("sortino_ratio", nan),
        "Calmar Ratio": m.get("calmar_ratio", nan),
        "Max Drawdown": m.get("max_drawdown", nan),
        "Max DD Duration": m.get("max_drawdown_duration", nan),
        "VaR (95%)": m.get("var_95", nan),
        "CVaR (95%)": m.get("cvar_95", nan),
        "Omega Ratio": m.get("omega_ratio", nan),
        "Tail Ratio": m.get("tail_ratio", nan),
        "Skewness": m.get("skewness", nan),
        "Kurtosis": m.get("kurtosis", nan),
        "Total Trades": m.get("n_trades", nan),
    }
    return pd.DataFrame({"Value": rows})


def monthly_returns_table(result: Any) -> pd.DataFrame:
    """Compute a month-by-year returns table.

    Args:
        result: A ``BacktestResult`` from the backtesting engine.

    Returns:
        DataFrame with years as rows (index) and months 1-12 as columns.
        Values are total returns for each month. Missing months are NaN.
        The first month runs from the first value of the series.

    Notes:
        Before QuantLite 1.13 the first month was always NaN, because month
        returns were changes between month-end values and the starting value
        was ignored: a series from 100 to 130.5 over January showed NaN
        where the return is 0.305.
    """
    pv = result.portfolio_value
    # Compute monthly returns from portfolio value
    monthly_pv = pv.resample("ME").last()
    monthly_rets = monthly_pv.pct_change()
    if len(monthly_pv) > 0:
        monthly_rets.iloc[0] = float(monthly_pv.iloc[0] / pv.iloc[0] - 1.0)

    # Build year x month table
    if len(monthly_rets) == 0:
        return pd.DataFrame()

    table_data: dict[int, dict[int, float]] = {}
    for date, ret in monthly_rets.items():
        year = date.year
        month = date.month
        if year not in table_data:
            table_data[year] = {}
        table_data[year][month] = ret

    df = pd.DataFrame(table_data).T
    # Ensure columns 1-12
    for m in range(1, 13):
        if m not in df.columns:
            df[m] = np.nan
    df = df[list(range(1, 13))]
    df.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    df.index.name = "Year"
    return df


def rolling_metrics(
    result: Any,
    window: int = 63,
    freq: int = 252,
) -> pd.DataFrame:
    """Compute rolling Sharpe, volatility, and drawdown.

    Args:
        result: A ``BacktestResult`` from the backtesting engine.
        window: Rolling window in periods.
        freq: Periods per year for annualisation.

    Returns:
        DataFrame with columns: rolling_sharpe, rolling_vol, rolling_drawdown.
        Every column is NaN until a full window of real returns exists, which
        is at position ``window``.

    Notes:
        Before QuantLite 1.13 the first observation's return was filled in as
        0.0 and used, so with a window of 5 the volatility at position 4 came
        from one invented zero and four real returns, and the rolling
        drawdown read 0.0 before the first full window.
    """
    pv = result.portfolio_value
    rets = pv.pct_change()

    rolling_vol = rets.rolling(window).std() * np.sqrt(freq)
    rolling_mean = rets.rolling(window).mean() * freq
    rolling_sharpe = rolling_mean / rolling_vol.replace(0, np.nan)

    # Rolling drawdown
    rolling_dd = pd.Series(np.nan, index=pv.index)
    for i in range(window, len(pv)):
        window_pv = pv.iloc[i - window:i + 1]
        peak = window_pv.cummax()
        dd = (window_pv - peak) / peak
        rolling_dd.iloc[i] = dd.iloc[-1]

    return pd.DataFrame({
        "rolling_sharpe": rolling_sharpe,
        "rolling_vol": rolling_vol,
        "rolling_drawdown": rolling_dd,
    })


class TradeAnalysis(ResultDict):
    """The result of :func:`trade_analysis`, which explains itself."""

    def summary(self) -> str:
        n = int(self.get("n_trades", 0))
        if n == 0:
            return "No trades were made."
        text = (
            f"{n:,} trades, with turnover of {self['turnover']:.2f} (the sum of absolute weight "
            f"changes) and costs of {self['total_cost']:,.2f} in total, {self['avg_trade_cost']:,.2f} "
            "per trade."
        )
        if not self.get("pnl_measured", False):
            return text + (
                " Win rate and profit factor need the prices the backtest ran on; pass "
                "prices=... to measure them."
            )
        positions = int(self["n_positions"])
        if positions == 0:
            return text + " No trade opened a position, so there is no profit or loss to measure."
        pf = self["profit_factor"]
        pf_text = "no losing positions" if math.isinf(pf) else f"a profit factor of {pf:.2f}"
        return text + (
            f" Of the {positions:,} positions those trades opened, {self['win_rate']:.0%} made money "
            f"net of costs: the average winner made {self['avg_win']:,.2f}, the average loser lost "
            f"{-self['avg_loss']:,.2f}, and {pf_text}."
        )


def trade_analysis(result: Any, prices: pd.DataFrame | None = None) -> TradeAnalysis:
    """Trade statistics: turnover and costs, and with prices, profit per position.

    Each trade that leaves a non-zero weight opens a position, held until
    the next trade in the same asset (or the end). Its profit is what that
    weight earned in the meantime, in the backtest's own accounting,
    less the cost of the trade that opened it and the cost of the trade
    that closed it to zero weight. A position wins if that is positive.

    Args:
        result: A ``BacktestResult`` from the backtesting engine.
        prices: The price DataFrame the backtest ran on. Needed for
            profit per position; without it, only turnover and costs are
            measured.

    Returns:
        A dict, which also explains itself, with keys:
        ``win_rate``, ``avg_win``, ``avg_loss``, ``profit_factor``
        (gross profit of winners over gross loss of losers), in currency
        units when ``prices`` is given; ``avg_trade_cost``, ``total_cost``,
        ``n_trades``, ``n_positions``, ``turnover`` and ``pnl_measured``.

    Raises:
        ValueError: If ``prices`` does not match the backtest's dates and
            assets.

    Notes:
        Before QuantLite 1.12 the profit of a trade was taken to be its
        change in weight, so every purchase counted as a win and every
        sale as a loss: ``win_rate`` was the share of trades that bought.
        Without ``prices`` those numbers are still returned, with a
        warning, and will be removed.

        Before QuantLite 1.13 the cost of a trade that closed a position was
        charged to no position, so "net of costs" was wrong for round trips:
        with a 1% fee and a 1.5% price rise, a round trip that lost 5.20
        (1000 to 994.80) reported a win of 4.85.
    """
    trades = result.trades
    base: dict[str, Any] = {
        "win_rate": 0.0, "avg_win": 0.0, "avg_loss": 0.0, "profit_factor": 0.0,
        "avg_trade_cost": 0.0, "total_cost": 0.0,
        "n_trades": 0, "n_positions": 0, "turnover": 0.0, "pnl_measured": prices is not None,
    }
    if not trades:
        return TradeAnalysis(base)

    costs = np.array([float(tr.get("cost", 0.0)) for tr in trades])
    deltas = np.array([float(tr["new_weight"]) - float(tr["old_weight"]) for tr in trades])
    base.update(
        avg_trade_cost=float(np.mean(costs)),
        total_cost=float(np.sum(costs)),
        n_trades=len(trades),
        turnover=float(np.sum(np.abs(deltas))),
    )

    if prices is None:
        warnings.warn(
            "Without prices, trade_analysis's win_rate, avg_win, avg_loss and profit_factor "
            "treat a trade's change in weight as its profit, so buying counts as winning. Pass "
            "the prices the backtest ran on to measure real profit per position; the old "
            "numbers will be removed.",
            FutureWarning,
            stacklevel=2,
        )
        wins = deltas[deltas > 0]
        losses = deltas[deltas < 0]
        gross_losses = float(abs(losses.sum()))
        base.update(
            win_rate=float(len(wins) / len(deltas)),
            avg_win=float(wins.mean()) if wins.size else 0.0,
            avg_loss=float(losses.mean()) if losses.size else 0.0,
            profit_factor=float(wins.sum()) / gross_losses if gross_losses > 0 else float("inf"),
        )
        return TradeAnalysis(base)

    pv = result.portfolio_value
    weights = result.weights_over_time
    px = pd.DataFrame(prices).sort_index()
    if len(px) != len(pv) or not px.index.equals(pd.Index(pv.index)):
        raise ValueError("prices must have the same dates as the backtest, in order.")
    missing = sorted(set(weights.columns) - set(px.columns))
    if missing:
        raise ValueError(f"prices lack assets the backtest traded: {missing}.")
    rets = px[list(weights.columns)].pct_change().fillna(0.0).to_numpy()
    w = weights.to_numpy(dtype=float)
    value = pv.to_numpy(dtype=float)
    # What each asset earned in each period: last period's weight on last
    # period's value, times this period's return (the engine's accounting).
    earned = np.zeros_like(rets)
    earned[1:] = w[:-1] * value[:-1, None] * rets[1:]

    col = {name: j for j, name in enumerate(weights.columns)}
    step = {d: i for i, d in enumerate(pv.index)}
    by_asset: dict[str, list[tuple[int, int]]] = {}
    for k, tr in enumerate(trades):
        by_asset.setdefault(tr["asset"], []).append((step[tr["date"]], k))

    pnls: list[float] = []
    for asset, events in by_asset.items():
        events.sort()
        open_pnl: float | None = None  # the position still open in this asset
        for idx, (i, k) in enumerate(events):
            if abs(float(trades[k]["new_weight"])) < 1e-12:
                # A closing trade: its cost belongs to the position it closes.
                if open_pnl is not None:
                    pnls.append(open_pnl - costs[k])
                    open_pnl = None
                continue
            if open_pnl is not None:
                pnls.append(open_pnl)
            end = events[idx + 1][0] if idx + 1 < len(events) else len(value) - 1
            open_pnl = float(earned[i + 1 : end + 1, col[asset]].sum()) - costs[k]
        if open_pnl is not None:
            pnls.append(open_pnl)

    arr = np.asarray(pnls)
    wins, losses = arr[arr > 0], arr[arr < 0]
    gross_losses = float(abs(losses.sum()))
    base.update(
        n_positions=int(arr.size),
        win_rate=float(wins.size / arr.size) if arr.size else 0.0,
        avg_win=float(wins.mean()) if wins.size else 0.0,
        avg_loss=float(losses.mean()) if losses.size else 0.0,
        profit_factor=float(wins.sum()) / gross_losses if gross_losses > 0 else (float("inf") if wins.size else 0.0),
    )
    return TradeAnalysis(base)


def regime_attribution(result: Any) -> pd.DataFrame:
    """Attribute portfolio P&L to market regimes.

    Args:
        result: A ``BacktestResult`` with regime_labels populated.

    Returns:
        DataFrame indexed by regime label with columns: total_return,
        mean_return, volatility, n_periods, pct_time. Only real returns are
        used: the return of period ``t`` is attributed to the label of
        period ``t``, so the first label, which has no return, is dropped
        and ``pct_time`` is a share of the returns.

    Raises:
        ValueError: If the number of labels differs from the number of
            portfolio values.

    Notes:
        Before QuantLite 1.13 the first period's return was invented as 0 and
        counted: 8 values reported 8 periods where there are 7 returns. A
        label array of the wrong length was trimmed silently.
    """
    if result.regime_labels is None:
        return pd.DataFrame()

    pv = result.portfolio_value
    labels = np.asarray(result.regime_labels)

    if len(labels) != len(pv):
        raise ValueError(
            f"regime_labels has {len(labels)} labels but the backtest has {len(pv)} values; "
            "supply one label per period."
        )
    rets = pv.pct_change().iloc[1:]
    labels = labels[1:]

    unique_regimes = sorted(set(labels))
    rows: list[dict[str, float]] = []

    for regime in unique_regimes:
        mask = labels == regime
        regime_rets = rets.values[mask]
        n = int(mask.sum())
        total_ret = float(np.prod(1 + regime_rets) - 1) if n > 0 else 0.0
        mean_ret = float(np.mean(regime_rets)) if n > 0 else 0.0
        vol = float(np.std(regime_rets, ddof=1)) if n > 1 else 0.0

        rows.append({
            "regime": int(regime),
            "total_return": total_ret,
            "mean_return": mean_ret,
            "volatility": vol,
            "n_periods": float(n),
            "pct_time": float(n) / len(labels) if len(labels) > 0 else 0.0,
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.set_index("regime")
    return df
