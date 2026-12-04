"""Dream API: high-level pipeline for the common quant workflow.

Provides a minimal, composable API that chains data fetching, regime
detection, portfolio construction, backtesting, and tearsheet generation
into a few intuitive function calls.

Example::

    import quantlite as ql

    data = ql.fetch(["AAPL", "BTC-USD", "GLD", "TLT"], period="5y")
    regimes = ql.detect_regimes(data)
    weights = ql.construct_portfolio(data, regime_aware=True, regimes=regimes)
    result = ql.backtest(data, weights)
    ql.tearsheet(result, regimes=regimes, save="portfolio.html")
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .core.types import ResultDict
from .metrics import sharpe_ratio as _sharpe_ratio

__all__ = [
    "fetch",
    "detect_regimes",
    "construct_portfolio",
    "backtest",
    "tearsheet",
]


def fetch(
    tickers: str | list[str],
    period: str = "5y",
    source: str = "yahoo",
    **kwargs: Any,
) -> pd.DataFrame:
    """Unified data fetching that returns a returns DataFrame.

    Fetches price data for one or more tickers and computes simple
    returns. For multiple tickers, returns a DataFrame with one column
    per ticker.

    Args:
        tickers: Single ticker string or list of ticker strings.
        period: Lookback period (e.g. ``"5y"``, ``"1y"``, ``"6mo"``).
            Forwarded to the data source.
        source: Data source name (default ``"yahoo"``).
        **kwargs: Extra parameters forwarded to
            :func:`quantlite.data.fetch`.

    Returns:
        DataFrame of simple returns with a DatetimeIndex.

    Raises:
        ImportError: If the required data source dependency is missing.
    """
    from .data import fetch as _data_fetch

    if isinstance(tickers, str):
        tickers = [tickers]

    result = _data_fetch(tickers, source=source, period=period, **kwargs)
    if not isinstance(result, dict):
        raise TypeError("data.fetch returned a single frame for a list of tickers.")

    # result is a dict of {ticker: DataFrame}
    close_frames = {}
    for ticker, df in result.items():
        if "close" in df.columns:
            series = df["close"]
        elif "Close" in df.columns:
            series = df["Close"]
        else:
            series = df.iloc[:, -1]

        close_frames[ticker] = _local_dates(series)

    # Align prices on the dates every asset traded, then difference. The
    # other order loses data: differencing a union of calendars leaves the
    # return after each gap undefined, so an equity next to bitcoin lost
    # every Monday (pandas 3) or showed flat weekends (pandas 2).
    prices = pd.DataFrame(close_frames).sort_index().dropna()
    returns = prices.pct_change().iloc[1:]
    return returns


def _local_dates(series: pd.Series) -> pd.Series:
    """A price series on timezone-naive dates, each market on its own date.

    Equities come back in America/New_York, crypto in UTC, the Nikkei in
    Asia/Tokyo. Dropping the zone keeps local wall time, so a Tokyo close
    stays on its Tokyo date; converting to UTC first would move it to the
    previous day. Daily bars become plain dates; intraday bars keep their
    times.
    """
    series = series.copy()
    idx = series.index
    if isinstance(idx, pd.DatetimeIndex):
        local = idx.tz_localize(None) if idx.tz is not None else idx
    else:
        # A cache round-trip can degrade the index to strings, each with
        # its own offset; parse them one by one, keeping local time.
        stamps = [pd.Timestamp(x) for x in idx]
        local = pd.DatetimeIndex([s.tz_localize(None) if s.tzinfo is not None else s for s in stamps])
    days = local.normalize()
    series.index = days if not days.has_duplicates else local
    return series


def detect_regimes(
    returns_df: pd.DataFrame,
    method: str = "hmm",
    n_regimes: int = 3,
    rng_seed: int | None = None,
    signal: str = "mean",
) -> np.ndarray:
    """Detect market regimes in a returns DataFrame.

    Wraps the HMM regime detection module. For multi-asset DataFrames,
    the ``signal`` parameter controls how returns are reduced to a
    univariate series before fitting:

    * ``"mean"``: arithmetic mean across assets (default).
    * ``"pca"``: first principal component, preserving multivariate
      correlation structure.
    * ``"min"``: worst-performing asset each period (most
      conservative signal).

    Args:
        returns_df: DataFrame of simple returns.
        method: Detection method. Currently only ``"hmm"`` is supported.
        n_regimes: Number of regimes to detect.
        rng_seed: Random seed for reproducibility.
        signal: Signal extraction method: ``"mean"``, ``"pca"``, or
            ``"min"``.

    Returns:
        Array of integer regime labels, same length as *returns_df*.

    Raises:
        ValueError: On unsupported method or signal.
        ImportError: If hmmlearn is not installed.
    """
    if method != "hmm":
        raise ValueError(f"Unsupported method: {method}. Use 'hmm'.")

    if signal not in ("mean", "pca", "min"):
        raise ValueError(f"Unsupported signal: {signal}. Use 'mean', 'pca', or 'min'.")

    from .regimes.hmm import fit_regime_model

    if isinstance(returns_df, pd.DataFrame) and returns_df.shape[1] > 1:
        if signal == "mean":
            sig = returns_df.mean(axis=1)
        elif signal == "pca":
            from numpy.linalg import eigh

            centered = returns_df.values - returns_df.values.mean(axis=0)
            cov = np.cov(centered, rowvar=False)
            eigenvalues, eigenvectors = eigh(cov)
            # First PC = eigenvector with largest eigenvalue (last from eigh)
            pc1 = centered @ eigenvectors[:, -1]
            sig = pd.Series(pc1, index=returns_df.index)
        elif signal == "min":
            sig = returns_df.min(axis=1)
    elif isinstance(returns_df, pd.DataFrame):
        sig = returns_df.iloc[:, 0]
    else:
        sig = returns_df

    model = fit_regime_model(sig, n_regimes=n_regimes, rng_seed=rng_seed)
    return model.regime_labels


def construct_portfolio(
    returns_df: pd.DataFrame,
    method: str = "hrp",
    regime_aware: bool = True,
    regimes: np.ndarray | None = None,
    defensive_tilt: float = 0.3,
) -> dict[str, float]:
    """Construct portfolio weights with optional regime awareness.

    Args:
        returns_df: DataFrame of simple returns (assets as columns).
        method: Weight method: ``"hrp"``, ``"min_variance"``, or
            ``"equal_weight"``.
        regime_aware: Whether to apply regime-aware defensive tilting.
        regimes: Regime labels (required if *regime_aware* is ``True``).
        defensive_tilt: Tilt magnitude for crisis regimes.

    Returns:
        Dictionary mapping asset names to weights summing to 1.0.

    Raises:
        ValueError: If *regime_aware* is True but *regimes* is None.

    Notes:
        Before QuantLite 1.13, ``method="min_variance"`` with
        ``regime_aware=False`` clipped the negative weights of the
        unconstrained solution to zero and renormalised, which is not the
        long-only minimum-variance portfolio. On a four-asset example it gave
        (0.863, 0, 0, 0.137) where the long-only optimum is
        (0.823, 0, 0.040, 0.137). It now solves the long-only problem.
    """
    if regime_aware:
        if regimes is None:
            raise ValueError("regimes must be provided when regime_aware=True")
        from .regime_integration.portfolio import regime_aware_weights
        return regime_aware_weights(
            returns_df, regimes, method=method, defensive_tilt=defensive_tilt,
        )

    n = len(returns_df.columns)
    assets = list(returns_df.columns)

    if method == "equal_weight":
        return {a: 1.0 / n for a in assets}
    elif method == "min_variance":
        from .portfolio.optimisation import min_variance_weights
        return dict(min_variance_weights(returns_df, long_only=True).weights)
    elif method == "hrp":
        from .dependency.clustering import hrp_weights
        return dict(hrp_weights(returns_df))
    else:
        raise ValueError(f"Unknown method: {method}")


class BacktestSummary(ResultDict):
    """The result of :func:`backtest`: a dict that also explains itself."""

    def summary(self) -> str:
        curve = self["equity_curve"]
        n = len(curve)
        span = ""
        if isinstance(curve.index, pd.DatetimeIndex) and n:
            span = f" from {curve.index[0].date()} to {curve.index[-1].date()}"
        rebalance = self.get("rebalance", "daily")
        return (
            f"Over {n:,} periods{span}, rebalanced {rebalance}, the portfolio returned "
            f"{self['total_return']:+.1%} in total, {self['annualised_return']:+.1%} a year, with "
            f"volatility of {self['annualised_volatility']:.1%} a year and a worst fall of "
            f"{-self['max_drawdown']:.1%}. Sharpe ratio: {self['sharpe_ratio']:.2f}."
        )


def _rebalance_points(index: pd.Index, rebalance: str) -> np.ndarray:
    """True where the portfolio is reset to its target weights."""
    n = len(index)
    if rebalance == "daily":
        return np.ones(n, dtype=bool)
    if isinstance(index, pd.DatetimeIndex):
        period = index.to_period("W" if rebalance == "weekly" else "M")
        points = np.r_[True, np.asarray(period[1:] != period[:-1], dtype=bool)]
    else:
        every = 5 if rebalance == "weekly" else 21
        points = np.arange(n) % every == 0
    return np.asarray(points, dtype=bool)


def backtest(
    returns_df: pd.DataFrame,
    weights: dict[str, float],
    rebalance: str = "daily",
    initial_capital: float = 10000.0,
) -> BacktestSummary:
    """Run a simple portfolio backtest with fixed target weights.

    The portfolio starts at its target weights and is reset to them at
    each rebalance; in between, holdings drift with prices. Weights are
    fractions of capital: if they sum to less than one, the rest is cash
    earning nothing.

    Args:
        returns_df: DataFrame of simple returns (assets as columns).
        weights: Dictionary mapping asset names to target weights.
        rebalance: ``"daily"`` (the default: back to target every
            period), ``"weekly"`` or ``"monthly"`` (at the first period
            of each calendar week or month; every 5 or 21 rows if the
            index has no dates).
        initial_capital: Starting portfolio value.

    Returns:
        A dict, which also explains itself, with keys:
        - ``"equity_curve"``: pandas Series of portfolio values.
        - ``"returns"``: pandas Series of portfolio returns.
        - ``"total_return"``: total percentage return.
        - ``"annualised_return"``: annualised return.
        - ``"annualised_volatility"``: annualised volatility.
        - ``"sharpe_ratio"``: the Sharpe ratio, as ``metrics.sharpe_ratio`` computes it.
        - ``"max_drawdown"``: maximum drawdown.
        - ``"weights"``: the target weights.
        - ``"rebalance"``: the rebalance schedule used.

    Raises:
        ValueError: On an unknown schedule, no returns, or returns that
            contain NaN or infinite values.
        KeyError: If the weights name an asset the returns do not have.

    Notes:
        Before QuantLite 1.12 ``rebalance`` was accepted but ignored, and
        every backtest rebalanced daily, although the documented default
        was monthly. The default is now ``"daily"``, so calls that did not
        set it return what they always did; ``"weekly"`` and
        ``"monthly"`` now do what they say.
    """
    if rebalance not in ("daily", "weekly", "monthly"):
        raise ValueError(f"rebalance must be 'daily', 'weekly' or 'monthly', got {rebalance!r}.")
    assets = list(returns_df.columns)
    unknown = sorted(set(map(str, weights)) - set(map(str, assets)))
    if unknown:
        raise KeyError(f"weights name assets the returns do not have: {unknown}; they have {assets}.")
    if len(returns_df) == 0:
        raise ValueError("there are no returns to backtest.")
    values = returns_df.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("returns contain NaN or infinite values; drop or fill them first.")
    w = np.array([weights.get(a, 0.0) for a in assets], dtype=float)

    if rebalance == "daily":
        port_returns = (values * w).sum(axis=1)
    else:
        reset = _rebalance_points(returns_df.index, rebalance)
        cash_weight = 1.0 - float(w.sum())
        port_returns = np.empty(len(values))
        holdings, cash, value = w.copy(), cash_weight, 1.0
        for i, row in enumerate(values):
            if reset[i]:
                holdings, cash = w * value, cash_weight * value
            holdings = holdings * (1.0 + row)
            new_value = float(holdings.sum()) + cash
            port_returns[i] = new_value / value - 1.0
            value = new_value
    equity = initial_capital * np.cumprod(1.0 + port_returns)

    equity_series = pd.Series(equity, index=returns_df.index)
    returns_series = pd.Series(port_returns, index=returns_df.index)

    total_ret = float(equity[-1] / initial_capital - 1.0)
    n = len(port_returns)
    ann_ret = float((1.0 + total_ret) ** (252.0 / max(n, 1)) - 1.0)
    ann_vol = float(np.std(port_returns, ddof=1) * np.sqrt(252)) if n > 1 else 0.0
    sharpe = _sharpe_ratio(port_returns) if ann_vol > 0 else 0.0

    peak = np.maximum(np.maximum.accumulate(equity), initial_capital)
    dd = (equity - peak) / np.where(peak > 0, peak, 1.0)
    max_dd = float(min(np.min(dd), 0.0))

    return BacktestSummary(
        equity_curve=equity_series,
        returns=returns_series,
        total_return=total_ret,
        annualised_return=ann_ret,
        annualised_volatility=ann_vol,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        weights=weights,
        rebalance=rebalance,
    )


class TearsheetSummary(ResultDict):
    """The result of :func:`tearsheet`: a dict that also explains itself."""

    def summary(self) -> str:
        parts = []
        m = self.get("overall_metrics")
        if isinstance(m, dict):
            parts.append(
                f"Total return {m['total_return']:+.1%}; {m['annualised_return']:+.1%} a year at "
                f"{m['annualised_volatility']:.1%} volatility; worst fall {-m['max_drawdown']:.1%}."
            )
        for key in ("honesty", "versus_gaussian"):
            text = self.get(key)
            if isinstance(text, str) and text:
                parts.append(text)
        return "\n\n".join(parts) if parts else "Tearsheet."


def tearsheet(
    backtest_result: dict[str, Any],
    regimes: np.ndarray | None = None,
    save: str | None = None,
) -> TearsheetSummary:
    """Generate a tearsheet from backtest results.

    Wraps the regime-aware tearsheet when regimes are provided,
    otherwise produces a basic performance summary.

    Args:
        backtest_result: Output from :func:`backtest`.
        regimes: Optional regime labels for regime-breakdown reporting.
        save: Optional file path. If provided, saves a text summary
            to this path.

    Returns:
        Dictionary containing tearsheet data (equity curves, metrics,
        and optionally regime breakdowns).
    """
    returns = backtest_result["returns"]

    if regimes is not None:
        from .regime_integration.reporting import (
            regime_comparison_table,
            regime_performance_attribution,
            regime_tearsheet,
        )

        ts = regime_tearsheet(returns, regimes)
        ts["attribution"] = regime_performance_attribution(returns, regimes)
        ts["comparison_table"] = regime_comparison_table(returns, regimes)
    else:
        equity = backtest_result["equity_curve"]
        ts = {
            "equity_curve": equity,
            "overall_metrics": {
                "total_return": backtest_result["total_return"],
                "annualised_return": backtest_result["annualised_return"],
                "annualised_volatility": backtest_result["annualised_volatility"],
                "sharpe_ratio": backtest_result["sharpe_ratio"],
                "max_drawdown": backtest_result["max_drawdown"],
            },
        }

    # The library's argument, on every tearsheet: what the data says
    # about the tail next to what a normal model would have said.
    try:
        from .risk.gaussian import versus_gaussian

        ts["versus_gaussian"] = versus_gaussian(
            np.asarray(returns, dtype=float), alpha=0.01, metric="cvar"
        ).explain()
    except ValueError as exc:
        ts["versus_gaussian"] = f"Not computed: {exc}"

    # And the one-call verdict on the track record. The bootstrap is
    # skipped here to keep the tearsheet fast; call honesty_check
    # directly for the interval.
    try:
        from .honesty import honesty_check

        ts["honesty"] = honesty_check(np.asarray(returns, dtype=float), with_ci=False).explain()
    except ValueError as exc:
        ts["honesty"] = f"Not computed: {exc}"

    if save is not None:
        _save_tearsheet(ts, save)

    return TearsheetSummary(ts)


def _save_tearsheet(ts: dict[str, Any], path: str) -> None:
    """Save tearsheet summary to a text file."""
    lines = ["QuantLite Portfolio Tearsheet", "=" * 40, ""]

    metrics = ts.get("overall_metrics", {})
    for key, val in metrics.items():
        if isinstance(val, float):
            lines.append(f"{key}: {val:.4f}")
        else:
            lines.append(f"{key}: {val}")

    if "versus_gaussian" in ts:
        lines.append("")
        lines.append("Versus Gaussian")
        lines.append("-" * 40)
        lines.append(ts["versus_gaussian"])

    if "honesty" in ts:
        lines.append("")
        lines.append("Honesty Check")
        lines.append("-" * 40)
        lines.append(ts["honesty"])

    if "comparison_table" in ts:
        lines.append("")
        lines.append("Regime Comparison")
        lines.append("-" * 40)
        lines.append(ts["comparison_table"])

    if "attribution" in ts:
        lines.append("")
        lines.append("Performance Attribution")
        lines.append("-" * 40)
        for regime, data in ts["attribution"].items():
            lines.append(f"  Regime {regime}: {data['contribution_pct']:.1f}% of total return")

    with open(path, "w") as f:
        f.write("\n".join(lines))
