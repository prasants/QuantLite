"""Tests for post-backtest analysis functions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlite.backtesting.analysis import (
    monthly_returns_table,
    performance_summary,
    regime_attribution,
    rolling_metrics,
    trade_analysis,
)
from quantlite.backtesting.engine import (
    BacktestContext,
    run_backtest,
)


@pytest.fixture()
def backtest_result():
    rng = np.random.default_rng(42)
    n = 504  # ~2 years
    dates = pd.bdate_range("2020-01-01", periods=n)
    prices = pd.DataFrame({
        "A": 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, n)),
        "B": 50 * np.cumprod(1 + rng.normal(0.0002, 0.015, n)),
    }, index=dates)

    def alloc(ctx: BacktestContext) -> dict[str, float]:
        return {"A": 0.6, "B": 0.4}

    labels = np.zeros(n, dtype=int)
    labels[n // 2:] = 1

    return run_backtest(prices, alloc, regime_labels=labels)


class TestPerformanceSummary:

    def test_returns_dataframe(self, backtest_result) -> None:
        summary = performance_summary(backtest_result)
        assert isinstance(summary, pd.DataFrame)
        assert "Value" in summary.columns

    def test_expected_rows(self, backtest_result) -> None:
        summary = performance_summary(backtest_result)
        assert "Sharpe Ratio" in summary.index
        assert "Max Drawdown" in summary.index
        assert "Total Trades" in summary.index


class TestMonthlyReturns:

    def test_has_12_columns(self, backtest_result) -> None:
        table = monthly_returns_table(backtest_result)
        assert table.shape[1] == 12

    def test_column_names(self, backtest_result) -> None:
        table = monthly_returns_table(backtest_result)
        assert table.columns[0] == "Jan"
        assert table.columns[11] == "Dec"


class TestRollingMetrics:

    def test_returns_dataframe(self, backtest_result) -> None:
        rm = rolling_metrics(backtest_result, window=63)
        assert isinstance(rm, pd.DataFrame)
        assert "rolling_sharpe" in rm.columns
        assert "rolling_vol" in rm.columns


class TestTradeAnalysis:
    @pytest.fixture()
    def switching(self):
        rng = np.random.default_rng(7)
        n = 300
        dates = pd.bdate_range("2021-01-01", periods=n)
        prices = pd.DataFrame({
            "A": 100 * np.cumprod(1 + rng.normal(0.0004, 0.012, n)),
            "B": 80 * np.cumprod(1 + rng.normal(0.0001, 0.012, n)),
        }, index=dates)

        def alloc(ctx: BacktestContext) -> dict[str, float]:
            h = ctx.historical_returns
            if len(h) < 10:
                return {"A": 0.5, "B": 0.5}
            m = h.iloc[-10:].sum()
            return {"A": 0.9, "B": 0.1} if m["A"] > m["B"] else {"A": 0.1, "B": 0.9}

        return prices, run_backtest(prices, alloc)

    def test_returns_dict(self, backtest_result) -> None:
        with pytest.warns(FutureWarning, match="buying counts as winning"):
            ta = trade_analysis(backtest_result)
        assert isinstance(ta, dict)
        assert "win_rate" in ta
        assert "profit_factor" in ta

    def test_legacy_numbers_are_kept_with_a_warning(self) -> None:
        from quantlite.backtesting.engine import BacktestResult

        result = BacktestResult(
            portfolio_value=pd.Series([100, 101]),
            weights_over_time=pd.DataFrame({"A": [1.0, 1.0]}),
            trades=[
                {"date": "2020-01-01", "asset": "A", "old_weight": 0.0, "new_weight": 1.0, "cost": 0.0},
                {"date": "2020-01-02", "asset": "A", "old_weight": 1.0, "new_weight": 0.5, "cost": 0.0},
            ],
            metrics={},
            drawdown_series=pd.Series([0, 0]),
        )
        with pytest.warns(FutureWarning):
            ta = trade_analysis(result)
        assert abs(ta["win_rate"] - 0.5) < 1e-6
        assert ta["turnover"] == pytest.approx(1.5)
        assert "pass prices=" in ta.explain()

    def test_position_profits_reconcile_with_the_backtest(self, switching) -> None:
        prices, result = switching
        ta = trade_analysis(result, prices)
        assert ta["pnl_measured"] and ta["n_positions"] == ta["n_trades"] > 5
        # Rebuild each position's net profit and check they sum to the
        # backtest's total gain, less the costs of any closing trades.
        w = result.weights_over_time.to_numpy()
        v = result.portfolio_value.to_numpy()
        r = prices.pct_change().fillna(0.0).to_numpy()
        earned = (w[:-1] * v[:-1, None] * r[1:]).sum()
        total_cost = sum(tr["cost"] for tr in result.trades)
        initial = v[0] + sum(tr["cost"] for tr in result.trades if tr["date"] == prices.index[0])
        assert v[-1] - initial == pytest.approx(earned - total_cost, rel=1e-9)
        wins, losses = ta["avg_win"] * ta["win_rate"], ta["avg_loss"] * (1 - ta["win_rate"])
        assert (wins + losses) * ta["n_positions"] == pytest.approx(earned - total_cost, rel=1e-6)

    def test_a_single_position_by_hand(self) -> None:
        dates = pd.bdate_range("2022-01-03", periods=4)
        prices = pd.DataFrame({"A": [100.0, 110.0, 99.0, 99.0]}, index=dates)
        result = run_backtest(prices, lambda ctx: {"A": 1.0})
        ta = trade_analysis(result, prices)
        cost = result.trades[0]["cost"]
        v0 = result.portfolio_value.iloc[0]
        expected = v0 * (1.10 * 0.90 - 1.0) - cost  # held through +10% and -10%
        assert ta["n_positions"] == 1
        assert ta["avg_loss"] == pytest.approx(expected, rel=1e-9)
        assert ta["win_rate"] == 0.0

    def test_prices_must_match(self, switching) -> None:
        prices, result = switching
        with pytest.raises(ValueError, match="same dates"):
            trade_analysis(result, prices.iloc[1:])
        with pytest.raises(ValueError, match="lack assets"):
            trade_analysis(result, prices[["A"]])

    def test_no_trades(self) -> None:
        from quantlite.backtesting.engine import BacktestResult

        empty = BacktestResult(pd.Series([1.0]), pd.DataFrame({"A": [0.0]}), [], {}, pd.Series([0.0]))
        ta = trade_analysis(empty)
        assert ta["n_trades"] == 0 and ta.explain() == "No trades were made."


class TestRegimeAttribution:

    def test_returns_dataframe(self, backtest_result) -> None:
        ra = regime_attribution(backtest_result)
        assert isinstance(ra, pd.DataFrame)
        assert len(ra) == 2  # two regimes

    def test_pct_time_sums_to_one(self, backtest_result) -> None:
        ra = regime_attribution(backtest_result)
        assert abs(ra["pct_time"].sum() - 1.0) < 0.01
