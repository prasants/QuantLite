"""Definition checks: backtesting, resampling, overfitting statistics, forensics, honesty.

Every expected value comes from a closed form, a hand computation written out in the test,
numpy or scipy directly, or a construction whose true answer is known. No QuantLite function
is used to produce an expected value.
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from quantlite.backtesting.analysis import (
    TradeAnalysis,
    monthly_returns_table,
    performance_summary,
    regime_attribution,
    rolling_metrics,
    trade_analysis,
)
from quantlite.backtesting.engine import (
    BacktestConfig,
    BacktestResult,
    RiskLimits,
    SlippageModel,
    run_backtest,
)
from quantlite.backtesting.legacy import legacy_run_backtest
from quantlite.backtesting.signals import (
    mean_reversion_signal,
    momentum_signal,
    regime_filter,
    trend_following,
    volatility_targeting,
)
from quantlite.forensics import (
    SignalDecayResult,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    haircut_sharpe_ratio,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    signal_decay,
)
from quantlite.honesty import HonestyReport, honesty_check
from quantlite.overfit import (
    PBOResult,
    TrialTracker,
    WalkForwardResult,
    min_backtest_length,
    multiple_testing_correction,
    probability_of_backtest_overfitting,
    walk_forward_validate,
)
from quantlite.resample import (
    BootstrapResult,
    block_bootstrap,
    bootstrap_confidence_interval,
    bootstrap_drawdown_distribution,
    bootstrap_sharpe_distribution,
    stationary_bootstrap,
)

checks = pytest.mark.checks
EULER = 0.5772156649015329


# --------------------------------------------------------------------------------------
# Helpers written independently of the library
# --------------------------------------------------------------------------------------


def _days(n, start="2024-01-01"):
    return pd.date_range(start, periods=n, freq="D")


def _frame(cols, start="2024-01-01"):
    n = len(next(iter(cols.values())))
    data = {k: np.asarray(v, dtype=float) for k, v in cols.items()}
    return pd.DataFrame(data, index=_days(n, start))


def _mertens_sd(sr, n, skew=0.0, kurt=3.0):
    """Standard deviation of the per-period Sharpe estimator (Mertens 2002)."""
    return math.sqrt((1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2) / (n - 1))


def _psr(sr, bench, n, skew=0.0, kurt=3.0):
    return float(stats.norm.cdf((sr - bench) / _mertens_sd(sr, n, skew, kurt)))


def _emax_z(n_trials):
    return (1 - EULER) * stats.norm.ppf(1 - 1 / n_trials) + EULER * stats.norm.ppf(
        1 - 1 / (n_trials * math.e)
    )


def _ref_pbo(matrix, n_splits):
    """PBO by CSCV, straight from Bailey, Borwein, Lopez de Prado and Zhu (2017)."""
    matrix = np.asarray(matrix, dtype=float)
    n_trials, n_obs = matrix.shape
    size = n_obs // n_splits
    blocks = [np.arange(s * size, (s + 1) * size) for s in range(n_splits)]
    hits = []
    for train in itertools.combinations(range(n_splits), n_splits // 2):
        test = [b for b in range(n_splits) if b not in train]
        tr = np.concatenate([blocks[b] for b in train])
        te = np.concatenate([blocks[b] for b in test])
        sr_in = matrix[:, tr].mean(axis=1) / matrix[:, tr].std(axis=1, ddof=1)
        sr_out = matrix[:, te].mean(axis=1) / matrix[:, te].std(axis=1, ddof=1)
        best = int(np.argmax(sr_in))
        omega = stats.rankdata(sr_out)[best] / (n_trials + 1)
        hits.append(math.log(omega / (1 - omega)))
    hits = np.array(hits)
    return float(np.mean(hits <= 0)), hits


def _two_sided_p(sr, n):
    return 2 * stats.norm.sf(abs(sr) / _mertens_sd(sr, n))


def _sharpe_for_p_normal(p_adj, n):
    """Sharpe whose Mertens p-value (normal returns) is p_adj: h^2 (n-1-z^2/2) = z^2."""
    if p_adj >= 1:
        return 0.0
    z = stats.norm.isf(p_adj / 2)
    return z / math.sqrt(n - 1 - 0.5 * z * z)


def _hand_result(pv, index=None, weights=None, trades=None, regimes=None):
    """A minimal stand-in carrying the attributes the analysis functions read."""
    idx = index if index is not None else _days(len(pv))
    pv = pd.Series(np.asarray(pv, dtype=float), index=idx)

    class _R:
        pass

    r = _R()
    r.portfolio_value = pv
    r.weights_over_time = weights
    r.trades = trades if trades is not None else []
    r.regime_labels = regimes
    r.metrics = {}
    return r


def _random_prices(n=300, seed=1, mu=0.0005, sd=0.01):
    rng = np.random.default_rng(seed)
    return 100 * np.cumprod(1 + rng.normal(mu, sd, n))


# --------------------------------------------------------------------------------------
# backtesting.engine
# --------------------------------------------------------------------------------------


@checks("quantlite.backtesting.engine.run_backtest")
def test_run_backtest_value_path_matches_hand_computation():
    """Value path with fee and slippage, worked by hand (daily marking, trade at the close).

    A decision at date t earns the return of t+1 onwards; a trade costs
    trade_value * (fee + spread_bps / 10000), charged once, out of portfolio value.
    """
    a = [100, 110, 99, 108.9]
    b = [50, 50, 55, 44]
    px = _frame({"A": a, "B": b})

    def alloc(ctx):
        i = list(px.index).index(ctx.date)
        if i < 2:
            return {"A": 1.0, "B": 0.0}
        if i == 2:
            return {"A": 0.0, "B": 0.0}
        return {"A": 0.0, "B": 1.0}

    cfg = BacktestConfig(
        initial_capital=1000.0,
        fee_per_trade_pct=0.001,
        slippage_model=SlippageModel("fixed", spread_bps=10.0),
    )
    res = run_backtest(px, alloc, cfg)
    rate = 0.001 + 10 / 10_000
    v0 = 1000.0 - 1000.0 * rate  # buy A with everything
    v1 = v0 * (110 / 100)
    v2 = v1 * (99 / 110)
    c2 = v2 * rate  # sell A
    v2 -= c2
    v3 = v2  # flat during period 3, nothing earned
    c3 = v3 * rate  # buy B
    v3 -= c3
    np.testing.assert_allclose(res.portfolio_value.values, [v0, v1, v2, v3], rtol=1e-12)
    np.testing.assert_allclose(
        [t["cost"] for t in res.trades], [1000.0 * rate, c2, c3], rtol=1e-12
    )
    assert [t["asset"] for t in res.trades] == ["A", "A", "B"]
    np.testing.assert_allclose(res.weights_over_time["A"].values, [1, 1, 0, 0])
    np.testing.assert_allclose(res.weights_over_time["B"].values, [0, 0, 0, 1])
    assert res.metrics["final_value"] == pytest.approx(v3, rel=1e-12)
    assert res.metrics["total_return"] == pytest.approx(v3 / 1000.0 - 1.0, rel=1e-12)
    assert res.metrics["n_trades"] == 3.0


@checks("quantlite.backtesting.engine.run_backtest")
def test_run_backtest_constant_mix_path_without_costs():
    """Two assets, 50/50, no costs: value path is cumprod(1 + w.r), the daily-rebalanced mix."""
    a = [100, 110, 99, 108.9, 100]
    b = [50, 50, 55, 44, 48]
    px = _frame({"A": a, "B": b})
    res = run_backtest(
        px,
        lambda c: {"A": 0.5, "B": 0.5},
        BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0),
    )
    ra = np.diff(a) / np.array(a[:-1])
    rb = np.diff(b) / np.array(b[:-1])
    expected = 1000.0 * np.concatenate([[1.0], np.cumprod(1 + 0.5 * ra + 0.5 * rb)])
    np.testing.assert_allclose(res.portfolio_value.values, expected, rtol=1e-12)


@checks("quantlite.backtesting.engine.run_backtest")
def test_run_backtest_no_lookahead_changing_the_future_leaves_the_past_alone():
    """A decision at t may use data to t only: altering prices after t0 cannot move anything to
    t0."""
    rng = np.random.default_rng(3)
    base = 100 * np.cumprod(1 + rng.normal(0, 0.02, (30, 2)), axis=0)
    alt = base.copy()
    t0 = 14
    alt[t0 + 1 :] *= rng.uniform(0.5, 1.5, (15, 2))
    cols = ["A", "B"]
    px1 = pd.DataFrame(base, index=_days(30), columns=cols)
    px2 = pd.DataFrame(alt, index=_days(30), columns=cols)

    def alloc(ctx):
        last3 = ctx.historical_returns.iloc[-3:].mean()
        return {k: (0.5 if last3[k] > 0 else 0.0) for k in cols}

    cfg = BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0.001)
    r1, r2 = run_backtest(px1, alloc, cfg), run_backtest(px2, alloc, cfg)
    np.testing.assert_allclose(
        r1.portfolio_value.values[: t0 + 1], r2.portfolio_value.values[: t0 + 1]
    )
    np.testing.assert_allclose(
        r1.weights_over_time.values[: t0 + 1], r2.weights_over_time.values[: t0 + 1]
    )
    assert not np.allclose(r1.portfolio_value.values[-1], r2.portfolio_value.values[-1])


@checks("quantlite.backtesting.engine.run_backtest")
def test_run_backtest_decision_at_t_earns_return_of_t_plus_one_not_t():
    """Weights set only at date index 2 must earn the 2->3 return and nothing earlier."""
    a = [100, 120, 90, 135, 100]
    px = _frame({"A": a, "B": [10, 10, 10, 10, 10]})

    def alloc(ctx):
        return {"A": 1.0 if ctx.date == px.index[2] else 0.0, "B": 0.0}

    res = run_backtest(px, alloc, BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0.0))
    pv = res.portfolio_value.values
    assert pv[1] == pytest.approx(1000.0)  # the 0->1 gain of +20% is not earned
    assert pv[2] == pytest.approx(1000.0)  # the 1->2 loss is not suffered
    assert pv[3] == pytest.approx(1000.0 * 135 / 90)  # earned: return of period 3
    assert pv[4] == pytest.approx(pv[3])  # flat again from 3, so the 3->4 fall is avoided


@checks("quantlite.backtesting.engine.BacktestContext")
def test_backtest_context_fields_and_immutability():
    """Context at date i carries prices at i, returns up to i, current weights and value."""
    px = _frame({"A": [100, 102, 101, 105], "B": [50, 49, 51, 52]})
    seen = []

    def alloc(ctx):
        seen.append(ctx)
        return {"A": 0.5, "B": 0.25}

    run_backtest(px, alloc, BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0.0))
    assert len(seen) == 4
    for i, ctx in enumerate(seen):
        assert ctx.date == px.index[i]
        np.testing.assert_allclose(ctx.current_prices.values, px.iloc[i].values)
        assert len(ctx.historical_returns) == i + 1
        np.testing.assert_allclose(
            ctx.historical_returns.iloc[1:].values, px.pct_change().iloc[1 : i + 1].values
        )
    assert seen[0].current_weights == {"A": 0.0, "B": 0.0}
    # Weights drift with prices: w_i (1 + r_i) / (1 + portfolio return).
    port = 1 + 0.5 * 0.02 + 0.25 * (-0.02)
    assert seen[1].current_weights["A"] == pytest.approx(0.5 * 1.02 / port)
    assert seen[1].current_weights["B"] == pytest.approx(0.25 * 0.98 / port)
    assert seen[0].portfolio_value == pytest.approx(1000.0)
    expected_v1 = 1000.0 * (1 + 0.5 * 0.02 + 0.25 * (-0.02))
    assert seen[1].portfolio_value == pytest.approx(expected_v1)
    assert seen[0].current_regime is None
    with pytest.raises(FrozenInstanceError):
        seen[0].date = "x"  # type: ignore[misc]


@checks("quantlite.backtesting.engine.run_backtest")
def test_run_backtest_regime_labels_reach_the_context_and_result():
    """Regime label i is handed to the allocator at date i and stored on the result."""
    px = _frame({"A": [100, 101, 102, 103]})
    labels = np.array([2, 0, 1, 1])
    got = []
    res = run_backtest(
        px,
        lambda c: got.append(c.current_regime) or {"A": 1.0},
        BacktestConfig(),
        regime_labels=labels,
    )
    assert got == [2, 0, 1, 1]
    np.testing.assert_array_equal(res.regime_labels, labels)


@checks("quantlite.backtesting.engine.RiskLimits", "quantlite.backtesting.engine.run_backtest")
def test_circuit_breaker_liquidates_when_drawdown_threshold_is_crossed_and_stays_off():
    """max_drawdown=-10%: at the first date the drawdown is at or below -10% everything is sold."""
    a = [100, 100, 95, 89, 95, 100, 110]
    px = _frame({"A": a})
    lim = RiskLimits(-0.10, 1.0, 1.0, -0.9)  # max_drawdown, position, leverage, daily loss
    res = run_backtest(
        px,
        lambda c: {"A": 1.0},
        BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0.0, risk_limits=lim),
    )
    pv = res.portfolio_value.values
    np.testing.assert_allclose(pv[:4], [1000, 1000, 950, 890])
    np.testing.assert_allclose(res.weights_over_time["A"].values, [1, 1, 1, 0, 0, 0, 0])
    np.testing.assert_allclose(pv[3:], 890.0)  # cash from the breach on, whatever the prices do
    assert res.trades[-1]["new_weight"] == 0.0 and res.trades[-1]["date"] == px.index[3]


@checks("quantlite.backtesting.engine.RiskLimits", "quantlite.backtesting.engine.run_backtest")
def test_circuit_breaker_does_not_fire_inside_the_threshold():
    """A -9% drawdown against a -10% limit leaves the position alone."""
    px = _frame({"A": [100, 100, 95, 91, 95, 100]})
    lim = RiskLimits(-0.10, 1.0, 1.0, -0.9)  # max_drawdown, position, leverage, daily loss
    res = run_backtest(
        px,
        lambda c: {"A": 1.0},
        BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0.0, risk_limits=lim),
    )
    np.testing.assert_allclose(res.weights_over_time["A"].values, 1.0)
    assert res.portfolio_value.values[-1] == pytest.approx(1000.0)


@checks("quantlite.backtesting.engine.RiskLimits", "quantlite.backtesting.engine.run_backtest")
def test_daily_loss_limit_halts_on_a_single_bad_day():
    """A one-day fall of 6% against a -5% daily limit liquidates on that day."""
    px = _frame({"A": [100, 101, 94.94, 95, 96]})
    lim = RiskLimits(-0.9, 1.0, 1.0, -0.05)  # max_drawdown, position, leverage, daily loss
    res = run_backtest(
        px,
        lambda c: {"A": 1.0},
        BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0.0, risk_limits=lim),
    )
    np.testing.assert_allclose(res.weights_over_time["A"].values, [1, 1, 0, 0, 0])
    assert res.portfolio_value.values[2] == pytest.approx(1000.0 * 94.94 / 100)


@checks("quantlite.backtesting.engine.RiskLimits", "quantlite.backtesting.engine.run_backtest")
def test_position_and_leverage_limits_clip_target_weights():
    """Each weight is capped at max_position_pct, then gross exposure is scaled down to
    max_leverage."""
    px = _frame({"A": [100, 101, 102], "B": [10, 10, 11]})
    cfg = BacktestConfig(
        fee_per_trade_pct=0.0,
        risk_limits=RiskLimits(-0.9, 0.25, 1.0, -0.9),
    )
    res = run_backtest(px, lambda c: {"A": 0.6, "B": -0.6}, cfg)
    np.testing.assert_allclose(res.weights_over_time.iloc[0].values, [0.25, -0.25])
    cfg2 = BacktestConfig(
        fee_per_trade_pct=0.0,
        risk_limits=RiskLimits(-0.9, 1.0, 1.0, -0.9),
    )
    res2 = run_backtest(px, lambda c: {"A": 0.9, "B": 0.3}, cfg2)  # gross 1.2 -> scaled by 1/1.2
    np.testing.assert_allclose(res2.weights_over_time.iloc[0].values, [0.75, 0.25])


@checks("quantlite.backtesting.engine.BacktestResult", "quantlite.backtesting.engine.run_backtest")
def test_backtest_metrics_agree_with_numpy_on_the_value_path():
    """Mean, volatility, total return, max drawdown, VaR and CVaR recomputed from the value path."""
    px = pd.DataFrame({"A": _random_prices()}, index=_days(300))
    res = run_backtest(
        px, lambda c: {"A": 1.0}, BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0.0)
    )
    assert isinstance(res, BacktestResult)
    pv = res.portfolio_value.to_numpy()
    r = pv[1:] / pv[:-1] - 1
    m = res.metrics
    assert m["mean_return"] == pytest.approx(r.mean(), rel=1e-12)
    assert m["volatility"] == pytest.approx(r.std(ddof=1), rel=1e-12)
    assert m["annualised_volatility"] == pytest.approx(r.std(ddof=1) * math.sqrt(252), rel=1e-12)
    assert m["total_return"] == pytest.approx(pv[-1] / 1000.0 - 1, rel=1e-12)
    assert m["final_value"] == pytest.approx(pv[-1])
    assert m["skewness"] == pytest.approx(stats.skew(r), rel=1e-9)
    mdd = (pv / np.maximum.accumulate(pv) - 1).min()
    assert m["max_drawdown"] == pytest.approx(mdd, rel=1e-9)
    assert res.drawdown_series.min() == pytest.approx(mdd, rel=1e-9)
    assert m["var_95"] == pytest.approx(np.quantile(r, 0.05), rel=1e-9)
    assert m["cvar_95"] == pytest.approx(r[r <= np.quantile(r, 0.05)].mean(), rel=1e-9)
    assert "BacktestResult(final_value=" in repr(res)


@checks("quantlite.backtesting.engine.run_backtest")
def test_backtest_sharpe_is_mean_over_std_annualised():
    """Sharpe ratio (Sharpe 1966, 1994): mean excess return over its standard deviation, annualised
    by sqrt(periods per year)."""
    px = pd.DataFrame({"A": _random_prices()}, index=_days(300))
    res = run_backtest(
        px, lambda c: {"A": 1.0}, BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0.0)
    )
    pv = res.portfolio_value.to_numpy()
    r = pv[1:] / pv[:-1] - 1
    expected = r.mean() / r.std(ddof=1) * math.sqrt(252)
    assert res.metrics["sharpe_ratio"] == pytest.approx(expected, rel=1e-6)


@checks("quantlite.backtesting.engine.run_backtest")
def test_backtest_drawdown_includes_cost_of_first_trade():
    """Drawdown = value / running peak - 1, the peak starting at the initial capital."""
    px = _frame({"A": [100, 100, 100, 100]})
    res = run_backtest(
        px, lambda c: {"A": 1.0}, BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0.05)
    )
    assert res.portfolio_value.iloc[0] == pytest.approx(950.0)
    assert res.drawdown_series.iloc[0] == pytest.approx(-0.05)


@checks("quantlite.backtesting.engine.run_backtest")
def test_backtest_charges_for_rebalancing_back_to_target_after_drift():
    """Holding constant target weights means trading back after prices move; each leg pays the
    fee."""
    a = [100, 110, 100, 110]
    px = _frame({"A": a, "B": [50, 50, 50, 50]})
    fee = 0.01
    res = run_backtest(
        px,
        lambda c: {"A": 0.5, "B": 0.5},
        BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=fee),
    )
    v = 1000.0
    for _ in range(2):  # opening legs, each sized on the value left after the previous leg's cost
        v -= 0.5 * v * fee
    for t in range(1, 4):
        r_a = a[t] / a[t - 1] - 1
        v *= 1 + 0.5 * r_a
        drift_a = 0.5 * (1 + r_a) / (1 + 0.5 * r_a)
        for delta in (abs(drift_a - 0.5), abs((1 - drift_a) - 0.5)):  # A leg, then B leg
            v -= delta * v * fee
    assert len(res.trades) > 2  # the drift trades exist
    assert res.portfolio_value.iloc[-1] == pytest.approx(v, rel=1e-12)


@checks("quantlite.backtesting.engine.SlippageModel")
def test_fixed_slippage_charges_spread_bps_of_trade_value():
    """Fixed slippage = trade value x spread_bps / 10000, on top of the fee, on every trade."""
    px = _frame({"A": [100, 100, 100]})
    cfg = BacktestConfig(
        initial_capital=10_000.0,
        fee_per_trade_pct=0.0,
        slippage_model=SlippageModel(kind="fixed", spread_bps=25.0),
    )
    res = run_backtest(px, lambda c: {"A": 0.5}, cfg)
    assert res.trades[0]["cost"] == pytest.approx(5000.0 * 25 / 10_000)
    assert res.portfolio_value.iloc[0] == pytest.approx(10_000.0 - 12.5)
    d = SlippageModel()
    assert (d.kind, d.spread_bps, d.impact_coeff) == ("fixed", 10.0, 0.1)


@checks("quantlite.backtesting.engine.SlippageModel")
def test_volume_impact_slippage_is_scale_free():
    """A cost model in proportional terms: scaling capital and trade by k scales the cost by k."""
    px = _frame({"A": [100, 101, 102, 103]})
    # Volume scales with capital, so the trade is the same share of the day's volume.
    sl_small = SlippageModel(kind="volume_impact", impact_coeff=0.1, daily_volume=1_000.0)
    sl_big = SlippageModel(kind="volume_impact", impact_coeff=0.1, daily_volume=1_000_000.0)
    small = run_backtest(
        px,
        lambda c: {"A": 1.0},
        BacktestConfig(initial_capital=100.0, fee_per_trade_pct=0, slippage_model=sl_small),
    )
    big = run_backtest(
        px,
        lambda c: {"A": 1.0},
        BacktestConfig(initial_capital=100_000.0, fee_per_trade_pct=0, slippage_model=sl_big),
    )
    r_small = small.portfolio_value.iloc[-1] / 100.0
    r_big = big.portfolio_value.iloc[-1] / 100_000.0
    assert np.isfinite(r_big) and r_big > 0
    assert r_big == pytest.approx(r_small, rel=0.05)


@checks("quantlite.backtesting.engine.SlippageModel", "quantlite.backtesting.engine.BacktestConfig")
def test_unknown_slippage_kind_and_rebalance_frequency_are_rejected():
    """An option the engine does not implement should raise, not run as another option."""
    px = _frame({"A": [100, 101, 102]})
    with pytest.raises(ValueError):
        run_backtest(
            px, lambda c: {"A": 1.0}, BacktestConfig(slippage_model=SlippageModel(kind="typo"))
        )
    with pytest.raises(ValueError):
        run_backtest(px, lambda c: {"A": 1.0}, BacktestConfig(rebalance_freq="quarterly"))


@checks("quantlite.backtesting.engine.BacktestConfig")
def test_rebalance_frequency_daily_weekly_monthly_on_daily_bars():
    """Weekly rebalances on the first bar of each calendar week, monthly on the first of each
    month."""
    px = _frame({"A": np.linspace(100, 140, 40)}, start="2024-01-22")  # Monday 22 Jan to 1 Mar
    out = {}
    for freq in ("daily", "weekly", "monthly"):
        dates = []
        run_backtest(
            px,
            lambda c, dates=dates: dates.append(c.date) or {"A": 1.0},
            BacktestConfig(rebalance_freq=freq),
        )
        out[freq] = dates
    assert len(out["daily"]) == 40
    expected_weekly = [d for d in px.index if d.weekday() == 0]
    assert out["weekly"] == expected_weekly
    expected_monthly = [px.index[0]] + [d for d in px.index if d.day == 1]
    assert out["monthly"] == expected_monthly


@checks("quantlite.backtesting.engine.BacktestConfig")
def test_weekly_rebalance_on_weekly_bars_rebalances_every_bar():
    """Each weekly bar starts a new week, so a weekly rebalance acts on every bar."""
    idx = pd.date_range("2024-01-05", periods=6, freq="W-FRI")
    px = pd.DataFrame({"A": np.arange(1, 7) * 10.0}, index=idx)
    calls = []
    run_backtest(
        px, lambda c: calls.append(c.date) or {"A": 1.0}, BacktestConfig(rebalance_freq="weekly")
    )
    assert len(calls) == 6


@checks("quantlite.backtesting.engine.BacktestConfig")
def test_backtest_config_defaults_and_input_validation():
    """Defaults as documented; an empty or non-DataFrame input raises; the short-run edge case."""
    c = BacktestConfig()
    assert c.initial_capital == 100_000.0 and c.fee_per_trade_pct == 0.001
    assert c.rebalance_freq == "daily" and c.fractional_shares is True
    lim = RiskLimits()
    assert (lim.max_drawdown, lim.max_position_pct, lim.max_leverage, lim.daily_loss_limit) == (
        -0.20, 0.25, 1.0, -0.05,
    )
    with pytest.raises(ValueError):
        run_backtest(pd.DataFrame(), lambda c: {})
    with pytest.raises(ValueError):
        run_backtest(pd.Series([1.0, 2.0]), lambda c: {})  # type: ignore[arg-type]
    short = run_backtest(_frame({"A": [1, 2, 3, 4]}), lambda c: {"A": 1.0}, BacktestConfig())
    assert np.isnan(short.metrics["sharpe_ratio"])  # fewer than 4 returns: NaN, not skipped
    assert short.metrics["max_drawdown"] == pytest.approx(-0.001)  # the entry fee, from capital


# --------------------------------------------------------------------------------------
# backtesting.legacy
# --------------------------------------------------------------------------------------


@checks("quantlite.backtesting.legacy.legacy_run_backtest")
def test_legacy_backtest_hand_computation_with_fee_and_per_share_cost():
    """Whole shares bought with all cash at the close; fee + per-share cost per trade."""
    s = pd.Series([10.0, 10.5, 11.0], index=_days(3))
    sig = {0: 1, 1: 0, 2: 0}
    res = legacy_run_backtest(
        s, lambda i, p: sig[i], initial_capital=1000.0, fee=1.0, per_share_cost=0.01
    )
    # buy 100 at 10: cash 1000 - 1000 - (1 + 100*0.01) = -2 ; sell at 10.5: -2 + 1050 - 2 = 1046
    np.testing.assert_allclose(res["portfolio_value"].values, [998.0, 1046.0, 1046.0])
    assert list(res["positions"].values) == [100, 0, 0]
    assert res["final_value"] == pytest.approx(1046.0)
    assert [t[1] for t in res["trades"]] == ["buy", "sell"]
    assert res["trades"][0][4] == pytest.approx(2.0)


@checks("quantlite.backtesting.legacy.legacy_run_backtest")
def test_legacy_backtest_options_short_partial_and_bad_input():
    """allow_short=False clamps -1 to 0; partial capital buys with the fraction; a list is
    rejected."""
    s = pd.Series([10.0, 10.0, 10.0], index=_days(3))
    r1 = legacy_run_backtest(s, lambda i, p: -1, initial_capital=1000.0, allow_short=False)
    assert list(r1["positions"].values) == [0, 0, 0] and r1["trades"] == []
    r2 = legacy_run_backtest(s, lambda i, p: -1, initial_capital=1000.0)
    assert r2["positions"].iloc[0] == -100
    r3 = legacy_run_backtest(
        s,
        lambda i, p: 1,
        initial_capital=1000.0,
        partial_capital=True,
        capital_fraction=0.5,
    )
    assert r3["positions"].iloc[0] == 50
    with pytest.raises(ValueError):
        legacy_run_backtest([1.0, 2.0], lambda i, p: 1)  # type: ignore[arg-type]


@checks("quantlite.backtesting.legacy.legacy_run_backtest")
def test_legacy_backtest_holds_a_position_while_the_signal_stays_on():
    """A signal of +1 on every bar means 'be long': one purchase, then hold."""
    s = pd.Series([10.0, 10.5, 11.0, 11.5, 12.0], index=_days(5))
    res = legacy_run_backtest(s, lambda i, p: 1, initial_capital=1000.0)
    assert list(res["positions"].values) == [100] * 5
    assert len(res["trades"]) == 1


@checks("quantlite.backtesting.legacy.legacy_run_backtest")
def test_legacy_signal_function_is_given_the_whole_series():
    """BEHAVIOUR: signal_function(i, price_data) receives all prices, future ones included."""
    s = pd.Series([10.0, 11.0, 12.0, 13.0], index=_days(4))
    lengths = []
    legacy_run_backtest(s, lambda i, p: lengths.append(len(p)) or 0)
    assert lengths == [4, 4, 4, 4]


# --------------------------------------------------------------------------------------
# backtesting.signals
# --------------------------------------------------------------------------------------


@checks("quantlite.backtesting.signals.momentum_signal")
def test_momentum_signal_series_and_cross_sectional_zscore():
    """Momentum = p_t / p_(t-L) - 1; across several assets it is standardised each date (ddof=1)."""
    p = pd.Series([100.0, 102, 101, 105, 110, 108], index=_days(6))
    m = momentum_signal(p, lookback=3)
    assert m.iloc[:3].isna().all()
    np.testing.assert_allclose(m.iloc[3:].values, [105 / 100 - 1, 110 / 102 - 1, 108 / 101 - 1])
    df = pd.DataFrame(
        {"A": [100, 101, 103, 106.0], "B": [50, 50, 49, 52.0], "C": [20, 21, 20, 22.0]},
        index=_days(4),
    )
    z = momentum_signal(df, lookback=2)
    raw = np.array(
        [[103 / 100 - 1, 49 / 50 - 1, 20 / 20 - 1], [106 / 101 - 1, 52 / 50 - 1, 22 / 21 - 1]]
    )
    expected = (raw - raw.mean(axis=1, keepdims=True)) / raw.std(axis=1, ddof=1, keepdims=True)
    np.testing.assert_allclose(z.iloc[2:].values, expected, rtol=1e-12)
    assert z.iloc[:2].isna().all().all()
    one = momentum_signal(df[["A"]], lookback=2)  # a single column is left raw
    np.testing.assert_allclose(one["A"].iloc[2:].values, [103 / 100 - 1, 106 / 101 - 1])
    flat = momentum_signal(pd.DataFrame({"A": [1.0, 1, 1], "B": [2.0, 2, 2]}, index=_days(3)), 1)
    assert flat.iloc[1:].isna().all().all()  # zero cross-sectional spread: undefined, not zero


@checks("quantlite.backtesting.signals.mean_reversion_signal")
def test_mean_reversion_signal_zscore_thresholds():
    """+1 when (p - rolling mean)/rolling std (ddof=1) < -k, -1 when > +k, else 0."""
    p = pd.Series([10.0] * 7 + [7.0] + [10.0] * 4 + [13.0], index=_days(13))
    sig = mean_reversion_signal(p, lookback=6, z_threshold=1.5)
    exp = []
    for t in range(len(p)):
        if t < 5:
            exp.append(0.0)
            continue
        w = p.values[t - 5 : t + 1]
        sd = w.std(ddof=1)
        z = (p.values[t] - w.mean()) / sd if sd > 0 else np.nan
        exp.append(1.0 if z < -1.5 else (-1.0 if z > 1.5 else 0.0))
    np.testing.assert_allclose(sig.values, exp)
    assert sig.iloc[7] == 1.0 and sig.iloc[12] == -1.0
    const = mean_reversion_signal(pd.Series(np.full(6, 5.0), index=_days(6)), 3)
    assert (const == 0.0).all()  # zero spread gives no signal
    two = pd.DataFrame({"A": p.values, "B": p.values[::-1]}, index=p.index)
    dfsig = mean_reversion_signal(two, 4)
    assert dfsig.shape == (13, 2) and set(np.unique(dfsig.values)) <= {-1.0, 0.0, 1.0}


@checks("quantlite.backtesting.signals.volatility_targeting")
def test_volatility_targeting_scalar_and_cap():
    """scalar = target_vol / (rolling std (ddof=1) x sqrt(freq)), capped at 3 (the cap is only in a
    code
    comment, not in the docstring)."""
    rng = np.random.default_rng(5)
    r = pd.Series(rng.normal(0, 0.01, 40), index=_days(40))
    sc = volatility_targeting(r, target_vol=0.10, lookback=10, freq=252)
    for t in (9, 20, 39):
        vol = r.values[t - 9 : t + 1].std(ddof=1) * math.sqrt(252)
        assert sc.iloc[t] == pytest.approx(min(0.10 / vol, 3.0), rel=1e-12)
    assert sc.iloc[:9].isna().all()
    sc52 = volatility_targeting(r, 0.10, 10, freq=52)
    vol = r.values[20 - 9 : 21].std(ddof=1) * math.sqrt(52)
    assert sc52.iloc[20] == pytest.approx(min(0.10 / vol, 3.0), rel=1e-12)
    calm = pd.Series(np.array([0.0001, 0.0002] * 10), index=_days(20))
    assert volatility_targeting(calm, 0.10, 5).iloc[-1] == pytest.approx(3.0)
    zero = volatility_targeting(pd.Series(np.zeros(8), index=_days(8)), 0.1, 3)
    assert zero.iloc[3:].isna().all()


@checks("quantlite.backtesting.signals.trend_following")
def test_trend_following_is_plus_one_above_minus_one_below_nan_before():
    """+1 where the fast MA is above the slow MA, -1 otherwise (including equal), NaN until the
    slow MA exists."""
    p = pd.Series([1.0, 2, 3, 4, 3, 2, 1, 2, 3], index=_days(9))
    s = trend_following(p, fast_window=2, slow_window=4)
    assert s.iloc[:3].isna().all()
    for t in range(3, 9):
        fast = p.values[t - 1 : t + 1].mean()
        slow = p.values[t - 3 : t + 1].mean()
        assert s.iloc[t] == (1.0 if fast > slow else -1.0)
    both = trend_following(pd.DataFrame({"A": p.values, "B": p.values[::-1]}, index=p.index), 2, 4)
    assert both.shape == (9, 2) and both.iloc[3:].notna().all().all()


@checks("quantlite.backtesting.signals.regime_filter")
def test_regime_filter_zeroes_disallowed_regimes_by_position():
    """Original value in allowed regimes, 0.0 elsewhere; regimes are matched by position."""
    sig = pd.Series([1.0, -1.0, 1.0, 1.0], index=_days(4))
    out = regime_filter(sig, np.array([0, 1, 2, 1]), {1})
    np.testing.assert_allclose(out.values, [0.0, -1.0, 0.0, 1.0])
    np.testing.assert_allclose(sig.values, [1.0, -1.0, 1.0, 1.0])  # input not modified
    df = pd.DataFrame({"A": [1.0, 2, 3], "B": [4.0, 5, 6]}, index=_days(3))
    out2 = regime_filter(df, [0, 1, 1], [1])
    np.testing.assert_allclose(out2.values, [[0, 0], [2, 5], [3, 6]])
    with pytest.raises(IndexError):
        regime_filter(sig, [1, 0], [1])  # length mismatch is an error, not a silent trim


@checks(
    "quantlite.backtesting.signals.momentum_signal",
    "quantlite.backtesting.signals.mean_reversion_signal",
    "quantlite.backtesting.signals.volatility_targeting",
    "quantlite.backtesting.signals.trend_following",
)
def test_signals_use_only_data_up_to_t():
    """Changing values after t0 must not change any signal value up to t0."""
    rng = np.random.default_rng(11)
    base = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0, 0.02, (80, 3)), axis=0),
        index=_days(80),
        columns=list("ABC"),
    )
    alt = base.copy()
    t0 = 50
    alt.iloc[t0 + 1 :] = alt.iloc[t0 + 1 :].values * rng.uniform(0.3, 3.0, (29, 3))
    rets_a, rets_b = base.pct_change(), alt.pct_change()
    pairs = [
        (momentum_signal(base, 10), momentum_signal(alt, 10)),
        (mean_reversion_signal(base, 10, 1.0), mean_reversion_signal(alt, 10, 1.0)),
        (trend_following(base, 5, 20), trend_following(alt, 5, 20)),
        (volatility_targeting(rets_a, 0.1, 10), volatility_targeting(rets_b, 0.1, 10)),
    ]
    for a, b in pairs:
        pd.testing.assert_frame_equal(a.iloc[: t0 + 1], b.iloc[: t0 + 1])
    assert not pairs[0][0].iloc[-1].equals(pairs[0][1].iloc[-1])


# --------------------------------------------------------------------------------------
# backtesting.analysis
# --------------------------------------------------------------------------------------


@checks("quantlite.backtesting.analysis.performance_summary")
def test_performance_summary_rows_are_the_result_metrics():
    """One column 'Value', each row the matching entry of result.metrics."""
    px = pd.DataFrame({"A": _random_prices(120, seed=4)}, index=_days(120))
    res = run_backtest(px, lambda c: {"A": 1.0}, BacktestConfig(initial_capital=500.0))
    tbl = performance_summary(res)
    assert list(tbl.columns) == ["Value"]
    m = res.metrics
    pairs = {
        "Initial Capital": "initial_capital", "Final Value": "final_value",
        "Total Return": "total_return", "Annualised Return": "annualised_return",
        "Annualised Volatility": "annualised_volatility", "Sharpe Ratio": "sharpe_ratio",
        "Sortino Ratio": "sortino_ratio", "Calmar Ratio": "calmar_ratio",
        "Max Drawdown": "max_drawdown", "Max DD Duration": "max_drawdown_duration",
        "VaR (95%)": "var_95", "CVaR (95%)": "cvar_95", "Omega Ratio": "omega_ratio",
        "Tail Ratio": "tail_ratio", "Skewness": "skewness", "Kurtosis": "kurtosis",
        "Total Trades": "n_trades",
    }
    for row, key in pairs.items():
        assert tbl.loc[row, "Value"] == pytest.approx(m[key], nan_ok=True)
    assert tbl.loc["Initial Capital", "Value"] == 500.0


@checks("quantlite.backtesting.analysis.performance_summary")
def test_performance_summary_does_not_report_missing_metrics_as_zero():
    """A metric that could not be computed should be NaN, not a number that reads as 'no
    drawdown'."""
    px = _frame({"A": [100, 110, 99, 108.9]})
    cfg = BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0)
    res = run_backtest(px, lambda c: {"A": 1.0}, cfg)
    assert res.drawdown_series.min() == pytest.approx(-0.1)
    tbl = performance_summary(res)
    assert tbl.loc["Max Drawdown", "Value"] != 0.0


@checks("quantlite.backtesting.analysis.monthly_returns_table")
def test_monthly_returns_table_matches_month_end_ratios():
    """Month return = last value of the month over last value of the previous month, minus 1."""
    idx = pd.date_range("2024-01-01", periods=91, freq="D")  # to 31 March
    pv = pd.Series(100 + np.arange(91) * 0.7 + np.sin(np.arange(91)), index=idx)
    tbl = monthly_returns_table(_hand_result(pv.values, index=idx))
    assert list(tbl.columns) == ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                 "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    assert tbl.index.name == "Year" and list(tbl.index) == [2024]
    jan, feb, mar = pv["2024-01-31"], pv["2024-02-29"], pv["2024-03-31"]
    assert tbl.loc[2024, "Feb"] == pytest.approx(feb / jan - 1, rel=1e-12)
    assert tbl.loc[2024, "Mar"] == pytest.approx(mar / feb - 1, rel=1e-12)
    assert tbl.loc[2024, ["Apr", "May", "Dec"]].isna().all()
    empty = monthly_returns_table(_hand_result([], index=pd.DatetimeIndex([])))
    assert empty.empty


@checks("quantlite.backtesting.analysis.monthly_returns_table")
def test_monthly_returns_table_first_month_uses_the_starting_value():
    """The first month's return runs from the first observation to the month end."""
    idx = pd.date_range("2024-01-01", periods=60, freq="D")
    vals = np.linspace(100.0, 160.0, 60)
    pv = pd.Series(vals, index=idx)
    tbl = monthly_returns_table(_hand_result(vals, index=idx))
    assert tbl.loc[2024, "Jan"] == pytest.approx(pv["2024-01-31"] / 100.0 - 1)


@checks("quantlite.backtesting.analysis.rolling_metrics")
def test_rolling_metrics_match_hand_computation_in_full_windows():
    """Rolling vol = std(ddof=1) x sqrt(freq); Sharpe = mean x freq / vol; drawdown inside the
    window."""
    rng = np.random.default_rng(8)
    pv = 1000 * np.cumprod(1 + rng.normal(0.001, 0.01, 40))
    res = _hand_result(pv)
    w = 6
    out = rolling_metrics(res, window=w, freq=252)
    assert list(out.columns) == ["rolling_sharpe", "rolling_vol", "rolling_drawdown"]
    r = np.concatenate([[0.0], pv[1:] / pv[:-1] - 1])
    for t in (10, 25, 39):
        win = r[t - w + 1 : t + 1]
        vol = win.std(ddof=1) * math.sqrt(252)
        assert out["rolling_vol"].iloc[t] == pytest.approx(vol, rel=1e-12)
        assert out["rolling_sharpe"].iloc[t] == pytest.approx(win.mean() * 252 / vol, rel=1e-12)
        seg = pv[t - w : t + 1]
        assert out["rolling_drawdown"].iloc[t] == pytest.approx(seg[-1] / seg.max() - 1, rel=1e-12)
    out52 = rolling_metrics(res, window=w, freq=52)
    scaled = out["rolling_vol"].iloc[25] * math.sqrt(52 / 252)
    assert out52["rolling_vol"].iloc[25] == pytest.approx(scaled)


@checks("quantlite.backtesting.analysis.rolling_metrics")
def test_rolling_metrics_are_undefined_until_a_full_window_of_real_returns():
    """No return exists for the first observation, so no window may use one."""
    pv = 1000 * np.cumprod(1 + np.random.default_rng(2).normal(0, 0.01, 30))
    out = rolling_metrics(_hand_result(pv), window=5)
    assert np.isnan(out["rolling_vol"].iloc[4])
    assert np.isnan(out["rolling_drawdown"].iloc[3])


@checks(
    "quantlite.backtesting.analysis.trade_analysis",
    "quantlite.backtesting.analysis.TradeAnalysis.summary",
)
def test_trade_analysis_positions_wins_losses_and_turnover_without_costs():
    """Position profit = what the weight earned until the next trade in that asset; turnover = sum
    |dw|."""
    px = _frame({"A": [100, 110, 121, 121], "B": [50, 50, 50, 45]})
    cfg = BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0.0)

    def alloc(ctx):
        return {"A": 1.0, "B": 0.0} if ctx.date < px.index[2] else {"A": 0.0, "B": 1.0}

    res = run_backtest(px, alloc, cfg)
    ta = trade_analysis(res, px)
    assert isinstance(ta, TradeAnalysis)
    win, loss = 1000 * 1.1 * 1.1 - 1000, 1210 * (45 / 50 - 1)
    assert ta["n_trades"] == 3 and ta["n_positions"] == 2
    assert ta["turnover"] == pytest.approx(3.0)
    assert ta["win_rate"] == pytest.approx(0.5)
    assert ta["avg_win"] == pytest.approx(win) and ta["avg_loss"] == pytest.approx(loss)
    assert ta["profit_factor"] == pytest.approx(win / -loss)
    assert ta["total_cost"] == 0.0 and ta["pnl_measured"] is True
    text = ta.summary()
    assert "3 trades" in text and "50%" in text
    assert f"{win:,.2f}" in text and f"{-loss:,.2f}" in text
    with pytest.raises(ValueError):
        trade_analysis(res, px.iloc[:-1])
    with pytest.raises(ValueError):
        trade_analysis(res, px[["A"]])


@checks("quantlite.backtesting.analysis.trade_analysis")
def test_trade_analysis_without_trades_and_without_prices():
    """No trades: zeros and a plain sentence. No prices: costs and turnover, old win-rate with a
    warning."""
    px = _frame({"A": [100, 101, 102]})
    empty = run_backtest(px, lambda c: {"A": 0.0}, BacktestConfig())
    ta0 = trade_analysis(empty, px)
    assert ta0["n_trades"] == 0 and ta0.summary() == "No trades were made."
    res = run_backtest(
        _frame({"A": [100, 101, 102, 103]}),
        lambda c: {"A": 1.0 if c.date < _days(4)[2] else 0.0},
        BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0.01),
    )
    with pytest.warns(FutureWarning):
        ta = trade_analysis(res)
    assert ta["pnl_measured"] is False and ta["n_trades"] == 2
    assert ta["turnover"] == pytest.approx(2.0)
    assert ta["total_cost"] == pytest.approx(sum(t["cost"] for t in res.trades))
    assert ta["avg_trade_cost"] == pytest.approx(ta["total_cost"] / 2)
    assert "pass prices" in ta.summary()


@checks("quantlite.backtesting.analysis.trade_analysis")
def test_trade_analysis_position_profit_is_net_of_entry_and_exit_costs():
    """A round trip that ends with less money than it started with is a losing position."""
    px = _frame({"A": [100, 101.5, 101.5, 101.5]})
    res = run_backtest(
        px,
        lambda c: {"A": 1.0 if c.date < px.index[2] else 0.0},
        BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0.01),
    )
    start = 1000.0
    end = res.portfolio_value.iloc[-1]
    assert end < start  # the round trip lost money
    ta = trade_analysis(res, px)
    assert ta["win_rate"] == 0.0
    assert ta["avg_loss"] == pytest.approx(end - start, rel=1e-6)


@checks("quantlite.backtesting.analysis.regime_attribution")
def test_regime_attribution_by_regime_matches_hand_computation():
    """Per regime: compounded return, mean and std (ddof=1) of the period returns, count and time
    share."""
    pv = np.array([100.0, 102, 101, 104, 103, 107, 106, 110])
    labels = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    out = regime_attribution(_hand_result(pv, regimes=labels))
    r = pv[1:] / pv[:-1] - 1  # seven returns; the return of period t belongs to label t
    lab = labels[1:]
    for g in (0, 1):
        x = r[lab == g]
        assert out.loc[g, "total_return"] == pytest.approx(np.prod(1 + x) - 1, rel=1e-12)
        assert out.loc[g, "mean_return"] == pytest.approx(x.mean(), rel=1e-12)
        assert out.loc[g, "volatility"] == pytest.approx(x.std(ddof=1), rel=1e-12)
        assert out.loc[g, "n_periods"] == len(x)
        assert out.loc[g, "pct_time"] == pytest.approx(len(x) / 7)
    assert out["pct_time"].sum() == pytest.approx(1.0)
    assert regime_attribution(_hand_result(pv)).empty


# --------------------------------------------------------------------------------------
# forensics
# --------------------------------------------------------------------------------------


@checks("quantlite.forensics.probabilistic_sharpe_ratio")
def test_psr_matches_bailey_lopez_de_prado_formula():
    """PSR = Phi((SR - SR*) sqrt(n - 1) / sqrt(1 - g3 SR + (g4 - 1)/4 SR^2)); Bailey and Lopez de
    Prado (2012), with the Mertens (2002) standard error."""
    sr, bench, n, g3, g4 = 0.1, 0.05, 250, -0.5, 5.0
    z = (sr - bench) * math.sqrt(n - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    got = probabilistic_sharpe_ratio(sr, bench, n, g3, g4)
    assert got == pytest.approx(stats.norm.cdf(z), rel=1e-12)
    assert probabilistic_sharpe_ratio(0.07, 0.07, 100) == pytest.approx(0.5)
    assert probabilistic_sharpe_ratio(0.2, 0.0, 500) > 0.9999
    assert probabilistic_sharpe_ratio(0.1, 0.1 - 1e-9, 250) == pytest.approx(0.5, abs=1e-6)
    # annualised inputs with periods_per_year are converted by sqrt(periods)
    a = probabilistic_sharpe_ratio(1.5, 0.5, 756, periods_per_year=252)
    b = probabilistic_sharpe_ratio(1.5 / math.sqrt(252), 0.5 / math.sqrt(252), 756)
    assert a == pytest.approx(b, rel=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert 0.0 <= probabilistic_sharpe_ratio(-0.3, 0.0, 300) < 0.001


@checks("quantlite.forensics.expected_max_sharpe")
def test_expected_max_sharpe_closed_form_and_exact_maximum():
    """E[max SR] = sqrt(V) ((1-g) Z^-1(1-1/N) + g Z^-1(1-1/(N e))) (Bailey and Lopez de Prado
    2014)."""
    for n_trials in (2, 10, 100, 1000):
        got = expected_max_sharpe(n_trials, 500, sharpe_variance=0.04)
        assert got == pytest.approx(0.2 * _emax_z(n_trials), rel=1e-12)
    # default variance under the null, 1/(n-1)
    assert expected_max_sharpe(50, 400) == pytest.approx(_emax_z(50) / math.sqrt(399), rel=1e-12)
    assert expected_max_sharpe(1, 400) == 0.0
    # annualised variance and result when periods_per_year is given
    ann = expected_max_sharpe(100, 1250, sharpe_variance=0.5, periods_per_year=250)
    assert ann == pytest.approx(math.sqrt(0.5) * _emax_z(100), rel=1e-12)
    # the approximation against the exact expectation of the maximum of N standard normals,
    # by numerical integration: the paper's formula is within about 2% for N >= 10
    for n_trials in (10, 100):
        x = np.linspace(-8, 8, 160_001)
        pdf = n_trials * stats.norm.pdf(x) * stats.norm.cdf(x) ** (n_trials - 1)
        exact = np.trapezoid(x * pdf, x) if hasattr(np, "trapezoid") else np.trapz(x * pdf, x)
        assert _emax_z(n_trials) == pytest.approx(exact, rel=0.025)
        got = expected_max_sharpe(n_trials, 2, sharpe_variance=1.0)
        assert got == pytest.approx(exact, rel=0.025)
    with pytest.raises(ValueError):
        expected_max_sharpe(0, 100)
    with pytest.raises(ValueError):
        expected_max_sharpe(5, 1)
    # skewness and kurtosis do not enter under the null
    assert expected_max_sharpe(5, 100, 0.0, 3.0) == expected_max_sharpe(5, 100, 2.0, 9.0)


@checks("quantlite.forensics.deflated_sharpe_ratio")
def test_deflated_sharpe_ratio_paper_example_and_hand_formula():
    """DSR = PSR against E[max SR]. Bailey and Lopez de Prado (2014): SR 2.5 annualised, 100 trials,
    1250 daily returns, skew -3, kurtosis 10, V = 0.5 gives about 0.90 (0.9004 as the docstring
    cites)."""
    got = deflated_sharpe_ratio(
        2.5, 100, 1250, -3.0, 10.0, sharpe_variance=0.5, periods_per_year=250
    )
    sr = 2.5 / math.sqrt(250)
    sr0 = math.sqrt(0.5 / 250) * _emax_z(100)
    z = (sr - sr0) * math.sqrt(1249) / math.sqrt(1 + 3 * sr + 9 / 4 * sr**2)
    assert sr0 == pytest.approx(0.1132, abs=5e-5)
    assert got == pytest.approx(stats.norm.cdf(z), rel=1e-12)
    assert got == pytest.approx(0.9004, abs=5e-4)
    # one trial: nothing to deflate, DSR is the PSR against 0
    one = deflated_sharpe_ratio(0.1, 1, 300)
    assert one == pytest.approx(_psr(0.1, 0.0, 300), rel=1e-12)
    # default variance under the null
    d = deflated_sharpe_ratio(0.2, 50, 400, 0.0, 3.0)
    assert d == pytest.approx(_psr(0.2, _emax_z(50) / math.sqrt(399), 400), rel=1e-12)
    assert deflated_sharpe_ratio(0.2, 500, 400) < deflated_sharpe_ratio(0.2, 5, 400)
    with pytest.raises(ValueError):
        deflated_sharpe_ratio(0.1, 0, 100)
    with pytest.raises(ValueError):
        deflated_sharpe_ratio(0.1, 5, 1)


@checks("quantlite.forensics.min_track_record_length")
def test_min_track_record_length_eq13_docstring_years_and_psr_identity():
    """MinTRL = 1 + (1 - g3 SR + (g4-1)/4 SR^2)(Z_c/(SR - SR*))^2 (Bailey and Lopez de Prado 2012,
    eq. 13); at that length the PSR equals the confidence level exactly."""
    sr, bench, g3, g4, conf = 0.12, 0.03, -0.4, 5.0, 0.95
    expected = 1 + (1 - g3 * sr + (g4 - 1) / 4 * sr**2) * (stats.norm.ppf(conf) / (sr - bench)) ** 2
    got = min_track_record_length(sr, bench, conf, g3, g4)
    assert got == pytest.approx(expected, rel=1e-12)
    assert _psr(sr, bench, got, g3, g4) == pytest.approx(conf, abs=1e-9)
    for ppy, years in ((252, 2.73), (52, 2.83), (12, 3.24)):
        obs = min_track_record_length(2.0, 1.0, 0.95, periods_per_year=ppy)
        assert obs / ppy == pytest.approx(years, abs=0.005)
    with pytest.raises(ValueError):
        min_track_record_length(0.1, 0.1)
    with pytest.raises(ValueError):
        min_track_record_length(0.2, 0.1, confidence=1.0)


@checks("quantlite.forensics.haircut_sharpe_ratio")
def test_haircut_sharpe_bonferroni_holm_bhy_with_trial_count():
    """Harvey and Liu (2015) as stated in the docstring: p-value from the Sharpe (Mertens error),
    adjusted for M trials (Bonferroni M p; Holm equal to it for the best of M; BHY M c(M) p),
    turned back
    into the Sharpe with that p-value. Normal returns solve in closed form."""
    sr, n, m = 0.1, 500, 10
    p = _two_sided_p(sr, n)
    c_m = sum(1 / k for k in range(1, m + 1))
    for method, adj in (("bonferroni", m * p), ("holm", m * p), ("bhy", m * c_m * p)):
        expected = _sharpe_for_p_normal(min(1.0, adj), n)
        got = haircut_sharpe_ratio(sr, n, method=method, n_trials=m)
        assert got == pytest.approx(expected, rel=1e-9)
        assert 0 <= got < sr
    # sign is kept, a swamped Sharpe goes to zero, and one trial is just the Sharpe itself
    assert haircut_sharpe_ratio(-sr, n, method="bonferroni", n_trials=m) == pytest.approx(
        -_sharpe_for_p_normal(min(1, m * p), n), rel=1e-9
    )
    assert haircut_sharpe_ratio(0.02, 100, method="bonferroni", n_trials=50) == 0.0
    assert haircut_sharpe_ratio(sr, n, method="holm", n_trials=1) == pytest.approx(sr, rel=1e-9)
    ann = haircut_sharpe_ratio(
        sr * math.sqrt(252), n, method="bhy", n_trials=m, periods_per_year=252
    )
    assert ann == pytest.approx(
        _sharpe_for_p_normal(min(1, m * c_m * p), n) * math.sqrt(252), rel=1e-9
    )
    with pytest.raises(ValueError):
        haircut_sharpe_ratio(0.1, 100, method="nope", n_trials=3)


@checks("quantlite.forensics.haircut_sharpe_ratio")
def test_haircut_sharpe_with_every_trials_sharpe_uses_holm_and_bhy_steps():
    """With all trials' Sharpe ratios, Holm and BHY adjust the observed p-value among all the
    p-values."""
    n = 500
    trials = np.array([0.15, 0.11, 0.09, 0.04, 0.0])
    obs = 0.09
    p = np.array([_two_sided_p(s, n) for s in trials])
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    holm = np.maximum.accumulate(np.minimum(1, (m - np.arange(m)) * ranked))
    c_m = sum(1 / k for k in range(1, m + 1))
    bhy = np.minimum.accumulate(np.minimum(1, m * c_m * ranked / np.arange(1, m + 1))[::-1])[::-1]
    pos = int(np.flatnonzero(order == 2)[0])  # the observed strategy, third best
    for method, adj in (("bonferroni", min(1, m * p[2])), ("holm", holm[pos]), ("bhy", bhy[pos])):
        got = haircut_sharpe_ratio(obs, n, method=method, trial_sharpes=trials)
        assert got == pytest.approx(_sharpe_for_p_normal(adj, n), rel=1e-9)
    with pytest.raises(ValueError):
        haircut_sharpe_ratio(obs, n, method="holm", n_trials=3, trial_sharpes=trials)
    with pytest.warns(UserWarning):
        haircut_sharpe_ratio(0.2, n, method="holm", trial_sharpes=trials)  # not in the list: added


@checks("quantlite.forensics.haircut_sharpe_ratio")
def test_haircut_sharpe_without_trial_count_is_the_old_fixed_factor():
    """BEHAVIOUR: with no n_trials or trial_sharpes the fixed 0.50 / 0.65 / 0.80 factors are applied
    (documented, with a FutureWarning), whatever the number of strategies tried."""
    for method, factor in (("bonferroni", 0.5), ("holm", 0.65), ("bhy", 0.8)):
        with pytest.warns(FutureWarning):
            got = haircut_sharpe_ratio(1.0, 250, method=method)
        assert got == pytest.approx(factor)


@checks("quantlite.forensics.signal_decay", "quantlite.forensics.SignalDecayResult.summary")
def test_signal_decay_curve_is_correlation_of_signal_with_later_returns():
    """Correlation of signal[t] with return[t + lag] at each lag; half-life is the first lag at
    which
    it is at most half the first-lag value."""
    rng = np.random.default_rng(21)
    n = 30_000
    s = rng.normal(size=n)
    b = np.array([0.6, 0.4, 0.25, 0.1])  # return[t] = sum_k b_k signal[t-k-1] + noise
    r = rng.normal(0, 1.0, n)
    for k, bk in enumerate(b, start=1):
        r[k:] += bk * s[: n - k]
    out = signal_decay(r, s, lags=[1, 2, 3, 4, 5])
    assert isinstance(out, SignalDecayResult) and out["n_obs"] == n
    for lag, c in out["decay_curve"]:
        assert c == pytest.approx(np.corrcoef(s[: n - lag], r[lag:])[0, 1], rel=1e-12)
    corrs = dict(out["decay_curve"])
    sd_r = math.sqrt(1 + (b**2).sum())
    for k, bk in enumerate(b, start=1):
        assert corrs[k] == pytest.approx(bk / sd_r, abs=0.012)  # about 4 standard errors, 1/sqrt(n)
    assert abs(corrs[5]) < 0.012
    assert out["half_life"] == 3.0  # first lag with corr <= half of lag 1 (0.25/0.6 < 0.5)
    for (lag, c), (lag2, r2) in zip(out["decay_curve"], out["r_squared_curve"], strict=True):
        assert lag == lag2 and r2 == pytest.approx(c * c)
    text = out.summary()
    assert f"{corrs[1]:+.3f}" in text and "lag 1" in text and "lag-1 value by about lag 3" in text


@checks("quantlite.forensics.signal_decay", "quantlite.forensics.SignalDecayResult.summary")
def test_signal_decay_edges_and_summary_branches():
    """Length mismatch raises; lags at or beyond n are dropped; a constant signal has correlation 0;
    a noise signal is described as too weak."""
    with pytest.raises(ValueError):
        signal_decay([0.1, 0.2, 0.3], [1.0, 2.0])
    short = signal_decay(np.arange(6.0), np.arange(6.0), lags=[1, 10])
    assert [lag for lag, _ in short["decay_curve"]] == [1]
    const = signal_decay(np.random.default_rng(0).normal(size=50), np.ones(50), lags=[1, 2])
    # an undefined correlation is reported as 0.0
    assert [c for _, c in const["decay_curve"]] == [0.0, 0.0]
    assert const["half_life"] is None
    assert "too weak" in const.summary()
    assert "Too few" in signal_decay([], [], lags=[1]).summary()


# --------------------------------------------------------------------------------------
# overfit
# --------------------------------------------------------------------------------------


@checks("quantlite.overfit.multiple_testing_correction")
def test_multiple_testing_correction_five_p_values_by_hand():
    """Bonferroni m p; Holm step-down max_j<=i (m - j + 1) p_(j); BHY step-up min_j>=i m c(m)
    p_(j)/j."""
    p = [0.01, 0.04, 0.03, 0.005, 0.2]
    bonf = multiple_testing_correction(p, "bonferroni")
    np.testing.assert_allclose(bonf, [0.05, 0.2, 0.15, 0.025, 1.0], rtol=1e-12)
    # sorted: .005 .01 .03 .04 .2 -> Holm .025 .04 .09 .08->.09 .2
    holm = multiple_testing_correction(p, "holm")
    np.testing.assert_allclose(holm, [0.04, 0.09, 0.09, 0.025, 0.2], rtol=1e-12)
    c5 = 1 + 1 / 2 + 1 / 3 + 1 / 4 + 1 / 5
    # sorted raw p times 5 c5 over its rank, then a running minimum from the end
    steps = [q * 5 * c5 / k for k, q in enumerate([0.005, 0.01, 0.03, 0.04, 0.2], start=1)]
    adj = [min(steps[j:]) for j in range(5)]
    expected = [adj[1], adj[3], adj[2], adj[0], adj[4]]  # back to the input order
    np.testing.assert_allclose(multiple_testing_correction(p, "bhy"), expected, rtol=1e-12)
    np.testing.assert_allclose(multiple_testing_correction([0.4, 0.9], "bonferroni"), [0.8, 1.0])
    assert multiple_testing_correction([], "holm").size == 0
    assert multiple_testing_correction([0.03], "bhy")[0] == pytest.approx(0.03)
    with pytest.raises(ValueError):
        multiple_testing_correction(p, "sidak")


@checks(
    "quantlite.overfit.probability_of_backtest_overfitting",
    "quantlite.overfit.PBOResult.summary",
)
def test_pbo_by_cscv_matches_definition_on_a_small_case():
    """PBO = share of CSCV splits where the in-sample best has relative OOS rank omega <= 0.5, with
    omega = rank / (N + 1) (Bailey, Borwein, Lopez de Prado and Zhu 2017)."""
    rng = np.random.default_rng(31)
    m = rng.normal(0.0, 0.01, (4, 48))
    res = probability_of_backtest_overfitting(m, n_splits=6)
    assert isinstance(res, PBOResult)
    pbo, logits = _ref_pbo(m, 6)
    assert res["n_combinations"] == 20 and res["n_trials"] == 4
    assert res["pbo"] == pytest.approx(pbo, abs=1e-12)
    np.testing.assert_allclose(res["logits"], logits, rtol=1e-9, atol=1e-12)
    assert len(res["rank_correlations"]) == 20


@checks("quantlite.overfit.probability_of_backtest_overfitting")
def test_pbo_zero_when_best_in_sample_is_best_out_of_sample_and_one_when_reversed():
    """Known answers by construction. Same noise plus an increasing drift: the winner always wins,
    PBO 0.
    A strategy and its exact negative (zero total): the in-sample winner is the out-of-sample
    loser, PBO 1."""
    rng = np.random.default_rng(4)
    noise = rng.normal(0, 0.01, 80)
    ladder = np.vstack([noise + mu for mu in (0.0, 0.002, 0.004, 0.006, 0.008)])
    assert probability_of_backtest_overfitting(ladder, n_splits=8)["pbo"] == 0.0
    x = rng.normal(0, 0.01, 80)
    x -= x.mean()
    both = probability_of_backtest_overfitting(np.vstack([x, -x]), n_splits=8)
    assert both["pbo"] == 1.0
    assert both["n_combinations"] == 70


@checks("quantlite.overfit.probability_of_backtest_overfitting")
def test_pbo_is_about_one_half_when_all_strategies_are_noise():
    """With no skill any rank is equally likely, so P(omega <= 0.5) = 0.5 for an even number of
    trials."""
    vals = [
        probability_of_backtest_overfitting(
            np.random.default_rng(s).normal(0, 0.01, (10, 160)), 8
        )["pbo"]
        for s in range(40)
    ]
    # each value has standard deviation near 0.17; the mean of 40 has standard error near 0.03
    assert np.mean(vals) == pytest.approx(0.5, abs=0.10)


@checks("quantlite.overfit.probability_of_backtest_overfitting")
def test_pbo_input_validation():
    """Odd splits, one trial, ragged trials, NaN and too few observations are errors."""
    ok = np.random.default_rng(0).normal(size=(3, 40))
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(ok, n_splits=5)
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(ok[:1], n_splits=4)
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting([np.zeros(40), np.zeros(39)], n_splits=4)
    bad = ok.copy()
    bad[0, 3] = np.nan
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(bad, n_splits=4)
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(ok[:, :6], n_splits=10)


@checks("quantlite.overfit.PBOResult.summary")
def test_pbo_summary_quotes_the_underlying_numbers():
    """The sentence states pbo, the number of splits and trials, and the median OOS percentile."""
    m = np.random.default_rng(31).normal(0.0, 0.01, (4, 48))
    res = probability_of_backtest_overfitting(m, n_splits=6)
    pbo, logits = _ref_pbo(m, 6)
    pct = float(np.median(1 / (1 + np.exp(-logits))))
    text = res.summary()
    assert f"{pbo:.0%} of 20 train/test splits" in text and "of 4 out of sample" in text
    assert f"percentile was {pct:.0%}" in text
    base = np.random.default_rng(4).normal(0, 0.01, 80)
    ladder = np.vstack([base + mu for mu in (0, 0.002, 0.004, 0.006)])
    assert "usually holds up" in probability_of_backtest_overfitting(ladder, 8).summary()


@checks("quantlite.overfit.min_backtest_length")
def test_min_backtest_length_equals_min_track_record_against_zero():
    """The observations needed for a Sharpe SR to be above zero at the confidence level:
    1 + (1 - g3 SR + (g4 - 1)/4 SR^2)(Z_c / SR)^2 (Bailey and Lopez de Prado 2012, eq. 13)."""
    for sr, g3, g4 in ((0.1, 0.0, 3.0), (1.0, 0.0, 3.0), (0.2, -0.5, 6.0)):
        expected = 1 + (1 - g3 * sr + (g4 - 1) / 4 * sr**2) * (stats.norm.ppf(0.95) / sr) ** 2
        assert min_backtest_length(sr, 0.95, g3, g4) == pytest.approx(expected, rel=1e-9)


@checks("quantlite.overfit.min_backtest_length")
def test_min_backtest_length_behaviour_and_scaling():
    """BEHAVIOUR: a zero Sharpe raises; the length falls with the square of the Sharpe and rises
    with
    confidence; it is never below 1 (the library's own convention)."""
    with pytest.raises(ValueError):
        min_backtest_length(0.0)
    a, b = min_backtest_length(0.1), min_backtest_length(0.2)
    assert (a - 1) / (b - 1) == pytest.approx(4.0, rel=0.02)  # the leading 1 is not scaled
    assert min_backtest_length(0.1, 0.99) > min_backtest_length(0.1, 0.9)
    assert min_backtest_length(50.0) >= 1.0
    z = stats.norm.ppf(0.95)
    # Normal returns: 1 + (1 + (3 - 1)/4 * SR^2) (z / SR)^2
    assert min_backtest_length(0.1) == pytest.approx(1 + (1 + 0.5 * 0.01) * (z / 0.1) ** 2, rel=1e-12)


@checks("quantlite.overfit.walk_forward_validate", "quantlite.overfit.WalkForwardResult.summary")
def test_walk_forward_no_test_data_in_any_training_window_and_fold_arithmetic():
    """Training data end where test data begin; each fold's return is the sum of test returns x
    weight;
    compounded is the product of 1 + weight x return."""
    n = 23
    ret = np.arange(n, dtype=float)  # value equals position, so overlap is visible
    seen = []

    def strat(train):
        seen.append(train.copy())
        return 0.01 * train.mean()

    res = walk_forward_validate(ret, strat, window=7, step=4, expanding=False)
    assert isinstance(res, WalkForwardResult)
    # folds start at 7, 11, 15, 19; the last test window ends at 23
    assert res["n_folds"] == 4
    for f, tr in zip(res["folds"], seen, strict=True):
        assert f["train_end"] == f["test_start"] and f["test_end"] - f["test_start"] == 4
        assert tr.max() < f["test_start"] <= ret[f["test_start"]]
        np.testing.assert_array_equal(tr, ret[f["train_start"] : f["train_end"]])
        assert len(tr) == 7
        w = 0.01 * tr.mean()
        assert f["weight"] == pytest.approx(w)
        assert f["test_return"] == pytest.approx(w * ret[f["test_start"] : f["test_end"]].sum())
    tests = [f["test_return"] for f in res["folds"]]
    assert res["aggregate_return"] == pytest.approx(sum(tests))
    assert res["mean_fold_return"] == pytest.approx(sum(tests) / 4)
    assert res["positive_folds"] == 4
    growth = 1.0
    for f in res["folds"]:
        growth *= np.prod(1 + f["weight"] * ret[f["test_start"] : f["test_end"]])
    assert res["compounded_return"] == pytest.approx(growth - 1)
    assert f"{res['positive_folds']} of 4 test windows" in res.summary()
    assert f"{res['compounded_return']:+.2%}" in res.summary()


@checks("quantlite.overfit.walk_forward_validate")
def test_walk_forward_expanding_window_and_edges():
    """Expanding windows start at 0; a series shorter than window + step gives zero folds; an array
    of
    weights is collapsed to its mean."""
    ret = np.arange(20, dtype=float)
    res = walk_forward_validate(ret, lambda t: 0.5, window=8, step=4, expanding=True)
    assert [f["train_start"] for f in res["folds"]] == [0, 0, 0]
    assert [f["train_end"] for f in res["folds"]] == [8, 12, 16]
    none = walk_forward_validate(ret[:10], lambda t: 1.0, window=8, step=4)
    assert none["n_folds"] == 0 and none["compounded_return"] == 0.0
    assert "No folds" in none.summary()
    leftover = walk_forward_validate(np.arange(12.0), lambda t: 1.0, window=5, step=2)
    assert leftover["folds"][-1]["test_end"] == 11  # the 12th observation is never used


@checks(
    "quantlite.overfit.TrialTracker.log",
    "quantlite.overfit.TrialTracker.best_trial",
    "quantlite.overfit.TrialTracker.overfitting_probability",
)
def test_trial_tracker_log_best_trial_and_cscv_probability():
    """best_trial is the highest logged Sharpe; with return series the probability is the CSCV
    PBO."""
    rng = np.random.default_rng(12)
    mats = rng.normal(0.0, 0.01, (4, 48))
    with TrialTracker("momentum") as tr:
        assert tr.best_trial is None
        for k in range(4):
            tr.log(params={"k": k}, sharpe=[0.3, 1.1, 0.7, 1.1][k], returns=mats[k])
        assert len(tr.trials) == 4 and tr.trials[0]["params"] == {"k": 0}
        assert tr.best_trial["params"] == {"k": 1}  # ties go to the first logged
        pbo, _ = _ref_pbo(mats, 6)
        assert tr.overfitting_probability(n_splits=6) == pytest.approx(pbo, abs=1e-12)
    odd = TrialTracker()
    odd.log(returns=mats[0, :7])
    odd.log(returns=mats[1, :7])
    # 10 blocks cannot fit in 7 observations, so 6 are used
    assert 0.0 <= odd.overfitting_probability(n_splits=10) <= 1.0


@checks("quantlite.overfit.TrialTracker.overfitting_probability")
def test_trial_tracker_without_returns_gives_a_heuristic_not_a_probability():
    """BEHAVIOUR: with no return series the value is 1 - 1/n (capped at 0.99) and a
    FutureWarning."""
    t = TrialTracker()
    assert t.overfitting_probability() == 0.0
    for k in range(4):
        t.log(sharpe=float(k))
    with pytest.warns(FutureWarning):
        assert t.overfitting_probability() == pytest.approx(0.75)
    assert t.best_trial["sharpe"] == 3.0


# --------------------------------------------------------------------------------------
# resample
# --------------------------------------------------------------------------------------


@checks("quantlite.resample.block_bootstrap")
def test_block_bootstrap_shape_values_and_blocks():
    """Shape (n_samples, n); every value is from the data; each block is a run of consecutive
    observations
    (moving blocks, Kunsch 1989); the last block is cut to fit n."""
    data = np.arange(100.0) * 1.5 + 7.0
    out = block_bootstrap(data, block_size=8, n_samples=50, seed=3)
    assert out.shape == (50, 100)
    assert set(np.unique(out)) <= set(data)
    for row in out:
        for start in range(0, 100, 8):
            chunk = row[start : start + 8]
            np.testing.assert_allclose(np.diff(chunk), 1.5)  # consecutive within a block
    again = block_bootstrap(data, 8, 5, seed=3)
    np.testing.assert_array_equal(block_bootstrap(data, 8, 5, seed=3), again)
    other = [block_bootstrap(data, 8, 5, seed=k) for k in (1, 2)]
    assert not np.array_equal(other[0], other[1])
    with pytest.raises(ValueError):
        block_bootstrap(data[:5], 6)


@checks("quantlite.resample.block_bootstrap")
def test_block_bootstrap_preserves_autocorrelation_within_blocks():
    """For AR(1) data with phi 0.7 and blocks of 50, about 49 of every 50 adjacent pairs sit inside
    a block,
    so the resampled lag-1 autocorrelation is near 0.7 x 49/50; shuffling would give about 0."""
    rng = np.random.default_rng(6)
    n, phi = 4000, 0.7
    e = rng.normal(size=n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    own = np.corrcoef(x[:-1], x[1:])[0, 1]
    out = block_bootstrap(x, 50, n_samples=60, seed=2)
    ac = np.mean([np.corrcoef(r[:-1], r[1:])[0, 1] for r in out])
    # sampling error of 60 resamples is near 0.01
    assert ac == pytest.approx(own * 49 / 50, abs=0.04)
    shuffled = np.mean(
        [np.corrcoef(r[:-1], r[1:])[0, 1] for r in block_bootstrap(x, 1, n_samples=60, seed=2)]
    )
    assert abs(shuffled) < 0.05


@checks("quantlite.resample.stationary_bootstrap")
def test_stationary_bootstrap_mean_block_length_is_the_one_asked_for():
    """Politis and Romano (1994): after each draw a new block starts with probability 1/b, so the
    chance of
    continuing is 1 - 1/b + 1/(b n) (a restart can land on the next point) and blocks average b."""
    n, b = 1000, 5
    data = np.arange(float(n))  # unique values: a continuation shows as value + 1 (mod n)
    out = stationary_bootstrap(data, b, n_samples=300, seed=9)
    assert out.shape == (300, n) and set(np.unique(out)) <= set(data)
    cont = np.mean(out[:, 1:] == (out[:, :-1] + 1) % n)
    p_cont = 1 - 1 / b + 1 / (b * n)
    se = math.sqrt(p_cont * (1 - p_cont) / (300 * (n - 1)))  # about 0.0007
    assert cont == pytest.approx(p_cont, abs=4 * se)
    mean_len = 1.0 / (1.0 - cont)
    assert mean_len == pytest.approx(b, rel=0.02)
    with pytest.raises(ValueError):
        stationary_bootstrap(data, 0)
    iid = stationary_bootstrap(data, 1, n_samples=20, seed=1)
    # block length 1 is the iid bootstrap
    assert np.mean(iid[:, 1:] == (iid[:, :-1] + 1) % n) < 0.01


@checks("quantlite.resample.stationary_bootstrap")
def test_stationary_bootstrap_is_stationary_and_wraps_around():
    """Each resample position has the data's marginal distribution (circular wrap keeps the mean
    unbiased),
    and a block that runs off the end continues from the start."""
    n = 100
    data = np.arange(float(n))
    out = stationary_bootstrap(data, 5, n_samples=4000, seed=5)
    # standard error of the grand mean is near 0.14 with 4000 resamples and blocks of 5
    assert out.mean() == pytest.approx(data.mean(), abs=0.6)
    # first position: sd 29 / sqrt(4000) = 0.46, so 2.0 is over four standard errors
    assert out[:, 0].mean() == pytest.approx(data.mean(), abs=2.0)
    assert out[:, -1].mean() == pytest.approx(data.mean(), abs=2.0)
    wrapped = np.sum((out[:, :-1] == n - 1) & (out[:, 1:] == 0))
    assert wrapped > 0
    same = stationary_bootstrap(data, 5, 3, seed=7)
    np.testing.assert_array_equal(same, stationary_bootstrap(data, 5, 3, seed=7))


@checks(
    "quantlite.resample.bootstrap_confidence_interval",
    "quantlite.resample.BootstrapResult.summary",
)
def test_bootstrap_confidence_interval_for_the_mean_matches_the_standard_error():
    """For iid data and block size 1 the interval for the mean is the point estimate +/- 1.96
    s/sqrt(n);
    the limits are the percentiles of the distribution (Efron 1979)."""
    rng = np.random.default_rng(14)
    x = rng.normal(0.0, 1.0, 400)
    res = bootstrap_confidence_interval(x, np.mean, n_samples=2000, block_size=1, seed=1)
    assert isinstance(res, BootstrapResult)
    assert res["point_estimate"] == pytest.approx(x.mean())
    half = 1.96 * x.std(ddof=1) / math.sqrt(400)
    # 2000 resamples: the 2.5% quantile has relative error of about 3%; use 10%
    assert res["ci_upper"] - res["ci_lower"] == pytest.approx(2 * half, rel=0.10)
    dist = res["distribution"]
    assert len(dist) == 2000
    assert res["ci_lower"] == pytest.approx(np.percentile(dist, 2.5))
    assert res["ci_upper"] == pytest.approx(np.percentile(dist, 97.5))
    assert dist.mean() == pytest.approx(x.mean(), abs=0.01)
    assert res["block_size"] == 1 and res["n_samples"] == 2000 and res["method"] == "block"
    wide = bootstrap_confidence_interval(
        x, np.mean, n_samples=500, confidence=0.5, block_size=1, seed=1
    )
    assert wide["ci_upper"] - wide["ci_lower"] < res["ci_upper"] - res["ci_lower"]
    default = bootstrap_confidence_interval(x, np.mean, n_samples=20, seed=1)
    assert default["block_size"] == 20  # int(sqrt(400))
    stat = bootstrap_confidence_interval(x, np.mean, n_samples=20, method="stationary", seed=1)
    assert stat["method"] == "stationary" and "about 20" in stat.summary()
    anon = bootstrap_confidence_interval(x, lambda s: s.mean(), 10, seed=1)
    assert "The statistic" in anon.summary()


@checks("quantlite.resample.bootstrap_confidence_interval")
def test_bootstrap_confidence_interval_rejects_bad_input():
    """Unknown method, bad confidence, zero samples and NaN are errors."""
    x = np.random.default_rng(0).normal(size=50)
    with pytest.raises(ValueError):
        bootstrap_confidence_interval(x, np.mean, method="wild")
    with pytest.raises(ValueError):
        bootstrap_confidence_interval(x, np.mean, confidence=1.0)
    with pytest.raises(ValueError):
        bootstrap_confidence_interval(x, np.mean, n_samples=0)
    bad = x.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError):
        bootstrap_confidence_interval(bad, np.mean)


@checks(
    "quantlite.resample.bootstrap_sharpe_distribution",
    "quantlite.resample.BootstrapResult.summary",
)
def test_bootstrap_sharpe_distribution_point_estimate_scaling_and_summary():
    """Sharpe = mean / std (ddof=1) x sqrt(freq); with the same seed the weekly figures are the
    daily
    ones times sqrt(52/252) exactly; the summary flags an interval that includes zero."""
    x = np.random.default_rng(15).normal(0.0002, 0.01, 500)
    daily = bootstrap_sharpe_distribution(x, n_samples=200, block_size=10, seed=4)
    weekly = bootstrap_sharpe_distribution(x, n_samples=200, block_size=10, seed=4, freq=52)
    sr_pp = x.mean() / x.std(ddof=1)
    assert daily["point_estimate"] == pytest.approx(sr_pp * math.sqrt(252), rel=1e-12)
    assert weekly["point_estimate"] == pytest.approx(sr_pp * math.sqrt(52), rel=1e-12)
    np.testing.assert_allclose(
        weekly["distribution"], daily["distribution"] * math.sqrt(52 / 252), rtol=1e-12
    )
    assert daily["ci_lower"] < daily["point_estimate"] < daily["ci_upper"]
    assert daily["confidence"] == 0.95
    text = daily.summary()
    assert f"{daily['point_estimate']:.2f}" in text and "Sharpe ratio (annualised)" in text
    if daily["ci_lower"] < 0 < daily["ci_upper"]:
        assert "includes zero" in text
    assert bootstrap_sharpe_distribution(x, 50, 5, 1, confidence=0.8)["confidence"] == 0.8


@checks(
    "quantlite.resample.bootstrap_drawdown_distribution",
    "quantlite.resample.BootstrapResult.summary",
)
def test_bootstrap_drawdown_distribution_point_estimate_by_hand():
    """Maximum drawdown as a positive fraction from a start of 1.0: [0.1, -0.2, 0.05] peaks at 1.1
    and troughs at
    0.88, so 0.2; a first-period loss counts against the starting value: [-0.1, 0.05] gives 0.1."""
    res = bootstrap_drawdown_distribution(
        np.array([0.1, -0.2, 0.05]), n_samples=20, block_size=1, seed=1
    )
    assert res["point_estimate"] == pytest.approx(1 - 0.88 / 1.1)
    first = bootstrap_drawdown_distribution(
        np.array([-0.1, 0.05]), n_samples=20, block_size=1, seed=1
    )
    assert first["point_estimate"] == pytest.approx(0.1)
    x = np.random.default_rng(17).normal(0.0004, 0.01, 400)
    cum = np.cumprod(1 + x)
    peak = np.maximum(np.maximum.accumulate(cum), 1.0)
    big = bootstrap_drawdown_distribution(x, n_samples=100, block_size=10, seed=2)
    assert big["point_estimate"] == pytest.approx(((peak - cum) / peak).max(), rel=1e-12)
    assert (big["distribution"] >= 0).all() and (big["distribution"] <= 1).all()
    assert big["ci_lower"] <= big["point_estimate"] * 2
    assert "Maximum drawdown" in big.summary() and "%" in big.summary()


# --------------------------------------------------------------------------------------
# honesty
# --------------------------------------------------------------------------------------


def _track(n=1000, mu=0.0008, sd=0.01, seed=7):
    return np.random.default_rng(seed).normal(mu, sd, n)


def _exact(n, sharpe_pp, seed=2, sd=0.01):
    """Returns whose sample mean / std (ddof=1) is exactly sharpe_pp."""
    z = np.random.default_rng(seed).normal(size=n)
    z = (z - z.mean()) / z.std(ddof=1)
    return sd * (sharpe_pp + z)


@checks("quantlite.honesty.honesty_check")
def test_honesty_check_every_number_against_the_forensics_formulas():
    """Sharpe annualised by sqrt(freq); PSR, luck benchmark, DSR and MinTRL as in Bailey and Lopez
    de Prado,
    written out with scipy; years in units of freq."""
    r = _track()
    n, freq, trials = len(r), 252, 20
    rep = honesty_check(r, n_trials=trials, with_ci=False)
    assert isinstance(rep, HonestyReport)
    sr = r.mean() / r.std(ddof=1)
    g3, g4 = stats.skew(r), stats.kurtosis(r, fisher=False)
    assert rep.n_obs == n and rep.freq == freq and rep.years == pytest.approx(n / freq)
    assert rep.sharpe == pytest.approx(sr * math.sqrt(freq), rel=1e-12)
    assert rep.skewness == pytest.approx(g3) and rep.kurtosis == pytest.approx(g4)
    assert rep.psr == pytest.approx(_psr(sr, 0.0, n, g3, g4), rel=1e-12)
    luck_pp = _emax_z(trials) / math.sqrt(n - 1)
    assert rep.luck_sharpe == pytest.approx(luck_pp * math.sqrt(freq), rel=1e-12)
    assert rep.dsr == pytest.approx(_psr(sr, luck_pp, n, g3, g4), rel=1e-12)
    # With 20 trials the bar is the luck benchmark. This Sharpe sits below it, so no length of
    # track record makes it significant.
    assert sr < luck_pp
    assert rep.hurdle_sharpe == pytest.approx(luck_pp * math.sqrt(freq), rel=1e-12)
    assert math.isinf(rep.min_track_record_years) and math.isinf(rep.years_more_needed)
    assert rep.n_trials == trials and math.isnan(rep.pbo) and math.isnan(rep.sharpe_ci_lower)
    assert rep.luck_basis == "theory" and rep.confidence == 0.95 and rep.benchmark_sharpe == 0.0
    # one trial: no deflation, DSR equals PSR, no luck benchmark, and the bar is the benchmark
    one = honesty_check(r, with_ci=False)
    assert one.dsr == one.psr and math.isnan(one.luck_sharpe)
    mt = 1 + (1 - g3 * sr + (g4 - 1) / 4 * sr**2) * (stats.norm.ppf(0.95) / sr) ** 2
    assert one.min_track_record_years == pytest.approx(mt / freq, rel=1e-12)
    assert one.years_more_needed == pytest.approx(max(0.0, (mt - n) / freq), abs=1e-12)
    # a Sharpe above the luck benchmark: the track record is measured against that benchmark
    strong = _exact(1000, 0.15)
    top = honesty_check(strong, n_trials=trials, with_ci=False)
    s2 = strong.mean() / strong.std(ddof=1)
    h3, h4 = stats.skew(strong), stats.kurtosis(strong, fisher=False)
    assert s2 > luck_pp
    mt2 = 1 + (1 - h3 * s2 + (h4 - 1) / 4 * s2**2) * (stats.norm.ppf(0.95) / (s2 - luck_pp)) ** 2
    assert top.min_track_record_years == pytest.approx(mt2 / freq, rel=1e-12)


@checks("quantlite.honesty.honesty_check")
def test_honesty_check_frequency_benchmark_and_confidence_options():
    """freq changes the annualisation; benchmark_sharpe is annualised; confidence feeds MinTRL."""
    r = _track(n=240, mu=0.01, sd=0.04, seed=3)
    rep = honesty_check(r, freq=12, benchmark_sharpe=0.3, confidence=0.9, with_ci=False)
    sr = r.mean() / r.std(ddof=1)
    g3, g4 = stats.skew(r), stats.kurtosis(r, fisher=False)
    bench = 0.3 / math.sqrt(12)
    assert rep.sharpe == pytest.approx(sr * math.sqrt(12), rel=1e-12)
    assert rep.years == pytest.approx(20.0)
    assert rep.psr == pytest.approx(_psr(sr, bench, 240, g3, g4), rel=1e-12)
    mt = 1 + (1 - g3 * sr + (g4 - 1) / 4 * sr**2) * (stats.norm.ppf(0.9) / (sr - bench)) ** 2
    assert rep.min_track_record_years == pytest.approx(mt / 12, rel=1e-12)


@checks("quantlite.honesty.honesty_check")
def test_honesty_check_with_trials_uses_their_sharpe_spread_and_cscv():
    """Trial returns set n_trials, the luck benchmark's variance is that of the trials' Sharpe
    ratios
    (ddof=1), and PBO is the CSCV statistic."""
    rng = np.random.default_rng(22)
    trials = rng.normal(0.0003, 0.01, (6, 200))
    r = trials[2]
    rep = honesty_check(r, trial_returns=trials, n_splits=4, with_ci=False)
    sr_t = trials.mean(axis=1) / trials.std(axis=1, ddof=1)
    v = sr_t.var(ddof=1)
    n = 200
    sr = r.mean() / r.std(ddof=1)
    g3, g4 = stats.skew(r), stats.kurtosis(r, fisher=False)
    luck_pp = math.sqrt(v) * _emax_z(6)
    assert rep.n_trials == 6 and rep.luck_basis == "trials"
    assert rep.luck_sharpe == pytest.approx(luck_pp * math.sqrt(252), rel=1e-12)
    assert rep.dsr == pytest.approx(_psr(sr, luck_pp, n, g3, g4), rel=1e-12)
    pbo, _ = _ref_pbo(trials, 4)
    assert rep.pbo == pytest.approx(pbo, abs=1e-12) and rep.pbo_combinations == 6
    mism = honesty_check(r, n_trials=3, trial_returns=trials, n_splits=4, with_ci=False)
    assert mism.n_trials == 6 and any("supplied series decide" in note for note in mism.notes)
    flat = np.vstack([trials[:2], np.full(200, 0.001)])
    with pytest.raises(ValueError):
        honesty_check(r, trial_returns=flat, with_ci=False)
    with pytest.raises(ValueError):
        honesty_check(r, trial_returns=[trials[0], trials[1][:100]], with_ci=False)


@checks("quantlite.honesty.honesty_check")
def test_honesty_check_bootstrap_interval_brackets_the_sharpe_like_the_normal_theory_interval():
    """Annualised Sharpe interval for iid returns is about SR +/- 1.96 sqrt(freq (1 + SR^2/2)/n);
    the
    block bootstrap should agree to within a third (it uses blocks of sqrt(n))."""
    r = _track(n=1500, mu=0.0004, sd=0.01, seed=11)
    rep = honesty_check(r, n_bootstrap=600, seed=5)
    sr_pp = r.mean() / r.std(ddof=1)
    half = 1.96 * math.sqrt(252) * math.sqrt((1 + sr_pp**2 / 2) / len(r))
    assert rep.sharpe_ci_lower < rep.sharpe < rep.sharpe_ci_upper
    assert (rep.sharpe_ci_upper - rep.sharpe_ci_lower) == pytest.approx(2 * half, rel=0.33)
    same = honesty_check(r, n_bootstrap=600, seed=5)
    assert same.sharpe_ci_lower == rep.sharpe_ci_lower
    assert same.sharpe_ci_upper == rep.sharpe_ci_upper


@checks("quantlite.honesty.honesty_check")
def test_honesty_check_verdict_rules_in_order():
    """Verdict order: Sharpe <= benchmark; PBO >= 0.5; DSR < 0.5 with several trials; track record
    too short;
    otherwise supported."""
    # 1: negative drift
    neg = honesty_check(_track(mu=-0.001), with_ci=False)
    assert "nothing to defend" in neg.verdict
    # 2: positive Sharpe but trials that reverse out of sample (a series and its negative, demeaned)
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.01, 200)
    x -= x.mean()
    rep2 = honesty_check(
        _track(mu=0.002), trial_returns=np.vstack([x, -x]), n_splits=4, with_ci=False
    )
    assert rep2.pbo == 1.0 and "likely overfit" in rep2.verdict
    # 3: a modest Sharpe, many trials
    rep3 = honesty_check(_exact(500, 0.07), n_trials=5000, with_ci=False)
    assert rep3.dsr < 0.5 and "luck than skill" in rep3.verdict
    # 4: positive Sharpe but a track record that is too short
    rep4 = honesty_check(_exact(250, 0.07), with_ci=False)
    assert rep4.years_more_needed > 0 and "not yet significant" in rep4.verdict
    assert f"{rep4.years_more_needed:.1f} more years" in rep4.verdict
    # 5: long and strong
    rep5 = honesty_check(_exact(3000, 0.07), with_ci=False)
    assert rep5.years_more_needed == 0.0 and "supports the Sharpe at 95%" in rep5.verdict


@checks("quantlite.honesty.HonestyReport.summary")
def test_honesty_report_summary_and_explain_quote_the_numbers():
    """summary() states each number held by the report, rounded as written; explain() appends
    notes."""
    r = _track()
    rep = honesty_check(r, n_trials=20, n_bootstrap=100, seed=1)
    text = rep.summary()
    assert text.startswith(rep.verdict)
    head = f"Sharpe {rep.sharpe:.2f} annualised over {rep.years:.1f} years ({rep.n_obs:,} obs"
    assert head in text
    assert f"beats {rep.benchmark_sharpe:.2f}: {rep.psr:.0%}" in text
    luck = f"Across 20 trials, luck alone would put the best Sharpe near {rep.luck_sharpe:.2f}"
    assert luck in text
    assert f"{rep.dsr:.0%}" in text
    assert f"[{rep.sharpe_ci_lower:.2f}, {rep.sharpe_ci_upper:.2f}]" in text
    assert math.isinf(rep.min_track_record_years)
    assert "No track record length makes a Sharpe at or below the luck benchmark" in text
    one = honesty_check(r, n_bootstrap=100, seed=1)
    assert f"{one.min_track_record_years:.1f} years" in one.summary()
    assert "HonestyReport(sharpe=" in repr(rep)
    assert rep.explain().startswith(text)
    heavy = honesty_check(np.concatenate([_track(n=500), [-0.2, 0.25, -0.18]]), with_ci=False)
    assert heavy.kurtosis > 6
    assert "Caveats: " in heavy.explain() and "Kurtosis is" in heavy.explain()


@checks("quantlite.honesty.honesty_check")
def test_honesty_check_input_forms_and_errors():
    """A Series, a backtest-like object and a dict give the same return series; NaN, too few
    observations,
    constant returns and a bad trial count raise; dropna drops NaN explicitly."""
    r = _track(n=300)
    base = honesty_check(r, with_ci=False)
    assert honesty_check(pd.Series(r), with_ci=False).sharpe == pytest.approx(base.sharpe)
    assert honesty_check({"returns": r}, with_ci=False).sharpe == pytest.approx(base.sharpe)
    pv = 100 * np.concatenate([[1.0], np.cumprod(1 + r)])
    from_pv = honesty_check(_hand_result(pv), with_ci=False)
    assert from_pv.sharpe == pytest.approx(base.sharpe, rel=1e-9)
    with_nan = r.copy()
    with_nan[5] = np.nan
    with pytest.raises(ValueError):
        honesty_check(with_nan, with_ci=False)
    dropped = honesty_check(with_nan, with_ci=False, dropna=True)
    assert dropped.n_obs == 299
    with pytest.raises(ValueError):
        honesty_check(r[:29], with_ci=False)
    with pytest.raises(ValueError):
        honesty_check(np.full(100, 0.001), with_ci=False)
    with pytest.raises(ValueError):
        honesty_check(r, n_trials=0, with_ci=False)
    with pytest.raises(ValueError):
        honesty_check(r, confidence=1.5, with_ci=False)
    with pytest.raises(ValueError):
        honesty_check({"nope": r}, with_ci=False)


# --------------------------------------------------------------------------------------
# Further findings: ignored arguments, units, intraday limits, selection under the null
# --------------------------------------------------------------------------------------


@checks("quantlite.backtesting.engine.BacktestConfig", "quantlite.backtesting.engine.run_backtest")
def test_fractional_shares_false_holds_whole_shares_only():
    """With fractional_shares=False a 0.55 weight, a price of 100 and capital of 1000 buys 5
    shares."""
    px = _frame({"A": [100.0, 110.0, 110.0]})
    cfg = BacktestConfig(initial_capital=1000.0, fractional_shares=False, fee_per_trade_pct=0.0)
    res = run_backtest(px, lambda c: {"A": 0.55}, cfg)
    assert res.portfolio_value.iloc[1] == pytest.approx(1000.0 + 5 * 10.0)


@checks("quantlite.backtesting.engine.run_backtest")
def test_backtest_metrics_can_be_annualised_for_monthly_bars():
    """Annualised volatility on monthly bars is the monthly standard deviation times sqrt(12)."""
    idx = pd.date_range("2020-01-31", periods=40, freq="ME")
    p = 100 * np.cumprod(1 + np.random.default_rng(1).normal(0.01, 0.04, 40))
    res = run_backtest(
        pd.DataFrame({"A": p}, index=idx),
        lambda c: {"A": 1.0},
        BacktestConfig(fee_per_trade_pct=0, periods_per_year=12),
    )
    pv = res.portfolio_value.to_numpy()
    r = pv[1:] / pv[:-1] - 1
    assert res.metrics["annualised_volatility"] == pytest.approx(r.std(ddof=1) * math.sqrt(12))


@checks("quantlite.backtesting.engine.RiskLimits", "quantlite.backtesting.engine.run_backtest")
def test_daily_loss_limit_is_measured_from_the_start_of_the_day():
    """A -5% daily limit should halt once the loss since the day's first value reaches 5%."""
    idx = pd.date_range("2024-01-01 09:00", periods=8, freq="h")
    px = pd.DataFrame({"A": 100 * 0.99 ** np.arange(8)}, index=idx)
    lim = RiskLimits(-0.9, 1.0, 1.0, -0.05)
    res = run_backtest(
        px, lambda c: {"A": 1.0}, BacktestConfig(fee_per_trade_pct=0.0, risk_limits=lim)
    )
    assert res.weights_over_time["A"].iloc[-1] == 0.0


@checks("quantlite.backtesting.engine.run_backtest")
def test_backtest_max_drawdown_metric_includes_the_first_trade_cost():
    """Maximum drawdown from the starting capital: a value of 950 from 1000 is a drawdown of 5%."""
    px = _frame({"A": [100.0] * 6})
    res = run_backtest(
        px, lambda c: {"A": 1.0}, BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0.05)
    )
    assert res.metrics["total_return"] == pytest.approx(-0.05)
    assert res.metrics["max_drawdown"] == pytest.approx(-0.05)


@checks("quantlite.backtesting.analysis.regime_attribution")
def test_regime_attribution_counts_only_real_returns():
    """Eight values make seven returns; the first value has no return to attribute to a regime."""
    pv = np.array([100.0, 102, 101, 104, 103, 107, 106, 110])
    labels = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    out = regime_attribution(_hand_result(pv, regimes=labels))
    assert out["n_periods"].sum() == 7


@checks("quantlite.overfit.walk_forward_validate")
def test_walk_forward_applies_an_array_of_weights_period_by_period():
    """One weight per test period: the fold return is the sum of weight x return."""
    ret = np.array([0.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.5])
    res = walk_forward_validate(ret, lambda t: np.array([1.0, 0.0, 0.0, 1.0]), window=4, step=4)
    assert res["folds"][0]["test_return"] == pytest.approx(0.6)


@checks("quantlite.honesty.honesty_check")
def test_honesty_check_false_support_rate_under_selection_from_pure_noise():
    """With no skill anywhere, picking the best of 20 should almost never be called supported.
    Control: a single noise strategy is called supported about 5% of the time (the test level)."""
    reps = 400  # standard error of a rate near 0.05 is about 0.011, near 0.4 about 0.025

    def rate(n_trials):
        hits = 0
        for k in range(reps):
            m = np.random.default_rng(1000 + k).normal(0, 0.01, (n_trials, 500))
            best = m[np.argmax(m.mean(axis=1) / m.std(axis=1, ddof=1))]
            hits += "supports" in honesty_check(best, n_trials=n_trials, with_ci=False).verdict
        return hits / reps

    assert rate(1) == pytest.approx(0.05, abs=0.04)  # the control holds (measured 0.0575)
    assert rate(20) < 0.10


# --------------------------------------------------------------------------------------
# New behaviour introduced by the fixes
# --------------------------------------------------------------------------------------


@checks("quantlite.backtesting.engine.run_backtest")
def test_weights_drift_between_weekly_rebalances_on_a_two_asset_path():
    """Hand path: 50/50, weekly rebalance, no costs. Weights drift on the days between."""
    idx = pd.date_range("2024-01-01", periods=9, freq="D")  # Monday to Tuesday
    a = np.array([100, 110, 121, 121, 121, 121, 121, 121, 121], dtype=float)
    b = np.full(9, 50.0)
    px = pd.DataFrame({"A": a, "B": b}, index=idx)
    res = run_backtest(
        px, lambda c: {"A": 0.5, "B": 0.5}, BacktestConfig(initial_capital=1000.0,
                                                          fee_per_trade_pct=0.0,
                                                          rebalance_freq="weekly")
    )
    w_a1 = 0.5 * 1.1 / (1 + 0.5 * 0.1)
    w_a2 = w_a1 * 1.1 / (1 + w_a1 * 0.1)
    np.testing.assert_allclose(res.weights_over_time["A"].values[:3], [0.5, w_a1, w_a2])
    np.testing.assert_allclose(res.weights_over_time["A"].values[3:7], w_a2)
    assert res.weights_over_time["A"].iloc[7] == pytest.approx(0.5)  # Monday 8 Jan, new week
    v = 1000.0 * (1 + 0.5 * 0.1) * (1 + w_a1 * 0.1)
    assert res.portfolio_value.iloc[6] == pytest.approx(v)
    assert [t["date"] for t in res.trades if t["date"] > idx[0]] == [idx[7], idx[7]]


@checks("quantlite.backtesting.engine.SlippageModel")
def test_volume_impact_is_square_root_law_and_needs_a_volume():
    """cost = value x coeff x sqrt(value / volume); no volume raises."""
    px = _frame({"A": [100.0, 100.0, 100.0]})
    sl = SlippageModel(kind="volume_impact", impact_coeff=0.1, daily_volume=1_000_000.0)
    res = run_backtest(
        px, lambda c: {"A": 1.0},
        BacktestConfig(initial_capital=10_000.0, fee_per_trade_pct=0.0, slippage_model=sl),
    )
    assert res.trades[0]["cost"] == pytest.approx(10_000.0 * 0.1 * math.sqrt(10_000.0 / 1e6))
    for bad in (None, 0.0, -5.0):
        with pytest.raises(ValueError, match="daily_volume"):
            run_backtest(
                px, lambda c: {"A": 1.0},
                BacktestConfig(slippage_model=SlippageModel("volume_impact", daily_volume=bad)),
            )
    ob = run_backtest(
        px, lambda c: {"A": 1.0},
        BacktestConfig(
            initial_capital=1000.0, fee_per_trade_pct=0.0,
            slippage_model=SlippageModel("orderbook", spread_bps=20.0),
        ),
    )
    assert ob.trades[0]["cost"] == pytest.approx(2.0)  # the fixed spread


@checks("quantlite.backtesting.engine.BacktestConfig")
def test_monthly_rebalance_uses_calendar_months_and_periods_per_year_is_checked():
    """Monthly bars rebalance every bar; a non-datetime index with weekly raises; bad ppy raises."""
    idx = pd.date_range("2024-01-31", periods=5, freq="ME")
    px = pd.DataFrame({"A": np.arange(1, 6) * 10.0}, index=idx)
    calls = []
    run_backtest(
        px, lambda c: calls.append(c.date) or {"A": 1.0}, BacktestConfig(rebalance_freq="monthly")
    )
    assert len(calls) == 5
    plain = pd.DataFrame({"A": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="DatetimeIndex"):
        run_backtest(plain, lambda c: {"A": 1.0}, BacktestConfig(rebalance_freq="weekly"))
    for bad in (0, -12, 2.5):
        with pytest.raises(ValueError, match="periods_per_year"):
            run_backtest(px, lambda c: {"A": 1.0}, BacktestConfig(periods_per_year=bad))


@checks("quantlite.backtesting.engine.run_backtest")
def test_daily_loss_limit_resets_on_the_next_calendar_day():
    """A 3% fall on each of two days never breaches a 5% daily limit, though 6% in total."""
    idx = pd.DatetimeIndex(
        ["2024-01-01 10:00", "2024-01-01 15:00", "2024-01-02 10:00", "2024-01-02 15:00"]
    )
    px = pd.DataFrame({"A": [100.0, 97.0, 97.0, 94.09]}, index=idx)
    res = run_backtest(
        px, lambda c: {"A": 1.0},
        BacktestConfig(fee_per_trade_pct=0.0, risk_limits=RiskLimits(-0.9, 1.0, 1.0, -0.05)),
    )
    np.testing.assert_allclose(res.weights_over_time["A"].values, 1.0)


@checks("quantlite.backtesting.engine.run_backtest")
def test_whole_shares_round_towards_zero_and_leave_the_rest_in_cash():
    """Short positions round towards zero too; a non-positive price raises."""
    px = _frame({"A": [100.0, 100.0], "B": [30.0, 30.0]})
    cfg = BacktestConfig(initial_capital=1000.0, fractional_shares=False, fee_per_trade_pct=0.0)
    res = run_backtest(px, lambda c: {"A": 0.55, "B": -0.4}, cfg)
    np.testing.assert_allclose(res.weights_over_time.iloc[0].values, [0.5, -0.39])
    with pytest.raises(ValueError, match="positive price"):
        run_backtest(_frame({"A": [0.0, 1.0]}), lambda c: {"A": 1.0}, cfg)


@checks("quantlite.backtesting.engine.run_backtest")
def test_metrics_use_a_plain_computation_and_nan_when_too_short():
    """Four or more returns give every metric; fewer give NaN for the ones that need four."""
    px = pd.DataFrame({"A": _random_prices(40, seed=7)}, index=_days(40))
    res = run_backtest(px, lambda c: {"A": 1.0}, BacktestConfig(fee_per_trade_pct=0))
    for key in ("sharpe_ratio", "sortino_ratio", "calmar_ratio", "omega_ratio", "tail_ratio"):
        assert np.isfinite(res.metrics[key]) or np.isinf(res.metrics[key])
    short = run_backtest(_frame({"A": [1, 2, 3]}), lambda c: {"A": 1.0}, BacktestConfig())
    assert all(np.isnan(short.metrics[k]) for k in ("volatility", "var_95", "calmar_ratio"))


@checks("quantlite.backtesting.analysis.trade_analysis")
def test_trade_analysis_positions_sum_to_earned_minus_all_costs_including_closing():
    """Sum of positions' profits = value change (what was earned less every trade's cost)."""
    px = _frame({"A": [100, 101.5, 103, 101, 104, 104], "B": [50, 51, 50, 52, 53, 52]})

    def alloc(ctx):
        i = list(px.index).index(ctx.date)
        return {"A": 0.5, "B": 0.0} if i < 3 else {"A": 0.0, "B": 0.5} if i < 5 else {"A": 0, "B": 0}

    res = run_backtest(px, alloc, BacktestConfig(initial_capital=1000.0, fee_per_trade_pct=0.01))
    ta = trade_analysis(res, px)
    total = res.portfolio_value.iloc[-1] - 1000.0
    pnl_sum = ta["win_rate"] * ta["n_positions"] * ta["avg_win"] + (
        (1 - ta["win_rate"]) * ta["n_positions"] * ta["avg_loss"]
    )
    assert pnl_sum == pytest.approx(total, rel=1e-9)


@checks("quantlite.backtesting.analysis.regime_attribution")
def test_regime_attribution_rejects_a_label_array_of_the_wrong_length():
    pv = np.array([100.0, 102, 101, 104])
    with pytest.raises(ValueError, match="one label per period"):
        regime_attribution(_hand_result(pv, regimes=np.array([0, 1, 0])))


@checks("quantlite.backtesting.analysis.performance_summary")
def test_performance_summary_missing_metrics_are_nan():
    tbl = performance_summary(_hand_result([100.0, 101.0]))
    assert tbl["Value"].isna().all()


@checks("quantlite.backtesting.legacy.legacy_run_backtest")
def test_legacy_backtest_resizes_only_when_the_signal_changes():
    s = pd.Series([10.0, 10.0, 10.0, 20.0, 20.0], index=_days(5))
    sig = [1, 1, 0, 0, 1]
    res = legacy_run_backtest(s, lambda i, p: sig[i], initial_capital=1000.0)
    assert list(res["positions"].values) == [100, 100, 0, 0, 50]
    assert len(res["trades"]) == 3


@checks("quantlite.overfit.min_backtest_length")
def test_min_backtest_length_converts_an_annualised_sharpe():
    daily = min_backtest_length(2.0 / math.sqrt(252))
    assert min_backtest_length(2.0, periods_per_year=252) == pytest.approx(daily, rel=1e-12)
    assert min_backtest_length(2.0, periods_per_year=252) == pytest.approx(
        min_track_record_length(2.0, 0.0, 0.95, periods_per_year=252), rel=1e-12
    )


@checks("quantlite.overfit.walk_forward_validate")
def test_walk_forward_scalar_applies_to_the_window_and_a_wrong_length_raises():
    ret = np.array([0.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.5])
    res = walk_forward_validate(ret, lambda t: 0.5, window=4, step=4)
    assert res["folds"][0]["test_return"] == pytest.approx(0.55)
    res_a = walk_forward_validate(ret, lambda t: np.array([1.0, 0.0, 0.0, 1.0]), window=4, step=4)
    assert res_a["compounded_return"] == pytest.approx(1.1 * 1.5 - 1.0)
    with pytest.raises(ValueError, match="one weight per test period"):
        walk_forward_validate(ret, lambda t: np.array([1.0, 0.0]), window=4, step=4)


@checks("quantlite.resample.block_bootstrap")
def test_block_bootstrap_rejects_block_sizes_below_one():
    for bad in (0, -3):
        with pytest.raises(ValueError, match="at least 1"):
            block_bootstrap(np.arange(10.0), bad, n_samples=2)
