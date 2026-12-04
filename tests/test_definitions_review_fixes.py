"""Checks added after an independent review of the 1.13 corrections.

Each test states the definition it checks and where the expected number comes from: a hand
computation written out in the test, numpy or scipy directly, or a simulation whose answer is
known by construction.
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

checks = pytest.mark.checks


# --------------------------------------------------------------------------------------
# Backtesting engine
# --------------------------------------------------------------------------------------

@checks("quantlite.backtesting.engine.run_backtest")
def test_backtest_survives_a_wipeout_and_reports_it():
    """A price that goes to zero takes the value to zero. Nothing is earned after that, so
    the later returns are 0, the total return and the maximum drawdown are -100%, and the
    metrics are numbers."""
    from quantlite.backtesting.engine import BacktestConfig, run_backtest

    px = pd.DataFrame({"A": [100.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                      index=pd.date_range("2024-01-01", periods=6))
    res = run_backtest(px, lambda c: {"A": 1.0}, BacktestConfig(slippage_model=None))
    assert res.portfolio_value.tolist()[1:] == [0.0] * 5
    assert res.metrics["total_return"] == pytest.approx(-1.0)
    assert res.metrics["max_drawdown"] == pytest.approx(-1.0)
    assert res.metrics["annualised_return"] == pytest.approx(-1.0)
    assert np.isfinite(res.metrics["sharpe_ratio"])


@checks("quantlite.backtesting.engine.run_backtest")
def test_whole_shares_stay_whole_after_costs():
    """Capital 1,000, price 100, fee 1%, target 100%. Ten shares cost 1,000 plus a fee of 10,
    which the account cannot pay; nine cost 900 plus 9, leaving 91 in cash and a value of 991."""
    from quantlite.backtesting.engine import BacktestConfig, run_backtest

    px = pd.DataFrame({"A": [100.0, 100.0, 100.0]}, index=pd.date_range("2024-01-01", periods=3))
    cfg = BacktestConfig(initial_capital=1000, fee_per_trade_pct=0.01, slippage_model=None,
                         fractional_shares=False, rebalance_freq="monthly")
    res = run_backtest(px, lambda c: {"A": 1.0}, cfg)
    shares = res.weights_over_time["A"] * res.portfolio_value / 100.0
    assert shares.tolist() == pytest.approx([9.0, 9.0, 9.0])
    assert res.portfolio_value.tolist() == pytest.approx([991.0, 991.0, 991.0])


@checks("quantlite.backtesting.engine.run_backtest")
def test_whole_shares_with_two_assets_rebalanced_every_bar():
    """Every holding is a whole number of shares on every bar, and cash is never negative."""
    from quantlite.backtesting.engine import BacktestConfig, run_backtest

    px = pd.DataFrame({"A": [100.0, 110.0, 105.0, 120.0], "B": [50.0, 49.0, 52.0, 51.0]},
                      index=pd.date_range("2024-01-01", periods=4))
    cfg = BacktestConfig(initial_capital=1000, fee_per_trade_pct=0.01, slippage_model=None,
                         fractional_shares=False)
    res = run_backtest(px, lambda c: {"A": 0.5, "B": 0.5}, cfg)
    shares = res.weights_over_time.mul(res.portfolio_value, axis=0) / px
    assert np.allclose(shares, np.round(shares), atol=1e-9)
    cash = res.portfolio_value * (1 - res.weights_over_time.sum(axis=1))
    assert (cash > -1e-9).all()


@checks("quantlite.backtesting.engine.run_backtest")
def test_entry_cost_is_in_every_return_metric_on_one_basis():
    """Flat prices and a 5% entry fee over 10 bars (9 periods). Total return -5%; the compound
    annual return is 0.95 ** (252 / 9) - 1; the maximum drawdown is -5%; Calmar is the first
    over the size of the second."""
    from quantlite.backtesting.engine import BacktestConfig, run_backtest

    px = pd.DataFrame({"A": [100.0] * 10}, index=pd.date_range("2024-01-01", periods=10))
    cfg = BacktestConfig(initial_capital=1000, fee_per_trade_pct=0.05, slippage_model=None,
                         rebalance_freq="monthly")
    m = run_backtest(px, lambda c: {"A": 1.0}, cfg).metrics
    annual = 0.95 ** (252 / 9) - 1
    assert m["total_return"] == pytest.approx(-0.05)
    assert m["annualised_return"] == pytest.approx(annual)
    assert m["max_drawdown"] == pytest.approx(-0.05)
    assert m["calmar_ratio"] == pytest.approx(annual / 0.05)


@checks("quantlite.backtesting.legacy.legacy_run_backtest")
def test_legacy_backtest_sizes_a_flip_on_what_the_account_is_worth():
    """Capital 10,000 at a price of 100: long 100 shares, and on the flip short 100, sized on
    the proceeds of the position closed (before 1.13.0 it went flat for a bar)."""
    from quantlite.backtesting.legacy import legacy_run_backtest

    px = pd.Series([100.0] * 5, index=pd.date_range("2024-01-01", periods=5))
    res = legacy_run_backtest(px, lambda i, s: [1, 1, -1, -1, -1][i], initial_capital=10000,
                              allow_short=True)
    assert res["positions"].tolist() == [100, 100, -100, -100, -100]


# --------------------------------------------------------------------------------------
# Portfolio
# --------------------------------------------------------------------------------------

@checks("quantlite.portfolio.optimisation.min_variance_weights")
@checks("quantlite.portfolio.optimisation.max_sharpe_weights")
@checks("quantlite.portfolio.optimisation.risk_parity_weights")
def test_optimiser_sharpe_ignores_a_missing_first_row():
    """prices.pct_change() leaves a first row of NaN. The Sharpe ratio reported is that of the
    portfolio's returns over the rows that have data: mean over standard deviation (ddof=1),
    times sqrt(252)."""
    from quantlite.portfolio.optimisation import (
        max_sharpe_weights,
        min_variance_weights,
        risk_parity_weights,
    )

    rng = np.random.default_rng(0)
    prices = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0.0005, 0.01, (500, 3)), axis=0),
                          columns=list("abc"))
    rets = prices.pct_change()
    for fn in (min_variance_weights, max_sharpe_weights, risk_parity_weights):
        out = fn(rets)
        w = np.array([out.weights[c] for c in "abc"])
        port = rets.dropna().to_numpy() @ w
        assert out.sharpe == pytest.approx(port.mean() / port.std(ddof=1) * np.sqrt(252), rel=1e-9)


@checks("quantlite.portfolio.rebalancing.rebalance_threshold")
def test_threshold_rule_does_not_order_twice_for_one_breach():
    """A jumps 50% in the second period, taking 50/50 to 60/40, past a 5% threshold. With a lag
    of two periods the order placed at that close lands two periods later; the drift still
    showing in between is the same breach and must not place a second order."""
    from quantlite.portfolio.rebalancing import rebalance_threshold

    idx = pd.bdate_range("2024-01-01", periods=6)
    rets = pd.DataFrame({"A": [0.0, 0.5, 0.0, 0.0, 0.0, 0.0], "B": 0.0}, index=idx)
    res = rebalance_threshold(rets, lambda df: {"A": 0.5, "B": 0.5}, 0.05, lag=2,
                              initial_weights={"A": 0.5, "B": 0.5})
    assert [d.date().isoformat() for d in res.rebalance_dates] == ["2024-01-01", "2024-01-04"]
    # 1.0 to open from cash, then 0.6/0.4 back to 0.5/0.5
    assert res.turnover == pytest.approx(1.2)


@checks("quantlite.overfit.min_backtest_length")
def test_min_backtest_length_is_infinite_for_a_negative_sharpe():
    """No length of record shows a negative Sharpe ratio to be above zero."""
    from quantlite.overfit import min_backtest_length

    assert min_backtest_length(-0.1) == float("inf")
    assert np.isfinite(min_backtest_length(0.1))


@checks("quantlite.portfolio.optimisation.kelly_criterion")
def test_kelly_on_a_series_that_never_loses_matches_the_exact_function():
    """A bet that never loses has no growth-optimal limit: both Kelly functions say so."""
    from quantlite.ergodicity import kelly_fraction
    from quantlite.portfolio.optimisation import kelly_criterion

    assert kelly_criterion([0.01] * 3) == kelly_fraction([0.01] * 3) == float("inf")
    assert kelly_criterion([0.01] * 3, method="continuous") == float("inf")
    assert kelly_criterion([-0.01] * 3) == float("-inf")
    assert kelly_criterion([0.0] * 3) == 0.0


@checks("quantlite.diversification.tail_diversification")
def test_tail_diversification_treats_a_short_as_a_position():
    """Long A and short minus-A are the same position twice: nothing is diversified, and both
    ratios are 1. A short's own tail is the tail of the asset's gains."""
    from quantlite.diversification import tail_diversification

    x = np.random.default_rng(0).standard_t(4, 4000) * 0.01
    out = tail_diversification(pd.DataFrame({"a": x, "b": -x}), np.array([0.5, -0.5]))
    assert out["normal_diversification"] == pytest.approx(1.0)
    assert out["tail_diversification"] == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# Instruments
# --------------------------------------------------------------------------------------

@checks("quantlite.instruments.option_pricing.black_scholes_greeks")
def test_greeks_at_expiry_at_the_money_are_the_limit_of_the_formula():
    """d1 tends to 0 as T falls to zero at S = K, so delta tends to N(0) = 0.5 for a call and
    -0.5 for a put; a call's delta less the put's is 1, as put-call parity requires."""
    from quantlite.instruments.option_pricing import black_scholes_greeks

    near_c = black_scholes_greeks(100, 100, 1e-10, 0.05, 0.2, "call").delta
    near_p = black_scholes_greeks(100, 100, 1e-10, 0.05, 0.2, "put").delta
    at_c = black_scholes_greeks(100, 100, 0, 0.05, 0.2, "call").delta
    at_p = black_scholes_greeks(100, 100, 0, 0.05, 0.2, "put").delta
    assert at_c == pytest.approx(near_c, abs=1e-4) == pytest.approx(0.5, abs=1e-4)
    assert at_p == pytest.approx(near_p, abs=1e-4) == pytest.approx(-0.5, abs=1e-4)
    for spot in (90.0, 100.0, 110.0):
        c = black_scholes_greeks(spot, 100, 0, 0.05, 0.2, "call").delta
        p = black_scholes_greeks(spot, 100, 0, 0.05, 0.2, "put").delta
        assert c - p == 1.0


@checks("quantlite.instruments.bond_pricing.bond_yield_to_maturity")
def test_yield_to_maturity_on_a_two_hundred_year_bond():
    """The discount factor at either end of the search overflows on a very long bond; the
    solver narrows the search and returns the yield that reprices it."""
    from quantlite.instruments.bond_pricing import bond_price, bond_yield_to_maturity

    y = bond_yield_to_maturity(100, 0.05, 90, 200, 1)
    assert bond_price(100, 0.05, y, 200, 1) == pytest.approx(90.0, abs=1e-3)
    assert 0.05 < y < 0.06


# --------------------------------------------------------------------------------------
# Regimes and benchmark
# --------------------------------------------------------------------------------------

@checks("quantlite.regimes.changepoint.detect_changepoints")
def test_cusum_works_on_a_series_that_is_mostly_zeros():
    """With 60% of returns exactly zero the MAD of a reference window is 0; the scale is then
    the standard deviation and the detector still runs. A fall of three standard deviations in
    the mean at index 300 is found within 60 points; with no break, 5 series of 40 or fewer
    alarm (measured 2.5% over 200)."""
    from quantlite.regimes.changepoint import detect_changepoints

    found = false_alarms = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        quiet = rng.normal(0, 0.01, 500)
        quiet[rng.random(500) < 0.6] = 0.0
        false_alarms += bool(detect_changepoints(quiet))
        shifted = rng.normal(0, 0.01, 600)
        shifted[300:] -= 0.03
        shifted[rng.random(600) < 0.6] = 0.0
        found += any(300 <= c.index <= 360 for c in detect_changepoints(shifted))
    assert found >= 36
    assert false_alarms <= 5


@checks("quantlite.regimes.conditional.regime_aware_var")
def test_mixture_var_takes_the_observation_alpha_lands_on():
    """100 equally weighted observations 1..100 in two regimes of 50 with equal probability:
    the 5% quantile of the mixture is the 5th smallest, whatever rounding the running sum of
    the weights carries."""
    from quantlite.regimes.conditional import regime_aware_var

    r = np.arange(1.0, 101.0)
    reg = np.tile([0, 1], 50)
    assert regime_aware_var(r, reg, 0.05, np.array([0.5, 0.5])) == 5.0
    assert regime_aware_var(r, reg, 0.10, np.array([0.5, 0.5])) == 10.0


@checks("quantlite.benchmark.tail_events.run_tail_event_analysis")
def test_simulated_crisis_holds_the_worst_day_it_names():
    """The worst day of each specification is in its path. The path may hold worse days: the
    shocks are not floored, which would undo the skewness and kurtosis specified."""
    from quantlite.benchmark import tail_events

    for spec in tail_events.CRISES:
        path = tail_events._simulate_crisis(spec)
        assert len(path) == spec.duration_days
        assert np.isclose(path, spec.worst_daily_loss).any()
        assert path.min() <= spec.worst_daily_loss


@checks("quantlite.viz.risk.plot_var_comparison")
def test_var_comparison_chart_says_when_evt_is_left_out():
    """With 90 observations only 9 losses lie beyond the 90th percentile, too few for the
    peaks-over-threshold estimate. The default chart leaves EVT out and says so; naming EVT
    explicitly raises."""
    from quantlite.viz.risk import plot_var_comparison

    small = np.random.default_rng(0).standard_t(4, 90) * 0.01
    fig, ax = plot_var_comparison(small)
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        "historical", "parametric (normal)", "cornish-fisher",
    ]
    assert any("EVT left out" in t.get_text() for t in fig.texts)
    plt.close(fig)
    with pytest.raises(ValueError):
        plot_var_comparison(small, methods=["evt"])
    large = np.random.default_rng(0).standard_t(4, 1000) * 0.01
    fig, ax = plot_var_comparison(large)
    assert "evt" in [t.get_text() for t in ax.get_yticklabels()] and not fig.texts
    plt.close(fig)


@checks("quantlite.monte_carlo.run_monte_carlo_sims")
def test_gbm_mode_simulates_at_the_volatility_of_the_data_by_default(monkeypatch):
    """In 'gbm' mode the default noise_scale is 1: the simulated log returns have the standard
    deviation of the data's (0.01 a period here; standard error of the pooled estimate about
    0.00004 over 60 paths of 999 returns)."""
    import quantlite.monte_carlo as mc

    rng = np.random.default_rng(3)
    prices = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, 1000))))
    seen = []

    def fake_backtest(series, signal):
        seen.append(series.to_numpy())
        return {}

    monkeypatch.setattr(mc, "run_backtest", fake_backtest)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mc.run_monte_carlo_sims(prices, lambda i, p: 0, n_sims=60, mode="gbm", rng_seed=1)
    sims = np.concatenate([np.diff(np.log(s)) for s in seen])
    data_sd = np.diff(np.log(prices.to_numpy())).std(ddof=1)
    assert sims.std(ddof=1) == pytest.approx(data_sd, rel=0.02)


# --------------------------------------------------------------------------------------
# Charts that must load without mplfinance
# --------------------------------------------------------------------------------------

@checks("quantlite.visualisation.plot_ohlc")
def test_basic_charts_load_when_mplfinance_cannot():
    """mplfinance imports ``six`` without declaring it, so in an environment without ``six``
    it fails to load. Only the candlestick chart needs it: the module and its other charts
    must import, and plot_ohlc must say what to install."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "sys.modules['mplfinance'] = None\n"  # makes 'import mplfinance' raise ImportError
        "import matplotlib; matplotlib.use('Agg')\n"
        "import pandas as pd\n"
        "import quantlite.visualisation as v\n"
        "v.plot_time_series\n"
        "df = pd.DataFrame({'Open':[1.0],'High':[2.0],'Low':[0.5],'Close':[1.5]},\n"
        "                  index=pd.date_range('2024-01-01', periods=1))\n"
        "try:\n"
        "    v.plot_ohlc(df)\n"
        "except ImportError as exc:\n"
        "    print('IMPORT-ERROR', exc)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert "IMPORT-ERROR" in out.stdout and "pip install mplfinance six" in out.stdout


# --------------------------------------------------------------------------------------
# Data helpers shared by the sources
# --------------------------------------------------------------------------------------

@checks("quantlite.data.base.parse_period")
def test_parse_period_counts_days():
    """A year is 365 days and a month 30, as the docstring states."""
    from quantlite.data.base import parse_period

    assert parse_period("5y") == pd.Timedelta(days=5 * 365)
    assert parse_period("6mo") == pd.Timedelta(days=180)
    assert parse_period("90d") == pd.Timedelta(days=90)
    assert parse_period(None) is None
    with pytest.raises(ValueError, match="Unrecognised period"):
        parse_period("two weeks")


@checks("quantlite.data.base.restrict_window")
def test_restrict_window_is_inclusive_and_refuses_an_empty_window():
    """start and end are both kept; period counts back from the last row."""
    from quantlite.data.base import restrict_window

    idx = pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC")
    df = pd.DataFrame({"close": np.arange(10.0)}, index=idx)
    cut = restrict_window(df, start="2024-01-03", end="2024-01-05")
    assert cut["close"].tolist() == [2.0, 3.0, 4.0]
    assert restrict_window(df, period="3d")["close"].tolist() == [6.0, 7.0, 8.0, 9.0]
    assert restrict_window(df).equals(df)
    with pytest.raises(ValueError):
        restrict_window(df, start="2025-01-01")


@checks("quantlite.data.base.reject_unknown_options")
def test_reject_unknown_options_names_the_option_and_the_accepted_ones():
    from quantlite.data.base import reject_unknown_options

    reject_unknown_options("local", {}, ("start", "end"))
    with pytest.raises(TypeError, match=r"'colour'.*Accepted options: start, end"):
        reject_unknown_options("local", {"colour": 1}, ("start", "end"))
