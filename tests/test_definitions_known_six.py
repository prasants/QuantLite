"""Definition checks for six errors found on 4 December 2026 and fixed in 1.13.

Each expected value comes from a closed form, a published definition or a
simulation whose true answer is known by construction, never from the
library itself.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.stats import norm

# ---------------------------------------------------------------------------
# Barrier options: Reiner and Rubinstein (1991) closed forms, with the
# discrete-monitoring correction of Broadie, Glasserman and Kou (1997).
# ---------------------------------------------------------------------------


def _vanilla_call(s, k, t, r, v):
    d1 = (math.log(s / k) + (r + 0.5 * v * v) * t) / (v * math.sqrt(t))
    return s * norm.cdf(d1) - k * math.exp(-r * t) * norm.cdf(d1 - v * math.sqrt(t))


def _up_and_out_call(s, k, h, t, r, v):
    """Continuous monitoring, strike below barrier (Haug, 2007, section 4.17.1)."""
    lam = (r + 0.5 * v * v) / (v * v)
    sq = v * math.sqrt(t)
    x1 = math.log(s / h) / sq + lam * sq
    y1 = math.log(h / s) / sq + lam * sq
    y = math.log(h * h / (s * k)) / sq + lam * sq
    disc = k * math.exp(-r * t)
    up_and_in = (
        s * norm.cdf(x1) - disc * norm.cdf(x1 - sq)
        - s * (h / s) ** (2 * lam) * (norm.cdf(-y) - norm.cdf(-y1))
        + disc * (h / s) ** (2 * lam - 2) * (norm.cdf(-y + sq) - norm.cdf(-y1 + sq))
    )
    return _vanilla_call(s, k, t, r, v) - up_and_in


def _down_and_out_call(s, k, h, t, r, v):
    """Continuous monitoring, strike above barrier (Haug, 2007, section 4.17.1)."""
    lam = (r + 0.5 * v * v) / (v * v)
    sq = v * math.sqrt(t)
    y = math.log(h * h / (s * k)) / sq + lam * sq
    down_and_in = (
        s * (h / s) ** (2 * lam) * norm.cdf(y)
        - k * math.exp(-r * t) * (h / s) ** (2 * lam - 2) * norm.cdf(y - sq)
    )
    return _vanilla_call(s, k, t, r, v) - down_and_in


class TestBarrierOption:
    S, K, T, R, V, STEPS, SIMS = 100.0, 100.0, 1.0, 0.05, 0.2, 252, 400_000

    def shifted(self, h, up):
        shift = 0.5826 * self.V * math.sqrt(self.T / self.STEPS)
        return h * math.exp(shift if up else -shift)

    @pytest.mark.checks("quantlite.instruments.exotic_options.barrier_option_knock_out")
    def test_up_and_out_call_matches_the_closed_form(self):
        from quantlite.instruments.exotic_options import barrier_option_knock_out

        got = barrier_option_knock_out(
            self.S, self.K, 120.0, self.T, self.R, self.V, barrier_type="up-and-out",
            steps=self.STEPS, sims=self.SIMS, rng_seed=7,
        )
        want = _up_and_out_call(self.S, self.K, self.shifted(120.0, True), self.T, self.R, self.V)
        # Payoff is at most 20 and non-zero on few paths: its standard error
        # at 400,000 paths is about 0.006. Allow five of them.
        assert got == pytest.approx(want, abs=0.03)
        assert got < 2.0  # the plain call is worth 10.45

    @pytest.mark.checks("quantlite.instruments.exotic_options.barrier_option_knock_out")
    def test_down_and_out_call_matches_the_closed_form(self):
        from quantlite.instruments.exotic_options import barrier_option_knock_out

        got = barrier_option_knock_out(
            self.S, self.K, 90.0, self.T, self.R, self.V, barrier_type="down-and-out",
            steps=self.STEPS, sims=self.SIMS, rng_seed=7,
        )
        want = _down_and_out_call(self.S, self.K, self.shifted(90.0, False), self.T, self.R, self.V)
        # Standard error of a call payoff at 400,000 paths is about 0.02.
        assert got == pytest.approx(want, abs=0.08)

    @pytest.mark.checks("quantlite.instruments.exotic_options.barrier_option_knock_out")
    @pytest.mark.parametrize(("barrier_type", "h"), [("up-and-out", 1e6), ("down-and-out", 1e-6)])
    def test_a_barrier_never_reached_gives_the_plain_option(self, barrier_type, h):
        from quantlite.instruments.exotic_options import barrier_option_knock_out

        got = barrier_option_knock_out(
            self.S, self.K, h, self.T, self.R, self.V, barrier_type=barrier_type,
            steps=50, sims=self.SIMS, rng_seed=3,
        )
        assert got == pytest.approx(_vanilla_call(self.S, self.K, self.T, self.R, self.V), abs=0.1)

    @pytest.mark.checks("quantlite.instruments.exotic_options.barrier_option_knock_out")
    def test_spot_beyond_the_barrier_is_knocked_out_at_once(self):
        from quantlite.instruments.exotic_options import barrier_option_knock_out

        assert barrier_option_knock_out(100, 100, 90, 1, 0.05, 0.2, barrier_type="up-and-out") == 0.0
        assert barrier_option_knock_out(100, 100, 110, 1, 0.05, 0.2, barrier_type="down-and-out") == 0.0

    @pytest.mark.checks("quantlite.instruments.exotic_options.barrier_option_knock_out")
    @pytest.mark.checks("quantlite.instruments.exotic_options.asian_option_arithmetic")
    def test_unknown_options_are_refused(self):
        from quantlite.instruments.exotic_options import (
            asian_option_arithmetic,
            barrier_option_knock_out,
        )

        with pytest.raises(ValueError, match="barrier_type"):
            barrier_option_knock_out(100, 100, 120, 1, 0.05, 0.2, barrier_type="up_and_out")
        with pytest.raises(ValueError, match="option_type"):
            barrier_option_knock_out(100, 100, 80, 1, 0.05, 0.2, option_type="Call")
        with pytest.raises(ValueError, match="option_type"):
            asian_option_arithmetic(100, 100, 1, 0.05, 0.2, option_type="digital")


# ---------------------------------------------------------------------------
# Sharpe ratio: mean excess return over its standard deviation (Sharpe 1966,
# 1994), annualised by the square root of the periods per year.
# ---------------------------------------------------------------------------


class TestSharpeRatio:
    @staticmethod
    def series(seed=0, n=1500, mean=0.002, sd=0.05):
        return np.random.default_rng(seed).normal(mean, sd, n)

    @pytest.mark.checks("quantlite.metrics.sharpe_ratio")
    def test_matches_the_definition(self):
        from quantlite.metrics import sharpe_ratio

        r = self.series()
        want = np.mean(r) / np.std(r, ddof=1) * math.sqrt(252)
        assert sharpe_ratio(r) == pytest.approx(want, rel=1e-12)
        assert sharpe_ratio(r, freq=52) == pytest.approx(want * math.sqrt(52 / 252), rel=1e-12)

    @pytest.mark.checks("quantlite.metrics.sharpe_ratio")
    def test_risk_free_rate_is_subtracted_per_period(self):
        from quantlite.metrics import sharpe_ratio

        r = self.series(1)
        excess = r - 0.03 / 252
        want = np.mean(excess) / np.std(excess, ddof=1) * math.sqrt(252)
        assert sharpe_ratio(r, risk_free_rate=0.03) == pytest.approx(want, rel=1e-12)

    @pytest.mark.checks("quantlite.metrics.sharpe_ratio")
    def test_hand_computed_case(self):
        from quantlite.metrics import sharpe_ratio

        # Returns 1%, 3%: mean 2%, sample standard deviation sqrt(2)%.
        assert sharpe_ratio([0.01, 0.03], freq=1) == pytest.approx(0.02 / (0.01 * math.sqrt(2)))

    @pytest.mark.checks("quantlite.metrics.sharpe_ratio")
    def test_degenerate_inputs(self):
        from quantlite.metrics import sharpe_ratio

        assert math.isnan(sharpe_ratio([]))
        assert math.isnan(sharpe_ratio([0.01]))
        assert math.isnan(sharpe_ratio([0.01, 0.01, 0.01]))

    @pytest.mark.checks("quantlite.metrics.sharpe_ratio")
    @pytest.mark.checks("quantlite.pipeline.backtest")
    @pytest.mark.checks("quantlite.backtesting.engine.run_backtest")
    @pytest.mark.checks("quantlite.regime_integration.reporting.regime_tearsheet")
    @pytest.mark.checks("quantlite.resample.bootstrap_sharpe_distribution")
    @pytest.mark.checks("quantlite.honesty.honesty_check")
    def test_every_front_door_reports_the_same_sharpe_ratio(self):
        """One series, one Sharpe ratio, wherever the library reports it."""
        from quantlite.backtesting.engine import run_backtest
        from quantlite.honesty import honesty_check
        from quantlite.metrics import sharpe_ratio
        from quantlite.pipeline import backtest
        from quantlite.regime_integration.reporting import regime_tearsheet
        from quantlite.resample import bootstrap_sharpe_distribution

        r = self.series(2)
        want = np.mean(r) / np.std(r, ddof=1) * math.sqrt(252)
        idx = pd.bdate_range("2018-01-01", periods=len(r))
        frame = pd.DataFrame({"x": r}, index=idx)
        assert sharpe_ratio(r) == pytest.approx(want, rel=1e-12)
        assert backtest(frame, {"x": 1.0})["sharpe_ratio"] == pytest.approx(want, rel=1e-12)
        assert honesty_check(r, with_ci=False).sharpe == pytest.approx(want, rel=1e-12)
        boot = bootstrap_sharpe_distribution(r, n_samples=10, seed=0)
        assert boot["point_estimate"] == pytest.approx(want, rel=1e-12)
        tear = regime_tearsheet(r, np.zeros(len(r), dtype=int))
        assert tear["overall_metrics"]["sharpe_ratio"] == pytest.approx(want, rel=1e-12)
        # The engine: hold one asset whose price path has exactly these returns.
        prices = pd.DataFrame({"x": 100 * np.cumprod(1 + np.r_[0.0, r])},
                              index=pd.bdate_range("2018-01-01", periods=len(r) + 1))
        result = run_backtest(prices, lambda ctx: {"x": 1.0})
        held = result.portfolio_value.pct_change().to_numpy()[1:].copy()
        # the first period runs from the initial capital, so it carries the opening costs
        held[0] = result.portfolio_value.iloc[1] / result.metrics["initial_capital"] - 1
        engine_want = np.mean(held) / np.std(held, ddof=1) * math.sqrt(252)
        assert result.metrics["sharpe_ratio"] == pytest.approx(engine_want, rel=1e-9)

    @pytest.mark.checks("quantlite.backtesting.engine.run_backtest")
    def test_engine_annualised_return_is_the_compound_return(self):
        from quantlite.backtesting.engine import run_backtest

        r = self.series(3)
        prices = pd.DataFrame({"x": 100 * np.cumprod(1 + np.r_[0.0, r])},
                              index=pd.bdate_range("2018-01-01", periods=len(r) + 1))
        result = run_backtest(prices, lambda ctx: {"x": 1.0})
        held = result.portfolio_value.pct_change().to_numpy()[1:].copy()
        held[0] = result.portfolio_value.iloc[1] / result.metrics["initial_capital"] - 1
        want = np.prod(1 + held) ** (252 / len(held)) - 1
        assert result.metrics["annualised_return"] == pytest.approx(want, rel=1e-9)
        # so it compounds to the total return over the periods held
        total = result.metrics["total_return"]
        assert want == pytest.approx((1 + total) ** (252 / len(held)) - 1, rel=1e-9)


# ---------------------------------------------------------------------------
# Sortino ratio: target downside deviation over all observations (Sortino and
# van der Meer 1991; Sortino and Price 1994).
# ---------------------------------------------------------------------------


class TestSortinoRatio:
    @pytest.mark.checks("quantlite.risk.metrics.sortino_ratio")
    def test_hand_computed_case(self):
        from quantlite.risk.metrics import sortino_ratio

        # Four periods: +2%, -1%, +3%, -2%. Mean 0.5%. Squared shortfalls
        # 0, 1e-4, 0, 4e-4: mean 1.25e-4 over all four periods.
        want = 0.005 / math.sqrt(1.25e-4)
        assert sortino_ratio([0.02, -0.01, 0.03, -0.02], freq=1) == pytest.approx(want, rel=1e-12)

    @pytest.mark.checks("quantlite.risk.metrics.sortino_ratio")
    @pytest.mark.checks("quantlite.portfolio.walkforward.sortino_score")
    def test_matches_the_definition_on_a_long_series(self):
        from quantlite.portfolio.walkforward import sortino_score
        from quantlite.risk.metrics import sortino_ratio

        r = np.random.default_rng(0).normal(0.0005, 0.01, 100_000)
        downside = math.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
        want = np.mean(r) / downside * math.sqrt(252)
        assert sortino_ratio(r) == pytest.approx(want, rel=1e-12)
        assert sortino_score(r) == pytest.approx(want, rel=1e-12)

    @pytest.mark.checks("quantlite.risk.metrics.sortino_ratio")
    def test_symmetric_returns_give_sortino_of_root_two_times_sharpe(self):
        """For returns symmetric about zero-ish mean, downside deviation is sd / sqrt(2)."""
        from quantlite.metrics import sharpe_ratio
        from quantlite.risk.metrics import sortino_ratio

        r = np.random.default_rng(1).normal(0.0, 0.01, 400_000) + 0.0002
        # Exact only for zero mean; the small mean moves the ratio by a few percent.
        assert sortino_ratio(r) / sharpe_ratio(r) == pytest.approx(math.sqrt(2), rel=0.05)

    @pytest.mark.checks("quantlite.risk.metrics.sortino_ratio")
    def test_target_is_the_risk_free_rate(self):
        from quantlite.risk.metrics import sortino_ratio

        r = np.array([0.02, -0.01, 0.03, -0.02])
        excess = r - 0.05 / 4
        want = np.mean(excess) / math.sqrt(np.mean(np.minimum(excess, 0) ** 2)) * 2.0
        assert sortino_ratio(r, risk_free_rate=0.05, freq=4) == pytest.approx(want, rel=1e-12)

    @pytest.mark.checks("quantlite.risk.metrics.sortino_ratio")
    def test_edges(self):
        from quantlite.risk.metrics import sortino_ratio

        assert sortino_ratio([0.01, 0.02]) == float("inf")
        assert math.isnan(sortino_ratio([]))
        assert math.isnan(sortino_ratio([0.0, 0.0]))


# ---------------------------------------------------------------------------
# Kelly criterion (Kelly 1956): the fraction that maximises expected log growth.
# ---------------------------------------------------------------------------


class TestKelly:
    @pytest.mark.checks("quantlite.ergodicity.kelly_fraction")
    @pytest.mark.checks("quantlite.portfolio.optimisation.kelly_criterion")
    @pytest.mark.checks("quantlite.portfolio.optimisation.half_kelly")
    def test_coin_closed_form_and_agreement(self):
        """A coin paying +a or -b with equal odds has f* = (a - b) / (2ab)."""
        from quantlite.ergodicity import kelly_fraction
        from quantlite.portfolio.optimisation import half_kelly, kelly_criterion

        coin = np.array([0.2, -0.1] * 500)
        want = (0.2 - 0.1) / (2 * 0.2 * 0.1)  # 2.5
        assert kelly_fraction(coin) == pytest.approx(want, abs=1e-6)
        assert kelly_criterion(coin) == pytest.approx(want, abs=1e-6)
        assert half_kelly(coin) == pytest.approx(want / 2, abs=1e-6)
        # The classic formula in units of the stake: p - q / b with b = 2,
        # times one over the loss per unit staked (0.1).
        assert kelly_criterion(win_prob=0.5, win_loss_ratio=2.0) / 0.1 == pytest.approx(want)

    @pytest.mark.checks("quantlite.portfolio.optimisation.kelly_criterion")
    def test_continuous_approximation_is_mean_over_variance(self):
        from quantlite.portfolio.optimisation import kelly_criterion

        coin = np.array([0.2, -0.1] * 500)
        want = np.mean(coin) / np.var(coin, ddof=1)
        assert kelly_criterion(coin, method="continuous") == pytest.approx(want, rel=1e-12)

    @pytest.mark.checks("quantlite.ergodicity.kelly_fraction")
    def test_first_order_condition_holds_at_the_optimum(self):
        """At f*, the mean of r / (1 + f* r) is zero."""
        from quantlite.ergodicity import kelly_fraction

        r = np.random.default_rng(0).normal(0.0005, 0.005, 5000)
        f = kelly_fraction(r)
        assert f > 10  # the old search stopped at 3
        assert abs(np.mean(r / (1 + f * r))) < 1e-8

    @pytest.mark.checks("quantlite.ergodicity.kelly_fraction")
    @pytest.mark.checks("quantlite.ergodicity.ruin.ruin_check")
    def test_agrees_with_the_ruin_calculator(self):
        from quantlite.ergodicity import kelly_fraction
        from quantlite.ergodicity.ruin import ruin_check

        r = np.random.default_rng(1).normal(0.0004, 0.01, 4000)
        report = ruin_check(r, leverage=1.0, n_paths=100, seed=0)
        assert kelly_fraction(r) == pytest.approx(report.growth_optimal_leverage, rel=1e-5)

    @pytest.mark.checks("quantlite.ergodicity.kelly_fraction")
    def test_short_and_risk_free(self):
        from quantlite.ergodicity import kelly_fraction

        coin = np.array([0.2, -0.1] * 500)
        assert kelly_fraction(-coin) == pytest.approx(-2.5, abs=1e-6)
        # Excess returns +19%, -11%: f* = (a - b) / (2ab).
        assert kelly_fraction(coin, risk_free=0.01) == pytest.approx(0.08 / (2 * 0.19 * 0.11), abs=1e-6)

    @pytest.mark.checks("quantlite.ergodicity.kelly_fraction")
    def test_samples_that_set_no_limit(self):
        from quantlite.ergodicity import kelly_fraction

        assert kelly_fraction([0.01, 0.02, 0.0]) == math.inf
        assert kelly_fraction([-0.01, -0.02]) == -math.inf
        assert kelly_fraction([0.0, 0.0]) == 0.0
        with pytest.raises(ValueError, match="empty"):
            kelly_fraction([])

    @pytest.mark.checks("quantlite.portfolio.optimisation.kelly_criterion")
    @pytest.mark.parametrize(("kwargs", "match"), [
        ({}, "give returns"),
        ({"win_prob": 0.6}, "both"),
        ({"win_prob": 1.2, "win_loss_ratio": 1.0}, "win_prob"),
        ({"win_prob": 0.6, "win_loss_ratio": 0.0}, "win_loss_ratio"),
        ({"returns": [0.1, -0.1], "method": "exact"}, "method"),
    ])
    def test_refusals(self, kwargs, match):
        from quantlite.portfolio.optimisation import kelly_criterion

        with pytest.raises(ValueError, match=match):
            kelly_criterion(**kwargs)


# ---------------------------------------------------------------------------
# CoVaR. Adrian and Brunnermeier (2016): B's quantile given A at its VaR, by
# quantile regression. Girardi and Ergun (2013): given A at or below its VaR.
# For standard normals correlated at rho, B given A = a is N(rho a, 1 - rho^2).
# ---------------------------------------------------------------------------


class TestCoVaR:
    RHO, ALPHA, N = 0.5, 0.05, 400_000

    @pytest.fixture(scope="class")
    def pair(self):
        rng = np.random.default_rng(1)
        a = rng.standard_normal(self.N)
        b = self.RHO * a + math.sqrt(1 - self.RHO**2) * rng.standard_normal(self.N)
        return a, b

    @pytest.mark.checks("quantlite.contagion.covar")
    @pytest.mark.checks("quantlite.contagion.delta_covar")
    def test_regression_method_is_the_conditional_quantile(self, pair):
        from quantlite.contagion import covar, delta_covar

        a, b = pair
        z = norm.ppf(self.ALPHA)
        want = self.RHO * z + math.sqrt(1 - self.RHO**2) * z  # -2.247
        got = covar(a, b, self.ALPHA, method="regression")
        # Sampling error of a 5% quantile regression at this size is about 0.005.
        assert got["covar"] == pytest.approx(want, abs=0.03)
        assert got["delta_covar"] == pytest.approx(self.RHO * z, abs=0.02)  # -0.822
        assert delta_covar(a, b, self.ALPHA, method="regression") == got["delta_covar"]

    @pytest.mark.checks("quantlite.contagion.covar")
    def test_quantile_method_conditions_on_distress_at_or_below_var(self, pair):
        from quantlite.contagion import covar

        a, b = pair
        want = np.percentile(b[a <= np.percentile(a, 5)], 5)
        assert covar(a, b, self.ALPHA)["covar"] == pytest.approx(want, rel=1e-12)
        assert covar(a, b, self.ALPHA)["delta_covar"] < 0  # losses are negative

    @pytest.mark.checks("quantlite.contagion.covar")
    def test_quantile_regression_solves_the_check_loss(self):
        """Against the exact linear programme for the same loss, on a small sample."""
        from scipy.optimize import linprog

        from quantlite.contagion import _quantile_regression

        rng = np.random.default_rng(2)
        n, q = 300, 0.1
        x = rng.standard_normal(n)
        y = 0.3 + 0.7 * x + rng.standard_t(4, n)
        # minimise q * sum(u) + (1 - q) * sum(v)  s.t.  a + b x + u - v = y,  u, v >= 0
        c = np.r_[0.0, 0.0, np.full(n, q), np.full(n, 1 - q)]
        a_eq = np.column_stack([np.ones(n), x, np.eye(n), -np.eye(n)])
        lp = linprog(c, A_eq=a_eq, b_eq=y, bounds=[(None, None)] * 2 + [(0, None)] * (2 * n))
        intercept, slope = _quantile_regression(x, y, q)
        resid = y - intercept - slope * x
        loss = float(np.sum(resid * (q - (resid < 0))))
        assert loss == pytest.approx(lp.fun, rel=1e-6)

    @pytest.mark.checks("quantlite.contagion.covar")
    def test_independent_assets_have_no_delta(self):
        from quantlite.contagion import covar

        rng = np.random.default_rng(3)
        a, b = rng.standard_normal(200_000), rng.standard_normal(200_000)
        got = covar(a, b, 0.05, method="regression")
        assert got["delta_covar"] == pytest.approx(0.0, abs=0.03)
        assert got["covar"] == pytest.approx(norm.ppf(0.05), abs=0.03)

    @pytest.mark.checks("quantlite.contagion.covar")
    @pytest.mark.parametrize(("a", "b", "kwargs", "match"), [
        ([0.1, 0.2], [0.1], {}, "same length"),
        ([0.1, np.nan, 0.2], [0.1, 0.2, 0.3], {}, "NaN"),
        ([0.1, 0.2, 0.3], [0.1, 0.2, 0.3], {"alpha": 1.5}, "alpha"),
        ([0.1, 0.2, 0.3], [0.1, 0.2, 0.3], {"method": "ols"}, "Unknown method"),
        ([0.1, 0.1, 0.1], [0.1, 0.2, 0.3], {"method": "regression"}, "constant"),
    ])
    def test_refusals(self, a, b, kwargs, match):
        from quantlite.contagion import covar

        with pytest.raises(ValueError, match=match):
            covar(a, b, **kwargs)


# ---------------------------------------------------------------------------
# Granger causality (Granger 1969): joint F-test on the other series' lags.
# ---------------------------------------------------------------------------


class TestGrangerCausality:
    @pytest.mark.checks("quantlite.contagion.granger_causality")
    def test_f_statistic_recomputed_by_hand(self):
        from quantlite.contagion import granger_causality

        rng = np.random.default_rng(0)
        x = rng.standard_normal(300)
        y = rng.standard_normal(300)
        y[2:] += 0.3 * x[:-2]
        lag, n = 3, 297
        target = y[lag:]
        own = np.column_stack([y[lag - k: lag - k + n] for k in (1, 2, 3)])
        other = np.column_stack([x[lag - k: lag - k + n] for k in (1, 2, 3)])
        restricted = np.column_stack([np.ones(n), own])
        full = np.column_stack([restricted, other])
        ssr_r = np.sum((target - restricted @ np.linalg.lstsq(restricted, target, rcond=None)[0]) ** 2)
        ssr_u = np.sum((target - full @ np.linalg.lstsq(full, target, rcond=None)[0]) ** 2)
        f = ((ssr_r - ssr_u) / lag) / (ssr_u / (n - 7))
        got = granger_causality(x, y, max_lag=3)["a_to_b"]
        assert got["f_statistic"] == pytest.approx(f, rel=1e-9)
        assert got["p_value"] == pytest.approx(stats.f.sf(f, lag, n - 7), rel=1e-9)
        assert got["lag"] == got["optimal_lag"] == 3 and got["p_value"] < 0.001

    @pytest.mark.checks("quantlite.contagion.granger_causality")
    def test_false_alarm_rate_on_independent_noise_is_nominal(self):
        from quantlite.contagion import granger_causality

        rng = np.random.default_rng(1)
        pvals = np.array([
            granger_causality(rng.standard_normal(300), rng.standard_normal(300), 5)["a_to_b"]["p_value"]
            for _ in range(800)
        ])
        # 800 trials at a true rate of 5%: standard error 0.8%. The old lag
        # search gave 8% to 10%.
        assert np.mean(pvals < 0.05) == pytest.approx(0.05, abs=0.025)

    @pytest.mark.checks("quantlite.contagion.granger_causality")
    def test_direction(self):
        from quantlite.contagion import granger_causality

        rng = np.random.default_rng(2)
        x = rng.standard_normal(1000)
        y = rng.standard_normal(1000)
        y[1:] += 0.4 * x[:-1]
        got = granger_causality(x, y, max_lag=2)
        assert got["a_to_b"]["p_value"] < 1e-6
        assert got["b_to_a"]["p_value"] > 0.01
        assert got["a_to_b"]["direction"] == "a_to_b"

    @pytest.mark.checks("quantlite.contagion.granger_causality")
    @pytest.mark.parametrize(("n", "lag", "match"), [(10, 5, "too few"), (50, 0, "max_lag")])
    def test_refusals(self, n, lag, match):
        from quantlite.contagion import granger_causality

        rng = np.random.default_rng(3)
        with pytest.raises(ValueError, match=match):
            granger_causality(rng.standard_normal(n), rng.standard_normal(n), lag)


# ---------------------------------------------------------------------------
# honesty_check: with several strategies tried, the track record is judged
# against the luck benchmark (Bailey and Lopez de Prado 2014), not against zero.
# ---------------------------------------------------------------------------


class TestHonestyUnderSelection:
    @staticmethod
    def best_of(trials, n, seed, skill=0.0):
        m = np.random.default_rng(seed).normal(0, 0.01, (trials, n))
        m[0] += skill
        return m[np.argmax(m.mean(1) / m.std(1, ddof=1))]

    @pytest.mark.checks("quantlite.honesty.honesty_check")
    def test_the_best_of_twenty_noise_strategies_is_rarely_called_supported(self):
        from quantlite.honesty import honesty_check

        reps = 300
        hits = sum(
            "supports" in honesty_check(self.best_of(20, 500, 1000 + k), n_trials=20,
                                        with_ci=False).verdict
            for k in range(reps)
        )
        # Before 1.13 this was 40%. A 5% test allows about 5%; 300 trials
        # at 5% have a standard error of 1.3%.
        assert hits / reps <= 0.09

    @pytest.mark.checks("quantlite.honesty.honesty_check")
    def test_a_real_edge_among_twenty_is_still_recognised(self):
        from quantlite.honesty import honesty_check

        reps = 200
        hits = sum(
            "supports" in honesty_check(self.best_of(20, 1000, 5000 + k, skill=0.00126),
                                        n_trials=20, with_ci=False).verdict
            for k in range(reps)
        )
        assert hits / reps >= 0.5

    @pytest.mark.checks("quantlite.honesty.honesty_check")
    def test_supported_means_the_deflated_probability_clears_the_confidence(self):
        from quantlite.honesty import honesty_check

        for k in range(60):
            r = honesty_check(self.best_of(20, 750, 9000 + k, skill=0.0012), n_trials=20,
                              with_ci=False)
            assert ("supports" in r.verdict) == (r.dsr >= r.confidence - 1e-9), (k, r.dsr)
            assert r.hurdle_sharpe == pytest.approx(max(r.benchmark_sharpe, r.luck_sharpe))

    @pytest.mark.checks("quantlite.honesty.honesty_check")
    def test_one_trial_is_judged_against_the_benchmark_as_before(self):
        from quantlite.honesty import honesty_check

        r = honesty_check(np.random.default_rng(3).normal(0.001, 0.01, 800), with_ci=False)
        assert r.hurdle_sharpe == r.benchmark_sharpe == 0.0
        assert "luck benchmark" not in r.summary()


class TestCausalNetwork:
    """A network of pairwise tests judged together (Holm, 1979; Benjamini and Hochberg, 1995)."""

    @pytest.mark.checks("quantlite.contagion.causal_network")
    def test_each_correction_against_a_hand_worked_family(self):
        """Five p-values at level 0.05. Bonferroni: p < 0.01. Holm: 0.001 < 0.05/5,
        0.011 < 0.05/4, 0.02 fails 0.05/3 and the rule stops. Benjamini-Hochberg: the largest
        rank k with p_(k) <= 0.05 k / 5 is 4 (0.04 <= 0.04), so the four smallest pass."""
        from quantlite.contagion import _significant

        p = [0.02, 0.001, 0.04, 0.011, 0.5]
        assert _significant(p, 0.05, "none").tolist() == [True, True, True, True, False]
        assert _significant(p, 0.05, "bonferroni").tolist() == [False, True, False, False, False]
        assert _significant(p, 0.05, "holm").tolist() == [False, True, False, True, False]
        assert _significant(p, 0.05, "fdr_bh").tolist() == [True, True, True, True, False]
        assert _significant([], 0.05, "holm").tolist() == []

    @pytest.mark.checks("quantlite.contagion.causal_network")
    def test_unrelated_series_rarely_show_an_edge(self):
        """Six independent series, 30 tests. Holm's rule bounds the chance of any false edge at
        5%; over 60 samples a true 5% rate gives 8 or more hits about one time in 100. Each test
        on its own (the rule before 1.13) shows an edge in most samples."""
        from quantlite.contagion import causal_network

        holm = alone = 0
        for seed in range(60):
            df = pd.DataFrame(np.random.default_rng(seed).standard_normal((250, 6)))
            holm += bool(causal_network(df, max_lag=1)["edges"])
            alone += bool(causal_network(df, max_lag=1, correction="none")["edges"])
        assert holm <= 7
        assert alone >= 36

    @pytest.mark.checks("quantlite.contagion.causal_network")
    def test_a_real_lead_is_found_with_its_direction(self):
        """Series 0 leads series 1 by one period; the edge runs from 0 to 1 and not back."""
        from quantlite.contagion import causal_network

        z = np.random.default_rng(4).standard_normal((400, 4))
        z[1:, 1] += 0.5 * z[:-1, 0]
        net = causal_network(pd.DataFrame(z, columns=list("abcd")), max_lag=1)
        assert [(s, t) for s, t, _, _ in net["edges"]] == [("a", "b")]
        assert net["adjacency_matrix"][0, 1] == 1.0 and net["adjacency_matrix"].sum() == 1.0
        assert net["n_tests"] == 12 and net["correction"] == "holm"
        assert np.isnan(np.diag(net["p_values"])).all()
        assert net["p_values"][0, 1] == net["edges"][0][2]

    @pytest.mark.checks("quantlite.contagion.causal_network")
    def test_bad_options_raise(self):
        from quantlite.contagion import causal_network

        df = pd.DataFrame(np.random.default_rng(0).standard_normal((100, 3)))
        with pytest.raises(ValueError, match="Unknown correction"):
            causal_network(df, correction="sidak")
        with pytest.raises(ValueError, match="significance"):
            causal_network(df, significance=1.5)
