"""Tests for quantlite.honesty."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quantlite.forensics import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
)
from quantlite.honesty import HonestyReport, honesty_check


def returns(mean, std, n, seed):
    return np.random.RandomState(seed).normal(mean, std, n)


@pytest.fixture
def strong():
    # Roughly Sharpe 1.6 annualised over five years.
    return returns(0.001, 0.01, 1260, 0)


@pytest.fixture
def weak():
    # Roughly Sharpe 0.16 annualised: real, tiny, and unprovable in a year.
    return returns(0.0001, 0.01, 252, 1)


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------

class TestVerdicts:
    def test_strong_record_is_supported(self, strong):
        r = honesty_check(strong, seed=0)
        assert r.sharpe > 1.0
        assert r.psr > 0.95
        assert r.years_more_needed == 0.0
        assert r.verdict.startswith("Verdict: the track record supports")

    def test_weak_record_needs_more_years(self, weak):
        r = honesty_check(weak, seed=0)
        assert r.years_more_needed > 0
        assert "more years" in r.verdict

    def test_best_of_many_noise_trials_sits_at_the_luck_benchmark(self):
        # The best of 40 zero-edge trials is, by construction, about what
        # luck predicts: its Sharpe lands near the expected maximum and
        # its deflated probability near one half. That is the statistic
        # working, not failing.
        rng = np.random.RandomState(7)
        trials = rng.normal(0.0, 0.01, (40, 500))
        sharpes = trials.mean(axis=1) / trials.std(axis=1, ddof=1)
        best = trials[np.argmax(sharpes)]
        r = honesty_check(best, n_trials=40, seed=0, with_ci=False)
        assert r.sharpe > 0
        assert abs(r.sharpe - r.luck_sharpe) / r.luck_sharpe < 0.4
        assert 0.2 < r.dsr < 0.8
        assert r.dsr < r.psr - 0.3  # the deflation is large and visible

    def test_good_but_not_best_of_many_trials_is_luck(self):
        # A strategy that looked good among forty tried, but was not the
        # best, sits below the luck benchmark. The verdict says so.
        rng = np.random.RandomState(7)
        trials = rng.normal(0.0, 0.01, (40, 500))
        sharpes = trials.mean(axis=1) / trials.std(axis=1, ddof=1)
        fourth_best = trials[np.argsort(sharpes)[-4]]
        r = honesty_check(fourth_best, n_trials=40, seed=0, with_ci=False)
        assert r.sharpe > 0
        assert r.luck_sharpe > r.sharpe
        assert r.dsr < 0.5
        assert "luck" in r.verdict

    def test_negative_sharpe_has_nothing_to_defend(self):
        r = honesty_check(returns(-0.001, 0.01, 500, 3), seed=0)
        assert "nothing to defend" in r.verdict

    def test_overfit_population_is_called_overfit(self):
        # Pure noise trials: in-sample rank says nothing about out-of-
        # sample rank, so PBO sits near one half or above.
        rng = np.random.RandomState(9)
        trials = rng.normal(0.0, 0.01, (12, 400))
        best = trials[np.argmax(trials.mean(axis=1))]
        r = honesty_check(best, trial_returns=trials, seed=0, with_ci=False)
        assert 0.0 <= r.pbo <= 1.0
        assert r.pbo_combinations == 252  # C(10, 5)
        assert r.n_trials == 12


# ---------------------------------------------------------------------------
# Units and arithmetic
# ---------------------------------------------------------------------------

class TestArithmetic:
    def test_sharpe_is_annualised(self, strong):
        r = honesty_check(strong, freq=252, with_ci=False)
        expected = strong.mean() / strong.std(ddof=1) * math.sqrt(252)
        assert r.sharpe == pytest.approx(expected, rel=1e-12)
        assert r.years == pytest.approx(1260 / 252)

    def test_psr_matches_forensics_in_per_period_units(self, strong):
        r = honesty_check(strong, with_ci=False)
        from scipy import stats
        sr_pp = strong.mean() / strong.std(ddof=1)
        expected = probabilistic_sharpe_ratio(
            sr_pp, 0.0, len(strong), stats.skew(strong), stats.kurtosis(strong, fisher=False)
        )
        assert r.psr == pytest.approx(expected, rel=1e-12)

    def test_single_trial_dsr_equals_psr(self, strong):
        r = honesty_check(strong, n_trials=1, with_ci=False)
        assert r.dsr == r.psr
        assert math.isnan(r.luck_sharpe)

    def test_benchmark_is_annualised(self, strong):
        low = honesty_check(strong, benchmark_sharpe=0.0, with_ci=False)
        high = honesty_check(strong, benchmark_sharpe=1.0, with_ci=False)
        assert high.psr < low.psr

    def test_zero_sharpe_against_zero_benchmark_is_undefined_not_a_crash(self):
        arr = returns(0.0, 0.01, 500, 4)
        arr = arr - arr.mean()  # Sharpe exactly zero
        r = honesty_check(arr, with_ci=False)
        assert r.sharpe == pytest.approx(0.0, abs=1e-12)
        assert math.isinf(r.min_track_record_years)
        assert any("undefined" in n for n in r.notes)
        assert "undefined" not in r.verdict  # verdict is the nothing-to-defend case
        assert "nothing to defend" in r.verdict


# ---------------------------------------------------------------------------
# The forensics extraction and the single-trial fix
# ---------------------------------------------------------------------------

class TestExpectedMaxSharpe:
    def test_one_trial_is_zero(self):
        assert expected_max_sharpe(1, 500) == 0.0

    def test_grows_with_trials(self):
        a = expected_max_sharpe(2, 500)
        b = expected_max_sharpe(40, 500)
        c = expected_max_sharpe(400, 500)
        assert 0 < a < b < c

    def test_single_trial_dsr_equals_psr_against_zero(self):
        # Before the fix, n_trials=1 evaluated norm.ppf(0) and returned 1.0
        # for any strategy.
        assert deflated_sharpe_ratio(0.05, 1, 500) == pytest.approx(
            probabilistic_sharpe_ratio(0.05, 0.0, 500), rel=1e-12
        )
        assert deflated_sharpe_ratio(-0.05, 1, 500) < 0.5

    @pytest.mark.parametrize("bad", [0, -1])
    def test_bad_trials_raise(self, bad):
        with pytest.raises(ValueError, match="n_trials"):
            expected_max_sharpe(bad, 500)


# ---------------------------------------------------------------------------
# Inputs accepted
# ---------------------------------------------------------------------------

class TestInputs:
    def test_accepts_series(self, strong):
        s = pd.Series(strong, index=pd.date_range("2020-01-01", periods=len(strong)))
        assert honesty_check(s, with_ci=False).n_obs == len(strong)

    def test_accepts_engine_backtest_result(self, strong):
        from quantlite.backtesting import BacktestResult

        pv = pd.Series(np.cumprod(1 + strong))
        result = BacktestResult(
            portfolio_value=pv,
            weights_over_time=pd.DataFrame(),
            trades=[],
            metrics={},
            drawdown_series=pd.Series(dtype=float),
        )
        r = honesty_check(result, with_ci=False)
        assert r.n_obs == len(strong) - 1

    def test_accepts_pipeline_dict(self, strong):
        r = honesty_check({"returns": pd.Series(strong)}, with_ci=False)
        assert r.n_obs == len(strong)

    def test_dict_without_returns_raises(self):
        with pytest.raises(ValueError, match="'returns'"):
            honesty_check({"equity_curve": [1, 2, 3]})


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestValidation:
    @pytest.mark.parametrize("bad", [0, -3, 2.5])
    def test_bad_n_trials_raises(self, strong, bad):
        with pytest.raises(ValueError, match="n_trials"):
            honesty_check(strong, n_trials=bad)

    def test_too_few_observations_raises(self):
        with pytest.raises(ValueError, match="too few"):
            honesty_check(returns(0.001, 0.01, 29, 0))

    def test_nan_raises_and_dropna_is_explicit(self, strong):
        with_nan = strong.copy()
        with_nan[5] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            honesty_check(with_nan)
        assert honesty_check(with_nan, dropna=True, with_ci=False).n_obs == len(strong) - 1

    def test_constant_raises(self):
        with pytest.raises(ValueError, match="constant"):
            honesty_check(np.full(100, 0.001))

    def test_unequal_trial_lengths_raise(self, strong):
        trials = [returns(0, 0.01, 200, 1), returns(0, 0.01, 199, 2)]
        with pytest.raises(ValueError, match="unequal"):
            honesty_check(strong, trial_returns=trials)

    def test_single_trial_with_pbo_raises(self, strong):
        with pytest.raises(ValueError, match="at least two trials"):
            honesty_check(strong, trial_returns=[returns(0, 0.01, 200, 1)])

    def test_trial_count_mismatch_is_noted(self, strong):
        trials = np.random.RandomState(2).normal(0, 0.01, (4, 200))
        r = honesty_check(strong, n_trials=9, trial_returns=trials, with_ci=False)
        assert r.n_trials == 4
        assert any("supplied series decide" in n for n in r.notes)

    def test_bad_confidence_raises(self, strong):
        with pytest.raises(ValueError, match="confidence"):
            honesty_check(strong, confidence=1.0)


# ---------------------------------------------------------------------------
# Result behaviour
# ---------------------------------------------------------------------------

class TestResult:
    def test_ci_brackets_sharpe(self, strong):
        r = honesty_check(strong, n_bootstrap=200, seed=3)
        assert r.sharpe_ci_lower <= r.sharpe <= r.sharpe_ci_upper
        assert "bootstrap interval" in r.summary()

    def test_ci_absent_when_disabled(self, strong):
        r = honesty_check(strong, with_ci=False)
        assert math.isnan(r.sharpe_ci_lower)
        assert "bootstrap" not in r.summary()

    def test_explain_starts_with_verdict(self, strong):
        text = honesty_check(strong, with_ci=False).explain()
        assert text.startswith("Verdict:")

    def test_frozen(self, strong):
        r = honesty_check(strong, with_ci=False)
        with pytest.raises(AttributeError):
            r.sharpe = 0.0

    def test_root_lazy_import(self):
        import quantlite

        assert quantlite.honesty_check is honesty_check
        assert quantlite.HonestyReport is HonestyReport

    def test_tearsheet_carries_honesty(self, strong):
        from quantlite.pipeline import tearsheet

        s = pd.Series(strong[:500], index=pd.date_range("2021-01-01", periods=500))
        equity = (1 + s).cumprod()
        fake = {
            "returns": s,
            "equity_curve": equity,
            "total_return": float(equity.iloc[-1] - 1),
            "annualised_return": 0.1,
            "annualised_volatility": 0.2,
            "sharpe_ratio": 0.5,
            "max_drawdown": -0.1,
        }
        ts = tearsheet(fake)
        assert "honesty" in ts
        assert ts["honesty"].startswith("Verdict:")


class TestLuckFromTrials:
    def test_trials_supply_the_dispersion(self, strong):
        rng = np.random.default_rng(12)
        trials = rng.normal(0.0002, 0.01, (15, 400))
        with_trials = honesty_check(strong, trial_returns=trials, with_ci=False)
        theory = honesty_check(strong, n_trials=15, with_ci=False)
        assert with_trials.luck_basis == "trials"
        assert theory.luck_basis == "theory"
        assert with_trials.luck_sharpe != pytest.approx(theory.luck_sharpe)
        assert "trials' Sharpe ratios spread" in with_trials.summary()
        assert "if none of them had any skill" in theory.summary()

    def test_constant_trial_raises_by_position(self, strong):
        trials = np.random.default_rng(1).normal(0, 0.01, (4, 200))
        trials[2] = 0.001
        with pytest.raises(ValueError, match="trial 2 has constant returns"):
            honesty_check(strong, trial_returns=trials)

    def test_identical_trials_add_no_luck(self, strong):
        one = np.random.default_rng(2).normal(0.0003, 0.01, 300)
        r = honesty_check(strong, trial_returns=np.vstack([one] * 5), with_ci=False)
        assert r.luck_sharpe == pytest.approx(0.0, abs=1e-12)
        assert r.dsr == pytest.approx(r.psr, rel=1e-12)
        assert any("added no luck" in n for n in r.notes)
