"""Tests for quantlite.ergodicity.ruin."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from quantlite.ergodicity.ruin import RuinReport, ruin_check


@pytest.fixture
def two_point():
    # +20% or -10% with equal frequency. Growth per period at leverage L is
    # 0.5 log(1 + 0.2L) + 0.5 log(1 - 0.1L), maximised where
    # 0.1 / (1 + 0.2L) = 0.05 / (1 - 0.1L), so L = 2.5, and zero where
    # (1 + 0.2L)(1 - 0.1L) = 1, so L = 5. Both by hand, no fitting.
    return np.tile([0.2, -0.1], 100)


@pytest.fixture
def short_vol():
    # The short-volatility signature: steady small gains, rare crashes
    # that arrive in clusters of three days.
    rng = np.random.default_rng(5)
    n = 2520
    r = np.full(n, 0.0012) + rng.normal(0, 0.002, n)
    for d in rng.choice(np.arange(20, n - 20), 12, replace=False):
        r[d:d + 3] = [-0.08, -0.05, -0.04]
    return r


class TestClosedForms:
    def test_growth_optimal_leverage_is_two_and_a_half(self, two_point):
        r = ruin_check(two_point, freq=1, seed=1)
        assert r.growth_optimal_leverage == pytest.approx(2.5, abs=1e-6)

    def test_growth_turns_negative_at_five(self, two_point):
        r = ruin_check(two_point, freq=1, seed=1)
        assert r.zero_growth_leverage == pytest.approx(5.0, abs=1e-6)

    def test_time_average_growth_matches_the_formula(self, two_point):
        for lev in (1.0, 2.5, 4.0):
            r = ruin_check(two_point, leverage=lev, freq=1, seed=1)
            g = 0.5 * math.log(1 + 0.2 * lev) + 0.5 * math.log(1 - 0.1 * lev)
            assert r.time_average_growth == pytest.approx(math.expm1(g), rel=1e-9)

    def test_growth_is_symmetric_about_the_optimum(self, two_point):
        # (1 + 0.2L)(1 - 0.1L) is a parabola centred on 2.5, so 1x and 4x
        # grow at exactly the same rate.
        a = ruin_check(two_point, leverage=1.0, freq=1, seed=1)
        b = ruin_check(two_point, leverage=4.0, freq=1, seed=1)
        assert a.time_average_growth == pytest.approx(b.time_average_growth, rel=1e-12)

    def test_ensemble_growth_is_the_arithmetic_mean_compounded(self, two_point):
        r = ruin_check(two_point, leverage=2.0, freq=1, seed=1)
        assert r.ensemble_growth == pytest.approx(2.0 * 0.05, rel=1e-12)

    def test_constant_positive_drift_never_ruins(self):
        rng = np.random.default_rng(0)
        r = 0.001 + rng.uniform(-1e-5, 1e-5, 500)
        report = ruin_check(r, leverage=3.0, seed=2)
        assert report.prob_ruin == 0.0
        assert report.median_terminal_wealth > 1.0


class TestVerdicts:
    def test_beyond_zero_growth_leverage_says_the_path_shrinks(self, two_point):
        r = ruin_check(two_point, leverage=6.0, freq=1, seed=1)
        assert r.time_average_growth < 0 < r.ensemble_growth
        assert "typical path shrinks" in r.verdict
        assert "above 5.00x" in r.verdict

    def test_wipeout_in_sample_is_called_out(self):
        rng = np.random.default_rng(1)
        r = rng.normal(0.001, 0.01, 300)
        r[150] = -0.4
        report = ruin_check(r, leverage=3.0, seed=1)
        assert report.worst_period_return <= -1.0
        assert "wiped out the account on its own" in report.verdict
        assert report.prob_ruin > 0

    def test_above_kelly_is_noted(self, two_point):
        r = ruin_check(two_point, leverage=4.0, freq=1, seed=1)
        assert any("above the growth-optimal" in n for n in r.notes)

    def test_zero_ruin_paths_is_reported_as_a_bound_not_zero(self):
        rng = np.random.default_rng(0)
        r = 0.001 + rng.uniform(-1e-5, 1e-5, 500)
        report = ruin_check(r, seed=2, n_paths=2000)
        assert any("not zero" in n for n in report.notes)
        assert report.prob_ruin_upper > 0.0


class TestFatTails:
    def test_normal_model_understates_short_vol_ruin(self, short_vol):
        r = ruin_check(short_vol, leverage=1.0, ruin_level=0.7, seed=3)
        # Measured when written: 7.7% from the sample's own paths against
        # effectively zero from a normal model with the same mean and sd.
        assert r.prob_ruin_lower > 0.05
        assert r.prob_ruin_gaussian < 0.01
        assert any("understates the chance of ruin" in n for n in r.notes)

    def test_more_leverage_more_ruin(self, short_vol):
        probs = [ruin_check(short_vol, leverage=lev, ruin_level=0.7, seed=3).prob_ruin
                 for lev in (1.0, 2.0, 3.0)]
        assert probs[0] < probs[1] < probs[2]


class TestMechanics:
    def test_interval_brackets_estimate(self, short_vol):
        r = ruin_check(short_vol, leverage=2.0, seed=4)
        assert r.prob_ruin_lower <= r.prob_ruin <= r.prob_ruin_upper

    def test_seed_is_deterministic(self, short_vol):
        a = ruin_check(short_vol, leverage=2.0, seed=9)
        b = ruin_check(short_vol, leverage=2.0, seed=9)
        assert a.prob_ruin == b.prob_ruin
        assert a.median_terminal_wealth == b.median_terminal_wealth

    def test_borrowing_cost_reduces_growth(self, short_vol):
        free = ruin_check(short_vol, leverage=2.0, seed=4)
        paid = ruin_check(short_vol, leverage=2.0, borrow_rate=0.05, seed=4)
        assert paid.time_average_growth < free.time_average_growth
        # Borrowing is charged only on the levered part.
        unlevered = ruin_check(short_vol, leverage=1.0, borrow_rate=0.05, seed=4)
        assert unlevered.time_average_growth == pytest.approx(
            ruin_check(short_vol, leverage=1.0, seed=4).time_average_growth, rel=1e-12
        )

    def test_default_block_size_is_root_n_at_least_five(self, short_vol):
        assert ruin_check(short_vol, seed=1, n_paths=200).block_size == int(math.sqrt(len(short_vol)))
        small = np.random.default_rng(0).normal(0, 0.01, 60)
        assert ruin_check(small, seed=1, n_paths=200).block_size == 7

    def test_horizon_longer_than_sample_is_noted(self):
        r = np.random.default_rng(0).normal(0.0005, 0.01, 100)
        report = ruin_check(r, horizon=500, seed=1, n_paths=500)
        assert any("longer than the sample" in n for n in report.notes)

    def test_nan_needs_explicit_dropna(self, short_vol):
        x = short_vol.copy()
        x[10] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            ruin_check(x)
        assert ruin_check(x, dropna=True, seed=1, n_paths=200).n_obs == len(short_vol) - 1


class TestValidation:
    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
    def test_bad_leverage(self, short_vol, bad):
        with pytest.raises(ValueError, match="leverage"):
            ruin_check(short_vol, leverage=bad)

    @pytest.mark.parametrize("bad", [0.0, 1.0, -0.2, 1.5])
    def test_bad_ruin_level(self, short_vol, bad):
        with pytest.raises(ValueError, match="ruin_level"):
            ruin_check(short_vol, ruin_level=bad)

    def test_too_few_observations(self):
        with pytest.raises(ValueError, match="too few"):
            ruin_check(np.random.default_rng(0).normal(0, 0.01, 59))

    def test_constant_returns(self):
        with pytest.raises(ValueError, match="constant"):
            ruin_check(np.full(100, 0.001))

    def test_block_longer_than_sample(self):
        with pytest.raises(ValueError, match="block_size"):
            ruin_check(np.random.default_rng(0).normal(0, 0.01, 80), block_size=81)

    @pytest.mark.parametrize(("kw", "match"), [({"horizon": 0}, "horizon"), ({"n_paths": 50}, "n_paths"),
                                               ({"borrow_rate": -0.01}, "borrow_rate"), ({"freq": 0}, "freq")])
    def test_other_bad_arguments(self, short_vol, kw, match):
        with pytest.raises(ValueError, match=match):
            ruin_check(short_vol, **kw)


class TestResult:
    def test_explain_leads_with_verdict(self, short_vol):
        text = ruin_check(short_vol, leverage=2.0, seed=1).explain()
        assert text.startswith("Verdict:")
        assert "A normal model with the same mean and volatility says" in text

    def test_frozen(self, short_vol):
        r = ruin_check(short_vol, seed=1, n_paths=200)
        with pytest.raises(AttributeError):
            r.prob_ruin = 0.0

    def test_exported_everywhere(self):
        import quantlite
        from quantlite import ergodicity

        assert quantlite.ruin_check is ruin_check
        assert quantlite.RuinReport is RuinReport
        assert ergodicity.ruin_check is ruin_check

    def test_accessor(self, short_vol):
        import pandas as pd

        import quantlite.accessor  # noqa: F401

        r = pd.Series(short_vol).ql.ruin_check(leverage=2.0, seed=1, n_paths=300)
        assert isinstance(r, RuinReport)

    def test_import_does_not_load_pandas(self):
        code = "import sys; import quantlite.ergodicity.ruin; sys.exit(1 if 'pandas' in sys.modules else 0)"
        assert subprocess.run([sys.executable, "-c", code]).returncode == 0
