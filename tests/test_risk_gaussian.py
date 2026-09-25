"""Tests for quantlite.risk.gaussian."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from quantlite.risk.gaussian import VersusGaussian, versus_gaussian


@pytest.fixture
def fat_tailed():
    rng = np.random.RandomState(0)
    return rng.standard_t(3, 5000) * 0.01


@pytest.fixture
def normal():
    rng = np.random.RandomState(1)
    return rng.normal(0.0003, 0.012, 200_000)


@pytest.fixture
def uniform():
    rng = np.random.RandomState(2)
    return rng.uniform(-0.02, 0.02, 5000)


# ---------------------------------------------------------------------------
# The headline: fat tails are understated, normal samples agree, thin tails
# are reported as thin
# ---------------------------------------------------------------------------

class TestHeadline:
    def test_student_t_cvar_is_understated_by_normal(self, fat_tailed):
        r = versus_gaussian(fat_tailed, alpha=0.01, metric="cvar")
        assert r.fat_tail < r.gaussian < 0
        assert r.ratio > 1.3
        assert "understates" in r.summary()

    def test_normal_sample_agrees_with_normal_model(self, normal):
        r = versus_gaussian(normal, alpha=0.01, metric="cvar")
        assert r.ratio == pytest.approx(1.0, abs=0.05)
        assert "agree" in r.summary()

    def test_uniform_is_thinner_and_not_clamped(self, uniform):
        r = versus_gaussian(uniform, alpha=0.01, metric="cvar")
        assert r.ratio < 1.0
        assert "thinner-tailed" in r.summary()
        assert any("not clamped" in n for n in r.notes)

    def test_sigma_moves_far_more_frequent_than_normal(self, fat_tailed):
        r = versus_gaussian(fat_tailed, metric="sigma_move", k=3.0)
        assert r.gaussian == pytest.approx(0.0027, abs=1e-4)
        assert r.ratio > 3.0

    def test_worst_loss_understated(self, fat_tailed):
        r = versus_gaussian(fat_tailed, metric="worst_loss", horizon=252)
        assert r.fat_tail < r.gaussian < 0
        assert r.ratio > 1.2
        assert r.method == "block minima"


# ---------------------------------------------------------------------------
# The Gaussian side is the textbook formula
# ---------------------------------------------------------------------------

class TestGaussianSide:
    def test_var_formula(self, normal):
        r = versus_gaussian(normal, alpha=0.05, metric="var")
        from scipy import stats
        expected = r.mean + r.volatility * stats.norm.ppf(0.05)
        assert r.gaussian == pytest.approx(expected, rel=1e-12)

    def test_cvar_formula(self, normal):
        r = versus_gaussian(normal, alpha=0.05, metric="cvar")
        from scipy import stats
        z = stats.norm.ppf(0.05)
        expected = r.mean - r.volatility * stats.norm.pdf(z) / 0.05
        assert r.gaussian == pytest.approx(expected, rel=1e-12)

    def test_expected_worst_of_one_is_the_mean(self, normal):
        r = versus_gaussian(normal, metric="worst_loss", horizon=1)
        assert r.gaussian == pytest.approx(r.mean, abs=1e-12)

    def test_expected_worst_of_two_uses_one_over_root_pi(self, normal):
        # E[max of two standard normals] is 1/sqrt(pi).
        r = versus_gaussian(normal, metric="worst_loss", horizon=2)
        expected = r.mean - r.volatility / math.sqrt(math.pi)
        assert r.gaussian == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# Method selection is honest about thin tails
# ---------------------------------------------------------------------------

class TestMethodSelection:
    def test_var_uses_historical_when_tail_is_populated(self, fat_tailed):
        r = versus_gaussian(fat_tailed, alpha=0.01, metric="var")
        assert r.method == "historical"

    def test_var_uses_evt_when_tail_is_thin(self):
        rng = np.random.RandomState(3)
        small = rng.standard_t(4, 100) * 0.01
        r = versus_gaussian(small, alpha=0.01, metric="var")
        assert r.method == "evt"
        assert any("extreme-value" in n for n in r.notes)

    def test_cvar_notes_thin_tail(self):
        rng = np.random.RandomState(4)
        small = rng.normal(0, 0.01, 100)
        r = versus_gaussian(small, alpha=0.01, metric="cvar")
        assert any("rests on" in n for n in r.notes)

    def test_worst_loss_few_blocks_note(self):
        rng = np.random.RandomState(5)
        r = versus_gaussian(rng.normal(0, 0.01, 600), metric="worst_loss", horizon=252)
        assert any("complete 252-period window" in n for n in r.notes)


# ---------------------------------------------------------------------------
# Unresolved cases say so instead of inventing a number
# ---------------------------------------------------------------------------

class TestUnresolved:
    def test_no_sigma_moves_is_unresolved_not_zero(self, uniform):
        # A uniform sample never strays 3 sigma from its mean (its extreme
        # is about 1.73 sigma). The ratio is unresolved, not zero.
        r = versus_gaussian(uniform, metric="sigma_move", k=3.0)
        assert r.fat_tail == 0.0
        assert math.isnan(r.ratio)
        assert any("unresolved, not zero" in n for n in r.notes)
        assert "unresolved" in r.summary()


# ---------------------------------------------------------------------------
# Confidence interval switch
# ---------------------------------------------------------------------------

class TestConfidenceInterval:
    def test_ci_absent_by_default(self, fat_tailed):
        r = versus_gaussian(fat_tailed)
        assert math.isnan(r.ci_lower) and math.isnan(r.ci_upper)
        assert "bootstrap" not in r.summary()

    def test_ci_brackets_the_point_estimate(self, fat_tailed):
        r = versus_gaussian(fat_tailed[:2000], with_ci=True, n_bootstrap=200, seed=7)
        assert r.ci_lower <= r.fat_tail <= r.ci_upper
        assert r.confidence == 0.95
        assert "95% bootstrap interval" in r.summary()

    def test_ci_is_deterministic_with_seed(self, fat_tailed):
        a = versus_gaussian(fat_tailed[:1000], with_ci=True, n_bootstrap=100, seed=11)
        b = versus_gaussian(fat_tailed[:1000], with_ci=True, n_bootstrap=100, seed=11)
        assert a.ci_lower == b.ci_lower and a.ci_upper == b.ci_upper


# ---------------------------------------------------------------------------
# Validation: raise, never paper over
# ---------------------------------------------------------------------------

class TestValidation:
    def test_too_few_observations_raises(self):
        with pytest.raises(ValueError, match="too few"):
            versus_gaussian(np.random.RandomState(0).normal(0, 0.01, 29))

    def test_constant_raises(self):
        with pytest.raises(ValueError, match="constant"):
            versus_gaussian(np.full(100, 0.001))

    def test_nan_raises_and_dropna_is_explicit(self, fat_tailed):
        with_nan = fat_tailed.copy()
        with_nan[10] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            versus_gaussian(with_nan)
        r = versus_gaussian(with_nan, dropna=True)
        assert r.n_obs == len(fat_tailed) - 1

    def test_inf_raises(self, fat_tailed):
        with_inf = fat_tailed.copy()
        with_inf[3] = np.inf
        with pytest.raises(ValueError, match="non-finite"):
            versus_gaussian(with_inf)

    @pytest.mark.parametrize("bad", [0.0, 0.5, -0.1, 0.6, 1.0])
    def test_bad_alpha_raises(self, fat_tailed, bad):
        with pytest.raises(ValueError, match="alpha"):
            versus_gaussian(fat_tailed, alpha=bad)

    def test_bad_metric_raises(self, fat_tailed):
        with pytest.raises(ValueError, match="metric"):
            versus_gaussian(fat_tailed, metric="tail_of_the_dog")

    @pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf")])
    def test_bad_k_raises(self, fat_tailed, bad):
        with pytest.raises(ValueError, match="k must"):
            versus_gaussian(fat_tailed, metric="sigma_move", k=bad)

    @pytest.mark.parametrize("bad", [0, -5, 2.5])
    def test_bad_horizon_raises(self, fat_tailed, bad):
        with pytest.raises(ValueError, match="horizon"):
            versus_gaussian(fat_tailed, metric="worst_loss", horizon=bad)

    def test_horizon_longer_than_sample_raises(self):
        rng = np.random.RandomState(6)
        with pytest.raises(ValueError, match="longer than the sample"):
            versus_gaussian(rng.normal(0, 0.01, 100), metric="worst_loss", horizon=252)


# ---------------------------------------------------------------------------
# Result object behaviour
# ---------------------------------------------------------------------------

class TestResult:
    def test_is_frozen(self, fat_tailed):
        r = versus_gaussian(fat_tailed)
        with pytest.raises(AttributeError):
            r.ratio = 1.0

    def test_explain_includes_caveats_when_present(self, uniform):
        text = versus_gaussian(uniform).explain()
        assert text.startswith("Your 99% CVaR")
        assert "Caveats:" in text

    def test_explain_omits_caveats_when_none(self, fat_tailed):
        text = versus_gaussian(fat_tailed).explain()
        assert "Caveats:" not in text

    def test_accepts_pandas_series(self, fat_tailed):
        s = pd.Series(fat_tailed, index=pd.date_range("2020-01-01", periods=len(fat_tailed)))
        r = versus_gaussian(s)
        assert isinstance(r, VersusGaussian)
        assert r.n_obs == len(fat_tailed)

    def test_root_lazy_import(self):
        import quantlite

        assert quantlite.versus_gaussian is versus_gaussian
        assert quantlite.VersusGaussian is VersusGaussian

    def test_import_does_not_load_pandas(self):
        # risk sits on the score path, which must stay pandas-free.
        code = (
            "import sys; import quantlite.risk.gaussian; "
            "sys.exit(1 if 'pandas' in sys.modules else 0)"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True)
        assert proc.returncode == 0, "importing quantlite.risk.gaussian pulled in pandas"


# ---------------------------------------------------------------------------
# The tearsheet carries the line
# ---------------------------------------------------------------------------

class TestTearsheetLine:
    def test_tearsheet_reports_versus_gaussian(self, fat_tailed):
        from quantlite.pipeline import tearsheet

        returns = pd.Series(fat_tailed[:500], index=pd.date_range("2021-01-01", periods=500))
        equity = (1 + returns).cumprod()
        fake = {
            "returns": returns,
            "equity_curve": equity,
            "total_return": float(equity.iloc[-1] - 1),
            "annualised_return": 0.1,
            "annualised_volatility": 0.2,
            "sharpe_ratio": 0.5,
            "max_drawdown": -0.1,
        }
        ts = tearsheet(fake)
        assert "versus_gaussian" in ts
        assert "normal model" in ts["versus_gaussian"]
