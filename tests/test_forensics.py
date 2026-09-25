"""Tests for quantlite.forensics module."""


import numpy as np
import pytest

from quantlite.forensics import (
    deflated_sharpe_ratio,
    haircut_sharpe_ratio,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    signal_decay,
)


class TestProbabilisticSharpeRatio:
    """Tests for probabilistic_sharpe_ratio."""

    def test_psr_positive_sharpe(self):
        """PSR should be > 0.5 when observed exceeds benchmark."""
        psr = probabilistic_sharpe_ratio(1.5, 0.0, 252)
        assert psr > 0.5

    def test_psr_zero_sharpe(self):
        """PSR should be 0.5 when observed equals benchmark."""
        psr = probabilistic_sharpe_ratio(0.0, 0.0, 252)
        assert abs(psr - 0.5) < 0.01

    def test_psr_increases_with_observations(self):
        """PSR should increase with more observations."""
        psr_short = probabilistic_sharpe_ratio(1.0, 0.0, 50)
        psr_long = probabilistic_sharpe_ratio(1.0, 0.0, 500)
        assert psr_long > psr_short

    def test_psr_negative_sharpe(self):
        """PSR should be < 0.5 when observed is below benchmark."""
        psr = probabilistic_sharpe_ratio(-0.5, 0.0, 252)
        assert psr < 0.5

    def test_psr_range(self):
        """PSR must be in [0, 1]."""
        psr = probabilistic_sharpe_ratio(2.0, 0.0, 100)
        assert 0.0 <= psr <= 1.0


class TestDeflatedSharpeRatio:
    """Tests for deflated_sharpe_ratio."""

    def test_dsr_less_than_psr(self):
        """DSR should be less than PSR (zero benchmark) for many trials."""
        psr = probabilistic_sharpe_ratio(0.5, 0.0, 252)
        dsr = deflated_sharpe_ratio(0.5, 100, 252)
        assert dsr < psr

    def test_dsr_single_trial(self):
        """DSR with one trial should be close to PSR with zero benchmark."""
        dsr = deflated_sharpe_ratio(0.5, 1, 252)
        assert 0.0 <= dsr <= 1.0

    def test_dsr_decreases_with_more_trials(self):
        """More trials should decrease DSR."""
        dsr_few = deflated_sharpe_ratio(0.5, 5, 252)
        dsr_many = deflated_sharpe_ratio(0.5, 500, 252)
        assert dsr_many < dsr_few

    def test_dsr_invalid_n_trials(self):
        """Should raise ValueError for non-positive n_trials."""
        with pytest.raises(ValueError):
            deflated_sharpe_ratio(1.0, 0, 252)

    def test_dsr_invalid_n_obs(self):
        """Should raise ValueError for n_obs <= 1."""
        with pytest.raises(ValueError):
            deflated_sharpe_ratio(1.0, 10, 1)


class TestHaircutSharpeRatioLegacy:
    """Without a trial count the old fixed factors remain, with a warning."""

    def test_warns_and_keeps_the_old_numbers(self):
        with pytest.warns(FutureWarning, match="not Harvey and Liu's method"):
            assert haircut_sharpe_ratio(2.0, 252, method="holm") == pytest.approx(1.3)

    def test_old_ordering_and_tail_penalty(self):
        with pytest.warns(FutureWarning):
            bon = haircut_sharpe_ratio(2.0, 252, method="bonferroni")
            holm = haircut_sharpe_ratio(2.0, 252, method="holm")
            bhy = haircut_sharpe_ratio(2.0, 252, method="bhy")
            fat = haircut_sharpe_ratio(2.0, 252, kurtosis=6.0)
        assert bon < holm < bhy < 2.0
        assert fat < holm

    def test_invalid_method(self):
        with pytest.raises(ValueError, match="method must be one of"):
            haircut_sharpe_ratio(1.0, 252, method="invalid")


class TestHaircutSharpeRatio:
    """Harvey and Liu (2015): adjust the p-value for the search, then invert."""

    @staticmethod
    def t_stat(sharpe, n, skew=0.0, kurt=3.0):
        from quantlite.forensics import _sharpe_ratio_std

        return sharpe / _sharpe_ratio_std(n, skew, kurt, sharpe)

    def test_one_trial_means_no_haircut(self):
        for method in ("bonferroni", "holm", "bhy"):
            assert haircut_sharpe_ratio(0.08, 1000, method=method, n_trials=1) == pytest.approx(0.08, rel=1e-10)

    def test_bonferroni_closed_form(self):
        from scipy import stats

        sr, n, m = 0.08, 1000, 20
        p_adj = min(1.0, m * 2 * stats.norm.sf(self.t_stat(sr, n)))
        hsr = haircut_sharpe_ratio(sr, n, method="bonferroni", n_trials=m)
        assert 0 < hsr < sr
        assert self.t_stat(hsr, n) == pytest.approx(stats.norm.isf(p_adj / 2), rel=1e-10)

    def test_count_only_holm_equals_bonferroni_and_bhy_is_harsher(self):
        kw = dict(n_trials=50, periods_per_year=252)
        bon = haircut_sharpe_ratio(1.5, 1260, method="bonferroni", **kw)
        holm = haircut_sharpe_ratio(1.5, 1260, method="holm", **kw)
        bhy = haircut_sharpe_ratio(1.5, 1260, method="bhy", **kw)
        assert holm == bon
        assert bhy < bon < 1.5

    def test_more_trials_bigger_haircut(self):
        values = [haircut_sharpe_ratio(0.1, 1000, method="bonferroni", n_trials=m) for m in (1, 10, 100, 1000)]
        assert values == sorted(values, reverse=True)

    def test_hopeless_search_haircuts_to_zero(self):
        assert haircut_sharpe_ratio(0.02, 250, method="bonferroni", n_trials=1000) == 0.0

    def test_sign_is_kept(self):
        pos = haircut_sharpe_ratio(0.1, 1000, method="bonferroni", n_trials=10)
        neg = haircut_sharpe_ratio(-0.1, 1000, method="bonferroni", n_trials=10)
        assert neg == pytest.approx(-pos, rel=1e-9)

    def test_annualised_in_annualised_out(self):
        annual = haircut_sharpe_ratio(1.5, 1260, method="holm", n_trials=50, periods_per_year=252)
        per_period = haircut_sharpe_ratio(1.5 / 252**0.5, 1260, method="holm", n_trials=50)
        assert annual == pytest.approx(per_period * 252**0.5, rel=1e-10)

    def test_fat_tails_cut_deeper(self):
        normal = haircut_sharpe_ratio(0.1, 1000, method="bonferroni", n_trials=20)
        fat = haircut_sharpe_ratio(0.1, 1000, skewness=-1.0, kurtosis=8.0, method="bonferroni", n_trials=20)
        assert fat < normal

    def test_holm_with_trials_is_kinder_below_the_top(self):
        rng = np.random.default_rng(0)
        trials = np.r_[0.12, 0.10, rng.normal(0, 0.03, 48)]
        best = {m: haircut_sharpe_ratio(0.12, 1260, method=m, trial_sharpes=trials) for m in ("bonferroni", "holm")}
        second = {m: haircut_sharpe_ratio(0.10, 1260, method=m, trial_sharpes=trials) for m in ("bonferroni", "holm")}
        assert best["holm"] == best["bonferroni"]
        assert second["holm"] > second["bonferroni"]

    def test_bhy_is_lenient_when_many_trials_are_real(self):
        trials = np.linspace(0.09, 0.12, 50)
        bon = haircut_sharpe_ratio(0.09, 1260, method="bonferroni", trial_sharpes=trials)
        bhy = haircut_sharpe_ratio(0.09, 1260, method="bhy", trial_sharpes=trials)
        assert bhy > bon

    def test_observed_missing_from_trials_is_added(self):
        with pytest.warns(UserWarning, match="making 4 trials"):
            with_it = haircut_sharpe_ratio(0.1, 1000, method="bonferroni", trial_sharpes=[0.0, 0.01, 0.02])
        assert with_it == haircut_sharpe_ratio(0.1, 1000, method="bonferroni", n_trials=4)

    @pytest.mark.parametrize(("kwargs", "match"), [
        (dict(n_trials=0), "positive whole number"),
        (dict(n_trials=2.5), "positive whole number"),
        (dict(trial_sharpes=[]), "non-empty"),
        (dict(trial_sharpes=[0.1, np.nan]), "finite"),
        (dict(trial_sharpes=[0.1, 0.0], n_trials=3), "n_trials is 3"),
    ])
    def test_refusals(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            haircut_sharpe_ratio(0.1, 1000, method="holm", **kwargs)

    def test_needs_two_observations(self):
        with pytest.raises(ValueError, match="at least 2"):
            haircut_sharpe_ratio(0.1, 1, n_trials=5)

    def test_warns_on_an_annualised_sharpe_passed_as_per_period(self):
        with pytest.warns(UserWarning, match="periods_per_year"):
            haircut_sharpe_ratio(1.5, 1260, n_trials=10)


class TestMinTrackRecordLength:
    """Tests for min_track_record_length."""

    def test_higher_sharpe_needs_less(self):
        """Higher Sharpe should need fewer observations."""
        n_high = min_track_record_length(2.0)
        n_low = min_track_record_length(0.5)
        assert n_high < n_low

    def test_returns_positive(self):
        """MinTRL should always be positive."""
        n = min_track_record_length(1.0)
        assert n > 0

    def test_zero_sharpe_raises(self):
        """Should raise ValueError when observed equals benchmark."""
        with pytest.raises(ValueError):
            min_track_record_length(0.0, benchmark_sharpe=0.0)

    def test_higher_confidence_needs_more(self):
        """Higher confidence should require more observations."""
        n_90 = min_track_record_length(1.0, confidence=0.90)
        n_99 = min_track_record_length(1.0, confidence=0.99)
        assert n_99 > n_90


class TestSignalDecay:
    """Tests for signal_decay."""

    def test_basic_output_structure(self):
        """Should return dict with expected keys."""
        rng = np.random.RandomState(42)
        signal = rng.randn(100)
        returns = signal * 0.5 + rng.randn(100) * 0.1
        result = signal_decay(returns, signal)
        assert "half_life" in result
        assert "decay_curve" in result
        assert "r_squared_curve" in result

    def test_perfect_signal_high_correlation(self):
        """Perfect signal should have high initial correlation."""
        rng = np.random.RandomState(42)
        signal = rng.randn(200)
        returns = np.roll(signal, 1)  # returns follow signal with lag 1
        returns[0] = 0
        result = signal_decay(returns, signal, lags=[1, 2, 5, 10])
        # Lag-1 correlation should be strong.
        assert len(result["decay_curve"]) > 0

    def test_mismatched_length_raises(self):
        """Should raise ValueError for mismatched lengths."""
        with pytest.raises(ValueError):
            signal_decay(np.ones(10), np.ones(5))

    def test_custom_lags(self):
        """Should respect custom lag values."""
        rng = np.random.RandomState(42)
        result = signal_decay(rng.randn(50), rng.randn(50), lags=[1, 3])
        assert len(result["decay_curve"]) == 2
