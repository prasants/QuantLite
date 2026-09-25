"""Tests for quantlite.overfit module."""

import numpy as np
import pytest

from quantlite.overfit import (
    TrialTracker,
    min_backtest_length,
    multiple_testing_correction,
    probability_of_backtest_overfitting,
    walk_forward_validate,
)


class TestMultipleTestingCorrection:
    """Tests for multiple_testing_correction."""

    def test_bonferroni(self):
        """Bonferroni should multiply p-values by number of tests."""
        pv = np.array([0.01, 0.04, 0.05])
        adj = multiple_testing_correction(pv, method="bonferroni")
        np.testing.assert_allclose(adj, [0.03, 0.12, 0.15])

    def test_holm(self):
        """Holm should produce ordered adjusted p-values."""
        pv = np.array([0.01, 0.04, 0.05])
        adj = multiple_testing_correction(pv, method="holm")
        assert all(0 <= v <= 1 for v in adj)
        assert adj[0] <= adj[1]

    def test_bhy(self):
        """BHY should produce valid adjusted p-values."""
        pv = np.array([0.01, 0.04, 0.05])
        adj = multiple_testing_correction(pv, method="bhy")
        assert all(0 <= v <= 1 for v in adj)

    def test_clipping(self):
        """Adjusted p-values should not exceed 1."""
        pv = np.array([0.5, 0.8])
        adj = multiple_testing_correction(pv, method="bonferroni")
        assert all(v <= 1.0 for v in adj)

    def test_invalid_method(self):
        """Should raise ValueError for unknown method."""
        with pytest.raises(ValueError):
            multiple_testing_correction([0.05], method="invalid")

    def test_empty_array(self):
        """Should handle empty input."""
        adj = multiple_testing_correction([], method="bonferroni")
        assert len(adj) == 0


class TestProbabilityOfBacktestOverfitting:
    """Tests for probability_of_backtest_overfitting."""

    def test_random_strategies_high_pbo(self):
        """Random strategies should have moderate to high PBO."""
        rng = np.random.RandomState(42)
        trials = rng.randn(10, 100)
        result = probability_of_backtest_overfitting(trials, n_splits=4)
        assert 0.0 <= result["pbo"] <= 1.0
        assert "rank_correlations" in result

    def test_odd_splits_raises(self):
        """Should raise ValueError for odd n_splits."""
        with pytest.raises(ValueError):
            probability_of_backtest_overfitting(np.ones((3, 20)), n_splits=5)

    def test_single_trial_raises(self):
        """Should raise ValueError for fewer than 2 trials."""
        with pytest.raises(ValueError):
            probability_of_backtest_overfitting(np.ones((1, 20)), n_splits=2)

    def test_two_trials(self):
        """Should work with exactly 2 trials."""
        rng = np.random.RandomState(42)
        trials = rng.randn(2, 40)
        result = probability_of_backtest_overfitting(trials, n_splits=4)
        assert 0.0 <= result["pbo"] <= 1.0

    def test_list_input(self):
        """Should accept list of arrays."""
        rng = np.random.RandomState(42)
        trials = [rng.randn(50) for _ in range(5)]
        result = probability_of_backtest_overfitting(trials, n_splits=4)
        assert 0.0 <= result["pbo"] <= 1.0


class TestPBOIsTheCSCVStatistic:
    """Bailey, Borwein, Lopez de Prado and Zhu (2017), checked by hand."""

    @staticmethod
    def by_hand(m, s):
        import itertools

        from scipy import stats

        n_trials, n_obs = m.shape
        size = n_obs // s
        blocks = [np.arange(i * size, (i + 1) * size if i < s - 1 else n_obs) for i in range(s)]
        logits = []
        for train in itertools.combinations(range(s), s // 2):
            test = [i for i in range(s) if i not in train]
            tr = np.concatenate([blocks[i] for i in train])
            te = np.concatenate([blocks[i] for i in test])
            sr_in = m[:, tr].mean(1) / m[:, tr].std(1, ddof=1)
            sr_out = m[:, te].mean(1) / m[:, te].std(1, ddof=1)
            w = stats.rankdata(sr_out)[int(np.argmax(sr_in))] / (n_trials + 1)
            logits.append(np.log(w / (1 - w)))
        return np.array(logits)

    @pytest.mark.parametrize(("n_trials", "n_obs", "s"), [(2, 120, 4), (7, 333, 6), (40, 1000, 10)])
    def test_matches_the_definition(self, n_trials, n_obs, s):
        rng = np.random.default_rng(n_trials)
        m = rng.normal(0, 0.01, (n_trials, n_obs))
        m[0] += 0.0005
        r = probability_of_backtest_overfitting(m, n_splits=s)
        expected = self.by_hand(m, s)
        assert np.allclose(r["logits"], expected, atol=1e-10)
        assert r["pbo"] == pytest.approx(float((expected <= 0).mean()))
        assert r["n_trials"] == n_trials

    def test_one_real_edge_among_noise_is_not_called_overfit(self):
        # One strategy with a real edge among 49 of noise. The old statistic,
        # the share of splits with negative rank correlation across all
        # trials, is still computable from rank_correlations; it averaged
        # near 0.27 here, against about 0.1 for the published PBO. Both vary
        # a good deal from one dataset to the next, so average.
        rng = np.random.default_rng(1)
        new, old = [], []
        for _ in range(12):
            m = rng.normal(0, 0.01, (50, 1000))
            m[0] += 0.0015
            r = probability_of_backtest_overfitting(m)
            new.append(r["pbo"])
            old.append(float(np.mean(np.asarray(r["rank_correlations"]) < 0)))
        assert np.mean(new) < 0.2 < np.mean(old)

    def test_explains_itself(self):
        rng = np.random.default_rng(3)
        m = rng.normal(0, 0.01, (50, 1000))
        m[0] += 0.0015
        text = probability_of_backtest_overfitting(m).explain()
        assert text.startswith("In ") and "train/test splits" in text and "percentile" in text

    def test_noise_is_near_a_coin(self):
        rng = np.random.default_rng(2)
        values = [probability_of_backtest_overfitting(rng.normal(0, 0.01, (30, 600)))["pbo"] for _ in range(12)]
        assert 0.3 < float(np.mean(values)) < 0.7

    def test_result_is_still_a_dict(self):
        import json

        rng = np.random.default_rng(3)
        r = probability_of_backtest_overfitting(rng.normal(0, 0.01, (5, 200)), n_splits=4)
        assert isinstance(r, dict) and r.pbo == r["pbo"]
        assert set(r) == {"pbo", "rank_correlations", "n_combinations", "n_trials", "logits"}
        json.dumps(r)

    @pytest.mark.parametrize(("data", "match"), [
        ([np.zeros(50), np.zeros(40)], "lengths differ"),
        (np.full((3, 40), np.nan), "NaN"),
        (np.ones((3, 3)), "Not enough observations"),
    ])
    def test_refusals(self, data, match):
        with pytest.raises(ValueError, match=match):
            probability_of_backtest_overfitting(data, n_splits=4)


class TestMinBacktestLength:
    """Tests for min_backtest_length."""

    def test_higher_sharpe_shorter(self):
        """Higher Sharpe should need fewer observations."""
        n_high = min_backtest_length(2.0)
        n_low = min_backtest_length(0.5)
        assert n_high < n_low

    def test_zero_sharpe_raises(self):
        """Should raise ValueError for zero Sharpe."""
        with pytest.raises(ValueError):
            min_backtest_length(0.0)

    def test_positive_result(self):
        """Should return positive value."""
        assert min_backtest_length(1.0) > 0


class TestWalkForwardValidate:
    """Tests for walk_forward_validate."""

    def test_basic_walk_forward(self):
        """Should produce correct number of folds."""
        ret = np.ones(100) * 0.01
        result = walk_forward_validate(
            ret, lambda x: 1.0, window=50, step=10,
        )
        assert result["n_folds"] == 5

    def test_expanding_window(self):
        """Expanding window should start training from index 0."""
        ret = np.ones(100) * 0.01
        result = walk_forward_validate(
            ret, lambda x: 1.0, window=50, step=10, expanding=True,
        )
        assert result["folds"][0]["train_start"] == 0
        assert result["folds"][-1]["train_start"] == 0

    def test_aggregate_return(self):
        """Aggregate return should equal sum of fold returns."""
        ret = np.ones(100) * 0.01
        result = walk_forward_validate(
            ret, lambda x: 1.0, window=50, step=10,
        )
        expected = sum(f["test_return"] for f in result["folds"])
        assert abs(result["aggregate_return"] - expected) < 1e-10


class TestTrialTracker:
    """Tests for TrialTracker."""

    def test_context_manager(self):
        """Should work as context manager."""
        with TrialTracker("test") as tracker:
            tracker.log(params={"a": 1}, sharpe=1.0)
        assert len(tracker.trials) == 1

    def test_best_trial(self):
        """Should return trial with highest Sharpe."""
        with TrialTracker("test") as tracker:
            tracker.log(sharpe=0.5)
            tracker.log(sharpe=1.5)
            tracker.log(sharpe=1.0)
        assert tracker.best_trial["sharpe"] == 1.5

    def test_empty_best_trial(self):
        """Should return None when no trials logged."""
        tracker = TrialTracker()
        assert tracker.best_trial is None

    def test_overfitting_probability_with_returns(self):
        """Should compute PBO when returns are available."""
        rng = np.random.RandomState(42)
        with TrialTracker("test") as tracker:
            for _ in range(5):
                ret = rng.randn(50)
                tracker.log(sharpe=float(np.mean(ret)), returns=ret)
            prob = tracker.overfitting_probability(n_splits=4)
        assert 0.0 <= prob <= 1.0

    def test_overfitting_probability_without_returns(self):
        """Without returns the old heuristic remains, flagged as not a probability."""
        with TrialTracker("test") as tracker:
            for i in range(10):
                tracker.log(sharpe=float(i) * 0.1)
            with pytest.warns(FutureWarning, match="not a probability"):
                prob = tracker.overfitting_probability()
        assert prob == pytest.approx(0.9)
