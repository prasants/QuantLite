"""Tests for dynamic and stress correlation analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from quantlite.dependency.correlation import (
    correlation_breakdown_test,
    exponential_weighted_correlation,
    rank_correlation,
    rolling_correlation,
    stress_correlation,
)


@pytest.fixture()
def returns_pair() -> tuple[pd.Series, pd.Series]:
    """Generate two correlated return series."""
    rng = np.random.default_rng(42)
    n = 500
    x = rng.normal(0, 0.01, n)
    y = 0.6 * x + 0.4 * rng.normal(0, 0.01, n)
    return pd.Series(x), pd.Series(y)


@pytest.fixture()
def returns_df() -> pd.DataFrame:
    """Generate multi-asset returns DataFrame."""
    rng = np.random.default_rng(42)
    n = 500
    data = rng.normal(0, 0.01, (n, 4))
    # Add some correlation
    data[:, 1] += 0.5 * data[:, 0]
    data[:, 3] += 0.3 * data[:, 2]
    return pd.DataFrame(data, columns=["A", "B", "C", "D"])


class TestRollingCorrelation:
    def test_output_length(self, returns_pair: tuple) -> None:
        x, y = returns_pair
        result = rolling_correlation(x, y, window=30)
        assert len(result) == len(x)

    def test_matches_pandas(self, returns_pair: tuple) -> None:
        x, y = returns_pair
        result = rolling_correlation(x, y, window=30)
        expected = x.rolling(30).corr(y)
        np.testing.assert_allclose(
            result.dropna().values, expected.dropna().values, atol=1e-10
        )


class TestEWMACorrelation:
    def test_output_length(self, returns_pair: tuple) -> None:
        x, y = returns_pair
        result = exponential_weighted_correlation(x, y, halflife=20)
        assert len(result) == len(x)

    def test_range(self, returns_pair: tuple) -> None:
        x, y = returns_pair
        result = exponential_weighted_correlation(x, y, halflife=20)
        valid = result.dropna()
        assert (valid >= -1.01).all() and (valid <= 1.01).all()


class TestStressCorrelation:
    def test_returns_valid_matrix(self, returns_df: pd.DataFrame) -> None:
        result = stress_correlation(returns_df, threshold_percentile=20)
        assert result.shape == (4, 4)
        np.testing.assert_allclose(np.diag(result.values), 1.0, atol=1e-10)


class TestCorrelationBreakdownTest:
    def test_returns_dict_keys(self, returns_df: pd.DataFrame) -> None:
        result = correlation_breakdown_test(returns_df)
        assert "test_statistic" in result
        assert "p_value" in result
        assert "calm_corr" in result
        assert "stress_corr" in result
        assert 0 <= result["p_value"] <= 1


class TestCorrelationBreakdownIsHonest:
    """The selection effect is accounted for; the old test ignored it."""

    @staticmethod
    def equicorrelated(rng, rho, n, k=3, scale=1e-4):
        c = np.full((k, k), rho)
        np.fill_diagonal(c, 1.0)
        return rng.multivariate_normal(np.zeros(k), c * scale, n)

    def test_constant_correlation_is_rarely_flagged(self) -> None:
        # The old Fisher-z version rejected 82% to 100% of these at 5%.
        rng = np.random.default_rng(0)
        pvals = [
            correlation_breakdown_test(pd.DataFrame(self.equicorrelated(rng, 0.4, 800)), n_simulations=200)["p_value"]
            for _ in range(40)
        ]
        assert np.mean(np.asarray(pvals) < 0.05) <= 0.15

    def test_raw_gap_is_negative_but_excess_is_not(self) -> None:
        rng = np.random.default_rng(1)
        r = correlation_breakdown_test(pd.DataFrame(self.equicorrelated(rng, 0.5, 2000)))
        assert r["stress_corr"] < r["calm_corr"]
        assert r["expected_gap"] < -0.1
        assert abs(r["excess_gap"]) < 0.1

    def test_genuine_breakdown_is_found(self) -> None:
        rng = np.random.default_rng(2)
        crisis = rng.random(2000) < 0.2
        x = np.where(crisis[:, None], self.equicorrelated(rng, 0.85, 2000, scale=4e-4),
                     self.equicorrelated(rng, 0.1, 2000))
        r = correlation_breakdown_test(pd.DataFrame(x, columns=["a", "b", "c"]))
        assert r["excess_gap"] > 0.2 and r["p_value"] < 0.01
        assert "move together in bad days more than a normal model" in r.explain()
        assert "p < 0.001" in r.summary()

    def test_reproducible_and_still_a_dict(self) -> None:
        rng = np.random.default_rng(3)
        df = pd.DataFrame(self.equicorrelated(rng, 0.3, 500))
        a, b = correlation_breakdown_test(df), correlation_breakdown_test(df)
        assert a == b and isinstance(a, dict)
        assert {"test_statistic", "p_value", "calm_corr", "stress_corr"} <= set(a)

    def test_nan_rows_are_dropped(self) -> None:
        rng = np.random.default_rng(4)
        df = pd.DataFrame(self.equicorrelated(rng, 0.3, 500))
        messy = df.copy()
        messy.iloc[7, 1] = np.nan
        assert correlation_breakdown_test(messy)["stress_corr"] == correlation_breakdown_test(df.drop(index=7))["stress_corr"]

    @pytest.mark.parametrize(("kwargs", "match"), [
        (dict(threshold_percentile=0.0), "threshold_percentile"),
        (dict(threshold_percentile=100.0), "threshold_percentile"),
    ])
    def test_refusals(self, kwargs, match) -> None:
        df = pd.DataFrame(np.random.default_rng(5).normal(size=(200, 3)))
        with pytest.raises(ValueError, match=match):
            correlation_breakdown_test(df, **kwargs)

    def test_one_asset_is_refused(self) -> None:
        with pytest.raises(ValueError, match="two assets"):
            correlation_breakdown_test(pd.DataFrame({"a": np.random.default_rng(6).normal(size=200)}))


class TestRankCorrelation:
    def test_spearman_matches_scipy(self, returns_pair: tuple) -> None:
        x, y = returns_pair
        corr, p = rank_correlation(x, y, method="spearman")
        expected_corr, expected_p = stats.spearmanr(x, y)
        assert abs(corr - expected_corr) < 1e-10
        assert abs(p - expected_p) < 1e-10

    def test_kendall_matches_scipy(self, returns_pair: tuple) -> None:
        x, y = returns_pair
        corr, p = rank_correlation(x, y, method="kendall")
        expected_corr, expected_p = stats.kendalltau(x, y)
        assert abs(corr - expected_corr) < 1e-10

    def test_unknown_method(self, returns_pair: tuple) -> None:
        x, y = returns_pair
        with pytest.raises(ValueError, match="Unknown method"):
            rank_correlation(x, y, method="pearson")
