"""Tests for quantlite.pipeline (Dream API)."""

from __future__ import annotations

import importlib.util
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from quantlite.pipeline import (
    backtest,
    construct_portfolio,
    detect_regimes,
    tearsheet,
)

# HMM regime detection needs the optional hmmlearn dependency.
requires_hmmlearn = pytest.mark.skipif(
    importlib.util.find_spec("hmmlearn") is None,
    reason="hmmlearn is not installed",
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def returns_df():
    """Multi-asset returns DataFrame with enough data for HMM."""
    rng = np.random.RandomState(42)
    n = 500
    dates = pd.date_range("2019-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "AAPL": rng.normal(0.001, 0.02, n),
        "GLD": rng.normal(0.0003, 0.008, n),
        "TLT": rng.normal(0.0002, 0.006, n),
    }, index=dates)


# ---------------------------------------------------------------------------
# detect_regimes
# ---------------------------------------------------------------------------

class TestDetectRegimes:
    @requires_hmmlearn
    def test_basic(self, returns_df):
        regimes = detect_regimes(returns_df, n_regimes=2, rng_seed=42)
        assert len(regimes) == len(returns_df)
        assert set(regimes).issubset({0, 1})

    @requires_hmmlearn
    def test_three_regimes(self, returns_df):
        regimes = detect_regimes(returns_df, n_regimes=3, rng_seed=42)
        assert len(regimes) == len(returns_df)
        assert len(set(regimes)) <= 3

    def test_invalid_method(self, returns_df):
        with pytest.raises(ValueError, match="Unsupported method"):
            detect_regimes(returns_df, method="magic")

    @requires_hmmlearn
    def test_single_column(self, returns_df):
        single = returns_df[["AAPL"]]
        regimes = detect_regimes(single, n_regimes=2, rng_seed=42)
        assert len(regimes) == len(single)


# ---------------------------------------------------------------------------
# construct_portfolio
# ---------------------------------------------------------------------------

class TestConstructPortfolio:
    def test_equal_weight(self, returns_df):
        w = construct_portfolio(returns_df, method="equal_weight", regime_aware=False)
        assert pytest.approx(sum(w.values())) == 1.0
        assert len(w) == 3

    def test_min_variance(self, returns_df):
        w = construct_portfolio(returns_df, method="min_variance", regime_aware=False)
        assert pytest.approx(sum(w.values()), abs=1e-6) == 1.0

    def test_hrp(self, returns_df):
        w = construct_portfolio(returns_df, method="hrp", regime_aware=False)
        assert pytest.approx(sum(w.values()), abs=1e-10) == 1.0

    @requires_hmmlearn
    def test_regime_aware(self, returns_df):
        regimes = detect_regimes(returns_df, n_regimes=2, rng_seed=42)
        w = construct_portfolio(returns_df, regime_aware=True, regimes=regimes)
        assert pytest.approx(sum(w.values()), abs=1e-6) == 1.0

    def test_regime_aware_no_regimes(self, returns_df):
        with pytest.raises(ValueError, match="regimes must be provided"):
            construct_portfolio(returns_df, regime_aware=True)

    def test_unknown_method(self, returns_df):
        with pytest.raises(ValueError):
            construct_portfolio(returns_df, method="magic", regime_aware=False)


# ---------------------------------------------------------------------------
# backtest
# ---------------------------------------------------------------------------

class TestBacktest:
    def test_basic(self, returns_df):
        w = {"AAPL": 0.5, "GLD": 0.3, "TLT": 0.2}
        result = backtest(returns_df, w)
        assert "equity_curve" in result
        assert "returns" in result
        assert "total_return" in result
        assert "sharpe_ratio" in result
        assert "max_drawdown" in result
        assert len(result["equity_curve"]) == len(returns_df)
        assert result["max_drawdown"] <= 0

    def test_equal_weight(self, returns_df):
        w = {"AAPL": 1.0 / 3, "GLD": 1.0 / 3, "TLT": 1.0 / 3}
        result = backtest(returns_df, w)
        assert result["equity_curve"].iloc[-1] > 0


# ---------------------------------------------------------------------------
# tearsheet
# ---------------------------------------------------------------------------

class TestTearsheet:
    def test_basic(self, returns_df):
        w = {"AAPL": 0.5, "GLD": 0.3, "TLT": 0.2}
        result = backtest(returns_df, w)
        ts = tearsheet(result)
        assert "overall_metrics" in ts

    @requires_hmmlearn
    def test_with_regimes(self, returns_df):
        regimes = detect_regimes(returns_df, n_regimes=2, rng_seed=42)
        w = {"AAPL": 0.5, "GLD": 0.3, "TLT": 0.2}
        result = backtest(returns_df, w)
        ts = tearsheet(result, regimes=regimes)
        assert "regime_metrics" in ts
        assert "attribution" in ts
        assert "comparison_table" in ts

    def test_save(self, returns_df):
        w = {"AAPL": 0.5, "GLD": 0.3, "TLT": 0.2}
        result = backtest(returns_df, w)
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            path = f.name
        try:
            tearsheet(result, save=path)
            assert os.path.exists(path)
            with open(path) as f:
                content = f.read()
            assert "QuantLite" in content
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Integration: full pipeline
# ---------------------------------------------------------------------------

class TestFullPipeline:
    @requires_hmmlearn
    def test_end_to_end(self, returns_df):
        """Test the full dream API pipeline with synthetic data."""
        regimes = detect_regimes(returns_df, n_regimes=2, rng_seed=42)
        weights = construct_portfolio(
            returns_df, method="hrp", regime_aware=True, regimes=regimes,
        )
        result = backtest(returns_df, weights)
        ts = tearsheet(result, regimes=regimes)
        assert "equity_curve" in ts
        assert "regime_metrics" in ts
        assert result["total_return"] != 0.0


class TestFetchAlignment:
    """The front door must not lose days when calendars differ."""

    @staticmethod
    def fake_fetch(frames):
        def _fetch(tickers, source=None, period=None, **kwargs):
            return {k: frames[k] for k in tickers}

        return _fetch

    def test_mondays_survive_next_to_bitcoin(self, monkeypatch):
        import quantlite.data
        from quantlite.pipeline import fetch

        ny = pd.bdate_range("2024-01-01", "2024-03-29", tz="America/New_York")
        utc = pd.date_range("2024-01-01", "2024-03-31", tz="UTC")
        spy = pd.DataFrame({"close": 100 * np.cumprod(np.full(len(ny), 1.01))}, index=ny)
        btc = pd.DataFrame({"close": 100 * np.cumprod(np.full(len(utc), 1.02))}, index=utc)
        monkeypatch.setattr(quantlite.data, "fetch", self.fake_fetch({"SPY": spy, "BTC": btc}))
        r = fetch(["SPY", "BTC"])
        assert (r.index.dayofweek == 0).sum() == 12
        assert (r.index.dayofweek >= 5).sum() == 0
        mondays = r[r.index.dayofweek == 0]
        assert np.allclose(mondays["SPY"], 0.01)
        assert np.allclose(mondays["BTC"], 1.02**3 - 1)  # Friday to Monday
        assert not r.isna().any().any()

    def test_tokyo_closes_keep_their_dates(self, monkeypatch):
        import quantlite.data
        from quantlite.pipeline import fetch

        tokyo = pd.bdate_range("2024-08-01", "2024-08-09", tz="Asia/Tokyo")
        nikkei = pd.DataFrame({"close": np.arange(1.0, len(tokyo) + 1)}, index=tokyo)
        monkeypatch.setattr(quantlite.data, "fetch", self.fake_fetch({"N225": nikkei}))
        r = fetch(["N225"])
        assert r.index[0] == pd.Timestamp("2024-08-02")
        assert r.loc["2024-08-05", "N225"] == pytest.approx(3 / 2 - 1)

    def test_string_index_from_a_cache(self, monkeypatch):
        import quantlite.data
        from quantlite.pipeline import fetch

        idx = pd.bdate_range("2024-08-01", "2024-08-09", tz="Asia/Tokyo").astype(str)
        frame = pd.DataFrame({"close": np.arange(1.0, len(idx) + 1)}, index=idx)
        monkeypatch.setattr(quantlite.data, "fetch", self.fake_fetch({"N225": frame}))
        assert fetch(["N225"]).index[0] == pd.Timestamp("2024-08-02")
