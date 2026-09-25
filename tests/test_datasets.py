"""Tests for quantlite.datasets and the offline Dream API."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlite import datasets
from quantlite.datasets import available, describe, load


class TestCatalogue:
    def test_available_lists_real_first(self):
        names = available()
        assert names[:4] == ["dff", "dgs10", "dgs2", "dtwexbgs"]
        assert names[-1] == "four_assets"

    def test_describe_labels_kind_and_source(self):
        real = describe("dgs10")
        assert real.startswith("dgs10: Real.")
        assert "FRED" in real and "public-domain" in real.lower()
        synthetic = describe("four_assets")
        assert synthetic.startswith("four_assets: Synthetic.")
        assert "no history behind it" in synthetic

    def test_unknown_name_lists_options(self):
        with pytest.raises(ValueError, match="Available: dff, dgs10"):
            load("spx")


class TestRealSeries:
    @pytest.mark.parametrize("name", ["dgs10", "dgs2", "dff", "dtwexbgs"])
    def test_loads_as_float_series(self, name):
        s = load(name)
        assert isinstance(s, pd.Series)
        assert s.dtype == float
        assert isinstance(s.index, pd.DatetimeIndex)
        assert s.index.tz is None
        assert s.index.is_monotonic_increasing
        assert s.name == name
        assert not s.isna().any()

    def test_trimmed_to_2000_onward(self):
        assert load("dgs10").index[0].year == 2000
        assert load("dgs10").index[-1].year >= 2026

    def test_yields_are_plausible_percent_levels(self):
        s = load("dgs10")
        assert s.min() > 0.0 and s.max() < 10.0

    def test_returns_flag_refused_for_rates(self):
        with pytest.raises(ValueError, match="not a price"):
            load("dgs10", returns=True)


class TestSyntheticPanel:
    def test_prices_shape_and_columns(self):
        p = load("four_assets")
        assert list(p.columns) == ["equity", "gold", "bonds", "crypto"]
        assert len(p) == 2520
        assert (p > 0).all().all()
        assert p.index.name == "date"

    def test_returns_flag(self):
        r = load("four_assets", returns=True)
        assert len(r) == 2519
        assert abs(float(r.mean().mean())) < 0.01

    def test_crypto_is_fat_tailed_as_labelled(self):
        r = load("four_assets", returns=True)
        assert r["crypto"].kurt() > 2.0
        assert r["bonds"].std() < r["equity"].std() < r["crypto"].std()

    def test_deterministic_across_loads(self):
        a, b = load("four_assets"), load("four_assets")
        assert a.equals(b)


class TestDatasetsSource:
    def test_registered(self):
        from quantlite.data import list_sources

        assert "datasets" in list_sources()

    def test_fetch_single_symbol_offline(self):
        from quantlite.data import fetch

        df = fetch("equity", source="datasets", cache=False)
        assert "close" in df.columns
        assert df.index.tz is not None
        assert df.attrs["metadata"].extra["kind"] == "synthetic"

    def test_period_trims(self):
        from quantlite.data import fetch

        df = fetch("gold", source="datasets", period="1y", cache=False)
        assert 240 <= len(df) <= 270

    def test_bad_period_raises(self):
        from quantlite.data import fetch

        with pytest.raises(ValueError, match="period"):
            fetch("gold", source="datasets", period="soon", cache=False)

    def test_real_series_carries_citation(self):
        from quantlite.data import fetch

        df = fetch("dgs10", source="datasets", cache=False)
        assert "FRED" in df.attrs["metadata"].extra["citation"]

    def test_supported_symbols(self):
        src = datasets.DatasetsSource()
        symbols = src.supported_symbols()
        assert "equity" in symbols and "dgs10" in symbols

    def test_dream_api_runs_offline(self):
        import quantlite as ql

        data = ql.fetch(["equity", "gold", "bonds", "crypto"], period="5y", source="datasets", cache=False)
        assert list(data.columns) == ["equity", "gold", "bonds", "crypto"]
        assert 1200 <= len(data) <= 1320
        weights = ql.construct_portfolio(data, regime_aware=False)
        assert abs(sum(weights.values()) - 1.0) < 1e-9
        result = ql.backtest(data, weights)
        ts = ql.tearsheet(result)
        assert "overall_metrics" in ts
        assert "versus_gaussian" in ts and "honesty" in ts
        assert np.isfinite(ts["overall_metrics"]["sharpe_ratio"])
