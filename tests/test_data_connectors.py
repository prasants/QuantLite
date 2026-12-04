"""Tests for quantlite.data connectors."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from quantlite.data import (
    DataSource,
    fetch,
    list_sources,
    register_source,
)
from quantlite.data.base import DataMetadata, attach_metadata, standardise_dataframe
from quantlite.data.cache import _cache_key, cache_get, cache_put, clear_cache


def _has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ohlcv(rows: int = 50) -> pd.DataFrame:
    """Create a toy OHLCV DataFrame."""
    idx = pd.bdate_range("2023-01-02", periods=rows, tz="UTC")
    rng = np.random.default_rng(42)
    close = 100 + rng.standard_normal(rows).cumsum()
    return pd.DataFrame(
        {
            "Open": close + rng.uniform(-1, 1, rows),
            "High": close + rng.uniform(0, 2, rows),
            "Low": close - rng.uniform(0, 2, rows),
            "Close": close,
            "Volume": rng.integers(1_000, 100_000, rows),
        },
        index=idx,
    )


def _mock_yfinance() -> MagicMock:
    """Create a mock yfinance module."""
    mock_yf = MagicMock()
    raw = _make_ohlcv()
    ticker = MagicMock()
    ticker.history.return_value = raw
    mock_yf.Ticker.return_value = ticker
    return mock_yf


# ---------------------------------------------------------------------------
# Base utilities
# ---------------------------------------------------------------------------


class TestStandardiseDataframe:
    def test_lowercases_columns(self) -> None:
        df = _make_ohlcv()
        result = standardise_dataframe(df)
        assert list(result.columns) == ["open", "high", "low", "close", "volume"]

    def test_sorts_by_index(self) -> None:
        df = _make_ohlcv().iloc[::-1]
        result = standardise_dataframe(df)
        assert result.index.is_monotonic_increasing

    def test_localises_naive_index(self) -> None:
        df = _make_ohlcv()
        df.index = df.index.tz_localize(None)
        result = standardise_dataframe(df)
        assert result.index.tz is not None

    def test_drops_all_nan_rows(self) -> None:
        df = _make_ohlcv()
        df.iloc[5] = np.nan
        result = standardise_dataframe(df)
        assert len(result) == len(df) - 1


class TestMetadata:
    def test_attach_and_read(self) -> None:
        df = _make_ohlcv()
        meta = DataMetadata(source="test", symbol="X", frequency="1d")
        attach_metadata(df, meta)
        assert df.attrs["metadata"].source == "test"
        assert df.attrs["metadata"].symbol == "X"


# ---------------------------------------------------------------------------
# Yahoo (mocked)
# ---------------------------------------------------------------------------


class TestYahooSource:
    def test_fetch_returns_standardised_df(self) -> None:
        mock_yf = _mock_yfinance()
        with patch.dict(sys.modules, {"yfinance": mock_yf}):
            df = fetch("AAPL", source="yahoo", cache=False)
            assert list(df.columns) == ["open", "high", "low", "close", "volume"]
            assert isinstance(df.index, pd.DatetimeIndex)

    def test_empty_raises(self) -> None:
        mock_yf = MagicMock()
        ticker = MagicMock()
        ticker.history.return_value = pd.DataFrame()
        mock_yf.Ticker.return_value = ticker
        with patch.dict(sys.modules, {"yfinance": mock_yf}), \
             pytest.raises(ValueError, match="No data"):
            fetch("BADTICKER", source="yahoo", cache=False)


# ---------------------------------------------------------------------------
# CCXT (mocked)
# ---------------------------------------------------------------------------


class TestCCXTSource:
    def test_fetch_candles(self) -> None:
        ts = int(dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
        candles = [
            [ts + i * 86_400_000, 100 + i, 105 + i, 95 + i, 102 + i, 1000]
            for i in range(10)
        ]
        mock_ccxt = MagicMock()
        exchange = MagicMock()
        exchange.fetch_ohlcv.return_value = candles
        mock_ccxt.binance = MagicMock(return_value=exchange)

        with patch.dict(sys.modules, {"ccxt": mock_ccxt}):
            df = fetch("BTC/USDT", source="ccxt", exchange="binance", cache=False)
            assert "close" in df.columns
            assert len(df) == 10

    def test_empty_raises(self) -> None:
        mock_ccxt = MagicMock()
        exchange = MagicMock()
        exchange.fetch_ohlcv.return_value = []
        mock_ccxt.binance = MagicMock(return_value=exchange)

        with patch.dict(sys.modules, {"ccxt": mock_ccxt}), \
             pytest.raises(ValueError, match="No data"):
            fetch("BAD/PAIR", source="ccxt", exchange="binance", cache=False)


# ---------------------------------------------------------------------------
# FRED (mocked)
# ---------------------------------------------------------------------------


class TestFREDSource:
    def test_fetch_series(self) -> None:
        idx = pd.date_range("2020-01-01", periods=30, freq="B")
        series = pd.Series(np.linspace(1.5, 2.0, 30), index=idx)
        mock_fredapi = MagicMock()
        fred_instance = MagicMock()
        fred_instance.get_series.return_value = series
        mock_fredapi.Fred.return_value = fred_instance

        with patch.dict(sys.modules, {"fredapi": mock_fredapi}), \
             patch.dict("os.environ", {"FRED_API_KEY": "test_key"}):
            df = fetch("DGS10", source="fred", cache=False)
            assert "close" in df.columns
            assert len(df) == 30

    def test_missing_api_key_raises(self) -> None:
        mock_fredapi = MagicMock()
        with patch.dict(sys.modules, {"fredapi": mock_fredapi}), \
             patch.dict("os.environ", {}, clear=True), pytest.raises(ValueError, match="API key"):
            fetch("DGS10", source="fred", cache=False)


# ---------------------------------------------------------------------------
# Local files
# ---------------------------------------------------------------------------


class TestLocalSource:
    def test_csv_loading(self, tmp_path: Path) -> None:
        df = _make_ohlcv()
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path)

        result = fetch(str(csv_path), source="local", cache=False)
        assert "close" in result.columns
        assert len(result) == len(df)

    @pytest.mark.skipif(
        not _has_pyarrow(),
        reason="pyarrow not installed",
    )
    def test_parquet_loading(self, tmp_path: Path) -> None:
        df = _make_ohlcv()
        pq_path = tmp_path / "test.parquet"
        df.to_parquet(pq_path)

        result = fetch(str(pq_path), source="local", cache=False)
        assert "close" in result.columns

    def test_missing_file_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            fetch("/nonexistent/file.csv", source="local", cache=False)

    def test_unsupported_format_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "data.xlsx"
        bad.touch()
        with pytest.raises(ValueError, match="Unsupported"):
            fetch(str(bad), source="local", cache=False)


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


class TestCaching:
    def test_write_and_read(self, tmp_path: Path) -> None:
        df = _make_ohlcv()
        df = standardise_dataframe(df)
        cache_put(df, "test", "SYM", {}, cache_dir=tmp_path)
        cached = cache_get("test", "SYM", {}, cache_dir=tmp_path)
        assert cached is not None
        assert len(cached) == len(df)

    def test_ttl_expiry(self, tmp_path: Path) -> None:
        df = _make_ohlcv()
        df = standardise_dataframe(df)
        cache_put(df, "test", "SYM", {}, cache_dir=tmp_path)

        cached = cache_get("test", "SYM", {}, cache_dir=tmp_path, ttl=0)
        assert cached is None

    def test_clear(self, tmp_path: Path) -> None:
        df = _make_ohlcv()
        df = standardise_dataframe(df)
        cache_put(df, "test", "A", {}, cache_dir=tmp_path)
        cache_put(df, "test", "B", {}, cache_dir=tmp_path)
        removed = clear_cache(cache_dir=tmp_path)
        assert removed == 2

    def test_cache_key_deterministic(self) -> None:
        k1 = _cache_key("yahoo", "AAPL", {"period": "5y"})
        k2 = _cache_key("yahoo", "AAPL", {"period": "5y"})
        assert k1 == k2

    def test_cache_key_varies_with_params(self) -> None:
        k1 = _cache_key("yahoo", "AAPL", {"period": "5y"})
        k2 = _cache_key("yahoo", "AAPL", {"period": "1y"})
        assert k1 != k2


# ---------------------------------------------------------------------------
# Plugin registration
# ---------------------------------------------------------------------------


class TestPluginRegistry:
    def test_builtin_sources(self) -> None:
        sources = list_sources()
        assert "yahoo" in sources
        assert "ccxt" in sources
        assert "fred" in sources
        assert "local" in sources

    def test_custom_registration(self) -> None:
        @register_source("test_custom")
        class CustomSource(DataSource):
            def fetch(self, symbol: str, **kwargs: Any) -> pd.DataFrame:
                return _make_ohlcv()

            def supported_symbols(self) -> list[str] | None:
                return ["TEST"]

        assert "test_custom" in list_sources()

    def test_non_datasource_raises(self) -> None:
        with pytest.raises(TypeError, match="not a DataSource"):

            @register_source("bad")
            class NotASource:  # type: ignore[type-arg]
                pass


# ---------------------------------------------------------------------------
# Unified fetch API
# ---------------------------------------------------------------------------


class TestFetchAPI:
    def test_list_of_symbols(self) -> None:
        mock_yf = _mock_yfinance()
        with patch.dict(sys.modules, {"yfinance": mock_yf}):
            result = fetch(["AAPL", "MSFT"], source="yahoo", cache=False)
            assert isinstance(result, dict)
            assert "AAPL" in result
            assert "MSFT" in result

    def test_dict_config(self) -> None:
        mock_yf = _mock_yfinance()
        with patch.dict(sys.modules, {"yfinance": mock_yf}):
            result = fetch({"AAPL": "yahoo"}, cache=False)
            assert isinstance(result, dict)
            assert "AAPL" in result

    def test_bad_type_raises(self) -> None:
        with pytest.raises(TypeError):
            fetch(123, cache=False)  # type: ignore[arg-type]

    def test_auto_infer_ccxt(self) -> None:
        from quantlite.data import _infer_source

        assert _infer_source("BTC/USDT") == "ccxt"
        assert _infer_source("data.csv") == "local"
        assert _infer_source("AAPL") == "yahoo"


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    def test_unknown_source_raises(self) -> None:
        with pytest.raises(KeyError, match="Unknown data source"):
            fetch("AAPL", source="nonexistent", cache=False)

    def test_missing_dependency(self) -> None:
        # Remove yfinance from sys.modules to trigger ImportError
        with patch.dict(sys.modules, {"yfinance": None}), pytest.raises(ImportError):
            fetch("AAPL", source="yahoo", cache=False)


# ---------------------------------------------------------------------------
# Behaviour added in 1.13: time convention, cache fidelity, honoured options
# ---------------------------------------------------------------------------


class TestTimeConvention:
    def test_intraday_new_york_is_converted_to_utc(self) -> None:
        idx = pd.DatetimeIndex(["2024-01-02 09:30", "2024-01-02 09:31"], tz="America/New_York")
        out = standardise_dataframe(pd.DataFrame({"Close": [1.0, 2.0]}, index=idx))
        assert str(out.index.tz) == "UTC"
        assert out.index[0] == pd.Timestamp("2024-01-02 14:30", tz="UTC")

    def test_daily_new_york_keeps_local_date_across_change_of_clocks(self) -> None:
        idx = pd.DatetimeIndex(["2024-03-08", "2024-03-11"], tz="America/New_York")
        out = standardise_dataframe(pd.DataFrame({"Close": [1.0, 2.0]}, index=idx))
        assert list(out.index) == [
            pd.Timestamp("2024-03-08", tz="UTC"),
            pd.Timestamp("2024-03-11", tz="UTC"),
        ]

    def test_mixed_offset_strings_keep_local_dates(self) -> None:
        idx = ["2024-03-08 00:00:00-05:00", "2024-03-11 00:00:00-04:00"]
        out = standardise_dataframe(pd.DataFrame({"Close": [1.0, 2.0]}, index=idx))
        assert [t.date() for t in out.index] == [dt.date(2024, 3, 8), dt.date(2024, 3, 11)]
        assert str(out.index.tz) == "UTC"

    def test_mixed_offset_intraday_strings_convert_to_utc(self) -> None:
        idx = ["2024-03-08 12:00:00-05:00", "2024-03-11 12:00:00-04:00"]
        out = standardise_dataframe(pd.DataFrame({"Close": [1.0, 2.0]}, index=idx))
        assert out.index[0] == pd.Timestamp("2024-03-08 17:00", tz="UTC")
        assert out.index[1] == pd.Timestamp("2024-03-11 16:00", tz="UTC")

    @pytest.mark.parametrize(
        ("raw", "unit_label"),
        [
            (1_704_067_200, "seconds"),
            (1_704_067_200_000, "milliseconds"),
            (1_704_067_200_000_000, "microseconds"),
            (1_704_067_200_000_000_000, "nanoseconds"),
        ],
    )
    def test_integer_epoch_unit_is_read_from_size(self, raw: int, unit_label: str) -> None:
        out = standardise_dataframe(pd.DataFrame({"Close": [1.0]}, index=[raw]))
        assert out.index[0] == pd.Timestamp("2024-01-01", tz="UTC"), unit_label

    def test_unparseable_stamp_raises(self) -> None:
        with pytest.raises(ValueError):
            standardise_dataframe(pd.DataFrame({"Close": [1.0, 2.0]}, index=["2024-01-01", "x"]))


class TestCacheFidelity:
    @staticmethod
    def _csv(monkeypatch: pytest.MonkeyPatch) -> None:
        from quantlite.data import cache as cache_mod

        monkeypatch.setattr(cache_mod, "_has_parquet", lambda: False)

    def test_dtypes_name_zone_and_metadata_round_trip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._csv(monkeypatch)
        idx = pd.DatetimeIndex(["2024-03-07", "2024-03-11"], tz="America/New_York", name="when")
        df = pd.DataFrame({"n": [1, 2], "flag": [True, False], "x": [0.1, 1 / 3]}, index=idx)
        meta = DataMetadata("yahoo", "AAPL", "1d", extra={"kind": "real"})
        attach_metadata(df, meta)
        cache_put(df, "yahoo", "AAPL", {}, cache_dir=tmp_path)
        back = cache_get("yahoo", "AAPL", {}, cache_dir=tmp_path)
        assert back is not None
        pd.testing.assert_frame_equal(df, back, check_freq=False)
        assert str(back.index.tz) == "America/New_York"
        assert back.attrs["metadata"] == meta

    def test_fixed_offset_zone_round_trips(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._csv(monkeypatch)
        idx = pd.DatetimeIndex(["2024-01-05 15:00"], tz=dt.timezone(dt.timedelta(hours=9)))
        df = pd.DataFrame({"x": [1.0]}, index=idx)
        cache_put(df, "s", "A", {}, cache_dir=tmp_path)
        back = cache_get("s", "A", {}, cache_dir=tmp_path)
        assert back is not None
        assert back.index.tz == idx.tz and list(back.index) == list(idx)

    def test_entry_written_by_an_older_version_still_loads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._csv(monkeypatch)
        path = cache_put(pd.DataFrame({"x": [1.0]}, index=pd.DatetimeIndex(["2024-01-01"], tz="UTC")),
                         "s", "A", {}, cache_dir=tmp_path)
        path.write_text(",x\n2024-01-01 00:00:00+00:00,1.0\n2024-01-02 00:00:00+00:00,2.0\n")
        back = cache_get("s", "A", {}, cache_dir=tmp_path)
        assert back is not None and back["x"].tolist() == [1.0, 2.0]
        assert isinstance(back.index, pd.DatetimeIndex) and back.attrs == {}

    def test_date_arguments_make_a_key_equal_to_their_iso_string(self) -> None:
        a = _cache_key("s", "A", {"start": dt.date(2024, 1, 1)})
        assert a == _cache_key("s", "A", {"start": "2024-01-01"})
        assert a != _cache_key("s", "A", {"start": dt.date(2024, 1, 2)})
        assert _cache_key("s", "A", {"end": pd.Timestamp("2024-01-01 12:00")})

    def test_unserialisable_argument_is_named(self) -> None:
        with pytest.raises(TypeError, match="argument 'client'"):
            _cache_key("s", "A", {"client": object()})

    def test_local_file_is_never_cached(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from quantlite.data import cache as cache_mod

        monkeypatch.setattr(cache_mod, "_DEFAULT_CACHE_DIR", tmp_path / "cache")
        p = tmp_path / "px.csv"
        pd.DataFrame({"Close": [1.0]}, index=pd.to_datetime(["2024-01-01"])).to_csv(p)
        fetch(str(p), source="local")
        assert not (tmp_path / "cache").exists()


class TestSourceOptions:
    @staticmethod
    def _csv(path: Path) -> None:
        idx = pd.date_range("2024-01-01", periods=6, freq="D", name="Date")
        pd.DataFrame({"Close": np.arange(6.0)}, index=idx).to_csv(path)

    def test_local_start_end_are_inclusive(self, tmp_path: Path) -> None:
        from quantlite.data.local import LocalSource

        p = tmp_path / "a.csv"
        self._csv(p)
        out = LocalSource().fetch(str(p), start="2024-01-02", end=dt.date(2024, 1, 4))
        assert out["close"].tolist() == [1.0, 2.0, 3.0]

    def test_local_period_counts_back_from_last_row(self, tmp_path: Path) -> None:
        from quantlite.data.local import LocalSource

        p = tmp_path / "a.csv"
        self._csv(p)
        assert LocalSource().fetch(str(p), period="2d")["close"].tolist() == [3.0, 4.0, 5.0]

    def test_local_rejects_unknown_option_and_lists_the_accepted_ones(self, tmp_path: Path) -> None:
        from quantlite.data.local import LocalSource

        p = tmp_path / "a.csv"
        self._csv(p)
        with pytest.raises(TypeError, match=r"'bogus'.*date_column, start, end, period"):
            LocalSource().fetch(str(p), bogus=1)

    def test_local_empty_window_and_bad_date_raise(self, tmp_path: Path) -> None:
        from quantlite.data.local import LocalSource

        p = tmp_path / "a.csv"
        self._csv(p)
        with pytest.raises(ValueError, match="2024-01-01 to 2024-01-06"):
            LocalSource().fetch(str(p), start="2030-01-01")
        with pytest.raises(ValueError, match="Cannot read start"):
            LocalSource().fetch(str(p), start="not a date")

    def test_datasets_start_end_interval_and_unknown(self) -> None:
        from quantlite.datasets import DatasetsSource

        out = DatasetsSource().fetch("equity", start="2020-01-01", end="2020-01-31")
        assert out.index[0] >= pd.Timestamp("2020-01-01", tz="UTC")
        assert out.index[-1] <= pd.Timestamp("2020-01-31", tz="UTC")
        assert len(DatasetsSource().fetch("equity", interval="1d")) > len(out)
        with pytest.raises(ValueError, match="interval='1h'"):
            DatasetsSource().fetch("equity", interval="1h")
        with pytest.raises(TypeError, match="'frequency'"):
            DatasetsSource().fetch("equity", frequency="1d")

    def test_unknown_source_error_lists_datasets(self) -> None:
        from quantlite.data.registry import get_source

        with pytest.raises(KeyError, match="datasets"):
            get_source("nope")

    def test_ccxt_since_forms_and_unknown_option(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import types

        from quantlite.data.crypto import CCXTSource

        seen: list[Any] = []

        class Ex:
            def fetch_ohlcv(self, symbol, timeframe=None, limit=None, since=None):  # type: ignore[no-untyped-def]
                seen.append(since)
                return [[1_704_153_600_000, 1, 2, 0.5, 1.5, 7]]

        mod = types.ModuleType("ccxt")
        mod.fakex = Ex  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "ccxt", mod)
        src = CCXTSource()
        src.fetch("BTC/USDT", exchange="fakex", since="2024-01-02")
        src.fetch("BTC/USDT", exchange="fakex", since=dt.date(2024, 1, 2))
        src.fetch("BTC/USDT", exchange="fakex", since=pd.Timestamp("2024-01-02", tz="UTC"))
        src.fetch("BTC/USDT", exchange="fakex", since=1_704_153_600_000)
        src.fetch("BTC/USDT", exchange="fakex")
        assert seen == [1_704_153_600_000] * 4 + [None]
        with pytest.raises(TypeError, match="'period'"):
            src.fetch("BTC/USDT", exchange="fakex", period="1y")

    def test_fred_maps_start_and_end(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import types

        from quantlite.data.fred import FREDSource

        got: dict[str, Any] = {}

        class Fred:
            def __init__(self, api_key: str) -> None:
                pass

            def get_series(self, symbol, observation_start=None, observation_end=None):  # type: ignore[no-untyped-def]
                got.update(start=observation_start, end=observation_end)
                return pd.Series([1.0], index=pd.to_datetime(["2024-01-03"]))

        mod = types.ModuleType("fredapi")
        mod.Fred = Fred  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "fredapi", mod)
        FREDSource().fetch("DGS10", api_key="k", start="2024-01-02", end="2024-01-05")
        assert got == {"start": "2024-01-02", "end": "2024-01-05"}
        with pytest.raises(ValueError, match="either end= or observation_end="):
            FREDSource().fetch("DGS10", api_key="k", end="2024-01-05", observation_end="x")

    def test_path_that_exists_without_a_known_suffix_is_local(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from quantlite.data import _infer_source

        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "prices.dat").write_text("x")
        monkeypatch.chdir(tmp_path)
        assert _infer_source("sub/prices.dat") == "local"
        assert _infer_source("SUB/PRICES.CSV") == "local"
        assert _infer_source("ETH/USDT") == "ccxt"


class TestStreamAndTypes:
    def test_ticker_without_usable_last_makes_no_tick_and_warns_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from quantlite.data import stream as stream_mod

        s = stream_mod.create_stream("BTC/USDT", exchange="fakex", use_websocket=False)
        with caplog.at_level("WARNING", logger=stream_mod.logger.name):
            for bad in ({}, {"last": None}, {"last": float("nan")}, {"last": 0.0}, {"last": -1}):
                assert s._make_tick("BTC/USDT", dict(bad, bid=1.0)) is None
        warnings = [r for r in caplog.records if "No usable last price" in r.getMessage()]
        assert len(warnings) == 1 and "BTC/USDT" in warnings[0].getMessage()
        tick = s._make_tick("BTC/USDT", {"last": 2.5})
        assert tick is not None and tick.price == 2.5

    def test_single_string_note_and_private_resultdict_keys(self) -> None:
        from quantlite.core.types import ResultDict

        r = ResultDict(score=1.0, _cache=3, notes="Short sample.")
        assert r.explain().endswith("Caveats: Short sample.")
        assert "cache" not in r.summary() and "_cache" not in r._repr_html_()
