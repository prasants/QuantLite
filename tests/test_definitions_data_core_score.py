"""Definition checks for data connectors, datasets, accessor, core types, doctor, score, reference.

Every test names what it checks with ``@pytest.mark.checks``. Where the library disagrees with the
definition the test keeps the correct expected value and is marked ``xfail(strict=True)`` with a
reason starting ``FINDING``. No test touches the network; connectors are checked against stubs
that stand in for the third-party packages, and every file is written to a temporary directory.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import datetime as dt
import hashlib
import importlib
import importlib.util
import json
import logging
import math
import os
import pickle
import re
import subprocess
import sys
import time
import types
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import quantlite
from quantlite import datasets as ds
from quantlite import reference as ref
from quantlite._doctor import doctor
from quantlite.core import types as ct
from quantlite.data import (
    DataMetadata,
    DataSource,
    attach_metadata,
    cache_get,
    cache_put,
    clear_cache,
    fetch,
    get_source,
    list_sources,
    register_source,
    standardise_dataframe,
)
from quantlite.data import cache as cache_mod
from quantlite.data import registry as reg
from quantlite.data import stream as stream_mod
from quantlite.data.crypto import CCXTSource
from quantlite.data.fred import FREDSource
from quantlite.data.local import LocalSource
from quantlite.data.yahoo import YahooSource
from quantlite.score import (
    COMPONENT_WEIGHTS,
    Alert,
    AlertKind,
    AttestedScore,
    Cadence,
    FirewallError,
    IntegrityFlag,
    Monitor,
    ScoreArtifact,
    ScoreHistory,
    Severity,
    SourceAttestation,
    assert_firewall,
    compute_score,
    input_digest,
    is_independent,
    validate_track_record,
    verify_artifact,
)
from quantlite.score import DataSource as ScoreSource
from quantlite.score import _qls1 as q1
from quantlite.score import engine as engine_mod
from quantlite.score import monitoring as mon_mod
from quantlite.score import provenance as prov_mod

REPO = Path(quantlite.__file__).resolve().parents[2]
PKG_PARENT = str(Path(quantlite.__file__).resolve().parents[1])
D = dt.date


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = PKG_PARENT
    return env


def _py(code):
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env=_env(), cwd=str(Path(PKG_PARENT).parent), check=True)
    return out.stdout.strip()


def _same(a, b):
    """Deep equality that understands dataclasses, dicts, arrays and pandas objects."""
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return type(a) is type(b) and all(
            _same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    if isinstance(a, dict):
        return type(a) is type(b) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(
            a, b, equal_nan=True)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, (pd.DataFrame, pd.Series, pd.Index)):
        return a.equals(b)
    if isinstance(a, float) and a != a:
        return isinstance(b, float) and b != b
    return a == b


def _noise(n, seed, mu=0.0007, sd=0.01):
    return np.random.default_rng(seed).normal(mu, sd, n)


# ======================================================================================
# quantlite.data.base
# ======================================================================================


@pytest.mark.checks("quantlite.data.base.standardise_dataframe")
def test_standardise_lowercases_sorts_and_drops_empty_rows():
    """Docstring: lowercase column names, sorted DatetimeIndex, fully-NaN rows dropped.

    Hand input of four rows out of order, one row entirely NaN.
    """
    idx = pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-04", "2024-01-02"])
    df = pd.DataFrame({" Open ": [3.0, 1.0, np.nan, 2.0], "CLOSE": [30.0, 10.0, np.nan, 20.0]},
                      index=idx)
    out = standardise_dataframe(df)
    assert list(out.columns) == ["open", "close"]
    assert out.index.is_monotonic_increasing
    assert out["close"].tolist() == [10.0, 20.0, 30.0]
    assert isinstance(out.index, pd.DatetimeIndex)


@pytest.mark.checks("quantlite.data.base.standardise_dataframe")
def test_standardise_keeps_partially_missing_rows_and_flattens_multiindex():
    """A row with one NaN is kept (only fully-NaN rows go); yfinance MultiIndex columns flatten."""
    mi = pd.MultiIndex.from_tuples([("Close", "AAPL"), ("Open", "AAPL")])
    df = pd.DataFrame([[1.0, np.nan], [np.nan, np.nan]], columns=mi,
                      index=pd.to_datetime(["2024-01-01", "2024-01-02"]))
    out = standardise_dataframe(df)
    assert list(out.columns) == ["close", "open"]
    assert len(out) == 1


@pytest.mark.checks("quantlite.data.base.standardise_dataframe")
def test_standardise_naive_dates_keep_their_calendar_date():
    """A timezone-naive date is localised to UTC without moving the date or the weekday."""
    df = pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.to_datetime(["2024-01-05", "2024-01-08"]))
    out = standardise_dataframe(df)
    assert str(out.index.tz) == "UTC"
    assert [t.date() for t in out.index] == [D(2024, 1, 5), D(2024, 1, 8)]
    assert [t.dayofweek for t in out.index] == [4, 0]


@pytest.mark.checks("quantlite.data.base.standardise_dataframe")
def test_standardise_tz_aware_tokyo_close_keeps_tokyo_date():
    """A Tokyo 15:00 close that is already tz-aware keeps the Tokyo date (Friday and Tuesday)."""
    idx = pd.DatetimeIndex(["2024-01-05 15:00", "2024-01-09 15:00"], tz="Asia/Tokyo")
    out = standardise_dataframe(pd.DataFrame({"Close": [1.0, 2.0]}, index=idx))
    assert [t.date() for t in out.index] == [D(2024, 1, 5), D(2024, 1, 9)]


@pytest.mark.checks("quantlite.data.base.standardise_dataframe")
def test_standardise_offset_string_index_keeps_local_date_and_monday():
    """A stamp written with an explicit offset should keep the calendar date it was written with."""
    idx = ["2024-01-05 00:00:00+09:00", "2024-01-08 00:00:00+09:00"]
    out = standardise_dataframe(pd.DataFrame({"Close": [1.0, 2.0]}, index=idx))
    assert [t.date() for t in out.index] == [D(2024, 1, 5), D(2024, 1, 8)]
    assert out.index[1].dayofweek == 0


@pytest.mark.checks("quantlite.data.base.standardise_dataframe")
def test_standardise_equity_next_to_seven_day_asset_aligns_by_date():
    """Two frames standardised by the same function should share an index convention."""
    ny = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"],
                          tz="America/New_York")
    eq = standardise_dataframe(pd.DataFrame({"Close": np.arange(5.0)}, index=ny))
    cr = standardise_dataframe(
        pd.DataFrame({"Close": np.arange(7.0)}, index=pd.date_range("2024-01-02", periods=7)))
    joined = pd.concat([eq["close"], cr["close"]], axis=1, sort=True)
    assert len(joined) == 7
    assert joined.iloc[:, 0].notna().sum() == 5


@pytest.mark.checks("quantlite.data.base.standardise_dataframe")
def test_standardise_does_not_modify_its_input():
    """A function documented to return a cleaned frame should leave the argument alone."""
    df = pd.DataFrame({"Close": [1.0]}, index=pd.to_datetime(["2024-01-01"]))
    standardise_dataframe(df)
    assert list(df.columns) == ["Close"]


@pytest.mark.checks("quantlite.data.base.attach_metadata", "quantlite.data.base.DataMetadata")
def test_attach_metadata_sets_attrs_and_returns_same_object():
    """attach_metadata puts the metadata in ``df.attrs['metadata']`` and returns the same frame."""
    df = pd.DataFrame({"close": [1.0]})
    meta = DataMetadata(source="x", symbol="Y", frequency="1d")
    assert attach_metadata(df, meta) is df
    assert df.attrs["metadata"] is meta
    assert meta.extra == {} and meta.fetch_time.tzinfo is not None
    other = DataMetadata(source="x", symbol="Y", frequency="1d")
    assert other.extra is not meta.extra
    with pytest.raises(dataclasses.FrozenInstanceError):
        meta.source = "z"  # type: ignore[misc]


@pytest.mark.checks("quantlite.data.base.DataSource.fetch",
                    "quantlite.data.base.DataSource.supported_symbols")
def test_datasource_is_abstract_and_needs_both_methods():
    """Subclasses must implement fetch and supported_symbols; the base class cannot be built."""
    with pytest.raises(TypeError):
        DataSource()  # type: ignore[abstract]

    class OnlyFetch(DataSource):
        def fetch(self, symbol, **kwargs):
            return pd.DataFrame()

    with pytest.raises(TypeError):
        OnlyFetch()  # type: ignore[abstract]


# ======================================================================================
# quantlite.data.cache
# ======================================================================================


def _csv_cache(monkeypatch):
    monkeypatch.setattr(cache_mod, "_has_parquet", lambda: False)


def _ohlc(index):
    n = len(index)
    return pd.DataFrame({"open": np.arange(n) + 0.1, "close": np.arange(n) * 1.1 + 1 / 3,
                         "volume": np.arange(n)}, index=index)


@pytest.mark.checks("quantlite.data.cache.cache_put", "quantlite.data.cache.cache_get")
def test_cache_round_trip_csv_utc_index(tmp_path, monkeypatch):
    """What is written is what is read back: values, dtypes, index values and tz (CSV engine)."""
    _csv_cache(monkeypatch)
    df = _ohlc(pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC", name="date"))
    path = cache_put(df, "yahoo", "AAPL", {"period": "5y"}, cache_dir=tmp_path)
    assert path.suffix == ".csv" and path.exists()
    back = cache_get("yahoo", "AAPL", {"period": "5y"}, cache_dir=tmp_path)
    pd.testing.assert_frame_equal(df, back, check_freq=False)
    assert isinstance(back.index, pd.DatetimeIndex)


@pytest.mark.checks("quantlite.data.cache.cache_put", "quantlite.data.cache.cache_get")
def test_cache_round_trip_keeps_datetime_index_across_dst_change(tmp_path, monkeypatch):
    """The index written must be a DatetimeIndex when read back, whatever the zone."""
    _csv_cache(monkeypatch)
    idx = pd.DatetimeIndex(["2024-03-07", "2024-03-08", "2024-03-11", "2024-03-12"],
                           tz="America/New_York")
    df = _ohlc(idx)
    cache_put(df, "yahoo", "AAPL", {}, cache_dir=tmp_path)
    back = cache_get("yahoo", "AAPL", {}, cache_dir=tmp_path)
    assert isinstance(back.index, pd.DatetimeIndex)
    assert list(back.index.tz_convert("UTC")) == list(idx.tz_convert("UTC"))


@pytest.mark.checks("quantlite.data.cache.cache_put", "quantlite.data.cache.cache_get")
def test_cache_round_trip_keeps_tokyo_instants_and_dates(tmp_path, monkeypatch):
    """A Tokyo index (no change of offset) comes back with the same instants and local dates."""
    _csv_cache(monkeypatch)
    idx = pd.DatetimeIndex(["2024-01-05 15:00", "2024-01-09 15:00"], tz="Asia/Tokyo")
    df = _ohlc(idx)
    cache_put(df, "yahoo", "N225", {}, cache_dir=tmp_path)
    back = cache_get("yahoo", "N225", {}, cache_dir=tmp_path)
    assert list(back.index.tz_convert("UTC")) == list(idx.tz_convert("UTC"))
    assert [t.date() for t in back.index] == [D(2024, 1, 5), D(2024, 1, 9)]


@pytest.mark.checks("quantlite.data.cache.cache_put", "quantlite.data.cache.cache_get")
def test_cache_round_trip_parquet_keeps_zone_and_dst_index(tmp_path):
    """With a parquet engine the New York index across a DST change round-trips exactly."""
    pytest.importorskip("pyarrow")
    idx = pd.DatetimeIndex(["2024-03-07", "2024-03-11"], tz="America/New_York")
    df = _ohlc(idx)
    path = cache_put(df, "yahoo", "AAPL", {}, cache_dir=tmp_path)
    assert path.suffix == ".parquet"
    back = cache_get("yahoo", "AAPL", {}, cache_dir=tmp_path)
    pd.testing.assert_frame_equal(df, back, check_freq=False)


@pytest.mark.checks("quantlite.data.cache.cache_get")
def test_cache_miss_expiry_and_ttl_override(tmp_path, monkeypatch):
    """Missing key returns None; a file older than 24h (daily) or 1h (intraday) is expired."""
    _csv_cache(monkeypatch)
    df = _ohlc(pd.date_range("2024-01-01", periods=3, tz="UTC"))
    assert cache_get("s", "A", {}, cache_dir=tmp_path) is None
    p_daily = cache_put(df, "s", "A", {}, cache_dir=tmp_path)
    p_intra = cache_put(df, "s", "A", {"interval": "1h"}, cache_dir=tmp_path)
    now = time.time()
    os.utime(p_daily, (now - 23 * 3600,) * 2)
    os.utime(p_intra, (now - 2 * 3600,) * 2)
    assert cache_get("s", "A", {}, cache_dir=tmp_path) is not None
    assert cache_get("s", "A", {"interval": "1h"}, cache_dir=tmp_path) is None
    assert cache_get("s", "A", {"interval": "1h"}, cache_dir=tmp_path, ttl=10_000) is not None
    os.utime(p_daily, (now - 25 * 3600,) * 2)
    assert cache_get("s", "A", {}, cache_dir=tmp_path) is None
    assert cache_get("s", "A", {}, cache_dir=tmp_path, ttl=10**7) is not None
    p_month = cache_put(df, "s", "B", {"interval": "1mo"}, cache_dir=tmp_path)
    os.utime(p_month, (now - 2 * 3600,) * 2)
    assert cache_get("s", "B", {"interval": "1mo"}, cache_dir=tmp_path) is not None


@pytest.mark.checks("quantlite.data.cache.cache_put")
def test_cache_key_depends_on_source_symbol_and_params_not_order(tmp_path, monkeypatch):
    """Different source, symbol or parameter value gives a different file; dict order does not."""
    _csv_cache(monkeypatch)
    df = _ohlc(pd.date_range("2024-01-01", periods=2, tz="UTC"))
    a = cache_put(df, "s", "A", {"x": 1, "y": 2}, cache_dir=tmp_path)
    assert cache_put(df, "s", "A", {"y": 2, "x": 1}, cache_dir=tmp_path) == a
    others = {cache_put(df, "t", "A", {"x": 1, "y": 2}, cache_dir=tmp_path),
              cache_put(df, "s", "B", {"x": 1, "y": 2}, cache_dir=tmp_path),
              cache_put(df, "s", "A", {"x": 2, "y": 2}, cache_dir=tmp_path)}
    assert a not in others and len(others) == 3


@pytest.mark.checks("quantlite.data.cache.cache_put")
def test_cache_put_strips_attrs_without_touching_original(tmp_path, monkeypatch):
    """Metadata attrs are not written to the file and stay on the caller's frame."""
    _csv_cache(monkeypatch)
    df = _ohlc(pd.date_range("2024-01-01", periods=2, tz="UTC"))
    df.attrs["metadata"] = object()
    cache_put(df, "s", "A", {}, cache_dir=tmp_path)
    assert "metadata" in df.attrs
    assert cache_get("s", "A", {}, cache_dir=tmp_path).attrs == {}


@pytest.mark.checks("quantlite.data.cache.clear_cache")
def test_clear_cache_counts_and_removes_only_cache_files(tmp_path, monkeypatch):
    """clear_cache removes .csv and .parquet files, returns the count, leaves other files."""
    _csv_cache(monkeypatch)
    df = _ohlc(pd.date_range("2024-01-01", periods=2, tz="UTC"))
    for sym in "ABC":
        cache_put(df, "s", sym, {}, cache_dir=tmp_path)
    (tmp_path / "keep.txt").write_text("x")
    (tmp_path / "old.parquet").write_bytes(b"")
    assert clear_cache(cache_dir=tmp_path) == 4
    assert [p.name for p in tmp_path.iterdir()] == ["keep.txt"]
    assert clear_cache(cache_dir=tmp_path) == 0
    assert clear_cache(cache_dir=tmp_path / "missing") == 0


# ======================================================================================
# quantlite.data.registry
# ======================================================================================


@pytest.fixture
def registry():
    saved = dict(reg._REGISTRY)
    yield reg
    reg._REGISTRY.clear()
    reg._REGISTRY.update(saved)


def _stub_cls(frame=None, symbols=None, record=None):
    class Stub(DataSource):
        def fetch(self, symbol, **kwargs):
            if record is not None:
                record.append((symbol, kwargs))
            df = standardise_dataframe((frame if frame is not None else pd.DataFrame(
                {"Close": [2.0, 1.0]}, index=pd.to_datetime(["2024-01-02", "2024-01-01"]))).copy())
            return attach_metadata(df, DataMetadata("stub", symbol, "1d"))

        def supported_symbols(self):
            return symbols

    return Stub


@pytest.mark.checks("quantlite.data.registry.register_source",
                    "quantlite.data.registry.get_source", "quantlite.data.registry.list_sources")
def test_registry_register_get_list(registry):
    """register_source adds a class, get_source returns a fresh instance, list is sorted."""
    cls = register_source("zz_stub")(_stub_cls())
    assert "zz_stub" in list_sources()
    assert list_sources() == sorted(list_sources())
    a, b = get_source("zz_stub"), get_source("zz_stub")
    assert isinstance(a, cls) and a is not b
    assert {"yahoo", "ccxt", "fred", "local"} <= set(list_sources())


@pytest.mark.checks("quantlite.data.registry.register_source",
                    "quantlite.data.registry.get_source")
def test_registry_errors_name_the_problem(registry):
    """Non-DataSource classes raise TypeError; unknown names raise KeyError listing the options."""
    with pytest.raises(TypeError, match="not a DataSource"):
        register_source("bad")(dict)
    with pytest.raises(TypeError):
        register_source("bad")(lambda: 1)
    with pytest.raises(KeyError, match="Unknown data source 'nope'.*yahoo"):
        get_source("nope")


@pytest.mark.checks("quantlite.data.registry.list_sources")
def test_registry_list_sources_empty_message(registry):
    """With nothing registered get_source says so rather than printing an empty list."""
    reg._REGISTRY.clear()
    assert list_sources() == []
    with pytest.raises(KeyError, match=r"\(none\)"):
        get_source("x")


# ======================================================================================
# quantlite.data (fetch) and the connectors, against stubs
# ======================================================================================


@pytest.fixture
def cache_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_mod, "_DEFAULT_CACHE_DIR", tmp_path / "cache")
    return tmp_path / "cache"


@pytest.mark.checks("quantlite.data.fetch")
def test_fetch_single_list_and_dict_forms(registry, cache_in_tmp):
    """A string returns a frame; a list or dict returns {symbol: frame}; bad types raise."""
    calls = []
    register_source("zz_stub")(_stub_cls(record=calls))
    one = fetch("A", source="zz_stub", cache=False, interval="1d")
    assert isinstance(one, pd.DataFrame) and one["close"].tolist() == [1.0, 2.0]
    assert calls[-1] == ("A", {"interval": "1d"})
    many = fetch(["A", "B"], source="zz_stub", cache=False)
    assert list(many) == ["A", "B"]
    mapped = fetch({"A": "zz_stub", "B": {"source": "zz_stub", "x": 1}}, cache=False)
    assert list(mapped) == ["A", "B"] and calls[-1] == ("B", {"x": 1})
    for bad in (3, ("A",)):
        with pytest.raises(TypeError, match="must be str, list, or dict"):
            fetch(bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Invalid config"):
        fetch({"A": 3}, cache=False)
    with pytest.raises(KeyError, match="Unknown data source"):
        fetch("A", source="nope", cache=False)


def _trap(name):
    class Trap(DataSource):
        def fetch(self, symbol, **kwargs):
            raise RuntimeError(f"routed {symbol!r} to {name}")

        def supported_symbols(self):
            return None

    return Trap


@pytest.mark.checks("quantlite.data.fetch")
def test_fetch_routes_pairs_ticker_and_absolute_paths(registry, cache_in_tmp):
    """'BTC/USDT' goes to ccxt, a ticker to yahoo, an absolute or ./ csv path to local.

    The three built-in sources are replaced by traps so that nothing touches the network.
    """
    for name in ("ccxt", "yahoo", "local"):
        reg._REGISTRY[name] = _trap(name)
    for symbol, name in [("BTC/USDT", "ccxt"), ("AAPL", "yahoo"), ("/tmp/p.csv", "local"),
                         ("./p.parquet", "local"), ("p.csv", "local"), ("q.pq", "local")]:
        with pytest.raises(RuntimeError) as exc:
            fetch(symbol, cache=False)
        assert exc.value.args[0] == f"routed {symbol!r} to {name}"


@pytest.mark.checks("quantlite.data.fetch")
def test_fetch_relative_csv_path_with_directory_goes_to_local(registry, cache_in_tmp, tmp_path,
                                                              monkeypatch):
    """The docstring promises .csv/.parquet paths are read locally."""
    (tmp_path / "data").mkdir()
    pd.DataFrame({"Close": [1.0]}, index=pd.to_datetime(["2024-01-01"])).to_csv(
        tmp_path / "data" / "prices.csv")
    monkeypatch.chdir(tmp_path)
    reg._REGISTRY["ccxt"] = _trap("ccxt")
    out = fetch("data/prices.csv", cache=False)
    assert out["close"].tolist() == [1.0]


@pytest.mark.checks("quantlite.data.fetch")
def test_fetch_cached_frame_still_carries_metadata(registry, cache_in_tmp):
    """A fetch result should look the same whether or not it came from the cache."""
    register_source("zz_stub")(_stub_cls())
    first = fetch("A", source="zz_stub")
    second = fetch("A", source="zz_stub")
    assert "metadata" in first.attrs
    assert "metadata" in second.attrs


@pytest.mark.checks("quantlite.data.fetch")
def test_fetch_accepts_date_objects_as_parameters(registry, cache_in_tmp):
    """Fetch forwards keyword arguments to the source; a date is a normal value."""
    register_source("zz_stub")(_stub_cls())
    out = fetch("A", source="zz_stub", start=dt.date(2024, 1, 1))
    assert len(out) == 2


@pytest.mark.checks("quantlite.data.fetch")
def test_fetch_local_file_is_not_served_stale(cache_in_tmp, tmp_path):
    """Rewriting a local file and fetching again should return the new numbers."""
    p = tmp_path / "px.csv"
    pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.to_datetime(["2024-01-01", "2024-01-02"])
                 ).to_csv(p)
    assert fetch(str(p), source="local")["close"].tolist() == [1.0, 2.0]
    pd.DataFrame({"Close": [5.0, 6.0]}, index=pd.to_datetime(["2024-01-01", "2024-01-02"])
                 ).to_csv(p)
    assert fetch(str(p), source="local")["close"].tolist() == [5.0, 6.0]


@pytest.mark.checks("quantlite.data.fetch", "quantlite.data.yahoo.YahooSource.fetch")
def test_fetch_yahoo_twice_returns_same_index_type(registry, cache_in_tmp, monkeypatch):
    """A cache hit should be indistinguishable from a fresh download."""
    _csv_cache(monkeypatch)
    idx = pd.DatetimeIndex(["2024-03-07", "2024-03-08", "2024-03-11"], tz="America/New_York")
    frame = pd.DataFrame({"Open": [1.0, 2, 3], "Close": [1.0, 2, 3]}, index=idx)
    monkeypatch.setitem(sys.modules, "yfinance", _fake_yfinance(frame, {}))
    a = fetch("AAPL", source="yahoo")
    b = fetch("AAPL", source="yahoo")
    assert isinstance(a.index, pd.DatetimeIndex)
    assert isinstance(b.index, pd.DatetimeIndex)


def _fake_yfinance(frame, calls):
    mod = types.ModuleType("yfinance")

    class Ticker:
        def __init__(self, symbol):
            calls["symbol"] = symbol

        def history(self, **kw):
            calls["kw"] = kw
            return frame.copy()

    mod.Ticker = Ticker
    return mod


@pytest.mark.checks("quantlite.data.yahoo.YahooSource.fetch")
def test_yahoo_fetch_parses_standardises_and_forwards(monkeypatch):
    """Stub yfinance: defaults period=5y, interval=1d; extras forwarded; columns lowercased."""
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-03"], tz="America/New_York")
    frame = pd.DataFrame({"Open": [1.0, 2.0], "High": [2.0, 3.0], "Low": [0.5, 1.0],
                          "Close": [1.5, 2.5], "Volume": [10, 20], "Dividends": [0.0, 0.0]},
                         index=idx)
    calls = {}
    monkeypatch.setitem(sys.modules, "yfinance", _fake_yfinance(frame, calls))
    out = YahooSource().fetch("AAPL", auto_adjust=False)
    assert calls["symbol"] == "AAPL"
    assert calls["kw"] == {"period": "5y", "interval": "1d", "auto_adjust": False}
    assert list(out.columns) == ["open", "high", "low", "close", "volume", "dividends"]
    assert out["close"].tolist() == [1.5, 2.5]
    meta = out.attrs["metadata"]
    assert (meta.source, meta.symbol, meta.frequency) == ("yahoo", "AAPL", "1d")
    out2 = YahooSource().fetch("AAPL", period="1mo", interval="1h")
    assert calls["kw"]["period"] == "1mo" and out2.attrs["metadata"].frequency == "1h"


@pytest.mark.checks("quantlite.data.yahoo.YahooSource.fetch",
                    "quantlite.data.yahoo.YahooSource.supported_symbols")
def test_yahoo_multiindex_empty_missing_dependency(monkeypatch):
    """MultiIndex columns flatten; empty data raises ValueError; no yfinance names the extra."""
    mi = pd.MultiIndex.from_tuples([("Close", "AAPL"), ("Open", "AAPL")])
    frame = pd.DataFrame([[1.0, 2.0]], columns=mi, index=pd.to_datetime(["2024-01-02"]))
    monkeypatch.setitem(sys.modules, "yfinance", _fake_yfinance(frame, {}))
    assert list(YahooSource().fetch("AAPL").columns) == ["close", "open"]
    monkeypatch.setitem(sys.modules, "yfinance", _fake_yfinance(frame.iloc[0:0], {}))
    with pytest.raises(ValueError, match="No data returned for symbol 'AAPL'"):
        YahooSource().fetch("AAPL")
    monkeypatch.setitem(sys.modules, "yfinance", None)
    with pytest.raises(ImportError, match=r"pip install quantlite\[yahoo\]"):
        YahooSource().fetch("AAPL")
    assert YahooSource().supported_symbols() is None


def _fake_ccxt(rows, calls, name="fakex"):
    mod = types.ModuleType("ccxt")

    class Ex:
        def fetch_ohlcv(self, symbol, timeframe=None, limit=None):
            calls.append((symbol, timeframe, limit))
            return rows

    setattr(mod, name, Ex)
    return mod


@pytest.mark.checks("quantlite.data.crypto.CCXTSource.fetch",
                    "quantlite.data.crypto.CCXTSource.supported_symbols")
def test_ccxt_fetch_converts_milliseconds_to_utc_and_names_columns(monkeypatch):
    """Candle timestamps are Unix milliseconds: 1704067200000 is 2024-01-01 00:00 UTC."""
    day = 86_400_000
    t0 = 1_704_067_200_000
    rows = [[t0 + day, 2, 3, 1, 2.5, 10], [t0, 1, 2, 0.5, 1.5, 7], [t0 + 2 * day, 3, 4, 2, 3.5, 9]]
    calls = []
    monkeypatch.setitem(sys.modules, "ccxt", _fake_ccxt(rows, calls))
    out = CCXTSource().fetch("BTC/USDT", exchange="fakex", timeframe="1d", limit=3)
    assert calls == [("BTC/USDT", "1d", 3)]
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert [t.date() for t in out.index] == [D(2024, 1, 1), D(2024, 1, 2), D(2024, 1, 3)]
    assert str(out.index.tz) == "UTC"
    assert out["close"].tolist() == [1.5, 2.5, 3.5]
    assert out.attrs["metadata"].extra == {"exchange": "fakex"}
    assert out.attrs["metadata"].frequency == "1d"
    assert CCXTSource().supported_symbols() is None


@pytest.mark.checks("quantlite.data.crypto.CCXTSource.fetch")
def test_ccxt_errors_and_defaults(monkeypatch):
    """Unknown exchange and empty data raise ValueError; default limit 1000; missing ccxt named."""
    calls = []
    monkeypatch.setitem(sys.modules, "ccxt", _fake_ccxt([], calls))
    with pytest.raises(ValueError, match="Unknown exchange 'nope'"):
        CCXTSource().fetch("BTC/USDT", exchange="nope")
    with pytest.raises(ValueError, match="No data returned for 'BTC/USDT' on fakex"):
        CCXTSource().fetch("BTC/USDT", exchange="fakex")
    assert calls == [("BTC/USDT", "1d", 1000)]
    monkeypatch.setitem(sys.modules, "ccxt", None)
    with pytest.raises(ImportError, match=r"pip install quantlite\[crypto\]"):
        CCXTSource().fetch("BTC/USDT")


@pytest.mark.checks("quantlite.data.crypto.CCXTSource.fetch")
def test_ccxt_unknown_option_is_not_silently_dropped(monkeypatch):
    """An argument that is accepted must be used or rejected."""
    seen = {}

    class Ex:
        def fetch_ohlcv(self, symbol, timeframe=None, limit=None, since=None):
            seen["since"] = since
            return [[1_704_067_200_000, 1, 2, 0.5, 1.5, 7]]

    mod = types.ModuleType("ccxt")
    mod.fakex = Ex
    monkeypatch.setitem(sys.modules, "ccxt", mod)
    try:
        CCXTSource().fetch("BTC/USDT", exchange="fakex", since=1_704_153_600_000)
    except (TypeError, ValueError):
        return
    assert seen["since"] == 1_704_153_600_000


def _fake_fredapi(series, calls=None):
    mod = types.ModuleType("fredapi")

    class Fred:
        def __init__(self, api_key=None):
            if calls is not None:
                calls["api_key"] = api_key

        def get_series(self, series_id, observation_start=None, observation_end=None, **kwargs):
            s = series.copy()
            if observation_start is not None:
                s = s[s.index >= pd.Timestamp(observation_start)]
            if observation_end is not None:
                s = s[s.index <= pd.Timestamp(observation_end)]
            return s

    mod.Fred = Fred
    return mod


@pytest.mark.checks("quantlite.data.fred.FREDSource.fetch",
                    "quantlite.data.fred.FREDSource.supported_symbols")
def test_fred_fetch_frame_shape_key_and_errors(monkeypatch):
    """Series becomes a 'close' column on a sorted UTC index; NaN rows go; key may be env var."""
    s = pd.Series([4.0, np.nan, 3.0, 5.0],
                  index=pd.to_datetime(["2024-01-04", "2024-01-03", "2024-01-02", "2024-01-05"]))
    calls = {}
    monkeypatch.setitem(sys.modules, "fredapi", _fake_fredapi(s, calls))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    with pytest.raises(ValueError, match="FRED API key required"):
        FREDSource().fetch("DGS10")
    out = FREDSource().fetch("DGS10", api_key="k1")
    assert calls["api_key"] == "k1"
    assert list(out.columns) == ["close"] and out["close"].tolist() == [3.0, 4.0, 5.0]
    assert out.index.is_monotonic_increasing and str(out.index.tz) == "UTC"
    assert out.attrs["metadata"].source == "fred" and out.attrs["metadata"].symbol == "DGS10"
    monkeypatch.setenv("FRED_API_KEY", "envkey")
    FREDSource().fetch("DGS10")
    assert calls["api_key"] == "envkey"
    monkeypatch.setitem(sys.modules, "fredapi", _fake_fredapi(s.iloc[0:0]))
    with pytest.raises(ValueError, match="No data returned for FRED series 'DGS10'"):
        FREDSource().fetch("DGS10")
    monkeypatch.setitem(sys.modules, "fredapi", None)
    with pytest.raises(ImportError, match=r"pip install quantlite\[fred\]"):
        FREDSource().fetch("DGS10")
    assert FREDSource().supported_symbols() is None


@pytest.mark.checks("quantlite.data.fred.FREDSource.fetch")
def test_fred_start_option_documented_in_docstring_restricts_dates(monkeypatch):
    """Docstring: 'start (str): Start date'."""
    s = pd.Series([1.0, 2.0, 3.0, 4.0], index=pd.to_datetime(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]))
    monkeypatch.setitem(sys.modules, "fredapi", _fake_fredapi(s))
    out = FREDSource().fetch("DGS10", api_key="k", start="2024-01-03")
    assert len(out) == 3


def _write_csv(path, index_name="Date"):
    df = pd.DataFrame({"Open": [1.1, 2.2, 3.3], "Close": [1.5, 2.5, 3.5], "Volume": [10, 20, 30]},
                      index=pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02"]))
    df.index.name = index_name
    df.to_csv(path)
    return df


@pytest.mark.checks("quantlite.data.local.LocalSource.fetch",
                    "quantlite.data.local.LocalSource.supported_symbols")
def test_local_csv_round_trip(tmp_path):
    """A CSV written with pandas comes back with the same numbers, lowercased and sorted."""
    p = tmp_path / "prices.csv"
    raw = _write_csv(p)
    out = LocalSource().fetch(str(p))
    assert list(out.columns) == ["open", "close", "volume"]
    exp = raw.sort_index()
    assert out["close"].tolist() == exp["Close"].tolist()
    assert out["open"].tolist() == exp["Open"].tolist()
    assert [t.date() for t in out.index] == [D(2024, 1, 1), D(2024, 1, 2), D(2024, 1, 3)]
    assert out.attrs["metadata"].source == "local"
    assert out.attrs["metadata"].frequency == "unknown"
    assert LocalSource().supported_symbols() is None


@pytest.mark.checks("quantlite.data.local.LocalSource.fetch")
def test_local_csv_date_column_and_tokyo_offsets(tmp_path):
    """date_column picks the index; explicit +09:00 stamps keep their Tokyo date."""
    p = tmp_path / "t.csv"
    p.write_text("Close,when\n1.0,2024-01-05 00:00:00+09:00\n2.0,2024-01-08 00:00:00+09:00\n")
    out = LocalSource().fetch(str(p), date_column="when")
    assert [t.date() for t in out.index] == [D(2024, 1, 5), D(2024, 1, 8)]
    assert out.index[1].dayofweek == 0


@pytest.mark.checks("quantlite.data.local.LocalSource.fetch")
def test_local_parquet_round_trip(tmp_path):
    """Parquet files, including .pq and a date_column, round-trip (needs a parquet engine)."""
    pytest.importorskip("pyarrow")
    raw = pd.DataFrame({"Close": [1.0, 2.0], "d": pd.to_datetime(["2024-01-02", "2024-01-01"])})
    raw.to_parquet(tmp_path / "a.parquet")
    raw.to_parquet(tmp_path / "b.pq")
    for name in ("a.parquet", "b.pq"):
        out = LocalSource().fetch(str(tmp_path / name), date_column="d")
        assert out["close"].tolist() == [2.0, 1.0]


@pytest.mark.checks("quantlite.data.local.LocalSource.fetch")
def test_local_errors(tmp_path):
    """Missing file, unsupported suffix and an empty file each raise the documented error."""
    with pytest.raises(FileNotFoundError, match="File not found"):
        LocalSource().fetch(str(tmp_path / "nope.csv"))
    (tmp_path / "x.xlsx").write_text("a")
    with pytest.raises(ValueError, match="Unsupported file format '.xlsx'"):
        LocalSource().fetch(str(tmp_path / "x.xlsx"))
    (tmp_path / "e.csv").write_text("Date,Close\n")
    with pytest.raises(ValueError, match="is empty"):
        LocalSource().fetch(str(tmp_path / "e.csv"))


@pytest.mark.checks("quantlite.data.local.LocalSource.fetch")
def test_local_unknown_option_is_not_silently_ignored(tmp_path):
    """An argument that is accepted must be used or rejected."""
    p = tmp_path / "prices.csv"
    _write_csv(p)
    try:
        out = LocalSource().fetch(str(p), bogus_option=True)
    except (TypeError, ValueError):
        return
    raise AssertionError(f"bogus_option was ignored; {len(out)} rows returned")


# ======================================================================================
# quantlite.data.stream
# ======================================================================================


@pytest.mark.checks("quantlite.data.stream.PriceTick.spread",
                    "quantlite.data.stream.PriceTick.mid_price")
def test_price_tick_spread_and_mid():
    """spread = ask - bid; mid = (bid + ask) / 2; None when either side is missing."""
    t = stream_mod.PriceTick("BTC/USDT", 100.0, bid=99.5, ask=100.75)
    assert t.spread() == pytest.approx(1.25, abs=1e-12)
    assert t.mid_price() == pytest.approx(100.125, abs=1e-12)
    assert stream_mod.PriceTick("X", 1.0, bid=0.0, ask=2.0).mid_price() == 1.0
    for kw in ({}, {"bid": 1.0}, {"ask": 1.0}):
        tk = stream_mod.PriceTick("X", 1.0, **kw)
        assert tk.spread() is None and tk.mid_price() is None


def _fake_poll_ccxt(tickers, name="fakex"):
    mod = types.ModuleType("ccxt")

    class Ex:
        def fetch_ticker(self, symbol):
            return tickers[symbol]

    setattr(mod, name, Ex)
    return mod


def _run(stream, wait=0.12):
    async def go():
        await stream.start()
        running = stream.is_running
        await asyncio.sleep(wait)
        await stream.stop()
        return running

    return asyncio.run(go())


@pytest.mark.checks("quantlite.data.stream.create_stream",
                    "quantlite.data.stream.PriceStream.start",
                    "quantlite.data.stream.PriceStream.stop",
                    "quantlite.data.stream.PriceStream.is_running",
                    "quantlite.data.stream.PriceStream.on_tick")
def test_stream_polling_delivers_ticks_to_callbacks(monkeypatch):
    """Stubbed ccxt ticker: price = 'last', time = ms / 1000, bid/ask/volume carried through."""
    tickers = {"BTC/USDT": {"last": 100.0, "bid": 99.0, "ask": 101.0,
                            "timestamp": 1_704_067_200_000, "quoteVolume": 55.0,
                            "baseVolume": 5.0}}
    monkeypatch.setitem(sys.modules, "ccxt", _fake_poll_ccxt(tickers))
    s = stream_mod.create_stream("btc-usd", exchange="FakeX", throttle_ms=0, use_websocket=False,
                                 poll_interval=0.01)
    got = []
    s.on_tick(got.append)
    assert not s.is_running
    assert _run(s) is True
    assert not s.is_running
    assert len(got) >= 2
    t = got[0]
    assert (t.symbol, t.price, t.bid, t.ask) == ("BTC/USDT", 100.0, 99.0, 101.0)
    assert t.timestamp == 1_704_067_200.0 and t.exchange == "fakex"
    assert t.mid_price() == 100.0 and t.spread() == 2.0
    assert t.volume == 55.0


@pytest.mark.checks("quantlite.data.stream.create_stream")
def test_create_stream_symbol_normalisation_and_options():
    """'BTC-USD' becomes 'BTC/USDT'; a string is wrapped in a list; extras reach PriceStream."""
    s = stream_mod.create_stream(["btc-usd", "ETH/USD", "sol-usdt", "BTC-EUR"], exchange="Kraken",
                                 throttle_ms=250, max_reconnects=3)
    assert s._symbols == ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BTC/EUR"]
    assert s._exchange_name == "kraken" and s._throttle_s == 0.25 and s._max_reconnects == 3
    assert stream_mod.create_stream("BTC-USD")._symbols == ["BTC/USDT"]
    assert not s.is_running


@pytest.mark.checks("quantlite.data.stream.PriceStream.on_tick",
                    "quantlite.data.stream.PriceStream.remove_callback")
def test_stream_remove_callback_and_failing_callback(monkeypatch, caplog):
    """A removed callback is not called; removing an unknown one raises ValueError; one callback
    raising does not stop the others."""
    tickers = {"BTC/USDT": {"last": 1.0, "timestamp": 1_704_067_200_000}}
    monkeypatch.setitem(sys.modules, "ccxt", _fake_poll_ccxt(tickers))
    s = stream_mod.create_stream("BTC/USDT", exchange="fakex", throttle_ms=0, use_websocket=False,
                                 poll_interval=0.01)
    a, b = [], []

    def bad(tick):
        raise RuntimeError("boom")

    s.on_tick(a.append)
    s.on_tick(b.append)
    s.on_tick(bad)
    s.remove_callback(bad)
    with pytest.raises(ValueError):
        s.remove_callback(bad)
    s.on_tick(bad)
    with caplog.at_level(logging.ERROR):
        _run(s)
    assert len(a) >= 2 and len(b) == len(a)
    assert any("Error in tick callback" in r.message for r in caplog.records)


@pytest.mark.checks("quantlite.data.stream.PriceStream.on_tick",
                    "quantlite.data.stream.PriceStream.remove_callback")
def test_stream_removed_callback_receives_nothing(monkeypatch):
    """After remove_callback the function is no longer invoked."""
    tickers = {"BTC/USDT": {"last": 1.0, "timestamp": 1_704_067_200_000}}
    monkeypatch.setitem(sys.modules, "ccxt", _fake_poll_ccxt(tickers))
    s = stream_mod.create_stream("BTC/USDT", exchange="fakex", throttle_ms=0, use_websocket=False,
                                 poll_interval=0.01)
    kept, dropped = [], []
    s.on_tick(kept.append)
    s.on_tick(dropped.append)
    s.remove_callback(dropped.append)
    _run(s)
    assert len(kept) >= 2 and dropped == []


@pytest.mark.checks("quantlite.data.stream.PriceStream.start")
def test_stream_throttle_keeps_first_tick_per_symbol(monkeypatch):
    """throttle_ms=60000 lets exactly one tick per symbol through in a 0.1 s run."""
    tickers = {"BTC/USDT": {"last": 1.0, "timestamp": 1}, "ETH/USDT": {"last": 2.0, "timestamp": 1}}
    monkeypatch.setitem(sys.modules, "ccxt", _fake_poll_ccxt(tickers))
    s = stream_mod.create_stream(["BTC/USDT", "ETH/USDT"], exchange="fakex", throttle_ms=60_000,
                                 use_websocket=False, poll_interval=0.01)
    got = []
    s.on_tick(got.append)
    _run(s)
    assert sorted(t.symbol for t in got) == ["BTC/USDT", "ETH/USDT"]


@pytest.mark.checks("quantlite.data.stream.PriceStream.start")
def test_stream_does_not_invent_a_zero_price(monkeypatch):
    """A price the exchange did not give must not appear as 0.0."""
    tickers = {"BTC/USDT": {"bid": 99.0, "ask": 101.0, "timestamp": 1_704_067_200_000}}
    monkeypatch.setitem(sys.modules, "ccxt", _fake_poll_ccxt(tickers))
    s = stream_mod.create_stream("BTC/USDT", exchange="fakex", throttle_ms=0, use_websocket=False,
                                 poll_interval=0.01)
    got = []
    s.on_tick(got.append)
    _run(s)
    assert all(t.price != 0.0 for t in got)


@pytest.mark.checks("quantlite.data.stream.PriceStream.start",
                    "quantlite.data.stream.PriceStream.stop")
def test_stream_async_iterator_and_context_manager(monkeypatch):
    """async with starts the stream; async for yields PriceTick; leaving stops it."""
    tickers = {"BTC/USDT": {"last": 7.0, "timestamp": 1_704_067_200_000}}
    monkeypatch.setitem(sys.modules, "ccxt", _fake_poll_ccxt(tickers))
    s = stream_mod.create_stream("BTC/USDT", exchange="fakex", throttle_ms=0, use_websocket=False,
                                 poll_interval=0.01)

    async def go():
        seen = []
        async with s:
            async for tick in s:
                seen.append(tick)
                if len(seen) == 3:
                    break
            running_inside = s.is_running
        return seen, running_inside

    seen, inside = asyncio.run(go())
    assert inside is True and not s.is_running
    assert [t.price for t in seen] == [7.0, 7.0, 7.0]


@pytest.mark.checks("quantlite.data.stream.PriceStream.start")
def test_stream_unknown_exchange_gives_up_after_max_reconnects(monkeypatch, caplog):
    """An unknown exchange raises inside the loop; after max_reconnects the stream stops itself."""
    monkeypatch.setitem(sys.modules, "ccxt", types.ModuleType("ccxt"))
    s = stream_mod.PriceStream(["BTC/USDT"], exchange="nope", use_websocket=False,
                               max_reconnects=1, reconnect_delay=0.001)

    async def go():
        await s.start()
        for _ in range(100):
            if not s.is_running:
                break
            await asyncio.sleep(0.01)
        await s.stop()

    with caplog.at_level(logging.ERROR):
        asyncio.run(go())
    assert any("Max reconnection attempts" in r.message for r in caplog.records)


# ======================================================================================
# quantlite.datasets
# ======================================================================================

_REAL = ("dff", "dgs10", "dgs2", "dtwexbgs")


@pytest.mark.checks("quantlite.datasets.available")
def test_available_lists_real_first_then_synthetic():
    """available() = sorted real series, then the synthetic panel (docs/datasets.md)."""
    assert ds.available() == ["dff", "dgs10", "dgs2", "dtwexbgs", "four_assets"]


@pytest.mark.checks("quantlite.datasets.load")
@pytest.mark.parametrize("name", ["dff", "dgs10", "dgs2", "dtwexbgs", "four_assets"])
def test_every_bundled_series_has_clean_index(name):
    """Sorted, unique, tz-naive DatetimeIndex named 'date', no NaN, finite values."""
    x = ds.load(name)
    assert isinstance(x.index, pd.DatetimeIndex)
    assert x.index.is_monotonic_increasing and x.index.is_unique
    assert x.index.tz is None and x.index.name == "date"
    vals = np.asarray(x.to_numpy(), dtype=float)
    assert np.isfinite(vals).all() and len(x) > 2000
    assert isinstance(x, pd.DataFrame) == (name == "four_assets")


@pytest.mark.checks("quantlite.datasets.load")
def test_yield_series_units_and_spot_values():
    """Percent per year: values within the range of US rates since 2000; spot values from FRED.

    DGS10 on 2000-01-03 was 6.58 and DGS2 6.38 (FRED history, recalled not downloaded); the DGS10
    all-time low of 0.52 percent was on 2020-08-04.
    """
    y10, y2, ff = ds.load("dgs10"), ds.load("dgs2"), ds.load("dff")
    for s in (y10, y2, ff):
        assert s.min() >= 0.0 and s.max() < 8.0
    assert y10.loc["2000-01-03"] == 6.58 and y2.loc["2000-01-03"] == 6.38
    assert y10.min() == 0.52 and y10.idxmin() == pd.Timestamp("2020-08-04")
    assert (ff.loc["2020-04-01":"2020-12-31"] < 0.5).all()
    assert (y10.name, y2.name, ff.name) == ("dgs10", "dgs2", "dff")


@pytest.mark.checks("quantlite.datasets.load")
def test_dollar_index_base_is_january_2006_equals_100():
    """Units 'index, January 2006 = 100': the mean of January 2006 is 100 to within 0.01."""
    s = ds.load("dtwexbgs")
    assert s.index[0] == pd.Timestamp("2006-01-02")
    assert s.loc["2006-01"].mean() == pytest.approx(100.0, abs=0.01)


def _missing_weekdays(s):
    from pandas.tseries.holiday import USFederalHolidayCalendar
    allb = pd.bdate_range(s.index[0], s.index[-1])
    hol = USFederalHolidayCalendar().holidays(s.index[0], s.index[-1])
    return allb.difference(s.index).difference(hol)


def _good_fridays(years):
    from dateutil.easter import easter
    return {pd.Timestamp(easter(y)) - pd.Timedelta(days=2) for y in years}


@pytest.mark.checks("quantlite.datasets.load")
@pytest.mark.parametrize("name", ["dgs10", "dgs2"])
def test_treasury_yields_have_no_gaps_beyond_weekends_holidays_and_closures(name):
    """Missing weekdays that are not US federal holidays are only Good Fridays and known market
    closures (11-12 Sep 2001, Reagan funeral 11 Jun 2004, Sandy 30 Oct 2012, Bush funeral 5 Dec
    2018)."""
    s = ds.load(name)
    extra = {pd.Timestamp(x) for x in ("2001-09-11", "2001-09-12", "2004-06-11", "2012-10-30",
                                      "2018-12-05")}
    allowed = _good_fridays(range(2000, 2027)) | extra
    assert set(_missing_weekdays(s)) <= allowed
    assert not s.index.dayofweek.isin([5, 6]).any()


@pytest.mark.checks("quantlite.datasets.load")
def test_fed_funds_rate_is_a_seven_day_series():
    """DFF is published every calendar day; the bundled file has no calendar gap."""
    s = ds.load("dff")
    assert len(s) == (s.index[-1] - s.index[0]).days + 1


# Weekdays missing from dtwexbgs that are not US federal holidays. They match days the Federal
# Reserve Board in Washington was closed (snow, storms, inaugurations, days of mourning, closures
# by executive order). Matched from recollection, not checked against the Board's calendar.
_DTWEX_CLOSURES = {pd.Timestamp(x) for x in (
    "2007-01-02", "2009-01-20", "2009-12-21", "2010-02-08", "2010-02-09", "2010-02-10",
    "2010-02-11", "2012-10-29", "2012-10-30", "2013-03-06", "2013-12-10", "2014-02-13",
    "2014-02-21", "2014-03-03", "2014-03-17", "2014-12-26", "2015-02-17", "2015-03-05",
    "2016-01-22", "2016-01-25", "2016-01-26", "2017-01-20", "2018-03-02", "2018-03-21",
    "2018-12-05", "2019-01-14", "2019-02-20", "2019-12-24", "2020-11-27", "2020-12-24",
    "2021-01-20")}


@pytest.mark.checks("quantlite.datasets.load")
def test_dollar_index_gaps_are_only_federal_holidays_and_known_closures():
    """Every weekday missing from dtwexbgs is a US federal holiday or one of 31 listed closure
    days (BEHAVIOUR: the list was read off the data, so this pins the gaps rather than proves
    them). describe() does not mention that such closures exist."""
    s = ds.load("dtwexbgs")
    assert set(_missing_weekdays(s)) == _DTWEX_CLOSURES
    assert not s.index.dayofweek.isin([5, 6]).any()


@pytest.mark.checks("quantlite.datasets.load")
def test_synthetic_panel_shape_labels_and_tail():
    """Four named columns, business days only, base near 100, crypto excess kurtosis above 9."""
    p = ds.load("four_assets")
    assert list(p.columns) == ["equity", "gold", "bonds", "crypto"]
    assert (p > 0).all().all()
    assert not p.index.dayofweek.isin([5, 6]).any()
    assert len(_bdays_missing(p)) == 0
    assert p.iloc[0].between(99.0, 101.0).all()
    r = ds.load("four_assets", returns=True)
    assert stats.kurtosis(r["crypto"]) > 9.0
    assert stats.kurtosis(r["equity"]) < 1.0
    text = ds.describe("four_assets")
    assert "Synthetic" in text and "no history behind it" in text and "price, base 100" in text


def _bdays_missing(p):
    return pd.bdate_range(p.index[0], p.index[-1]).difference(p.index)


@pytest.mark.checks("quantlite.datasets.load")
def test_load_returns_true_is_simple_percentage_change():
    """returns=True on the panel is p_t / p_{t-1} - 1, first row dropped (hand computation)."""
    p = ds.load("four_assets")
    r = ds.load("four_assets", returns=True)
    assert len(r) == len(p) - 1 and r.index[0] == p.index[1]
    exp = p.to_numpy()[1:] / p.to_numpy()[:-1] - 1.0
    assert np.allclose(r.to_numpy(), exp, rtol=0, atol=1e-15)


@pytest.mark.checks("quantlite.datasets.load")
@pytest.mark.parametrize("name", _REAL)
def test_load_returns_on_a_rate_series_raises_as_documented(name):
    """Documented: passing returns=True for a rate level raises ValueError."""
    with pytest.raises(ValueError, match="rate level in percent"):
        ds.load(name, returns=True)


@pytest.mark.checks("quantlite.datasets.load", "quantlite.datasets.describe")
def test_unknown_dataset_name_raises_with_choices():
    """An unknown name raises ValueError listing the available names."""
    for fn in (ds.load, ds.describe):
        with pytest.raises(ValueError, match="Unknown dataset 'nope'.*dgs10.*four_assets"):
            fn("nope")


@pytest.mark.checks("quantlite.datasets.describe")
def test_describe_carries_kind_units_and_citation():
    """describe() says Real or Synthetic, the units and the FRED citation."""
    t = ds.describe("dgs10")
    assert t.startswith("dgs10: Real.") and "Units: percent per year." in t
    assert "FRED, Federal Reserve Bank of St. Louis" in t
    assert "Units: index, January 2006 = 100." in ds.describe("dtwexbgs")
    assert ds.describe("four_assets").startswith("four_assets: Synthetic.")


@pytest.mark.checks("quantlite.datasets.DatasetsSource.fetch",
                    "quantlite.datasets.DatasetsSource.supported_symbols")
def test_datasets_source_fetch_panel_column_and_period():
    """fetch('equity') returns the panel column as 'close' on a UTC index; period trims by days."""
    src = ds.DatasetsSource()
    full = src.fetch("equity")
    panel = ds.load("four_assets")
    assert list(full.columns) == ["close"] and str(full.index.tz) == "UTC"
    assert np.array_equal(full["close"].to_numpy(), panel["equity"].to_numpy())
    five = src.fetch("equity", period="5y")
    cut = panel.index[-1] - pd.Timedelta(days=5 * 365)
    assert [t.tz_localize(None) for t in five.index] == list(panel.index[panel.index >= cut])
    assert len(src.fetch("gold", period="90d")) == int((panel.index >= panel.index[-1]
                                                      - pd.Timedelta(days=90)).sum())
    assert len(src.fetch("bonds", period="6mo")) == int((panel.index >= panel.index[-1]
                                                       - pd.Timedelta(days=180)).sum())
    meta = full.attrs["metadata"]
    assert meta.extra["kind"] == "synthetic" and meta.source == "datasets"
    y = src.fetch("dgs10")
    assert y.attrs["metadata"].extra["kind"] == "real" and len(y) == len(ds.load("dgs10"))
    assert set(src.supported_symbols()) == {"equity", "gold", "bonds", "crypto", "dgs10", "dgs2",
                                            "dff", "dtwexbgs"}


@pytest.mark.checks("quantlite.datasets.DatasetsSource.fetch")
def test_datasets_source_errors():
    """Bad period, the panel name and unknown names raise ValueError."""
    src = ds.DatasetsSource()
    with pytest.raises(ValueError, match="Unrecognised period"):
        src.fetch("equity", period="6m")
    with pytest.raises(ValueError, match="is a panel"):
        src.fetch("four_assets")
    with pytest.raises(ValueError, match="Unknown dataset"):
        src.fetch("nope")


@pytest.mark.checks("quantlite.datasets.DatasetsSource.fetch")
def test_datasets_source_ignores_start_silently():
    """start= is the usual way to cut a window in the other sources."""
    try:
        out = ds.DatasetsSource().fetch("equity", start="2020-01-01")
    except (TypeError, ValueError):
        return
    assert out.index[0] >= pd.Timestamp("2020-01-01", tz="UTC")


@pytest.mark.checks("quantlite.data.fetch", "quantlite.datasets.DatasetsSource.fetch")
def test_documented_offline_fetch_works_after_import_quantlite_alone():
    """The 'Dream API, offline' snippet, run in a new interpreter."""
    out = _py("import quantlite as ql\n"
              "d = ql.fetch(['equity','gold'], source='datasets', period='5y', cache=False)\n"
              "print(sorted(d))")
    assert out == "['equity', 'gold']"


# ======================================================================================
# quantlite.accessor
# ======================================================================================


@pytest.mark.checks("quantlite.accessor.SeriesAccessor.var")
def test_accessor_registration_needs_explicit_import():
    """Documented: importing quantlite alone does not register .ql; quantlite.accessor does."""
    out = _py("import pandas as pd\nimport quantlite\n"
              "a = hasattr(pd.Series, 'ql') or hasattr(pd.DataFrame, 'ql')\n"
              "import quantlite.accessor\n"
              "b = hasattr(pd.Series, 'ql') and hasattr(pd.DataFrame, 'ql')\n"
              "print(a, b)")
    assert out == "False True"


@pytest.fixture(scope="module")
def returns_frame():
    import quantlite.accessor  # noqa: F401  registers .ql
    return ds.load("four_assets", returns=True)


@pytest.mark.checks("quantlite.accessor.SeriesAccessor.var",
                    "quantlite.accessor.SeriesAccessor.cvar")
def test_accessor_var_and_cvar_equal_the_functions(returns_frame):
    """Series.ql.var / cvar return exactly what the wrapped functions return for the same
    Series (DatetimeIndex, and with one NaN), called on the Series itself."""
    from quantlite.risk.metrics import cvar, value_at_risk
    s = returns_frame["crypto"]
    for method in ("historical", "parametric", "cornish-fisher"):
        assert s.ql.var(0.01, method) == value_at_risk(s, alpha=0.01, method=method)
    assert s.ql.var() == value_at_risk(s)
    assert s.ql.cvar(0.01) == cvar(s, alpha=0.01) and s.ql.cvar() == cvar(s)
    sn = s.mask(s.index == s.index[10])
    assert _same(sn.ql.var(0.05), value_at_risk(sn, alpha=0.05))
    assert _same(sn.ql.cvar(0.05), cvar(sn, alpha=0.05))
    with pytest.raises(ValueError):
        s.ql.var(0.05, "nonsense")


@pytest.mark.checks("quantlite.accessor.SeriesAccessor.sharpe")
def test_accessor_sharpe_equals_function(returns_frame):
    """Series.ql.sharpe returns exactly what metrics.sharpe_ratio returns."""
    from quantlite.metrics import sharpe_ratio
    s = returns_frame["equity"]
    assert s.ql.sharpe(0.01, 365) == sharpe_ratio(s, risk_free_rate=0.01, freq=365)
    assert s.ql.sharpe() == sharpe_ratio(s)
    sn = s.mask(s.index == s.index[10])
    assert _same(sn.ql.sharpe(), sharpe_ratio(sn))


@pytest.mark.checks("quantlite.accessor.SeriesAccessor.sharpe")
def test_accessor_sharpe_is_mean_over_std_annualised():
    """Sharpe (1966): mean excess return over standard deviation, annualised by sqrt(freq)."""
    import quantlite.accessor  # noqa: F401
    x = _noise(1000, 5, 0.0009, 0.01)
    expected = x.mean() / x.std(ddof=1) * math.sqrt(252)
    assert pd.Series(x).ql.sharpe() == pytest.approx(expected, rel=1e-3)


@pytest.mark.checks("quantlite.accessor.SeriesAccessor.versus_gaussian",
                    "quantlite.accessor.SeriesAccessor.honesty_check",
                    "quantlite.accessor.SeriesAccessor.ruin_check")
def test_accessor_series_results_equal_the_functions(returns_frame):
    """versus_gaussian, honesty_check and ruin_check forward their keywords unchanged."""
    from quantlite.ergodicity.ruin import ruin_check
    from quantlite.honesty import honesty_check
    from quantlite.risk.gaussian import versus_gaussian
    s = returns_frame["crypto"]
    assert _same(s.ql.versus_gaussian(alpha=0.05), versus_gaussian(s, alpha=0.05))
    assert _same(s.ql.honesty_check(n_trials=8, seed=1, n_bootstrap=100),
                 honesty_check(s, n_trials=8, seed=1, n_bootstrap=100))
    assert _same(s.ql.ruin_check(leverage=2, seed=1, n_paths=500),
                 ruin_check(s, leverage=2, seed=1, n_paths=500))
    sn = s.mask(s.index == s.index[10])
    for method, fn in ((sn.ql.versus_gaussian, versus_gaussian),
                       (sn.ql.honesty_check, honesty_check), (sn.ql.ruin_check, ruin_check)):
        with pytest.raises(ValueError, match="NaN") as a:
            method()
        with pytest.raises(ValueError, match="NaN") as b:
            fn(sn)
        assert str(a.value) == str(b.value)


@pytest.mark.checks("quantlite.accessor.SeriesAccessor.garch")
def test_accessor_garch_equals_function(returns_frame):
    """Series.ql.garch is volatility.fit_garch on the values."""
    from quantlite.volatility import fit_garch
    s = returns_frame["equity"].iloc[:800]
    assert _same(s.ql.garch(model="gjr"), fit_garch(s, model="gjr"))


@pytest.mark.checks("quantlite.accessor.FrameAccessor.hrp", "quantlite.accessor.FrameAccessor.dcc")
def test_accessor_frame_hrp_and_dcc_equal_the_functions(returns_frame):
    """DataFrame.ql.hrp and .dcc return what hrp_weights and fit_dcc return for the frame."""
    from quantlite.portfolio.optimisation import hrp_weights
    from quantlite.volatility import fit_dcc
    assert _same(returns_frame.ql.hrp(), hrp_weights(returns_frame))
    small = returns_frame.iloc[:500, :3]
    assert _same(small.ql.dcc(), fit_dcc(small))


@pytest.mark.checks("quantlite.accessor.FrameAccessor.regimes")
def test_accessor_frame_regimes_equal_function(returns_frame):
    """DataFrame.ql.regimes is pipeline.detect_regimes (needs hmmlearn)."""
    pytest.importorskip("hmmlearn")
    from quantlite.pipeline import detect_regimes
    a = returns_frame.ql.regimes(n_regimes=2, rng_seed=1)
    b = detect_regimes(returns_frame, n_regimes=2, rng_seed=1)
    assert np.array_equal(a, b)


@pytest.mark.checks("quantlite.accessor.FrameAccessor.versus_gaussian",
                    "quantlite.accessor.FrameAccessor.honesty_check")
def test_accessor_frame_per_column_results(returns_frame):
    """One result per column, keyed by column name, each equal to the Series call."""
    vg = returns_frame.ql.versus_gaussian(alpha=0.05)
    hc = returns_frame.ql.honesty_check(n_bootstrap=50, seed=0)
    assert list(vg) == list(hc) == ["equity", "gold", "bonds", "crypto"]
    for col in vg:
        assert _same(vg[col], returns_frame[col].ql.versus_gaussian(alpha=0.05))
        assert _same(hc[col], returns_frame[col].ql.honesty_check(n_bootstrap=50, seed=0))


# ======================================================================================
# quantlite.core.types
# ======================================================================================


class _Thing(ct.Explainable):
    def __init__(self, notes=()):
        self.notes = notes
        self.name = "x"

    def summary(self):
        return "The number is 3."


@pytest.mark.checks("quantlite.core.types.Explainable.summary",
                    "quantlite.core.types.Explainable.explain")
def test_explainable_explain_appends_notes():
    """explain() = summary, then 'Caveats: ' plus the notes joined by a space; none, no line."""
    assert _Thing().explain() == "The number is 3."
    assert _Thing(("Short sample.", "Boundary fit.")).explain() == (
        "The number is 3.\nCaveats: Short sample. Boundary fit.")
    assert _Thing(["only one"]).explain().endswith("Caveats: only one")
    with pytest.raises(NotImplementedError):
        ct.Explainable().summary()


@pytest.mark.checks("quantlite.core.types.Explainable.explain")
def test_explainable_single_string_note_is_kept_whole():
    """A caveat given as one string should appear as written."""
    assert _Thing("Short sample.").explain().endswith("Caveats: Short sample.")


@dataclasses.dataclass
class _Fit(ct.Explainable):
    value: float
    label: str
    arr: object
    _secret: int = 7
    notes: tuple = ()

    def summary(self):
        return "Value <b>3</b> & more."


@pytest.mark.checks("quantlite.core.types.Explainable.explain")
def test_explainable_html_escapes_text_and_hides_private_fields():
    """_repr_html_ escapes labels, values and prose, and omits notes and underscore fields."""
    obj = _Fit(value=0.5, label="<script>alert(1)</script>", arr=np.zeros((3, 2)),
               notes=("a <note>",))
    html = obj._repr_html_()
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "Value &lt;b&gt;3&lt;/b&gt; &amp; more." in html and "a &lt;note&gt;" in html
    assert "_secret" not in html and ">notes<" not in html
    assert "ndarray of shape (3, 2)" in html and "0.5000" in html and ">value<" in html


class _Result(ct.ResultDict):
    pass


@pytest.mark.checks("quantlite.core.types.ResultDict.to_dict",
                    "quantlite.core.types.ResultDict.summary")
def test_resultdict_behaves_as_a_dict():
    """Equality, JSON, pickle, copies, mutation and attribute access all behave as for a dict."""
    r = _Result(pbo=0.25, n=3, label="x", notes=("careful",))
    plain = {"pbo": 0.25, "n": 3, "label": "x", "notes": ("careful",)}
    assert r == plain and plain == r and isinstance(r, dict) and len(r) == 4
    assert r["pbo"] == r.pbo == 0.25 and "pbo" in r and list(r) == list(plain)
    assert json.dumps(r) == json.dumps(plain)
    r2 = pickle.loads(pickle.dumps(r))
    assert type(r2) is _Result and r2 == r
    for c in (copy.copy(r), copy.deepcopy(r)):
        assert type(c) is _Result and c == r and c is not r
    r["pbo"] = 0.5
    assert r.pbo == 0.5
    del r["n"]
    assert "n" not in r and not hasattr(r, "n")
    td = r.to_dict()
    assert type(td) is dict and td == dict(r) and td is not r
    assert "pbo" in dir(r)
    assert r.summary() == "_Result: pbo 0.5000; label x."


@pytest.mark.checks("quantlite.core.types.ResultDict.to_dict")
def test_resultdict_missing_attribute_message_and_private_names():
    """A missing field raises AttributeError naming the fields; underscore names never look up."""
    r = _Result(a=1)
    with pytest.raises(AttributeError, match=r"_Result has no field 'zzz'; its fields are \['a'\]"):
        r.zzz  # noqa: B018
    assert getattr(r, "zzz", "d") == "d" and not hasattr(r, "zzz")
    r["_hidden"] = 1
    with pytest.raises(AttributeError):
        r._hidden  # noqa: B018
    assert _Result().summary() == "_Result"


@pytest.mark.checks("quantlite.core.types.ResultDict.summary")
def test_resultdict_explain_and_html_use_notes():
    """explain() carries the 'notes' entry; the HTML table escapes and omits 'notes'."""
    r = _Result(score=1.0, tag="<i>", notes=("be careful",))
    assert r.explain().endswith("Caveats: be careful")
    h = r._repr_html_()
    assert "&lt;i&gt;" in h and "<i>" not in h and ">notes<" not in h and ">score<" in h


@pytest.mark.checks("quantlite.core.types.ResultDict.summary")
def test_resultdict_html_hides_private_fields():
    """The same rule (private fields hidden) should hold for dict-based results."""
    r = _Result(score=1.0, _internal=99)
    assert "_internal" not in r._repr_html_()
    assert "internal" not in r.summary()


@pytest.mark.checks("quantlite.core.types.ResultDict.summary")
def test_resultdict_attribute_access_for_field_named_like_a_dict_method():
    """Documented in ResultDict: such a key is reached by indexing, not as an attribute."""
    r = _Result(values=[1, 2, 3])
    assert r["values"] == [1, 2, 3]
    assert callable(r.values)


@pytest.mark.checks("quantlite.core.types.BacktestResult", "quantlite.core.types.GreeksResult",
                    "quantlite.core.types.ReturnMoments", "quantlite.core.types.DrawdownInfo")
def test_result_dataclasses_repr_and_frozen():
    """Reprs follow the documented formats; instances are frozen."""
    bt = ct.BacktestResult(pd.Series([100.0, 1234.5]), pd.Series([0, 1]),
                           [("t", "buy", 1, 1.0, 1.0)], 1234.5)
    assert repr(bt) == "BacktestResult(final_value=1,234.50, trades=1, bars=2)"
    g = ct.GreeksResult(0.5, 0.01, 0.2, -0.03, 0.04)
    assert repr(g) == "Greeks(delta=0.5000, gamma=0.0100, vega=0.2000, theta=-0.0300, rho=0.0400)"
    m = ct.ReturnMoments(0.001, 0.02, -0.5, 4.0)
    assert repr(m) == "ReturnMoments(mean=0.001000, vol=0.020000, skew=-0.5000, kurt=4.0000)"
    d = ct.DrawdownInfo(-0.25, 12, 3, 15)
    assert repr(d) == "DrawdownInfo(max_dd=-0.2500, duration=12 periods)"
    for obj, attr in ((bt, "final_value"), (g, "delta"), (m, "mean"), (d, "duration")):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(obj, attr, 1)


@pytest.mark.checks("quantlite.core.types.GPDFit", "quantlite.core.types.GEVFit",
                    "quantlite.core.types.HillEstimate", "quantlite.core.types.TailRiskSummary")
def test_tail_dataclasses_repr_and_fields():
    """Reprs follow the documented formats and the summary nests the fits."""
    gpd = ct.GPDFit(0.2, 1.5, 3.0, 40, 1000)
    gev = ct.GEVFit(0.1, 2.0, 0.5)
    hill = ct.HillEstimate(3.5, 50)
    assert repr(gpd) == "GPDFit(shape=0.2000, scale=1.5000, threshold=3.0000, exceedances=40)"
    assert repr(gev) == "GEVFit(shape=0.1000, loc=2.0000, scale=0.5000)"
    assert repr(hill) == "HillEstimate(alpha=3.5000, k=50)"
    ts = ct.TailRiskSummary(gpd, hill, -0.02, -0.04, -0.03, -0.06, -0.08, 4.2)
    assert repr(ts) == ("TailRiskSummary(VaR95=-0.0200, VaR99=-0.0400, CVaR99=-0.0600, "
                        "tail_idx=3.5000)")
    assert ts.gpd_fit is gpd and ts.excess_kurtosis == 4.2
    with pytest.raises(dataclasses.FrozenInstanceError):
        gpd.shape = 1.0  # type: ignore[misc]


# ======================================================================================
# quantlite._doctor
# ======================================================================================

_EXTRAS = {"yahoo": ["yfinance"], "crypto": ["ccxt"], "fred": ["fredapi"], "pdf": ["weasyprint"],
           "all": ["yfinance", "ccxt", "fredapi", "weasyprint", "hmmlearn"]}


@pytest.mark.checks("quantlite._doctor.doctor")
def test_doctor_status_matches_importability_and_output(capsys):
    """Each extra is True iff its packages are findable; the table has version and install hints."""
    status = doctor(echo=False)
    assert capsys.readouterr().out == ""
    assert set(status) == set(_EXTRAS)
    for name, pkgs in _EXTRAS.items():
        assert status[name] == all(importlib.util.find_spec(p) is not None for p in pkgs)
    doctor()
    out = capsys.readouterr().out
    assert out.startswith(f"QuantLite {quantlite.__version__} on Python {sys.version.split()[0]}")
    for name, ok in status.items():
        line = next(ln for ln in out.splitlines() if ln.strip().startswith(name + " "))
        assert ("installed" in line) == ok
        assert (f"pip install quantlite[{name}]" in out) == (not ok)
    assert "quantlite.datasets.available()" in out


@pytest.mark.checks("quantlite._doctor.doctor")
def test_doctor_reports_missing_package_and_broken_find_spec(monkeypatch, capsys):
    """A package that cannot be found is reported missing; find_spec raising does not crash."""
    real = importlib.util.find_spec

    def fake(name, *a, **k):
        if name == "yfinance":
            return None
        if name == "ccxt":
            raise ValueError("broken")
        if name == "numpy":
            return None
        return real(name, *a, **k)

    monkeypatch.setattr(importlib.util, "find_spec", fake)
    status = doctor(echo=True)
    out = capsys.readouterr().out
    assert status["yahoo"] is False and status["crypto"] is False
    assert "pip install quantlite[yahoo]   (needs yfinance)" in out
    assert "Core packages missing: numpy" in out


@pytest.mark.checks("quantlite._doctor.doctor")
def test_doctor_all_extra_means_every_package_of_the_all_extra(monkeypatch):
    """pyproject.toml defines all = [yfinance, ccxt, fredapi, weasyprint, hmmlearn]."""
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda n, *a, **k: object() if n == "hmmlearn" else (
                            None if n in ("yfinance", "ccxt", "fredapi", "weasyprint")
                            else real(n, *a, **k)))
    assert doctor(echo=False)["all"] is False


# ======================================================================================
# quantlite.reference
# ======================================================================================


def _indep_sr0(n, v):
    g = 0.5772156649015329
    return math.sqrt(v) * ((1 - g) * stats.norm.ppf(1 - 1 / n)
                           + g * stats.norm.ppf(1 - 1 / (n * math.e)))


def _indep_psr(sr, bench, t, skew, kurt):
    """Bailey and Lopez de Prado (2012): Mertens standard error with (T - 1) and raw kurtosis."""
    se = math.sqrt((1 - skew * sr + (kurt - 1) / 4 * sr**2) / (t - 1))
    return stats.norm.cdf((sr - bench) / se)


def _indep_mintrl_years(freq, skew=0.0, kurt=3.0):
    sr, bench = 2 / math.sqrt(freq), 1 / math.sqrt(freq)
    var = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    return (1 + var * (stats.norm.ppf(0.95) / (sr - bench)) ** 2) / freq


@pytest.mark.checks("quantlite.reference.reference_check")
def test_reference_check_published_numbers_match_independent_formulas():
    """Each of the 29 published numbers equals an independent recomputation from the cited
    formula to one unit of its last printed digit, and QuantLite agrees with that recomputation.

    From memory (not looked up): Bailey and Lopez de Prado (2014) print SR0 = 0.1132 and DSR =
    0.9004 for N = 100 and 0.9505 for N = 46; Bailey and Lopez de Prado (2012) print the
    hedge-fund MinTRL of 4.99 years. The other published values are confirmed here only through
    their formulas.
    """
    rep = ref.reference_check(echo=False)
    assert len(rep.results) == 29 and rep.all_passed and rep.notes[0].startswith("Published")
    sr = 2.5 / math.sqrt(250)
    v = 0.5 / 250
    indep = {
        "DSR example: luck threshold SR0": (_indep_sr0(100, v), 4),
        "DSR example: N=100, skew -3, kurtosis 10": (
            _indep_psr(sr, _indep_sr0(100, v), 1250, -3, 10), 4),
        "DSR example: N=46": (_indep_psr(sr, _indep_sr0(46, v), 1250, -3, 10), 4),
        "DSR example: N=88, normal returns": (_indep_psr(sr, _indep_sr0(88, v), 1250, 0, 3), 4),
        "PSR: monthly SR 0.458, 2 years, normal": (_indep_psr(0.458, 0, 24, 0, 3), 3),
        "PSR: 2 years, skew -2.448, kurtosis 10.164": (_indep_psr(0.458, 0, 24, -2.448, 10.164), 3),
        "PSR: 3 years, same moments": (_indep_psr(0.458, 0, 36, -2.448, 10.164), 3),
        "MinTRL years, SR 2 vs 1, daily": (_indep_mintrl_years(252), 2),
        "MinTRL years, weekly": (_indep_mintrl_years(52), 2),
        "MinTRL years, monthly": (_indep_mintrl_years(12), 2),
        "MinTRL years, monthly hedge fund index": (_indep_mintrl_years(12, -0.72, 5.78), 2),
        "E[max of 2 normals] = 1/sqrt(pi)": (1 / math.sqrt(math.pi), None),
        "E[max of 3 normals] = 3/(2 sqrt(pi))": (3 / (2 * math.sqrt(math.pi)), None),
        "Normal 99% VaR, in standard deviations": (stats.norm.ppf(0.99), 6),
        "Normal 99% expected shortfall": (stats.norm.pdf(stats.norm.ppf(0.99)) / 0.01, 6),
        "Normal 97.5% expected shortfall": (stats.norm.pdf(stats.norm.ppf(0.975)) / 0.025, 6),
        "Kelly fraction, even-money bet, p = 0.6": (0.2, None),
        "Kelly growth per bet at f*": (
            math.log(2) + 0.6 * math.log(0.6) + 0.4 * math.log(0.4), None),
        "Parkinson vol, ln(H/L) = 0.02": (0.02 / (2 * math.sqrt(math.log(2))), None),
    }
    # The ten closed forms added in 1.13, each from numpy or scipy directly.
    four = np.array([0.02, -0.01, 0.02, -0.01])
    d1 = (math.log(42 / 40) + (0.10 + 0.5 * 0.2**2) * 0.5) / (0.2 * math.sqrt(0.5))
    d2 = d1 - 0.2 * math.sqrt(0.5)
    call = 42 * stats.norm.cdf(d1) - 40 * math.exp(-0.05) * stats.norm.cdf(d2)
    put = call - 42 + 40 * math.exp(-0.05)  # put-call parity
    star = np.zeros((5, 5))
    star[0, 1:] = star[1:, 0] = 1.0
    lead = np.abs(np.linalg.eigh(star)[1][:, -1])
    indep.update({
        "Sharpe ratio of +2%, -1%, +2%, -1%": (four.mean() / four.std(ddof=1), None),
        "Sortino ratio of the same returns": (
            four.mean() / math.sqrt(np.mean(np.minimum(four, 0.0) ** 2)), None),
        "Kelly fraction, coin paying +20% or -10%": ((0.5 * 0.2 - 0.5 * 0.1) / (0.2 * 0.1), None),
        "Drawdown of -10% then +5%": (1 - min(0.9, 0.9 * 1.05) / 1.0, None),
        "Black-Scholes call: S 42, K 40, r 10%, vol 20%, 6 months": (call, 2),
        "Black-Scholes put, same inputs": (put, 2),
        "Yield of a 10-year 5% bond priced at par": (0.05, None),
        "Effective number of bets, 4 equal uncorrelated bets": (4.0, None),
        "Gumbel copula upper tail dependence, theta = 2": (2 - 2 ** 0.5, None),
        "Eigenvector centrality of the hub of a 5-node star": (lead[0] / lead.sum(), None),
    })
    assert {r.name for r in rep.results} == set(indep)
    for r in rep.results:
        mine, decimals = indep[r.name]
        tol = 1e-6 if decimals is None else 10.0 ** -decimals
        assert abs(mine - r.published) <= tol * (1 + 1e-9), r.name
        assert abs(r.computed - mine) < 1e-8, r.name
        assert r.tolerance == tol


@pytest.mark.checks("quantlite.reference.ReferenceResult.difference",
                    "quantlite.reference.ReferenceResult.ok")
def test_reference_result_difference_and_ok_boundaries():
    """difference = computed - published; ok iff |difference| <= tolerance; NaN is not ok."""
    r = ref.ReferenceResult("n", "s", 1.0, 1.0004, 0.0005)
    assert r.difference == pytest.approx(0.0004, abs=1e-15) and r.ok
    assert not ref.ReferenceResult("n", "s", 1.0, 1.0006, 0.0005).ok
    assert ref.ReferenceResult("n", "s", 0.9004, 0.9005, 0.0001).ok
    assert not ref.ReferenceResult("n", "s", 1.0, math.nan, 1.0).ok
    assert ref.ReferenceResult("n", "s", 1.0, 0.9996, 0.0005).difference < 0


def _report():
    good = ref.ReferenceResult("good one", "src A", 2.0, 2.00001, 0.0001)
    bad = ref.ReferenceResult("bad one", "src <B>", 2.0, 2.5, 0.0001)
    return ref.ReferenceReport(results=(good, bad)), good, bad


@pytest.mark.checks("quantlite.reference.ReferenceReport.all_passed",
                    "quantlite.reference.ReferenceReport.failures",
                    "quantlite.reference.ReferenceReport.summary",
                    "quantlite.reference.ReferenceReport.table")
def test_reference_report_logic_summary_and_table():
    """all_passed, failures, summary text and table rows on a hand-built report."""
    rep, good, bad = _report()
    assert rep.all_passed is False and rep.failures == (bad,)
    assert rep.summary() == "1 of 2 published results NOT reproduced: bad one."
    lines = rep.table().splitlines()
    assert len(lines) == 3 and lines[1].startswith("  good one")
    assert lines[2].startswith("! bad one")
    assert "+5.00e-01" in lines[2] and "2.5" in lines[2]
    only_good = ref.ReferenceReport(results=(good,))
    assert only_good.all_passed and only_good.failures == ()
    assert only_good.summary().startswith("All 1 published results reproduced")
    assert "src &lt;B&gt;" in rep._repr_html_()


@pytest.mark.checks("quantlite.reference.reference_check")
def test_reference_check_failed_computation_is_a_failure_with_note(monkeypatch, capsys):
    """A check that raises is reported as a failed row (NaN) with the error in notes."""
    def boom():
        raise RuntimeError("kaput")

    monkeypatch.setattr(ref, "_checks", lambda: [("broken", "src", 1.0, 3, boom),
                                                 ("fine", "src", 2.0, None, lambda: 2.0)])
    rep = ref.reference_check(echo=True)
    out = capsys.readouterr().out
    assert not rep.all_passed and [r.name for r in rep.failures] == ["broken"]
    assert math.isnan(rep.results[0].computed)
    assert any("broken: raised RuntimeError: kaput" in n for n in rep.notes)
    assert "NOT reproduced: broken" in out


# ======================================================================================
# quantlite.score
# ======================================================================================


@pytest.fixture(scope="module")
def base():
    r = _noise(756, 11, 0.0007, 0.01)
    return r, compute_score(r, n_trials=5)


def _doc_grades():
    text = (REPO / "docs" / "score.md").read_text()
    rows = re.findall(r"\|\s*(?:&ge;|&lt;)\s*([0-9.]+)\s*\|\s*([A-F]\+?)\s*\|", text)
    return [(float(a), g) for a, g in rows if g != "F"], text


@pytest.mark.checks("quantlite.score.engine.compute_score", "quantlite.score.engine.ScoreResult")
def test_base_series_has_no_flags_and_expected_shape(base):
    """The fixture series is clean, so later tests see uncapped scores."""
    r, res = base
    assert res.flags == () and 0 <= res.score <= 100
    assert res.artifact.n_obs == 756 and res.artifact.n_trials == 5
    assert res.score == res.artifact.score and res.grade == res.artifact.grade
    assert res.components == res.artifact.components and res.metrics == res.artifact.metrics
    assert set(res.components) == set(COMPONENT_WEIGHTS)
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.score = 1.0  # type: ignore[misc]


@pytest.mark.checks("quantlite.score.engine.compute_score")
def test_composite_is_the_weighted_sum_with_documented_weights(base):
    """docs/score.md: weights 35/20/20/15/10; composite = sum of weight x component."""
    _, res = base
    text = (REPO / "docs" / "score.md").read_text()
    doc_w = {k.lower(): int(v) / 100 for k, v in re.findall(
        r"\|\s*(Skill|Robustness|Tail|Consistency|Sufficiency)\s*\|\s*(\d+)%", text)}
    assert doc_w == COMPONENT_WEIGHTS and sum(doc_w.values()) == pytest.approx(1.0, abs=1e-12)
    assert res.score == pytest.approx(sum(doc_w[k] * v for k, v in res.components.items()),
                                      abs=2e-6)


@pytest.mark.checks("quantlite.score.engine.compute_score")
def test_tail_consistency_sufficiency_components_by_hand(base):
    """Components recomputed from docs/score.md with numpy only (population moments for the
    shape terms; the difference from sample moments is O(1/n), so 0.05 points of tolerance)."""
    r, res = base
    n = len(r)
    cum = np.r_[1.0, np.cumprod(1 + r)]
    dd = float(np.min(cum / np.maximum.accumulate(cum) - 1))
    q = np.percentile(r, 5)
    cv = float(r[r <= q].mean())
    tail = (0.6 * max(0, 1 - abs(dd) / 0.5)
            + 0.4 * max(0, 1 - abs(cv) * math.sqrt(252) / 0.8)) * 100
    assert res.metrics["max_drawdown"] == pytest.approx(dd, abs=1e-6)
    assert res.metrics["cvar_95"] == pytest.approx(cv, abs=1e-6)
    assert res.components["tail"] == pytest.approx(tail, abs=1e-4)
    win, step = 63, 21
    means = [r[s:s + win].mean() for s in range(0, n - win + 1, step)]
    frac = float(np.mean([m > 0 for m in means]))
    assert res.components["consistency"] == pytest.approx(100 * frac, abs=1e-6)
    sd = r.std(ddof=1)
    sr = r.mean() / sd
    sk, ku = stats.skew(r), stats.kurtosis(r, fisher=False)
    mintrl = max((1 - sk * sr + (ku - 3) / 4 * sr**2) * (stats.norm.ppf(0.95) / sr) ** 2, 1.0)
    suff = 100 * min(1.0, n / max(mintrl, 252))
    assert res.components["sufficiency"] == pytest.approx(suff, abs=0.05)
    assert res.metrics["min_track_record_length"] == pytest.approx(mintrl, rel=2e-3)


@pytest.mark.checks("quantlite.score.engine.compute_score")
def test_skill_component_is_the_frozen_deflated_sharpe_by_hand(base):
    """QLS-1.0 skill = 100 x DSR with the frozen formula, written out here with scipy."""
    r, res = base
    n, trials = len(r), 5
    sd = r.std(ddof=1)
    sr = r.mean() / sd
    sk, ku = stats.skew(r), stats.kurtosis(r, fisher=False)
    se = lambda s: math.sqrt((1 - sk * s + (ku - 3) / 4 * s * s) / n)  # noqa: E731
    g = 0.5772156649015329
    emax = ((1 - g) * stats.norm.ppf(1 - 1 / trials)
            + g * stats.norm.ppf(1 - 1 / (trials * math.e)))
    dsr = stats.norm.cdf((sr - emax * se(0.0)) / se(sr))
    assert res.components["skill"] == pytest.approx(100 * dsr, abs=0.05)
    assert res.metrics["deflated_sharpe_ratio"] == pytest.approx(dsr, abs=5e-4)


@pytest.mark.checks("quantlite.score.engine.compute_score")
def test_robustness_component_logistic_and_bootstrap_percentile(base):
    """Robustness = 100 / (1 + exp(-1.2 x)) of the 5th percentile of bootstrapped Sharpe ratios.

    Independent stationary bootstrap (mean block sqrt(n), 8 seeds averaged); a single run of the
    library's percentile has a standard deviation of about 0.04 (measured over 40 seeds), so
    0.2 is five of them.
    """
    r, res = base
    p5 = res.metrics["bootstrap_sharpe_p5"]
    assert res.components["robustness"] == pytest.approx(100 / (1 + math.exp(-1.2 * p5)), abs=1e-4)
    n = len(r)
    L = int(math.sqrt(n))
    vals = []
    for seed in range(8):
        g = np.random.default_rng(seed)
        restart = g.random((1000, n)) < 1.0 / L
        restart[:, 0] = True
        newpos = g.integers(0, n, size=(1000, n))
        cols = np.arange(n)
        last = np.maximum.accumulate(np.where(restart, cols, 0), axis=1)
        idx = (np.take_along_axis(newpos, last, axis=1) + (cols - last)) % n
        s = r[idx]
        vals.append(np.percentile(s.mean(axis=1) / s.std(axis=1, ddof=1) * math.sqrt(252), 5))
    assert abs(p5 - float(np.mean(vals))) < 0.2


@pytest.mark.checks("quantlite.score.engine.compute_score")
def test_supporting_metrics_by_hand(base):
    """annualised_return, annualised_volatility and positive_window_fraction by hand."""
    r, res = base
    assert res.metrics["annualised_return"] == pytest.approx(
        np.prod(1 + r) ** (252 / len(r)) - 1, abs=1e-6)
    assert res.metrics["annualised_volatility"] == pytest.approx(
        r.std(ddof=1) * math.sqrt(252), abs=1e-6)


@pytest.mark.checks("quantlite.score.engine.compute_score")
def test_artifact_sharpe_metric_is_mean_over_std_annualised(base):
    """The artifact's sharpe_ratio should be the annualised Sharpe ratio, mean/std x sqrt(freq)."""
    r, res = base
    assert res.metrics["sharpe_ratio"] == pytest.approx(
        r.mean() / r.std(ddof=1) * math.sqrt(252), abs=1e-3)


@pytest.mark.checks("quantlite.score.engine.compute_score")
def test_compute_score_rejects_bad_input_and_documented_minimum():
    """Fewer than 30 observations, NaN/inf and n_trials < 1 raise ValueError."""
    with pytest.raises(ValueError, match="at least 30 observations"):
        compute_score(_noise(29, 1))
    with pytest.raises(ValueError, match="NaN or infinite"):
        compute_score(np.r_[_noise(40, 1), np.nan])
    with pytest.raises(ValueError, match="NaN or infinite"):
        compute_score(np.r_[_noise(40, 1), np.inf])
    with pytest.raises(ValueError, match="n_trials"):
        compute_score(_noise(40, 1), n_trials=0)
    assert compute_score(_noise(30, 1), n_bootstrap=20).artifact.n_obs == 30


@pytest.mark.checks("quantlite.score.engine.compute_score")
def test_scoring_is_deterministic_in_process_and_across_processes(base):
    """Same inputs give the same score, components and content hash; created_at is not hashed;
    a fresh interpreter reproduces the hash bit for bit."""
    r, res = base
    again = compute_score(r, n_trials=5)
    assert again.score == res.score and again.components == res.components
    assert again.artifact.content_hash == res.artifact.content_hash
    code = ("import numpy as np\nfrom quantlite.score import compute_score\n"
            "r = np.random.default_rng(11).normal(0.0007, 0.01, 756)\n"
            "print(compute_score(r, n_trials=5).artifact.content_hash)")
    assert _py(code) == res.artifact.content_hash
    assert compute_score(r, n_trials=5, seed=1).artifact.content_hash != res.artifact.content_hash
    assert compute_score(r, n_trials=6).artifact.content_hash != res.artifact.content_hash


@pytest.mark.checks("quantlite.score.engine.compute_score")
def test_grades_map_to_documented_score_ranges(base):
    """docs/score.md grade table: >=90 A+, >=80 A, >=65 B, >=50 C, >=35 D, otherwise F."""
    bands, _ = _doc_grades()
    assert bands == [(90.0, "A+"), (80.0, "A"), (65.0, "B"), (50.0, "C"), (35.0, "D")]

    def doc(s):
        return next((g for lo, g in bands if s >= lo), "F")

    for s in [100, 90, 89.999999, 80, 79.999999, 65, 64.999999, 50, 49.999999, 35, 34.999999, 0]:
        assert engine_mod._grade(s) == doc(s), s
    scores = set()
    for seed, mu in [(1, 0.004), (2, 0.002), (3, 0.0012), (4, 0.0006), (5, 0.0), (6, -0.001),
                     (7, 0.0030)]:
        res = compute_score(_noise(500, seed, mu, 0.01), n_bootstrap=50)
        assert res.grade == doc(res.score)
        scores.add(res.grade)
    assert len(scores) >= 3


def _ar1(n, phi, seed, drift=0.0, sd=0.004):
    e = np.random.default_rng(seed).normal(0, sd, n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x + drift


@pytest.mark.checks("quantlite.score.engine.compute_score")
def test_critical_flag_caps_at_40_and_warning_caps_at_70():
    """docs/score.md: a critical flag caps the composite at 40 (best grade D); a warning at 70
    (best grade B). Preconditions check the cap binds (uncapped weighted sum above the cap)."""
    crit = _ar1(600, 0.6, 3, drift=0.0035, sd=0.003)
    res = compute_score(crit, n_bootstrap=100)
    assert [f.severity for f in res.flags] == ["critical"]
    uncapped = sum(COMPONENT_WEIGHTS[k] * v for k, v in res.components.items())
    assert uncapped > 40 and res.score == 40.0 and res.grade == "D"
    r = np.random.default_rng(8).normal(0.003, 0.005, 300)
    r[[10, 60, 120, 200, 280]] = 0.3
    res = compute_score(r, n_bootstrap=100)
    assert {f.code for f in res.flags} == {"outlier_dependence"}
    uncapped = sum(COMPONENT_WEIGHTS[k] * v for k, v in res.components.items())
    assert uncapped > 70 and res.score == 70.0 and res.grade == "B"
    clean = np.random.default_rng(9).normal(0.003, 0.005, 400)
    res = compute_score(clean, n_bootstrap=100)
    assert res.flags == () and res.score > 70 and res.grade in ("A", "A+")


# ---- artifact ---------------------------------------------------------------------


@pytest.mark.checks("quantlite.score.artifact.input_digest")
def test_input_digest_is_sha256_of_little_endian_float64_bytes():
    """Spec: cast to little-endian float64, hash raw bytes with SHA-256; platform independent."""
    x = np.array([0.01, -0.02, 0.0, 1e-9])
    want = hashlib.sha256(np.array([0.01, -0.02, 0.0, 1e-9], dtype="<f8").tobytes()).hexdigest()
    assert input_digest(x) == want
    assert input_digest(x.astype(">f8")) == want and input_digest(list(x)) == want
    assert input_digest(x.astype(np.float32)) == hashlib.sha256(
        x.astype(np.float32).astype("<f8").tobytes()).hexdigest()
    pad = np.zeros(8)
    pad[::2] = x
    assert input_digest(pad[::2]) == want
    assert input_digest([]) == hashlib.sha256(b"").hexdigest()
    assert input_digest(x) != input_digest(x[::-1])


def _hash_by_spec(art):
    d = art.to_dict()
    d.pop("created_at")
    d.pop("content_hash")
    return hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@pytest.mark.checks("quantlite.score.artifact.ScoreArtifact.is_internally_consistent",
                    "quantlite.score.artifact.ScoreArtifact.to_dict")
def test_content_hash_covers_everything_except_created_at_and_itself(base):
    """Spec: SHA-256 over canonical JSON of every field but created_at and content_hash."""
    r, res = base
    art = res.artifact
    assert art.content_hash == _hash_by_spec(art) and art.is_internally_consistent()
    assert art.input_digest == hashlib.sha256(np.asarray(r, dtype="<f8").tobytes()).hexdigest()
    same = dataclasses.replace(art, created_at="1999-01-01T00:00:00+00:00", content_hash="")
    assert same.content_hash == art.content_hash
    changes = {"methodology_version": "QLS-9", "library_version": "0", "input_digest": "0" * 64,
               "n_obs": 1, "freq": 12, "n_trials": 99, "n_bootstrap": 7, "seed": 5,
               "score": art.score + 0.5, "grade": "A+",
               "components": {**art.components, "tail": 1.0},
               "metrics": {**art.metrics, "cvar_95": 0.0},
               "flags": (IntegrityFlag("x", "warning", "d"),)}
    assert set(changes) | {"created_at", "content_hash"} == {
        f.name for f in dataclasses.fields(art)}
    for name, value in changes.items():
        forged = dataclasses.replace(art, **{name: value}, content_hash=art.content_hash)
        assert not forged.is_internally_consistent(), name
        assert dataclasses.replace(art, **{name: value}, content_hash="").content_hash != \
            art.content_hash, name
    tampered_flag = dataclasses.replace(art, flags=(IntegrityFlag("x", "warning", "d"),),
                                        content_hash=art.content_hash)
    assert not tampered_flag.is_internally_consistent()


@pytest.mark.checks("quantlite.score.artifact.ScoreArtifact.to_json",
                    "quantlite.score.artifact.ScoreArtifact.from_json",
                    "quantlite.score.artifact.ScoreArtifact.to_dict")
def test_artifact_json_is_canonical_and_round_trips(base):
    """Sorted keys, no whitespace, exact floats; from_json(to_json(a)) equals a."""
    _, res = base
    art = res.artifact
    text = art.to_json()
    assert text == json.dumps(art.to_dict(), sort_keys=True, separators=(",", ":"))
    assert ", " not in text and ": " not in text
    back = ScoreArtifact.from_json(text)
    assert back == art and back.to_json() == text and back.is_internally_consistent()
    assert isinstance(back.flags, tuple)
    assert json.loads(text)["metrics"] == art.metrics
    flagged = compute_score(_ar1(400, 0.6, 3, 0.003), n_bootstrap=20).artifact
    assert flagged.flags and ScoreArtifact.from_json(flagged.to_json()) == flagged
    assert isinstance(flagged.to_dict()["flags"][0], dict)


@pytest.mark.checks("quantlite.score.artifact.ScoreArtifact.to_json",
                    "quantlite.score.engine.compute_score")
def test_artifact_json_is_strict_json_even_for_a_degenerate_record():
    """A published artifact parses with any JSON parser (RFC 8259 has no NaN): a metric with no
    defined value, here the Sharpe ratio of a constant series, is null."""
    for constant in (0.0, 0.001, 0.01, -0.003):
        # 0.01 is the telling case: sixty copies of it have a sample standard deviation of
        # 1.7e-18 from rounding, not zero, and a naive Sharpe ratio of 9e16.
        res = compute_score([constant] * 60, n_bootstrap=20)
        art = res.artifact
        parsed = json.loads(art.to_json(),
                            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        assert parsed["metrics"]["sharpe_ratio"] is None, constant
        assert res.metrics["sharpe_ratio"] is None
        assert [f.code for f in res.flags] == ["zero_variance"]
        assert all(v is None or (math.isfinite(v) and abs(v) < 1e6)
                   for v in art.metrics.values()), art.metrics
        assert math.isfinite(art.score)
        assert all(math.isfinite(v) for v in art.components.values())
        assert ScoreArtifact.from_json(art.to_json()) == art
        assert verify_artifact(art, [constant] * 60) is True


# ---- verification -----------------------------------------------------------------


@pytest.mark.checks("quantlite.score.engine.verify_artifact")
def test_verify_accepts_own_returns_object_and_json(base):
    """An artifact verifies against the returns it was computed from, as object or JSON."""
    r, res = base
    assert verify_artifact(res.artifact, r) is True
    assert verify_artifact(res.artifact.to_json(), r) is True
    assert verify_artifact(res.artifact, list(r)) is True
    assert verify_artifact(res.artifact, pd.Series(r)) is True


@pytest.mark.checks("quantlite.score.engine.verify_artifact")
def test_verify_fails_after_any_one_value_tamper(base):
    """Change any single return, by 1 ulp, by 1e-12 or by sign, and verification fails; so does
    dropping, adding, swapping or reordering values."""
    r, res = base
    rng = np.random.default_rng(0)
    idx = [0, 1, 377, 754, 755] + list(rng.integers(0, len(r), 25))
    for i in idx:
        for new in (np.nextafter(r[i], 1.0), r[i] + 1e-12, -r[i], r[i] * 1.01):
            if new == r[i]:
                continue
            t = r.copy()
            t[i] = new
            assert verify_artifact(res.artifact, t) is False, (i, new)
    assert verify_artifact(res.artifact, r[:-1]) is False
    assert verify_artifact(res.artifact, r[1:]) is False
    assert verify_artifact(res.artifact, np.r_[r, 0.0]) is False
    assert verify_artifact(res.artifact, r[::-1]) is False
    t = r.copy()
    t[[3, 4]] = t[[4, 3]]
    assert verify_artifact(res.artifact, t) is False
    assert verify_artifact(res.artifact, r.astype(np.float32)) is False


@pytest.mark.checks("quantlite.score.engine.verify_artifact")
def test_verify_fails_after_artifact_tamper_even_with_resealed_hash(base):
    """Edit any field: fails. Edit a field that decides the score, or the score, grade,
    components or flags themselves, and recompute the hash: still fails (recomputation). The
    library version is the one field that does not decide the verdict, and a methodology this
    library does not compute cannot be checked, which is an error and not a verdict."""
    r, res = base
    art = res.artifact
    for name, value in [("score", art.score + 1.0), ("grade", "A+"), ("n_trials", 1),
                        ("seed", 1), ("freq", 12), ("n_bootstrap", 10),
                        ("components", {**art.components, "skill": 99.0}),
                        ("flags", (IntegrityFlag("zero_variance", "critical", "x"),))]:
        assert verify_artifact(dataclasses.replace(art, **{name: value}), r) is False, name
        resealed = dataclasses.replace(art, **{name: value}, content_hash="")
        assert resealed.is_internally_consistent()
        assert verify_artifact(resealed, r) is False, name
    for name, value in [("library_version", "0.0.0"), ("methodology_version", "QLS-2.0")]:
        assert verify_artifact(dataclasses.replace(art, **{name: value}), r) is False, name
    later_version = dataclasses.replace(art, library_version="9.9.9", content_hash="")
    assert verify_artifact(later_version, r) is True
    unknown = dataclasses.replace(art, methodology_version="QLS-2.0", content_hash="")
    with pytest.raises(ValueError, match="QLS-2.0"):
        verify_artifact(unknown, r)
    # A supporting metric is a number a customer reads: a false one fails, hash recomputed or
    # not, one metric at a time and all together.
    for name, value in art.metrics.items():
        forged = {**art.metrics, name: value + 0.01}
        assert verify_artifact(dataclasses.replace(art, metrics=forged), r) is False, name
        resealed = dataclasses.replace(art, metrics=forged, content_hash="")
        assert resealed.is_internally_consistent()
        assert verify_artifact(resealed, r) is False, name
    rosy = {**art.metrics, "sharpe_ratio": 3.5, "max_drawdown": -0.01, "annualised_return": 0.9}
    assert verify_artifact(dataclasses.replace(art, metrics=rosy, content_hash=""), r) is False
    # Relabelling the issuing release as one from before 1.13 does not help: the Sharpe ratio
    # is then checked against the definition of that time, which this artifact does not hold.
    old_def = float(np.prod(1 + r)) ** (252 / len(r)) - 1
    old_def /= float(np.std(r, ddof=1) * math.sqrt(252))
    assert round(old_def, 6) != art.metrics["sharpe_ratio"]
    relabelled = dataclasses.replace(art, library_version="1.12.0", content_hash="")
    assert verify_artifact(relabelled, r) is False
    # Parameters no score can be computed with give False, never an exception.
    for name, value in [("n_bootstrap", 0), ("freq", 0), ("seed", -1), ("n_trials", 0),
                        ("freq", -252), ("n_bootstrap", -5)]:
        broken = dataclasses.replace(art, **{name: value}, content_hash="")
        assert verify_artifact(broken, r) is False, (name, value)
    for kw in ({"freq": 0}, {"n_bootstrap": 0}, {"n_trials": 0}):
        with pytest.raises(ValueError, match=next(iter(kw))):
            compute_score(r, **kw)
    edited = art.to_json().replace(f'"score":{art.score!r}', f'"score":{art.score + 1!r}')
    assert edited != art.to_json() and verify_artifact(edited, r) is False


# ---- QLS-1.0 frozen statistics ----------------------------------------------------


@pytest.mark.checks("quantlite.score._qls1.qls1_deflated_sharpe_ratio")
def test_qls1_dsr_matches_its_frozen_definition_written_out():
    """Frozen QLS-1.0 form: benchmark = E[max Z of N] x se(0), E[max] by the Euler-Mascheroni
    approximation, se = sqrt((1 - g3 s + (g4 - 3)/4 s^2) / n); DSR = Phi((s - benchmark)/se(s))."""
    g = 0.5772156649015329
    for s, n_t, n, sk, ku in [(0.08, 1, 500, 0.0, 3.0), (0.1, 10, 750, -0.5, 5.0),
                              (0.05, 100, 1250, -3.0, 10.0), (-0.02, 20, 300, 0.2, 3.5)]:
        se = lambda x, sk=sk, ku=ku, n=n: math.sqrt(  # noqa: E731
            (1 - sk * x + (ku - 3) / 4 * x * x) / n)
        bench = 0.0 if n_t == 1 else ((1 - g) * stats.norm.ppf(1 - 1 / n_t)
                                      + g * stats.norm.ppf(1 - 1 / (n_t * math.e))) * se(0.0)
        want = stats.norm.cdf((s - bench) / se(s))
        assert q1.qls1_deflated_sharpe_ratio(s, n_t, n, sk, ku) == pytest.approx(want, abs=1e-12)
    with pytest.raises(ValueError):
        q1.qls1_deflated_sharpe_ratio(0.1, 0, 100)
    with pytest.raises(ValueError):
        q1.qls1_deflated_sharpe_ratio(0.1, 5, 1)
    assert q1.qls1_deflated_sharpe_ratio(0.1, 1, 400) > q1.qls1_deflated_sharpe_ratio(0.1, 50, 400)


@pytest.mark.checks("quantlite.score._qls1.qls1_min_track_record_length")
def test_qls1_min_track_record_length_matches_frozen_definition():
    """Frozen QLS-1.0 form: max((1 - g3 s + (g4 - 3)/4 s^2) (z / (s - s*))^2, 1)."""
    z = stats.norm.ppf(0.95)
    assert q1.qls1_min_track_record_length(0.1) == pytest.approx((z / 0.1) ** 2, rel=1e-12)
    want = (1 - (-0.5) * 0.2 + (6 - 3) / 4 * 0.04) * (stats.norm.ppf(0.9) / (0.2 - 0.05)) ** 2
    got = q1.qls1_min_track_record_length(0.2, 0.05, 0.9, -0.5, 6.0)
    assert got == pytest.approx(want, rel=1e-12)
    assert q1.qls1_min_track_record_length(10.0) == 1.0
    assert q1.qls1_min_track_record_length(-0.1, -0.3) == pytest.approx((z / 0.2) ** 2, rel=1e-12)
    with pytest.raises(ValueError, match="must differ"):
        q1.qls1_min_track_record_length(0.1, 0.1)


# ---- integrity --------------------------------------------------------------------


def _codes(flags):
    return {(f.code, f.severity) for f in flags}


@pytest.mark.checks("quantlite.score.integrity.IntegrityFlag",
                    "quantlite.score.integrity.validate_track_record")
def test_flags_non_finite_zero_variance_and_short_record():
    """Empty or non-finite, constant and short records are critical, with documented codes."""
    assert _codes(validate_track_record([])) == {("non_finite_values", "critical")}
    assert _codes(validate_track_record(np.r_[_noise(50, 1), np.nan])) == {
        ("non_finite_values", "critical")}
    assert _codes(validate_track_record([0.001] * 60)) == {("zero_variance", "critical")}
    short = validate_track_record(_noise(100, 1), freq=252)
    assert ("short_record", "critical") in _codes(short)
    assert "at least 126" in next(f for f in short if f.code == "short_record").detail
    assert "short_record" not in {f.code for f in validate_track_record(_noise(126, 1))}
    assert ("short_record", "critical") in _codes(validate_track_record(_noise(125, 1)))
    assert "short_record" not in {f.code for f in validate_track_record(_noise(40, 1), freq=12)}
    f = IntegrityFlag("a", "warning", "d")
    with pytest.raises(dataclasses.FrozenInstanceError):
        f.code = "b"  # type: ignore[misc]


@pytest.mark.checks("quantlite.score.integrity.validate_track_record")
def test_flag_truncated_start_fires_on_cherry_picked_start():
    """A record that opens with a hot first 10% and then has a modest edge trips
    start_date_sensitivity (dropping the first 10% cuts the Sharpe by more than half)."""
    r = _noise(756, 21, 0.0004, 0.01)
    r[:75] += 0.012
    flags = validate_track_record(r)
    assert ("start_date_sensitivity", "warning") in _codes(flags)
    n = len(r)
    full = r.mean() / r.std(ddof=1)
    trimmed = r[int(n * 0.1):].mean() / r[int(n * 0.1):].std(ddof=1)
    assert trimmed < 0.5 * full
    assert "start_date_sensitivity" not in {
        f.code for f in validate_track_record(_noise(756, 22, 0.002, 0.01))}


@pytest.mark.checks("quantlite.score.integrity.validate_track_record")
def test_flag_sold_tail_series_fires_short_volatility_signature():
    """96% winning days of +0.3% and a 6% loss every 25th day: win rate above 85%, skew < -1."""
    n = 500
    r = np.where(np.arange(n) % 25 == 24, -0.06, 0.003) + np.random.default_rng(2).normal(
        0, 0.0005, n)
    assert (r > 0).mean() > 0.85 and stats.skew(r) < -1
    assert ("short_volatility_signature", "warning") in _codes(validate_track_record(r))
    assert "short_volatility_signature" not in {
        f.code for f in validate_track_record(_noise(500, 3, 0.0005, 0.01))}


@pytest.mark.checks("quantlite.score.integrity.validate_track_record")
def test_flag_smoothing_and_outlier_dependence_thresholds():
    """Lag-1 autocorrelation above 0.30 is a warning, above 0.50 critical; five days making up
    more than half of all positive log growth is outlier_dependence."""
    for phi, want in [(0.2, None), (0.4, "warning"), (0.65, "critical")]:
        x = _ar1(3000, phi, 4) + 0.0004
        ac = np.corrcoef(x[:-1], x[1:])[0, 1]
        got = [f.severity for f in validate_track_record(x) if f.code == "excessive_smoothing"]
        assert got == ([want] if want else []), (phi, ac)
    r = np.random.default_rng(5).normal(0.0001, 0.005, 400)
    r[[10, 50, 90, 200, 300]] = 0.3
    assert ("outlier_dependence", "warning") in _codes(validate_track_record(r))
    top5 = np.sort(np.log1p(r)[np.log1p(r) > 0])[-5:].sum() / np.log1p(r)[np.log1p(r) > 0].sum()
    assert top5 > 0.5


@pytest.mark.checks("quantlite.score.integrity.validate_track_record")
def test_flags_quiet_on_plain_noise_with_a_clear_edge():
    """Honest iid noise with annualised Sharpe near 2 trips none of the pattern flags, except
    possibly start_date_sensitivity, whose rate is measured in the next test."""
    rng = np.random.default_rng(31)
    counts = {}
    for _ in range(300):
        for f in validate_track_record(rng.normal(0.0012, 0.01, 756)):
            counts[f.code] = counts.get(f.code, 0) + 1
    assert set(counts) <= {"start_date_sensitivity"}
    assert counts.get("start_date_sensitivity", 0) <= 3


@pytest.mark.checks("quantlite.score.integrity.validate_track_record")
def test_false_flag_rate_on_noise_is_at_most_five_percent():
    """A manipulation flag should not fire on more than 5% of series with no manipulation. Under
    QLS-1.0 the start-date flag had no test for chance and fired on 7.8% of these series; that
    version is kept for scores already issued, and the same series show it."""
    rng = np.random.default_rng(20240101)
    mu = 0.5 / math.sqrt(252) * 0.01
    series = [rng.normal(mu, 0.01, 756) for _ in range(1000)]
    hits = sum(bool(validate_track_record(r)) for r in series)
    assert hits / 1000 <= 0.05, hits / 1000
    old = sum(bool(validate_track_record(r, methodology="QLS-1.0")) for r in series)
    assert old / 1000 > 0.05 and old > hits


@pytest.mark.checks("quantlite.score.integrity.validate_track_record")
def test_start_date_flag_needs_both_the_halving_and_a_significant_opening():
    """QLS-1.1: the flag is raised when dropping the first 10% more than halves the Sharpe AND
    Welch's one-sided t-test of the opening 10% against the rest has p < 0.05. The two conditions
    are computed here with numpy and scipy and compared with the flag on 400 series, half with a
    hot start; every QLS-1.1 flag is also a QLS-1.0 flag."""
    rng = np.random.default_rng(99)
    seen = {True: 0, False: 0}
    for i in range(400):
        r = rng.normal(0.0003, 0.01, 500)
        if i % 2:
            r[:50] += 0.004
        full = r.mean() / r.std(ddof=1)
        rest = r[50:]
        halves = full > 0 and rest.mean() / rest.std(ddof=1) < 0.5 * full
        p = stats.ttest_ind(r[:50], rest, equal_var=False, alternative="greater").pvalue
        expected = bool(halves and p < 0.05)
        new = "start_date_sensitivity" in {f.code for f in validate_track_record(r)}
        old = "start_date_sensitivity" in {
            f.code for f in validate_track_record(r, methodology="QLS-1.0")}
        assert new is expected and old is bool(halves)
        seen[expected] += 1
    assert seen[True] > 50 and seen[False] > 50
    with pytest.raises(ValueError, match="QLS-3"):
        validate_track_record(r, methodology="QLS-3")


@pytest.mark.checks("quantlite.score._methodology.check_methodology")
def test_methodology_versions_listed_and_checked():
    """The current methodology is QLS-1.1; QLS-1.0 stays computable; anything else is refused
    with the list of versions this library computes."""
    from quantlite.score import METHODOLOGY_VERSION, SUPPORTED_METHODOLOGIES
    from quantlite.score._methodology import check_methodology
    assert METHODOLOGY_VERSION == "QLS-1.1"
    assert SUPPORTED_METHODOLOGIES == ("QLS-1.0", "QLS-1.1")
    assert [check_methodology(m) for m in SUPPORTED_METHODOLOGIES] == ["QLS-1.0", "QLS-1.1"]
    with pytest.raises(ValueError, match="QLS-1.0, QLS-1.1"):
        check_methodology("QLS-2.0")
    with pytest.raises(ValueError, match="qls-1.1"):
        compute_score(_noise(60, 1), n_bootstrap=20, methodology="qls-1.1")


# ---- provenance -------------------------------------------------------------------


@pytest.mark.checks("quantlite.score.provenance.DataSource",
                    "quantlite.score.provenance.is_independent")
def test_is_independent_for_each_source_and_strings():
    """Exchange custody, fund administrator and prime broker are independent; the manager is
    not; strings are accepted; unknown names raise ValueError."""
    for s in (ScoreSource.EXCHANGE_CUSTODY, ScoreSource.FUND_ADMINISTRATOR,
              ScoreSource.PRIME_BROKER):
        assert is_independent(s) is True and is_independent(s.value) is True
    assert is_independent(ScoreSource.MANAGER_SUBMITTED) is False
    assert is_independent("manager_submitted") is False
    assert {s.value for s in ScoreSource} == {"exchange_custody", "fund_administrator",
                                              "prime_broker", "allocator_supplied",
                                              "manager_submitted"}
    with pytest.raises(ValueError):
        is_independent("my_cousin")


@pytest.mark.checks("quantlite.score.provenance.DataSource",
                    "quantlite.score.provenance.is_independent")
def test_allocator_supplied_is_independent_and_the_docstring_says_so():
    """docs/firewall.md lists four independent sources, the allocator among them, and one that
    is not (the manager). The DataSource docstring used to say three and two."""
    assert is_independent(ScoreSource.ALLOCATOR_SUPPLIED) is True
    independent = [s for s in ScoreSource if is_independent(s)]
    assert len(independent) == 4 and ScoreSource.MANAGER_SUBMITTED not in independent
    doc = " ".join(ScoreSource.__doc__.split())
    assert "first four sources are *independent*" in doc and "MANAGER_SUBMITTED" in doc
    firewall = (REPO / "docs" / "firewall.md").read_text()
    assert "ALLOCATOR_SUPPLIED" in firewall


def _attestation(r, source=ScoreSource.EXCHANGE_CUSTODY):
    return SourceAttestation.create(source=source, account_ref="acct-7a3f",
                                    period_start="2024-01-01", period_end="2024-12-31",
                                    ingested_at="2025-01-04T09:00:00Z", returns=r,
                                    attester="exchange:quantmarket")


@pytest.mark.checks("quantlite.score.provenance.SourceAttestation.create",
                    "quantlite.score.provenance.SourceAttestation.is_internally_consistent",
                    "quantlite.score.provenance.SourceAttestation.is_firewall_clean")
def test_attestation_create_hash_and_firewall_clean(base):
    """create() binds input_digest; the hash is SHA-256 of the canonical JSON of the other
    fields; any edit breaks consistency; a manager source is never firewall-clean."""
    r, _ = base
    att = _attestation(r)
    d = att.to_dict()
    h = d.pop("attestation_hash")
    assert h == hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()
                               ).hexdigest()
    assert att.input_digest == input_digest(r) and att.source == "exchange_custody"
    assert att.is_internally_consistent() and att.is_firewall_clean()
    for name, value in [("account_ref", "x"), ("period_end", "2025-01-01"), ("attester", "me"),
                        ("ingested_at", "z"), ("input_digest", "0" * 64),
                        ("source", "prime_broker")]:
        forged = dataclasses.replace(att, **{name: value}, attestation_hash=att.attestation_hash)
        assert not forged.is_internally_consistent() and not forged.is_firewall_clean(), name
    mgr = _attestation(r, ScoreSource.MANAGER_SUBMITTED)
    assert mgr.is_internally_consistent() and not mgr.is_firewall_clean()
    with pytest.raises(ValueError):
        _attestation(r, "nope")


@pytest.mark.checks("quantlite.score.provenance.SourceAttestation.to_dict",
                    "quantlite.score.provenance.SourceAttestation.to_json",
                    "quantlite.score.provenance.SourceAttestation.from_json")
def test_attestation_json_round_trip(base):
    """to_json is canonical; from_json restores an equal, consistent attestation."""
    att = _attestation(base[0])
    text = att.to_json()
    assert text == json.dumps(att.to_dict(), sort_keys=True, separators=(",", ":"))
    back = SourceAttestation.from_json(text)
    assert back == att and back.is_internally_consistent()
    assert set(att.to_dict()) == {f.name for f in dataclasses.fields(att)}


@pytest.mark.checks("quantlite.score.provenance.assert_firewall",
                    "quantlite.score.provenance.FirewallError")
def test_assert_firewall_raises_on_tamper_and_on_manager_source(base):
    """No error for a clean attestation; FirewallError for a bad hash or a manager source."""
    r, _ = base
    att = _attestation(r)
    assert assert_firewall(att) is None
    forged = dataclasses.replace(att, attester="me", attestation_hash=att.attestation_hash)
    with pytest.raises(FirewallError, match="hash does not match"):
        assert_firewall(forged)
    with pytest.raises(FirewallError, match="controlled by the rated party"):
        assert_firewall(_attestation(r, ScoreSource.MANAGER_SUBMITTED))
    assert issubclass(FirewallError, Exception)


@pytest.mark.checks("quantlite.score.provenance.AttestedScore.verify",
                    "quantlite.score.provenance.FirewallReport.ok")
def test_attested_score_verify_each_check_and_ok(base):
    """Clean case passes every check; each kind of tamper flips exactly the documented check."""
    r, res = base
    att = _attestation(r)
    rep = AttestedScore(res.artifact, att).verify(r)
    assert rep.ok and rep == prov_mod.FirewallReport(True, True, True, True, True)
    t = r.copy()
    t[100] += 0.001
    rep = AttestedScore(res.artifact, att).verify(t)
    assert (rep.artifact_consistent, rep.attestation_consistent) == (True, True)
    assert rep.digests_match is False and rep.score_reproduces is False and not rep.ok
    forged_art = dataclasses.replace(res.artifact, score=99.0,
                                     content_hash=res.artifact.content_hash)
    rep = AttestedScore(forged_art, att).verify(r)
    assert rep.artifact_consistent is False and rep.score_reproduces is False and not rep.ok
    forged_att = dataclasses.replace(att, attester="me", attestation_hash=att.attestation_hash)
    rep = AttestedScore(res.artifact, forged_att).verify(r)
    assert rep.attestation_consistent is False and rep.firewall_clean is False and not rep.ok
    rep = AttestedScore(res.artifact, _attestation(r, ScoreSource.MANAGER_SUBMITTED)).verify(r)
    assert rep.firewall_clean is False and rep.score_reproduces and not rep.ok
    other = _attestation(t)
    rep = AttestedScore(res.artifact, other).verify(r)
    assert rep.digests_match is False and not rep.ok
    for field in dataclasses.fields(prov_mod.FirewallReport):
        flags = {f.name: True for f in dataclasses.fields(prov_mod.FirewallReport)}
        flags[field.name] = False
        assert prov_mod.FirewallReport(**flags).ok is False


# ---- monitoring -------------------------------------------------------------------


@pytest.mark.checks("quantlite.score.monitoring.Cadence.freq",
                    "quantlite.score.monitoring.Severity",
                    "quantlite.score.monitoring.AlertKind")
def test_cadence_frequencies_and_enum_values():
    """Daily 252, weekly 52, monthly 12, yearly 1 periods a year; enum values are stable strings."""
    assert [c.freq for c in (Cadence.DAILY, Cadence.WEEKLY, Cadence.MONTHLY, Cadence.YEARLY)] == [
        252, 52, 12, 1]
    assert Cadence("weekly") is Cadence.WEEKLY and Cadence.DAILY == "daily"
    assert [s.value for s in Severity] == ["info", "warning", "critical"]
    assert {a.value for a in AlertKind} == {"new_critical_flag", "grade_drop", "score_drop",
                                            "trailing_divergence"}


@pytest.fixture
def fast_scores(monkeypatch):
    monkeypatch.setattr(mon_mod, "compute_score", partial(engine_mod.compute_score, n_bootstrap=50))


def _monitor(**kw):
    return Monitor(Cadence.DAILY, ScoreSource.EXCHANGE_CUSTODY, "exchange:quantmarket",
                   "acct-7a3f", **kw)


@pytest.fixture
def two_step(fast_scores):
    r1 = _noise(400, 41, 0.002, 0.008)
    r2 = np.r_[r1, np.random.default_rng(42).normal(-0.004, 0.012, 200)]
    m = _monitor()
    a1 = m.observe(r1, as_of="2024-06-30")
    a2 = m.observe(r2, as_of="2024-12-31")
    return m, r1, r2, a1, a2


@pytest.mark.checks("quantlite.score.monitoring.Monitor.observe",
                    "quantlite.score.monitoring.ScoreHistory.append",
                    "quantlite.score.monitoring.ScoreHistory.latest",
                    "quantlite.score.monitoring.ScoreHistory.is_chain_valid",
                    "quantlite.score.monitoring.ScoreSnapshot.score",
                    "quantlite.score.monitoring.ScoreSnapshot.grade",
                    "quantlite.score.monitoring.ScoreSnapshot.is_internally_consistent")
def test_monitor_chain_snapshots_and_attestations(two_step):
    """Two observations give two chained snapshots whose expanding scores verify and are
    firewall-clean; tampering with order or content breaks the chain."""
    m, r1, r2, _, _ = two_step
    s1, s2 = m.history.snapshots
    assert m.history.latest is s2 and ScoreHistory().latest is None
    assert ScoreHistory().is_chain_valid()
    assert s1.prev_hash == "" and s2.prev_hash == s1.snapshot_hash and m.history.is_chain_valid()
    assert s1.score == s1.expanding.artifact.score and s2.grade == s2.expanding.artifact.grade
    assert s1.is_internally_consistent() and s2.is_internally_consistent()
    assert s1.expanding.verify(r1).ok and s2.expanding.verify(r2).ok
    assert s2.expanding.attestation.period_end == "2024-12-31"
    assert s2.expanding.attestation.attester == "exchange:quantmarket"
    assert s1.cadence == "daily" and s1.as_of == "2024-06-30"
    assert not ScoreHistory((s2, s1)).is_chain_valid()
    assert not ScoreHistory((s2,)).is_chain_valid()
    bad = dataclasses.replace(s1, trailing_score=99.0, snapshot_hash=s1.snapshot_hash)
    assert not bad.is_internally_consistent() and not ScoreHistory((bad, s2)).is_chain_valid()
    h0 = ScoreHistory()
    h1 = h0.append(s1)
    assert h0.snapshots == () and h1.snapshots == (s1,)


@pytest.mark.checks("quantlite.score.monitoring.ScoreHistory.to_json",
                    "quantlite.score.monitoring.Alert.to_dict")
def test_history_json_and_alert_dict(two_step):
    """to_json is canonical JSON of the snapshots; Alert.to_dict lists all five fields."""
    m, _, _, _, a2 = two_step
    text = m.history.to_json()
    data = json.loads(text)
    assert text == json.dumps(data, sort_keys=True, separators=(",", ":"))
    assert [s["as_of"] for s in data["snapshots"]] == ["2024-06-30", "2024-12-31"]
    for s, snap in zip(data["snapshots"], m.history.snapshots):
        assert s["expanding"] == snap.expanding.artifact.to_dict()
        assert s["attestation"] == snap.expanding.attestation.to_dict()
        assert s["snapshot_hash"] == snap.snapshot_hash and s["prev_hash"] == snap.prev_hash
    a = a2[0]
    assert set(a.to_dict()) == {"kind", "severity", "as_of", "detail", "snapshot_hash"}
    assert Alert(**a.to_dict()) == a


@pytest.mark.checks("quantlite.score.monitoring.Monitor.observe")
def test_monitor_alert_rules_follow_documented_thresholds(two_step):
    """GRADE_DROP iff the grade got worse; SCORE_DROP iff the score fell by >= 5 points."""
    m, _, _, _, alerts = two_step
    s1, s2 = m.history.snapshots
    order = ["A+", "A", "B", "C", "D", "F"]
    kinds = {a.kind for a in alerts}
    assert ("grade_drop" in kinds) == (order.index(s2.grade) > order.index(s1.grade))
    assert ("score_drop" in kinds) == (s1.score - s2.score >= 5.0)
    assert {"grade_drop", "score_drop"} <= kinds
    sd = next(a for a in alerts if a.kind == "score_drop")
    assert sd.detail == (f"Score fell {s1.score - s2.score:.1f} points, from {s1.score:.1f} "
                         f"to {s2.score:.1f}.")
    gd = next(a for a in alerts if a.kind == "grade_drop")
    assert gd.detail == f"Grade fell from {s1.grade} to {s2.grade}."
    assert all(a.snapshot_hash == s2.snapshot_hash and a.as_of == "2024-12-31" for a in alerts)
    assert all(a.severity == "warning" for a in alerts)


@pytest.mark.checks("quantlite.score.monitoring.Monitor.observe")
def test_monitor_thresholds_are_honoured_and_stable_record_is_quiet(fast_scores):
    """With huge thresholds no SCORE_DROP; extending a record by 5 average days raises no
    grade or score alert."""
    r1 = _noise(400, 41, 0.002, 0.008)
    r2 = np.r_[r1, np.random.default_rng(42).normal(-0.004, 0.012, 200)]
    m = _monitor(score_drop_threshold=1000.0, divergence_threshold=1000.0)
    m.observe(r1, as_of="2024-06-30")
    assert {a.kind for a in m.observe(r2, as_of="2024-12-31")} == {"grade_drop"}
    q = _monitor()
    q.observe(r1, as_of="2024-06-30")
    more = np.r_[r1, np.full(5, r1.mean())]
    assert {a.kind for a in q.observe(more, as_of="2024-07-07")} <= {"trailing_divergence"}


@pytest.mark.checks("quantlite.score.monitoring.Monitor.observe")
def test_monitor_new_critical_flag_alert(fast_scores):
    """A smoothing signature that appears at the second observation raises NEW_CRITICAL_FLAG."""
    r1 = _noise(400, 41, 0.002, 0.008)
    r3 = np.r_[r1, 0.002 + _ar1(1500, 0.9, 7)]
    assert any(f.severity == "critical" for f in validate_track_record(r3))
    m = _monitor()
    m.observe(r1, as_of="2024-06-30")
    alerts = m.observe(r3, as_of="2024-12-31")
    nc = [a for a in alerts if a.kind == "new_critical_flag"]
    assert len(nc) == 1 and nc[0].severity == "critical" and "excessive_smoothing" in nc[0].detail
    assert m.history.snapshots[1].critical_flags == ("excessive_smoothing",)
    assert m.history.snapshots[0].critical_flags == ()


@pytest.mark.checks("quantlite.score.monitoring.Monitor.observe")
def test_monitor_trailing_divergence_detects_decay_and_reports_the_gap(fast_scores):
    """A year that is strong for half and negative for half: the recent half-year Sharpe sits well
    below the previous one and the alert detail states that gap."""
    rng = np.random.default_rng(4)
    r = np.r_[rng.normal(0.002, 0.01, 126), rng.normal(-0.002, 0.01, 126)]
    m = _monitor()
    alerts = m.observe(r, as_of="2024-12-31")
    td = [a for a in alerts if a.kind == "trailing_divergence"]
    assert len(td) == 1
    nums = [float(x) for x in re.findall(r"-?\d+\.\d+", td[0].detail)]
    recent, gap, prior, needed, gap_se = nums
    assert gap == pytest.approx(prior - recent, abs=0.011) and gap >= 0.75
    # The detail states the two Sharpe ratios, the gap, the gap needed and its standard error;
    # each is recomputed here from the two half-years with numpy.
    first, second = r[:126], r[126:]

    def ann(x):
        return x.mean() / x.std(ddof=1) * math.sqrt(252)

    def se(x):  # Mertens (2002): Var(s) = (1 - g3 s + (g4 - 1)/4 s^2) / (n - 1), annualised
        s_, sd = x.mean() / x.std(ddof=1), x.std(ddof=1)
        g3 = ((x - x.mean()) ** 3).mean() / sd**3
        g4 = ((x - x.mean()) ** 4).mean() / sd**4
        return math.sqrt((1 - g3 * s_ + (g4 - 1) / 4 * s_**2) / (len(x) - 1) * 252)

    assert recent == pytest.approx(ann(second), abs=0.006)
    assert prior == pytest.approx(ann(first), abs=0.006)
    def widen(x):  # Newey-West factor, floored at 1
        c = x - x.mean()
        lags = int(4 * (len(x) / 100) ** (2 / 9))
        f = 1 + 2 * sum((1 - k / (lags + 1)) * (c[k:] * c[:-k]).sum() / (c * c).sum()
                        for k in range(1, lags + 1))
        return math.sqrt(max(f, 1.0))

    want_se = math.hypot(se(first) * widen(first), se(second) * widen(second))
    assert gap_se == pytest.approx(want_se, abs=0.006)
    assert needed == pytest.approx(max(0.75, stats.norm.ppf(0.95) * want_se), abs=0.006)
    assert gap >= needed
    assert m.history.latest.trailing_score is not None
    m0 = _monitor(trailing_window=0)
    assert m0.observe(r, as_of="2024-12-31") == () and m0.history.latest.trailing_score is None
    full = _monitor(trailing_window=252)
    full.observe(r, as_of="2024-12-31")
    assert full.history.latest.trailing_score == full.history.latest.score


@pytest.mark.checks("quantlite.score.monitoring.Monitor.observe")
def test_trailing_divergence_false_alarm_rate_on_stationary_noise(monkeypatch):
    """An early-warning alert should stay quiet when nothing deteriorates: at the default
    confidence of 0.95 about 5% of year-long records with a constant edge raise it. With the
    test for chance switched off (confidence 0.5, the rule before 1.13) a third of the same
    records do, because two half-year Sharpe ratios each carry a standard error near 1.4."""
    monkeypatch.setattr(mon_mod, "compute_score",
                        partial(engine_mod.compute_score, n_bootstrap=10))
    rng = np.random.default_rng(7)
    trials, hits, old_hits = 600, 0, 0
    for i in range(trials):
        r = rng.normal(0.0004, 0.01, 252)
        hits += any(a.kind == "trailing_divergence"
                    for a in _monitor().observe(r, as_of="2024-12-31"))
        if i < 200:
            old_hits += any(a.kind == "trailing_divergence" for a in _monitor(
                divergence_confidence=0.5).observe(r, as_of="2024-12-31"))
    # Nominal rate 5%; three binomial standard errors on 600 trials are 0.027.
    assert hits / trials <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / trials), hits / trials
    assert hits > 0
    assert 0.25 <= old_hits / 200 <= 0.45, old_hits / 200


@pytest.mark.checks("quantlite.score.monitoring.Monitor.observe")
def test_trailing_divergence_detects_a_collapse_most_of_the_time(monkeypatch):
    """A record whose annualised Sharpe goes from 3 to -3 between two half-years is 6 Sharpe
    points apart against a standard error of the gap near 2.1, so the alert is raised in
    nearly every case (normal power about 0.9; asserted above 0.8 on 200 records)."""
    monkeypatch.setattr(mon_mod, "compute_score",
                        partial(engine_mod.compute_score, n_bootstrap=10))
    rng = np.random.default_rng(12)
    per_day = 3 / math.sqrt(252) * 0.01
    hits = 0
    for _ in range(200):
        r = np.r_[rng.normal(per_day, 0.01, 126), rng.normal(-per_day, 0.01, 126)]
        hits += any(a.kind == "trailing_divergence"
                    for a in _monitor().observe(r, as_of="2024-12-31"))
    assert hits / 200 > 0.8, hits / 200


def _mertens_se(x, freq):
    """Mertens (2002): Var(s) = (1 - g3 s + (g4 - 1)/4 s^2) / (n - 1), annualised."""
    sd = x.std(ddof=1)
    s_ = x.mean() / sd
    g3 = ((x - x.mean()) ** 3).mean() / sd**3
    g4 = ((x - x.mean()) ** 4).mean() / sd**4
    return math.sqrt((1 - g3 * s_ + (g4 - 1) / 4 * s_**2) / (len(x) - 1) * freq)


@pytest.mark.checks("quantlite.score.monitoring.Monitor.observe")
def test_divergence_rule_at_its_boundary(fast_scores):
    """The rule is: gap >= max(divergence_threshold, z * se), z the one-sided normal quantile
    of the confidence (1.645 at 0.95, not the two-sided 1.96). Checked at the boundary by
    handing the rule a gap and a standard error directly."""
    r = _noise(300, 1)
    m = _monitor()
    m.observe(r, as_of="2024-06-30")
    snap = m.history.latest

    def fires(monitor, gap, se):
        alerts = monitor._evaluate(snap, snap, 1.0 - gap, 1.0, se)
        return any(a.kind == "trailing_divergence" for a in alerts)

    z95, z99 = stats.norm.ppf(0.95), stats.norm.ppf(0.99)
    assert fires(m, 2.0 * z95 + 0.001, 2.0) and not fires(m, 2.0 * z95 - 0.001, 2.0)
    assert fires(m, 2.0 * 1.80, 2.0)           # between 1.645 and 1.96 standard errors
    strict = _monitor(divergence_confidence=0.99)
    assert not fires(strict, 2.0 * 1.80, 2.0) and fires(strict, 2.0 * z99 + 0.001, 2.0)
    assert not fires(m, 0.74, 0.1) and fires(m, 0.75, 0.1)   # material as well as significant
    assert not fires(m, 50.0, None)            # sampling error unknown: no alert
    old = _monitor(divergence_confidence=0.5)
    assert fires(old, 0.75, 9.9) and fires(old, 0.75, None) and not fires(old, 0.74, 0.01)


@pytest.mark.checks("quantlite.score.monitoring.Monitor")
def test_default_trailing_window_is_scoreable_at_every_cadence(fast_scores):
    """Half a year at the cadence's frequency, and never fewer than the 30 periods the engine
    scores: 126 days, 30 weeks, 30 months. Before 1.13 the weekly and monthly defaults were 26
    and 6, which the engine cannot score, so those monitors never raised the divergence alert.
    A window between 1 and 29 is refused; 0 switches the trailing score off."""
    want = {Cadence.DAILY: 126, Cadence.WEEKLY: 30, Cadence.MONTHLY: 30, Cadence.YEARLY: 30}
    for cadence, window in want.items():
        m = Monitor(cadence, ScoreSource.EXCHANGE_CUSTODY, "exchange:quantmarket", "acct")
        assert m._effective_trailing_window == window == max(cadence.freq // 2, 30)
    rng = np.random.default_rng(21)
    weekly = np.r_[rng.normal(0.012, 0.02, 30), rng.normal(-0.012, 0.02, 30)]
    m = Monitor(Cadence.WEEKLY, ScoreSource.EXCHANGE_CUSTODY, "exchange:quantmarket", "acct")
    alerts = m.observe(weekly, as_of="2024-12-31")
    assert m.history.latest.trailing_score is not None
    assert [a.kind for a in alerts] == ["trailing_divergence"]
    monthly = np.r_[rng.normal(0.03, 0.03, 30), rng.normal(-0.03, 0.03, 30)]
    m = Monitor(Cadence.MONTHLY, ScoreSource.EXCHANGE_CUSTODY, "exchange:quantmarket", "acct")
    assert [a.kind for a in m.observe(monthly, as_of="2024-12-31")] == ["trailing_divergence"]
    # The first thirty months earn their volatility every month (a per-period Sharpe of 1.2
    # with thin tails), which makes the frozen QLS-1.0 variance expression
    # 1 - g3 s + (g4 - 3)/4 s^2 negative. Before 1.13 that raised "math domain error" and the
    # record could not be scored; the standard error is now taken as zero there, which gives
    # a deflated Sharpe ratio of 1 and a skill component of 100 under either methodology.
    strong = monthly[:30]
    sd = strong.std(ddof=1)
    s_, c = strong.mean() / sd, strong - strong.mean()
    g3, g4 = (c**3).mean() / sd**3, (c**4).mean() / sd**4
    assert 1 - g3 * s_ + (g4 - 3) / 4 * s_**2 < 0
    for methodology in ("QLS-1.0", "QLS-1.1"):
        res = compute_score(strong, freq=12, n_bootstrap=20, methodology=methodology)
        assert res.components["skill"] == 100.0
        assert res.metrics["deflated_sharpe_ratio"] == 1.0
        assert verify_artifact(res.artifact, strong) is True
    for bad in (1, 6, 26, 29, -1):
        with pytest.raises(ValueError, match="trailing_window"):
            _monitor(trailing_window=bad)
    assert _monitor(trailing_window=0)._effective_trailing_window == 0
    assert _monitor(trailing_window=30)._effective_trailing_window == 30


@pytest.mark.checks("quantlite.score.monitoring.Monitor")
def test_monitor_sharpe_standard_error_matches_simulation_and_confidence_is_checked():
    """The standard error behind the alert is the spread of the annualised Sharpe ratio across
    windows: for 126 normal daily returns with a per-day Sharpe of 0.1 the formula
    sqrt((1 + s^2/2) / (n - 1) * 252) gives 1.42, and 20,000 simulated windows agree."""
    rng = np.random.default_rng(3)
    x = rng.normal(0.001, 0.01, (20000, 126))
    sharpes = x.mean(axis=1) / x.std(axis=1, ddof=1) * math.sqrt(252)
    formula = math.sqrt((1 + 0.1**2 / 2) / 125 * 252)
    assert sharpes.std(ddof=1) == pytest.approx(formula, rel=0.03)
    got = np.array([mon_mod._sharpe_standard_error(x[i], 252) for i in range(2000)])
    # Never below the Mertens value (the autocorrelation factor is floored at 1), and on
    # independent returns a few percent above it on average, from noise in the factor.
    assert np.all(got >= np.array([_mertens_se(x[i], 252) for i in range(2000)]) - 1e-12)
    assert formula * 0.99 <= got.mean() <= formula * 1.08
    assert mon_mod._sharpe_standard_error(np.zeros(50), 252) is None
    assert mon_mod._sharpe_standard_error(np.full(50, 0.01), 252) is None  # spread 1.7e-18
    assert mon_mod._sharpe_standard_error(np.array([0.01, 0.02]), 252) is None
    # Returns that follow one another (AR(1), rho 0.3): the Sharpe ratio of a window varies
    # more than the independent formula says. Simulated spread against the function's mean.
    e = rng.normal(0, 0.01, (4000, 176))
    ar = np.empty_like(e)
    ar[:, 0] = e[:, 0]
    for t in range(1, 176):
        ar[:, t] = 0.3 * ar[:, t - 1] + e[:, t]
    ar = ar[:, 50:] + 0.0004
    spread = (ar.mean(axis=1) / ar.std(axis=1, ddof=1) * math.sqrt(252)).std(ddof=1)
    widened = np.mean([mon_mod._sharpe_standard_error(row, 252) for row in ar[:1500]])
    plain = np.mean([_mertens_se(row, 252) for row in ar[:1500]])
    assert spread > 1.25 * plain          # the independent formula is too small by a third
    assert widened == pytest.approx(spread, rel=0.12)
    # One window written out: factor 1 + 2 * sum((1 - k / (L + 1)) * rho_k), L = 4.
    w = ar[0]
    c = w - w.mean()
    lags = int(4 * (126 / 100) ** (2 / 9))
    factor = 1 + 2 * sum((1 - k / (lags + 1)) * (c[k:] * c[:-k]).sum() / (c * c).sum()
                         for k in range(1, lags + 1))
    assert lags == 4
    assert mon_mod._sharpe_standard_error(w, 252) == pytest.approx(
        _mertens_se(w, 252) * math.sqrt(max(factor, 1.0)), rel=1e-12)
    for bad in (0.49, 1.0, 1.5, -0.1):
        with pytest.raises(ValueError, match="divergence_confidence"):
            _monitor(divergence_confidence=bad)
    assert _monitor(divergence_confidence=0.5).divergence_confidence == 0.5


@pytest.mark.checks("quantlite.score.monitoring.Monitor.observe")
def test_monitor_first_observation_carries_only_the_divergence_alert(fast_scores):
    """Definition as stated in Monitor.observe's docstring: the three alerts that compare with
    the prior snapshot cannot be raised by a first observation; TRAILING_DIVERGENCE compares two
    windows inside the history supplied, so a monitor first pointed at a record that is already
    deteriorating says so at once."""
    rng = np.random.default_rng(4)
    r = np.r_[rng.normal(0.002, 0.01, 126), rng.normal(-0.002, 0.01, 126)]
    first = _monitor().observe(r, as_of="2024-12-31")
    assert [a.kind for a in first] == ["trailing_divergence"]
    smoothed = _ar1(400, 0.6, 3, 0.003)
    m = _monitor(trailing_window=0)
    assert compute_score(smoothed, n_bootstrap=20).grade == "D"
    assert m.observe(smoothed, as_of="2024-12-31") == ()
    assert m.history.latest.critical_flags == ("excessive_smoothing",)


@pytest.mark.checks("quantlite.score.monitoring.Monitor")
def test_monitor_refuses_a_manager_submitted_source(fast_scores):
    """The firewall requirement in the class docstring is enforced when the monitor is built,
    for the enum and for its string value; the four independent sources are accepted."""
    for source in (ScoreSource.MANAGER_SUBMITTED, "manager_submitted"):
        with pytest.raises(FirewallError, match="manager_submitted"):
            Monitor(Cadence.DAILY, source, "mgr", "acct")
    for source in ScoreSource:
        if source is not ScoreSource.MANAGER_SUBMITTED:
            m = Monitor(Cadence.DAILY, source, "exchange:quantmarket", "acct")
            m.observe(_noise(300, 1), as_of="2024-12-31")
            assert m.history.latest.expanding.attestation.is_firewall_clean()


@pytest.mark.checks("quantlite.score.monitoring.ScoreHistory.append")
def test_history_append_does_not_check_the_link():
    """append documents that prev_hash 'should' link the tip; it does not enforce it, so an
    unlinked snapshot is caught only by is_chain_valid (behaviour only)."""
    r = _noise(60, 5)
    res = compute_score(r, n_bootstrap=20)
    att = _attestation(r)
    snap = mon_mod.ScoreSnapshot("2024-01-01", "daily", AttestedScore(res.artifact, att),
                                 None, None, (), "")
    h = ScoreHistory().append(snap).append(snap)
    assert len(h.snapshots) == 2 and h.is_chain_valid() is False


# ---- additions after review ------------------------------------------------------------


@pytest.mark.checks("quantlite.score.engine.verify_artifact")
def test_verification_survives_a_library_version_bump(base, monkeypatch):
    """The stated reason for freezing a methodology is that issued scores still verify."""
    r, res = base
    monkeypatch.setattr(engine_mod, "_library_version", "1.14.0")
    later = compute_score(r, n_trials=5)
    assert later.score == res.score and later.components == res.components
    assert later.artifact.content_hash != res.artifact.content_hash
    assert verify_artifact(res.artifact, r) is True
    assert verify_artifact(later.artifact, r) is True


def _issued_by_1_12_0():
    return json.loads((REPO / "tests" / "data" / "qls1_artifacts_1_12_0.json").read_text())


@pytest.mark.checks("quantlite.score.engine.verify_artifact",
                    "quantlite.score.engine.compute_score")
def test_artifacts_issued_by_quantlite_1_12_0_verify_and_reproduce():
    """tests/data/qls1_artifacts_1_12_0.json holds five artifacts issued by the published
    QuantLite 1.12.0 (installed from PyPI) with the returns they score: plain noise, a smoothed
    record, a hot start that QLS-1.0 flags, a record that opens with a 20% loss, and a weekly
    record with its own seed and bootstrap count. Each must verify here, and recomputing under
    QLS-1.0 must give the same score, grade, components and flags to the last digit."""
    issued = _issued_by_1_12_0()
    assert issued["issued_by"] == "1.12.0" and len(issued["cases"]) == 5
    codes = {}
    for name, case in issued["cases"].items():
        r = np.array(case["returns"])
        text = json.dumps(case["artifact"], sort_keys=True, separators=(",", ":"))
        art = ScoreArtifact.from_json(text)
        assert art.library_version == "1.12.0" and art.methodology_version == "QLS-1.0"
        assert art.is_internally_consistent(), name
        assert verify_artifact(art, r) is True, name
        assert verify_artifact(text, r) is True, name
        again = compute_score(r, n_trials=art.n_trials, freq=art.freq,
                              n_bootstrap=art.n_bootstrap, seed=art.seed,
                              methodology="QLS-1.0")
        assert again.score == art.score and again.grade == art.grade, name
        assert again.components == art.components and again.flags == art.flags, name
        assert again.artifact.methodology_version == "QLS-1.0"
        tampered = r.copy()
        tampered[7] += 1e-9
        assert verify_artifact(art, tampered) is False, name
        raised = dataclasses.replace(art, score=art.score + 0.5, content_hash="")
        assert verify_artifact(raised, r) is False, name
        # The Sharpe ratio these artifacts hold is the one 1.12.0 defined (compound annual
        # return over annualised volatility), written out here; the current definition gives
        # another number, and an artifact relabelled with it fails.
        old_def = float(np.prod(1 + r)) ** (art.freq / len(r)) - 1
        old_def /= float(np.std(r, ddof=1) * math.sqrt(art.freq))
        assert art.metrics["sharpe_ratio"] == pytest.approx(old_def, abs=5e-7), name
        assert again.metrics["sharpe_ratio"] != art.metrics["sharpe_ratio"], name
        for metric, value in art.metrics.items():
            forged = dataclasses.replace(art, metrics={**art.metrics, metric: value + 0.01},
                                         content_hash="")
            assert verify_artifact(forged, r) is False, (name, metric)
        swapped = dataclasses.replace(
            art, metrics={**art.metrics, "sharpe_ratio": again.metrics["sharpe_ratio"]},
            content_hash="")
        assert verify_artifact(swapped, r) is False, name
        assert {k: v for k, v in again.metrics.items() if k != "sharpe_ratio"} == {
            k: v for k, v in art.metrics.items() if k != "sharpe_ratio"}, name
        codes[name] = [f.code for f in art.flags]
    assert codes["hot_start"] == ["start_date_sensitivity"]
    assert codes["smoothed"] == ["excessive_smoothing"]


@pytest.mark.checks("quantlite.score.engine.compute_score")
def test_qls_1_1_differs_from_qls_1_0_only_in_its_two_corrections():
    """QLS-1.1 is QLS-1.0 with the drawdown measured from the starting value and a test for
    chance on the start-date flag. On the five 1.12.0 records: four have the same score and
    components under both (the hot start among them: a warning flag only caps a score at 70, and
    its score is below that); the record that opens with a 20% loss scores lower (its drawdown
    is now counted); and the hot start, which QLS-1.0 flagged, is flagged under QLS-1.1 only if
    its opening stretch beats the rest by more than chance, which is recomputed here with
    scipy."""
    issued = _issued_by_1_12_0()
    same = []
    for name, case in issued["cases"].items():
        r, a = np.array(case["returns"]), case["artifact"]
        new = compute_score(r, n_trials=a["n_trials"], freq=a["freq"],
                            n_bootstrap=a["n_bootstrap"], seed=a["seed"])
        assert new.artifact.methodology_version == "QLS-1.1"
        assert verify_artifact(new.artifact, r) is True
        if new.score == a["score"] and new.components == a["components"]:
            same.append(name)
    assert issued["cases"]["hot_start"]["artifact"]["score"] < 70.0
    assert sorted(same) == ["hot_start", "plain_edge", "smoothed", "weekly"]
    case = issued["cases"]["opening_loss"]
    r = np.array(case["returns"])
    new = compute_score(r, n_trials=2)
    cum = np.r_[1.0, np.cumprod(1 + r)]
    true_dd = float(np.min(cum / np.maximum.accumulate(cum) - 1))
    assert new.metrics["max_drawdown"] == pytest.approx(true_dd, abs=1e-6) and true_dd < -0.19
    assert case["artifact"]["metrics"]["max_drawdown"] == pytest.approx(-0.00896, abs=1e-6)
    assert new.components["tail"] < case["artifact"]["components"]["tail"] - 20
    assert {k: v for k, v in new.components.items() if k != "tail"} == {
        k: v for k, v in case["artifact"]["components"].items() if k != "tail"}
    hot = np.array(issued["cases"]["hot_start"]["returns"])
    trim = int(len(hot) * 0.10)
    p = stats.ttest_ind(hot[:trim], hot[trim:], equal_var=False, alternative="greater").pvalue
    flagged = "start_date_sensitivity" in {f.code for f in compute_score(hot).flags}
    assert flagged is bool(p < 0.05)


@pytest.mark.checks("quantlite.score.engine.compute_score")
def test_drawdown_includes_the_opening_loss():
    """Maximum drawdown measured from the starting value of 1.0 (QLS-1.1). QLS-1.0, kept for
    scores already issued, starts its running peak after the first period and reports 0.9% for
    a record that opens with a 20% loss."""
    r = np.r_[-0.2, np.random.default_rng(3).normal(0.0005, 0.002, 99)]
    cum = np.r_[1.0, np.cumprod(1 + r)]
    true_dd = float(np.min(cum / np.maximum.accumulate(cum) - 1))
    assert true_dd < -0.19
    got = compute_score(r, n_bootstrap=20).metrics["max_drawdown"]
    assert got == pytest.approx(true_dd, abs=1e-6)
    late = np.cumprod(1 + r)
    old_dd = float(np.min(late / np.maximum.accumulate(late) - 1))
    old = compute_score(r, n_bootstrap=20, methodology="QLS-1.0").metrics["max_drawdown"]
    assert old == pytest.approx(old_dd, abs=1e-6) and old > -0.02


@pytest.mark.checks("quantlite.data.local.LocalSource.fetch")
def test_local_csv_with_changing_offset_keeps_local_dates_and_monday(tmp_path):
    """A file of local-midnight daily stamps should come back with the same calendar dates."""
    idx = pd.DatetimeIndex(["2024-04-04", "2024-04-05", "2024-04-08", "2024-04-09"],
                           tz="Australia/Sydney")
    p = tmp_path / "syd.csv"
    pd.DataFrame({"Close": [1.0, 2, 3, 4]}, index=idx).to_csv(p)
    out = LocalSource().fetch(str(p))
    assert [t.date() for t in out.index] == [D(2024, 4, 4), D(2024, 4, 5), D(2024, 4, 8),
                                             D(2024, 4, 9)]
    assert out.index[2].dayofweek == 0


@pytest.mark.checks("quantlite.data.local.LocalSource.fetch")
def test_local_csv_with_epoch_millisecond_index(tmp_path):
    """1704067200000 ms is 2024-01-01 00:00 UTC; a silent 1970 date is a wrong answer."""
    p = tmp_path / "ms.csv"
    p.write_text("timestamp,open,high,low,close,volume\n"
                 "1704067200000,1,2,0.5,1.5,7\n1704153600000,2,3,1,2.5,8\n")
    try:
        out = LocalSource().fetch(str(p))
    except ValueError:
        return
    assert [t.date() for t in out.index] == [D(2024, 1, 1), D(2024, 1, 2)]


@pytest.mark.checks("quantlite.data.stream.PriceStream.start")
def test_stream_falls_back_to_polling_when_ccxt_pro_is_missing(monkeypatch):
    """With websocket requested and no ccxt.pro, the stream logs the fallback and polls."""
    tickers = {"BTC/USDT": {"last": 3.0, "timestamp": 1_704_067_200_000}}
    monkeypatch.setitem(sys.modules, "ccxt", _fake_poll_ccxt(tickers))
    monkeypatch.delitem(sys.modules, "ccxt.pro", raising=False)
    s = stream_mod.create_stream("BTC/USDT", exchange="fakex", throttle_ms=0, poll_interval=0.01)
    got = []
    s.on_tick(got.append)
    _run(s)
    assert s._use_websocket is False and len(got) >= 2 and got[0].price == 3.0
