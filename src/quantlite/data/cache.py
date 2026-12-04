"""Local disk caching with configurable TTL for fetched data.

A cache hit returns a frame equal to the one that was stored: the same
index type, time zone and values, the same columns and dtypes, and the
:class:`~quantlite.data.base.DataMetadata` in ``df.attrs["metadata"]``.

With a parquet engine the file keeps index, zone and dtypes natively and
the metadata travels in the parquet schema metadata. Without one the file
is a CSV whose first line is a header, ``#quantlite-cache {json}``, that
records the index (kind, time zone, unit, name), the column dtypes and the
metadata. The index is written as UTC ISO strings so that an index whose
offset changes (New York across a change of clocks) reads back as a
DatetimeIndex. A CSV without that first line, written by QuantLite 1.12
or earlier, still loads as it did before.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .base import DataMetadata

logger = logging.getLogger(__name__)

_DEFAULT_CACHE_DIR = Path.home() / ".quantlite" / "cache"

_CSV_MARKER = "#quantlite-cache "
_PARQUET_ATTR = "quantlite_cache"
_FORMAT_VERSION = 1


def _has_parquet() -> bool:
    """Check whether a parquet engine is available."""
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        pass
    try:
        import fastparquet  # noqa: F401
        return True
    except ImportError:
        return False


def _cache_ext() -> str:
    """Return the file extension for cached files."""
    return ".parquet" if _has_parquet() else ".csv"

# Default TTLs in seconds
TTL_DAILY: int = 86_400  # 24 hours
TTL_INTRADAY: int = 3_600  # 1 hour


def _key_default(value: Any) -> str:
    """JSON hook for the key: dates and timestamps become ISO strings."""
    if isinstance(value, (dt.date, dt.datetime, pd.Timestamp)):
        return value.isoformat()
    msg = f"{type(value).__name__} value {value!r} cannot be turned into a cache key"
    raise TypeError(msg)


def _cache_key(source: str, symbol: str, params: dict[str, Any]) -> str:
    """Compute a deterministic cache key from fetch parameters.

    Dates, datetimes and timestamps are written with ``isoformat()``.

    Args:
        source: Data source name.
        symbol: Ticker or instrument identifier.
        params: Additional parameters passed to the fetch call.

    Returns:
        A hex digest string suitable for use as a filename.

    Raises:
        TypeError: If a parameter value cannot be written into the key. The
            message names the argument.
    """
    for name, value in params.items():
        try:
            json.dumps(value, default=_key_default)
        except TypeError as exc:
            msg = (
                f"Cannot build a cache key: argument {name!r} has a {type(value).__name__} "
                "value that is not a string, number, bool, None, list, dict, date or "
                "timestamp. Pass a plain value, or pass cache=False."
            )
            raise TypeError(msg) from exc
    blob = json.dumps(
        {"source": source, "symbol": symbol, **params}, sort_keys=True, default=_key_default
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def _is_intraday(params: dict[str, Any]) -> bool:
    """Heuristic: if interval looks intraday, return True."""
    interval = str(params.get("interval", "1d"))
    return any(tag in interval for tag in ("m", "h")) and "mo" not in interval


def _tz_to_json(tz: Any) -> Any:
    """Describe a time zone so that it can be rebuilt."""
    if tz is None:
        return None
    if str(tz) == "UTC":
        return "UTC"
    key = getattr(tz, "key", None) or getattr(tz, "zone", None)
    if key:
        return str(key)
    if isinstance(tz, dt.timezone):
        return {"offset_seconds": int(tz.utcoffset(None).total_seconds())}
    return str(tz)


def _tz_from_json(spec: Any) -> Any:
    """Rebuild a time zone from :func:`_tz_to_json`."""
    if isinstance(spec, dict):
        return dt.timezone(dt.timedelta(seconds=int(spec["offset_seconds"])))
    return spec


def _metadata_to_json(meta: DataMetadata) -> dict[str, Any]:
    """Serialise a DataMetadata. Extra entries that are not JSON are dropped and logged."""
    extra: dict[str, Any] = {}
    dropped: list[str] = []
    for key, value in meta.extra.items():
        try:
            json.dumps(value)
        except TypeError:
            dropped.append(str(key))
        else:
            extra[str(key)] = value
    if dropped:
        logger.warning(
            "Cache: metadata entries %s of %s are not JSON and are not stored; "
            "a cache hit will not carry them.",
            dropped,
            meta.symbol,
        )
    return {
        "source": meta.source,
        "symbol": meta.symbol,
        "frequency": meta.frequency,
        "fetch_time": meta.fetch_time.isoformat(),
        "extra": extra,
    }


def _metadata_from_json(spec: dict[str, Any]) -> DataMetadata:
    """Rebuild a DataMetadata from :func:`_metadata_to_json`."""
    return DataMetadata(
        source=spec["source"],
        symbol=spec["symbol"],
        frequency=spec["frequency"],
        fetch_time=dt.datetime.fromisoformat(spec["fetch_time"]),
        extra=dict(spec.get("extra", {})),
    )


def _csv_header(df: pd.DataFrame) -> dict[str, Any]:
    """The header line content for a CSV cache entry."""
    index = df.index
    if isinstance(index, pd.DatetimeIndex):
        index_spec: dict[str, Any] = {
            "kind": "datetime",
            "tz": _tz_to_json(index.tz),
            "unit": index.unit,
            "name": index.name,
        }
    else:
        index_spec = {"kind": "other", "name": None}
    header: dict[str, Any] = {
        "version": _FORMAT_VERSION,
        "index": index_spec,
        "dtypes": [str(t) for t in df.dtypes],
    }
    meta = df.attrs.get("metadata")
    if isinstance(meta, DataMetadata):
        header["metadata"] = _metadata_to_json(meta)
    return header


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a frame as a CSV with the header line described in the module docstring."""
    header = _csv_header(df)
    out = df.copy()
    out.attrs = {}
    if isinstance(df.index, pd.DatetimeIndex):
        stamps = df.index.tz_convert("UTC") if df.index.tz is not None else df.index
        out.index = pd.Index([t.isoformat() for t in stamps], name=df.index.name)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        handle.write(_CSV_MARKER + json.dumps(header) + "\n")
        out.to_csv(handle, lineterminator="\n")


def _restore_column(series: pd.Series, dtype: str) -> pd.Series:
    """Give a column read from CSV the dtype it had when it was stored."""
    if str(series.dtype) == dtype:
        return series
    target = pd.api.types.pandas_dtype(dtype)
    if dtype.startswith("datetime64"):
        return pd.to_datetime(series, utc="," in dtype).astype(target)
    return series.astype(target)


def _read_csv(path: Path) -> pd.DataFrame | None:
    """Read a CSV cache entry; an entry without the header line loads as it always did."""
    with open(path, encoding="utf-8") as handle:
        first = handle.readline()
    if not first.startswith(_CSV_MARKER):
        return pd.read_csv(path, index_col=0, parse_dates=True)

    header = json.loads(first[len(_CSV_MARKER):])
    df = pd.read_csv(path, index_col=0, skiprows=1)
    spec = header["index"]
    try:
        if spec["kind"] == "datetime":
            stamps = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True)).as_unit(spec["unit"])
            tz = _tz_from_json(spec["tz"])
            index = stamps.tz_convert(tz) if tz is not None else stamps.tz_localize(None)
            df.index = index.rename(spec["name"])
        else:
            df.index = df.index.rename(spec["name"])
        for position, dtype in enumerate(header["dtypes"]):
            df.isetitem(position, _restore_column(df.iloc[:, position], dtype).array)
    except (ValueError, TypeError, KeyError) as exc:
        logger.warning(
            "Cache entry %s cannot be restored exactly (%s); treating it as a miss.", path.name, exc
        )
        return None
    if "metadata" in header:
        df.attrs["metadata"] = _metadata_from_json(header["metadata"])
    return df


def _read_parquet(path: Path) -> pd.DataFrame:
    """Read a parquet cache entry and restore the metadata kept in its schema."""
    df = pd.read_parquet(path)
    raw = df.attrs.pop(_PARQUET_ATTR, None)
    df.attrs.pop("metadata", None)
    if raw:
        spec = json.loads(raw)
        if "metadata" in spec:
            df.attrs["metadata"] = _metadata_from_json(spec["metadata"])
    return df


def cache_get(
    source: str,
    symbol: str,
    params: dict[str, Any],
    *,
    cache_dir: Path | None = None,
    ttl: int | None = None,
) -> pd.DataFrame | None:
    """Retrieve a cached DataFrame if it exists and has not expired.

    A hit equals what :func:`cache_put` stored: index type, time zone and
    values, columns and dtypes, and ``attrs["metadata"]``.

    Args:
        source: Data source name.
        symbol: Ticker or instrument identifier.
        params: Fetch parameters used for key generation.
        cache_dir: Override the default cache directory.
        ttl: Override the default TTL (seconds).

    Returns:
        The cached DataFrame, or ``None`` if the cache misses.

    Notes:
        Before QuantLite 1.13 a CSV cache hit lost the metadata and read an
        index whose offset changes (New York from ``-05:00`` to ``-04:00``
        on 2024-03-10) back as strings, so a second ``fetch("AAPL")`` had an
        object index where the first had a DatetimeIndex.
    """
    cache_dir = cache_dir or _DEFAULT_CACHE_DIR
    key = _cache_key(source, symbol, params)
    ext = _cache_ext()
    path = cache_dir / f"{key}{ext}"
    if not path.exists():
        # Check for the other format (migration between parquet/csv)
        alt_ext = ".csv" if ext == ".parquet" else ".parquet"
        alt_path = cache_dir / f"{key}{alt_ext}"
        if not alt_path.exists():
            return None
        path = alt_path

    if ttl is None:
        ttl = TTL_INTRADAY if _is_intraday(params) else TTL_DAILY

    age = time.time() - path.stat().st_mtime
    if age > ttl:
        return None

    if path.suffix == ".parquet":
        return _read_parquet(path)
    return _read_csv(path)


def cache_put(
    df: pd.DataFrame,
    source: str,
    symbol: str,
    params: dict[str, Any],
    *,
    cache_dir: Path | None = None,
) -> Path:
    """Write a DataFrame to the cache.

    Only ``attrs["metadata"]`` (a :class:`~quantlite.data.base.DataMetadata`)
    is stored; other attributes are not.

    Args:
        df: DataFrame to cache.
        source: Data source name.
        symbol: Ticker or instrument identifier.
        params: Fetch parameters used for key generation.
        cache_dir: Override the default cache directory.

    Returns:
        The path to the written cache file.
    """
    cache_dir = cache_dir or _DEFAULT_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(source, symbol, params)
    ext = _cache_ext()
    path = cache_dir / f"{key}{ext}"
    if ext == ".parquet":
        clean_df = df.copy()
        clean_df.attrs = {}
        meta = df.attrs.get("metadata")
        if isinstance(meta, DataMetadata):
            clean_df.attrs[_PARQUET_ATTR] = json.dumps(
                {"version": _FORMAT_VERSION, "metadata": _metadata_to_json(meta)}
            )
        clean_df.to_parquet(path)
    else:
        _write_csv(df, path)
    return path


def clear_cache(*, cache_dir: Path | None = None) -> int:
    """Remove all cached files.

    Args:
        cache_dir: Override the default cache directory.

    Returns:
        Number of files removed.
    """
    cache_dir = cache_dir or _DEFAULT_CACHE_DIR
    if not cache_dir.exists():
        return 0
    count = 0
    for f in list(cache_dir.glob("*.parquet")) + list(cache_dir.glob("*.csv")):
        f.unlink()
        count += 1
    return count
