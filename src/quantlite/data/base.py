"""Base classes and types for data connectors."""

from __future__ import annotations

import datetime as dt
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DataMetadata:
    """Metadata attached to a fetched DataFrame.

    Attributes:
        source: Name of the data source (e.g. ``"yahoo"``, ``"ccxt"``).
        symbol: The ticker or symbol fetched.
        frequency: Data frequency string (e.g. ``"1d"``, ``"1h"``).
        fetch_time: UTC timestamp of when the data was retrieved.
        extra: Any additional source-specific metadata.
    """

    source: str
    symbol: str
    frequency: str
    fetch_time: dt.datetime = field(default_factory=lambda: dt.datetime.now(dt.timezone.utc))
    extra: dict[str, Any] = field(default_factory=dict)


def attach_metadata(df: pd.DataFrame, metadata: DataMetadata) -> pd.DataFrame:
    """Attach a :class:`DataMetadata` instance to a DataFrame.

    Args:
        df: The DataFrame to annotate.
        metadata: Metadata to attach.

    Returns:
        The same DataFrame, with a ``.metadata`` attribute set.
    """
    df.attrs["metadata"] = metadata
    return df


# Epoch integers: the unit is read from the size of the largest value.
_EpochUnit = Literal["s", "ms", "us", "ns"]
_EPOCH_LIMITS: tuple[tuple[float, _EpochUnit], ...] = ((1e11, "s"), (1e14, "ms"), (1e17, "us"))


def _epoch_unit(values: Any) -> _EpochUnit:
    """Infer the unit of integer epoch timestamps from their magnitude.

    Seconds below 1e11, milliseconds below 1e14, microseconds below 1e17,
    otherwise nanoseconds.
    """
    finite = np.abs(np.asarray(values, dtype="float64"))
    finite = finite[np.isfinite(finite)]
    top = float(finite.max()) if finite.size else 0.0
    for limit, unit in _EPOCH_LIMITS:
        if top < limit:
            return unit
    return "ns"


def _is_local_midnight(stamp: pd.Timestamp) -> bool:
    """True when a stamp is exactly 00:00:00 on the wall clock of its own zone or offset."""
    return (
        stamp.hour == 0 and stamp.minute == 0 and stamp.second == 0
        and stamp.microsecond == 0 and stamp.nanosecond == 0
    )


def _utc_index_from_stamps(stamps: list[pd.Timestamp], name: Any) -> pd.DatetimeIndex:
    """Apply the UTC convention to stamps that may each carry a different offset."""
    aware = [s.tz_localize("UTC") if s.tzinfo is None else s for s in stamps]
    if aware and all(_is_local_midnight(s) for s in aware):
        days = [pd.Timestamp(year=s.year, month=s.month, day=s.day) for s in aware]
        return pd.DatetimeIndex(days, name=name).tz_localize("UTC")
    return pd.DatetimeIndex([s.tz_convert("UTC") for s in aware], name=name)


def _to_utc_index(index: pd.Index) -> pd.DatetimeIndex:
    """Turn any index into the tz-aware UTC DatetimeIndex that standardise_dataframe returns."""
    if not isinstance(index, pd.DatetimeIndex):
        if pd.api.types.is_numeric_dtype(index) and not pd.api.types.is_bool_dtype(index):
            unit = _epoch_unit(index.to_numpy())
            return pd.DatetimeIndex(
                pd.to_datetime(pd.Series(index.to_numpy()), unit=unit, utc=True), name=index.name
            )
        try:
            index = pd.DatetimeIndex(pd.to_datetime(index), name=index.name)
        except ValueError:
            # Mixed offsets (a change of clocks) cannot share one dtype: parse each stamp alone.
            # A stamp that cannot be parsed at all raises here, naming the stamp.
            return _utc_index_from_stamps([pd.Timestamp(x) for x in index], index.name)
    if index.tz is None:
        return index.tz_localize("UTC")
    if str(index.tz) == "UTC":
        return index
    if bool((index == index.normalize()).all()):
        return index.tz_localize(None).tz_localize("UTC")
    return index.tz_convert("UTC")


def standardise_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names, sort by index, and drop NaN rows.

    Ensures the DataFrame has lowercase OHLCV columns, a sorted
    :class:`~pandas.DatetimeIndex`, and no fully-NaN rows. The input
    frame is not modified.

    One time convention applies to every input. The index that comes out
    is a tz-aware UTC DatetimeIndex.

    - Daily data, meaning every stamp sits at midnight on the clock of
      its own zone or offset, keeps its local calendar date, stamped at
      midnight UTC. A New York equity frame and a UTC crypto frame for
      the same dates therefore share their index, and Tokyo midnight on
      Friday 5 January stays Friday 5 January.
    - Intraday data is converted to UTC.
    - Timezone-naive stamps are taken to be UTC.
    - Strings with offsets are parsed one by one, so a change of clocks
      (``-05:00`` then ``-04:00``) does not force a conversion.
    - Integer or float epoch values have their unit read from their
      size: seconds below 1e11, milliseconds below 1e14, microseconds
      below 1e17, otherwise nanoseconds.

    Args:
        df: Raw DataFrame from a data source.

    Returns:
        Cleaned copy of the DataFrame.

    Notes:
        Before QuantLite 1.13 the input frame was changed in place
        (columns lowercased, index replaced). A tz-aware index was left in
        its own zone, so a New York daily frame (``2024-01-02 00:00-05:00``)
        and a UTC daily frame for the same date did not share a timestamp
        and a join of seven calendar days gave 12 rows. Offset strings were
        converted to UTC, so Friday ``2024-01-05 00:00+09:00`` became
        Thursday 4 January. Integer epochs were always read as nanoseconds,
        so ``1704067200000`` milliseconds became 1970-01-01.
    """
    df = df.copy()
    # Handle MultiIndex columns (e.g. yfinance >= 0.2.40 returns (Price, Ticker))
    if isinstance(df.columns, pd.MultiIndex):
        # Take the first level (Price, Open, High, etc.) and flatten
        df.columns = [
            c[0].lower().strip() if isinstance(c, tuple) else str(c).lower().strip()
            for c in df.columns
        ]
        # Drop duplicate columns that may result from flattening
        df = df.loc[:, ~df.columns.duplicated()]
    else:
        df.columns = [str(c).lower().strip() for c in df.columns]
    df.index = _to_utc_index(df.index)
    df = df.sort_index()
    df = df.dropna(how="all")
    return df


def parse_period(period: str | None) -> pd.Timedelta | None:
    """Turn a period such as ``"5y"``, ``"6mo"`` or ``"90d"`` into a Timedelta.

    A year is 365 days and a month 30 days.

    Args:
        period: The period string, or ``None`` for no window.

    Returns:
        The window length, or ``None`` when *period* is ``None``.

    Raises:
        ValueError: If the string is not of the form ``<number><y|mo|d>``.
    """
    if period is None:
        return None
    text = str(period).strip().lower()
    units = {"y": 365, "mo": 30, "d": 1}
    for suffix, days in units.items():
        if text.endswith(suffix):
            try:
                count = float(text[: -len(suffix)])
            except ValueError:
                break
            return pd.Timedelta(days=count * days)
    msg = f"Unrecognised period {period!r}; use forms like '5y', '6mo', '90d'."
    raise ValueError(msg)


def _as_utc_stamp(value: Any, option: str) -> pd.Timestamp:
    """Parse a date option with pandas; naive values are taken as UTC."""
    try:
        stamp = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        msg = f"Cannot read {option}={value!r} as a date; use a form like '2024-01-31'."
        raise ValueError(msg) from exc
    if pd.isna(stamp):
        msg = f"{option}={value!r} is not a date; use a form like '2024-01-31'."
        raise ValueError(msg)
    utc_stamp: pd.Timestamp = (
        stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    )
    return utc_stamp


def restrict_window(
    df: pd.DataFrame,
    *,
    start: Any = None,
    end: Any = None,
    period: str | None = None,
    label: str = "data",
) -> pd.DataFrame:
    """Keep the rows of a standardised frame inside a date window.

    ``start`` and ``end`` are inclusive and parsed with pandas; they are
    compared with the frame's UTC index. ``period`` keeps the last
    ``period`` of the full frame, measured back from its final row.

    Args:
        df: A frame with a UTC DatetimeIndex (from :func:`standardise_dataframe`).
        start: First date to keep, or ``None``.
        end: Last date to keep, or ``None``.
        period: Window length such as ``"5y"``, or ``None``.
        label: What the frame holds, used in the error message.

    Returns:
        The rows inside the window.

    Raises:
        ValueError: If a date or period cannot be read, or the window is empty.
    """
    if start is None and end is None and period is None:
        return df
    window = parse_period(period)
    mask = np.ones(len(df), dtype=bool)
    if window is not None and len(df):
        mask &= np.asarray(df.index >= df.index[-1] - window)
    if start is not None:
        mask &= np.asarray(df.index >= _as_utc_stamp(start, "start"))
    if end is not None:
        mask &= np.asarray(df.index <= _as_utc_stamp(end, "end"))
    out = df[mask]
    if out.empty and len(df):
        msg = (
            f"No rows of {label} fall inside start={start!r}, end={end!r}, period={period!r}; "
            f"it covers {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}."
        )
        raise ValueError(msg)
    return out


def reject_unknown_options(owner: str, options: dict[str, Any], accepted: tuple[str, ...]) -> None:
    """Raise TypeError naming any option a source does not accept.

    Args:
        owner: Source name for the message.
        options: Keyword options left after the known ones were removed.
        accepted: Every option the source accepts.

    Raises:
        TypeError: If *options* is not empty.
    """
    if options:
        names = ", ".join(repr(k) for k in sorted(options))
        msg = (
            f"{owner} got unknown option(s) {names}. "
            f"Accepted options: {', '.join(accepted)}."
        )
        raise TypeError(msg)


class DataSource(ABC):
    """Abstract base class for all data sources.

    Subclasses must implement :meth:`fetch` and :meth:`supported_symbols`.
    """

    @abstractmethod
    def fetch(self, symbol: str, **kwargs: Any) -> pd.DataFrame:
        """Fetch OHLCV data for *symbol*.

        Args:
            symbol: Ticker or instrument identifier.
            **kwargs: Source-specific parameters (period, interval, etc.).

        Returns:
            A pandas DataFrame with a DatetimeIndex and lowercase
            ``open``, ``high``, ``low``, ``close``, ``volume`` columns.

        Raises:
            ValueError: If the symbol is invalid or data is empty.
            ImportError: If a required optional dependency is missing.
        """
        ...

    @abstractmethod
    def supported_symbols(self) -> list[str] | None:
        """Return a list of supported symbols, or ``None`` if unbounded.

        Returns:
            A list of symbol strings, or ``None``.
        """
        ...
