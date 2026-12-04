"""Local file data source (CSV and Parquet)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .base import (
    DataMetadata,
    DataSource,
    attach_metadata,
    reject_unknown_options,
    restrict_window,
    standardise_dataframe,
)
from .registry import register_source

_OPTIONS = ("date_column", "start", "end", "period")


@register_source("local")
class LocalSource(DataSource):
    """Load OHLCV data from local CSV or Parquet files.

    The file must contain columns mappable to ``open``, ``high``,
    ``low``, ``close``, ``volume`` (case-insensitive). A date or
    datetime column (or the index) is used as the DatetimeIndex. The
    index follows the convention of
    :func:`~quantlite.data.base.standardise_dataframe`: daily stamps keep
    their local calendar date, intraday stamps are converted to UTC, and
    integer epochs have their unit read from their size.
    """

    def fetch(self, symbol: str, **kwargs: Any) -> pd.DataFrame:
        """Read a local CSV or Parquet file.

        Args:
            symbol: Path to the file (CSV or Parquet).
            **kwargs: Additional options:
                - ``date_column`` (str): Column name to parse as dates.
                  If omitted, the first column or index is used.
                - ``start`` (str, date or Timestamp): First date to keep,
                  inclusive.
                - ``end`` (str, date or Timestamp): Last date to keep,
                  inclusive.
                - ``period`` (str): Keep the last ``period`` of the file,
                  such as ``"5y"``, ``"6mo"`` or ``"90d"``.

        Returns:
            Standardised OHLCV DataFrame.

        Raises:
            FileNotFoundError: If *symbol* does not point to a file.
            ValueError: If the file format is unsupported or empty, a date
                or period cannot be read, or the window holds no rows.
            TypeError: If an option is not one of those above.

        Notes:
            Before QuantLite 1.13 every option except ``date_column`` was
            accepted and ignored, so ``start="2024-01-02"`` returned the
            whole file. A CSV with Unix milliseconds in its first column was
            read as nanoseconds (``1704067200000`` became 1970-01-01), and
            local-midnight stamps written with offsets
            (``2024-04-05 00:00:00+11:00``) were converted to UTC, moving
            Friday 5 April to Thursday 4 April.
        """
        date_column = kwargs.pop("date_column", None)
        start = kwargs.pop("start", None)
        end = kwargs.pop("end", None)
        period = kwargs.pop("period", None)
        reject_unknown_options("LocalSource.fetch", kwargs, _OPTIONS)
        path = Path(symbol)
        if not path.exists():
            msg = f"File not found: {symbol}"
            raise FileNotFoundError(msg)

        suffix = path.suffix.lower()

        if suffix == ".csv":
            # Dates are parsed by standardise_dataframe, which keeps local calendar
            # dates across offsets and reads integer epochs by their size.
            df = pd.read_csv(path, index_col=date_column if date_column else 0)
        elif suffix in (".parquet", ".pq"):
            df = pd.read_parquet(path)
            if date_column and date_column in df.columns:
                df = df.set_index(date_column)
        else:
            msg = f"Unsupported file format {suffix!r}. Use .csv or .parquet."
            raise ValueError(msg)

        if df.empty:
            msg = f"File {symbol} is empty"
            raise ValueError(msg)

        df = standardise_dataframe(df)
        df = restrict_window(df, start=start, end=end, period=period, label=symbol)
        meta = DataMetadata(source="local", symbol=symbol, frequency="unknown")
        attach_metadata(df, meta)
        return df

    def supported_symbols(self) -> list[str] | None:
        """Local files are user-provided.

        Returns:
            ``None`` (any file path is valid).
        """
        return None
