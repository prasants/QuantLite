"""Cryptocurrency data source (CCXT wrapper)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .base import (
    DataMetadata,
    DataSource,
    attach_metadata,
    reject_unknown_options,
    standardise_dataframe,
)
from .registry import register_source

_OPTIONS = ("exchange", "timeframe", "limit", "since")


def _since_ms(since: Any) -> int | None:
    """Convert a ``since`` option to Unix milliseconds (UTC)."""
    if since is None:
        return None
    if isinstance(since, (bool, float)):
        msg = (
            f"since={since!r} must be an int in milliseconds or a date, "
            f"not {type(since).__name__}"
        )
        raise TypeError(msg)
    if isinstance(since, int):
        return since
    try:
        stamp = pd.Timestamp(since)
    except (ValueError, TypeError) as exc:
        msg = (
            f"Cannot read since={since!r} as a date; "
            "use milliseconds or a form like '2024-01-02'."
        )
        raise ValueError(msg) from exc
    if pd.isna(stamp):
        msg = f"since={since!r} is not a date; use milliseconds or a form like '2024-01-02'."
        raise ValueError(msg)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return int(stamp.value // 1_000_000)  # Timestamp.value is nanoseconds


@register_source("ccxt")
class CCXTSource(DataSource):
    """Fetch OHLCV data from cryptocurrency exchanges via :pypi:`ccxt`.

    Requires the ``ccxt`` optional dependency::

        pip install quantlite[crypto]
    """

    def fetch(self, symbol: str, **kwargs: Any) -> pd.DataFrame:
        """Download OHLCV candles for *symbol* from a crypto exchange.

        Args:
            symbol: A CCXT trading pair (e.g. ``"BTC/USDT"``).
            **kwargs: Additional options:
                - ``exchange`` (str): Exchange id, default ``"binance"``.
                - ``timeframe`` (str): Candle interval, default ``"1d"``.
                - ``limit`` (int): Number of candles, default ``1000``.
                - ``since`` (int, str, date or Timestamp): First candle to
                  fetch. An int is Unix milliseconds; anything else is
                  parsed with pandas (a naive value is taken as UTC) and
                  converted to milliseconds.

        Returns:
            Standardised OHLCV DataFrame.

        Raises:
            ImportError: If ccxt is not installed.
            ValueError: If the download returns no data, or ``since`` cannot
                be read as a date.
            TypeError: If an option is not one of those above.

        Notes:
            Before QuantLite 1.13 any option other than ``exchange``,
            ``timeframe`` and ``limit`` was dropped without a message, so
            ``since="2024-01-02"`` returned the exchange's latest candles
            instead of candles from 2 January 2024.
        """
        try:
            import ccxt  # type: ignore[import-untyped]
        except ImportError as exc:
            msg = "ccxt is required for crypto data. Install with: pip install quantlite[crypto]"
            raise ImportError(msg) from exc

        exchange_id = kwargs.pop("exchange", "binance")
        timeframe = kwargs.pop("timeframe", "1d")
        limit = kwargs.pop("limit", 1000)
        since = _since_ms(kwargs.pop("since", None))
        reject_unknown_options("CCXTSource.fetch", kwargs, _OPTIONS)

        exchange_cls = getattr(ccxt, exchange_id, None)
        if exchange_cls is None:
            msg = f"Unknown exchange {exchange_id!r}"
            raise ValueError(msg)

        exchange = exchange_cls()
        if since is None:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        else:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit, since=since)

        if not ohlcv:
            msg = f"No data returned for {symbol!r} on {exchange_id}"
            raise ValueError(msg)

        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df.set_index("timestamp")
        df = standardise_dataframe(df)

        meta = DataMetadata(
            source="ccxt",
            symbol=symbol,
            frequency=timeframe,
            extra={"exchange": exchange_id},
        )
        attach_metadata(df, meta)
        return df

    def supported_symbols(self) -> list[str] | None:
        """CCXT supports thousands of pairs across many exchanges.

        Returns:
            ``None`` (unbounded).
        """
        return None
