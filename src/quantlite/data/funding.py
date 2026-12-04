"""Perpetual-futures funding-rate history via CCXT.

Settled rates only. The predicted next rate is a different concept, and
mixing forecasts into history is how funding analytics go quietly wrong,
so it lives in its own function (:func:`fetch_current_funding`) and is
marked as a prediction in the result.

Timestamps are returned rounded to the whole second: venue APIs stamp
settlements with millisecond jitter (a Binance funding timestamp is
routinely a few milliseconds off the 8-hour grid), and unrounded stamps
silently break cross-venue joins.

Linear (quote-margined) contracts only. Coin-margined inverse perps
settle funding in the base currency; returning quote-currency numbers
for them would be subtly wrong, so they are refused with an explanation
rather than mishandled.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "fetch_current_funding",
    "fetch_funding_history",
]

_CCXT_INSTALL_MSG = (
    "ccxt is required for funding data. Install with: pip install quantlite[crypto]"
)


def _exchange(exchange_id: str) -> Any:
    try:
        import ccxt  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(_CCXT_INSTALL_MSG) from exc

    exchange_cls = getattr(ccxt, exchange_id, None)
    if exchange_cls is None:
        raise ValueError(f"Unknown exchange {exchange_id!r}")
    return exchange_cls()


def _refuse_inverse(ex: Any, symbol: str, exchange_id: str) -> None:
    """Refuse coin-margined inverse contracts; warn when unverifiable."""
    ex.load_markets()
    try:
        market = ex.market(symbol)
    except Exception as exc:
        raise ValueError(f"Unknown symbol {symbol!r} on {exchange_id}") from exc

    if market.get("inverse"):
        raise NotImplementedError(
            f"{symbol!r} on {exchange_id} is a coin-margined inverse contract. "
            "Inverse perps settle funding in the base currency, and expressing "
            "that in quote currency would be quietly wrong. Only linear "
            "(quote-margined) contracts are supported."
        )
    if market.get("linear") is None and market.get("inverse") is None:
        warnings.warn(
            f"{exchange_id} does not report margining for {symbol!r}; could "
            "not verify the contract is linear. The returned numbers assume "
            "it is.",
            UserWarning,
            stacklevel=3,
        )


def fetch_funding_history(
    symbol: str,
    exchange: str = "binance",
    since: int | None = None,
    limit: int = 500,
) -> pd.DataFrame:
    """Fetch settled funding-rate history for a linear perpetual.

    Parameters
    ----------
    symbol : str
        CCXT perp notation, e.g. ``"BTC/USDT:USDT"``.
    exchange : str
        CCXT exchange id, default ``"binance"``.
    since : int, optional
        Millisecond epoch to start from.
    limit : int
        Maximum number of settlements to return.

    Returns
    -------
    pd.DataFrame
        UTC DatetimeIndex named ``timestamp`` (rounded to the second),
        columns ``rate`` (decimal per settlement) and ``interval_hours``
        (modal settlement spacing). Pass ``df["rate"]`` straight into
        :mod:`quantlite.crypto.funding`.

    Raises
    ------
    ImportError
        If ccxt is not installed.
    ValueError
        If the exchange or symbol is unknown, or no data comes back.
    NotImplementedError
        If the contract is coin-margined (inverse).
    """
    ex = _exchange(exchange)
    _refuse_inverse(ex, symbol, exchange)

    rows = ex.fetch_funding_rate_history(symbol, since=since, limit=limit)
    if not rows:
        raise ValueError(f"No funding history returned for {symbol!r} on {exchange}")

    df = pd.DataFrame(
        {
            "timestamp": [r["timestamp"] for r in rows],
            "rate": [float(r["fundingRate"]) for r in rows],
        }
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.round("s")
    df = df.drop_duplicates("timestamp").sort_values("timestamp").set_index("timestamp")

    index = pd.DatetimeIndex(df.index)
    if index.tz is not None:
        index = index.tz_convert(None)  # UTC wall time; spacings are unchanged
    stamps = index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    if len(stamps) > 1:
        minutes = np.rint(np.diff(stamps) / 6e10).astype(np.int64)
        values, counts = np.unique(minutes, return_counts=True)
        interval_hours = float(values[np.argmax(counts)]) / 60.0
    else:
        interval_hours = float("nan")
    df["interval_hours"] = interval_hours
    return df


def fetch_current_funding(symbol: str, exchange: str = "binance") -> dict[str, Any]:
    """Fetch the venue's current (predicted) funding rate.

    This is a forecast of the next settlement, not a settled rate, and
    must never be appended to history. The result says so explicitly.

    Returns
    -------
    dict
        Keys: ``symbol``, ``exchange``, ``rate``, ``next_settlement``
        (UTC Timestamp or None), ``predicted`` (always True).
    """
    ex = _exchange(exchange)
    _refuse_inverse(ex, symbol, exchange)

    info = ex.fetch_funding_rate(symbol)
    next_ts = info.get("fundingTimestamp")
    return {
        "symbol": symbol,
        "exchange": exchange,
        "rate": float(info["fundingRate"]),
        "next_settlement": (
            pd.to_datetime(next_ts, unit="ms", utc=True) if next_ts is not None else None
        ),
        "predicted": True,
    }
