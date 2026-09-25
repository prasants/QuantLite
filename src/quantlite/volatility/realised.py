"""Realised volatility estimators from OHLC bars.

Close-to-close volatility throws away most of what a price bar tells you.
The high and the low record how far price actually travelled; the open
records the overnight gap. Estimators that use the full bar extract more
information from the same data: Parkinson (1980) uses the range,
Garman-Klass (1980) adds the open and close, Rogers-Satchell (1991)
remains unbiased when there is drift, and Yang-Zhang (2000) combines
overnight and intraday components into the most complete of the four. On
the same sample, a range-based estimator can be several times more
efficient than close-to-close; that is not a free lunch, it is simply
information the close-only estimator discards.

All estimators return annualised volatility and validate their inputs
strictly. Bad bars (a high below the low, a close outside the range, a
non-positive price) raise with a count of the offending rows rather than
flowing silently into a wrong number.

    from quantlite.volatility import yang_zhang, realised_volatility

    vol = yang_zhang(open_, high, low, close)          # arrays
    vol = realised_volatility(ohlc_df)                 # DataFrame, full sample
    series = realised_volatility(ohlc_df, window=21)   # rolling
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "close_to_close",
    "parkinson",
    "garman_klass",
    "rogers_satchell",
    "yang_zhang",
    "realised_volatility",
]

_PARKINSON_FACTOR = 1.0 / (4.0 * math.log(2.0))
_GK_FACTOR = 2.0 * math.log(2.0) - 1.0

# Method registry: name -> (function, requires_full_ohlc, min_bars)
_METHOD_MIN_BARS = {
    "close_to_close": 3,
    "parkinson": 2,
    "garman_klass": 2,
    "rogers_satchell": 2,
    "yang_zhang": 3,
}


def _as_array(values: np.ndarray | Sequence[float], name: str) -> np.ndarray:
    """Convert an input to a float array, rejecting non-finite values.

    Parameters
    ----------
    values : array-like
        Input series.
    name : str
        Name used in error messages.

    Returns
    -------
    numpy.ndarray
        Float64 array.

    Raises
    ------
    ValueError
        If the input contains NaN or infinite values.
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}.")
    bad = ~np.isfinite(arr)
    if bad.any():
        raise ValueError(
            f"{name} contains {int(bad.sum())} NaN or infinite value(s); "
            "clean the data first, or pass dropna=True to realised_volatility."
        )
    return arr


def _validate_freq(freq: int) -> None:
    """Reject non-positive annualisation frequencies.

    Parameters
    ----------
    freq : int
        Periods per year.

    Raises
    ------
    ValueError
        If freq is not a positive number.
    """
    if freq <= 0:
        raise ValueError(f"freq must be positive, got {freq}.")


def _validate_ohlc(
    open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray,
) -> None:
    """Check that OHLC bars are internally consistent.

    A bar is invalid when any price is non-positive, when the high is
    below the low, or when the open or close falls outside the range.
    Vendors do ship such bars; computing a volatility from them produces
    a confident number with nothing behind it, so the check is strict.

    Parameters
    ----------
    open_, high, low, close : numpy.ndarray
        Equal-length price arrays.

    Raises
    ------
    ValueError
        If the arrays disagree on length, or any bar is invalid, with a
        count of the offending rows.
    """
    n = len(open_)
    if not (len(high) == len(low) == len(close) == n):
        raise ValueError(
            "open, high, low, and close must have equal lengths, got "
            f"{n}, {len(high)}, {len(low)}, {len(close)}."
        )
    nonpositive = (open_ <= 0) | (high <= 0) | (low <= 0) | (close <= 0)
    if nonpositive.any():
        raise ValueError(
            f"{int(nonpositive.sum())} bar(s) contain non-positive prices; "
            "log-price volatility is undefined for them."
        )
    broken = (high < low) | (high < open_) | (high < close) | (low > open_) | (low > close)
    if broken.any():
        raise ValueError(
            f"{int(broken.sum())} bar(s) are internally inconsistent "
            "(high below low, or open or close outside the high-low range); "
            "check the data source."
        )


def _require_bars(n: int, minimum: int, estimator: str) -> None:
    """Reject samples too short for the estimator.

    Parameters
    ----------
    n : int
        Number of bars supplied.
    minimum : int
        Minimum bars the estimator needs.
    estimator : str
        Name used in the error message.

    Raises
    ------
    ValueError
        If the sample is too short.
    """
    if n < minimum:
        raise ValueError(
            f"{estimator} needs at least {minimum} bars, got {n}."
        )


def close_to_close(
    close: np.ndarray | Sequence[float],
    freq: int = 252,
) -> float:
    """Annualised close-to-close volatility.

    The baseline estimator: the sample standard deviation of log returns,
    annualised. Every other estimator in this module exists because this
    one ignores everything that happens between two closes.

    Parameters
    ----------
    close : array-like
        Closing prices.
    freq : int
        Periods per year (default 252 for daily bars).

    Returns
    -------
    float
        Annualised volatility.
    """
    _validate_freq(freq)
    c = _as_array(close, "close")
    _require_bars(len(c), _METHOD_MIN_BARS["close_to_close"], "close_to_close")
    if (c <= 0).any():
        raise ValueError("close contains non-positive prices; log returns are undefined.")
    log_returns = np.diff(np.log(c))
    return float(np.std(log_returns, ddof=1) * math.sqrt(freq))


def parkinson(
    high: np.ndarray | Sequence[float],
    low: np.ndarray | Sequence[float],
    freq: int = 252,
) -> float:
    """Annualised Parkinson (1980) range volatility.

    Uses the high-low range of each bar. Roughly five times more
    efficient than close-to-close on the same sample, at a price: it
    assumes no drift and no overnight gaps, so it understates volatility
    for assets that trend or that gap between sessions.

    Parameters
    ----------
    high, low : array-like
        Bar highs and lows.
    freq : int
        Periods per year (default 252).

    Returns
    -------
    float
        Annualised volatility.
    """
    _validate_freq(freq)
    h = _as_array(high, "high")
    low_arr = _as_array(low, "low")
    if len(h) != len(low_arr):
        raise ValueError(f"high and low must have equal lengths, got {len(h)} and {len(low_arr)}.")
    _require_bars(len(h), _METHOD_MIN_BARS["parkinson"], "parkinson")
    if (h <= 0).any() or (low_arr <= 0).any():
        raise ValueError("high and low must be positive prices.")
    if (h < low_arr).any():
        raise ValueError(
            f"{int((h < low_arr).sum())} bar(s) have a high below the low; check the data source."
        )
    hl = np.log(h / low_arr)
    variance = _PARKINSON_FACTOR * float(np.mean(hl**2))
    return float(math.sqrt(freq * variance))


def garman_klass(
    open_: np.ndarray | Sequence[float],
    high: np.ndarray | Sequence[float],
    low: np.ndarray | Sequence[float],
    close: np.ndarray | Sequence[float],
    freq: int = 252,
) -> float:
    """Annualised Garman-Klass (1980) volatility.

    Extends Parkinson with the open and close, and is roughly seven
    times more efficient than close-to-close. Like Parkinson, it assumes
    no drift and no overnight gaps.

    Parameters
    ----------
    open_, high, low, close : array-like
        Bar prices.
    freq : int
        Periods per year (default 252).

    Returns
    -------
    float
        Annualised volatility.

    Raises
    ------
    ValueError
        If the estimated variance is negative, which indicates data
        problems the bar validation cannot see.
    """
    _validate_freq(freq)
    o = _as_array(open_, "open")
    h = _as_array(high, "high")
    low_arr = _as_array(low, "low")
    c = _as_array(close, "close")
    _validate_ohlc(o, h, low_arr, c)
    _require_bars(len(o), _METHOD_MIN_BARS["garman_klass"], "garman_klass")
    hl = np.log(h / low_arr)
    co = np.log(c / o)
    variance = float(np.mean(0.5 * hl**2 - _GK_FACTOR * co**2))
    if variance < 0:
        raise ValueError(
            "Garman-Klass variance is negative; the bars pass basic validation "
            "but are not consistent with a diffusion. Check the data source."
        )
    return float(math.sqrt(freq * variance))


def rogers_satchell(
    open_: np.ndarray | Sequence[float],
    high: np.ndarray | Sequence[float],
    low: np.ndarray | Sequence[float],
    close: np.ndarray | Sequence[float],
    freq: int = 252,
) -> float:
    """Annualised Rogers-Satchell (1991) volatility.

    The first range estimator that stays unbiased when the asset trends.
    Parkinson and Garman-Klass read drift as volatility; Rogers-Satchell
    does not, which makes it the right building block for trending
    markets. It still ignores overnight gaps.

    Parameters
    ----------
    open_, high, low, close : array-like
        Bar prices.
    freq : int
        Periods per year (default 252).

    Returns
    -------
    float
        Annualised volatility.
    """
    _validate_freq(freq)
    o = _as_array(open_, "open")
    h = _as_array(high, "high")
    low_arr = _as_array(low, "low")
    c = _as_array(close, "close")
    _validate_ohlc(o, h, low_arr, c)
    _require_bars(len(o), _METHOD_MIN_BARS["rogers_satchell"], "rogers_satchell")
    variance = float(np.mean(_rs_terms(o, h, low_arr, c)))
    # Each term is non-negative for a valid bar, so the mean cannot be
    # negative once validation has passed.
    return float(math.sqrt(freq * variance))


def _rs_terms(
    o: np.ndarray, h: np.ndarray, low_arr: np.ndarray, c: np.ndarray,
) -> np.ndarray:
    """Per-bar Rogers-Satchell variance terms.

    Parameters
    ----------
    o, h, low_arr, c : numpy.ndarray
        Validated bar prices.

    Returns
    -------
    numpy.ndarray
        One non-negative variance term per bar.
    """
    terms = np.log(h / c) * np.log(h / o) + np.log(low_arr / c) * np.log(low_arr / o)
    return np.asarray(terms, dtype=float)


def yang_zhang(
    open_: np.ndarray | Sequence[float],
    high: np.ndarray | Sequence[float],
    low: np.ndarray | Sequence[float],
    close: np.ndarray | Sequence[float],
    freq: int = 252,
) -> float:
    """Annualised Yang-Zhang (2000) volatility.

    The most complete of the four estimators: it sums an overnight
    component (close to next open), an open-to-close component, and a
    Rogers-Satchell component, weighted to minimise estimator variance.
    It handles both drift and overnight gaps, which is why it is the
    default in :func:`realised_volatility`.

    The first bar is consumed by the overnight term, so ``n`` bars yield
    ``n - 1`` effective observations; at least 3 bars are required.

    Parameters
    ----------
    open_, high, low, close : array-like
        Bar prices.
    freq : int
        Periods per year (default 252).

    Returns
    -------
    float
        Annualised volatility.
    """
    _validate_freq(freq)
    o = _as_array(open_, "open")
    h = _as_array(high, "high")
    low_arr = _as_array(low, "low")
    c = _as_array(close, "close")
    _validate_ohlc(o, h, low_arr, c)
    _require_bars(len(o), _METHOD_MIN_BARS["yang_zhang"], "yang_zhang")

    # Effective observations: bars 1..n-1, each paired with the prior close.
    overnight = np.log(o[1:] / c[:-1])
    open_to_close = np.log(c[1:] / o[1:])
    n_eff = len(overnight)

    sigma_overnight = float(np.var(overnight, ddof=1))
    sigma_oc = float(np.var(open_to_close, ddof=1))
    sigma_rs = float(np.mean(_rs_terms(o[1:], h[1:], low_arr[1:], c[1:])))

    k = 0.34 / (1.34 + (n_eff + 1) / (n_eff - 1))
    variance = sigma_overnight + k * sigma_oc + (1.0 - k) * sigma_rs
    return float(math.sqrt(freq * variance))


def _extract_ohlc(data: pd.DataFrame) -> dict[str, np.ndarray]:
    """Find OHLC columns in a DataFrame, case-insensitively.

    Parameters
    ----------
    data : pandas.DataFrame
        Price bars with open, high, low, and close columns under any
        capitalisation.

    Returns
    -------
    dict
        Keys ``open``, ``high``, ``low``, ``close`` mapped to arrays.

    Raises
    ------
    ValueError
        If a required column is missing or appears more than once.
    """
    lookup: dict[str, str] = {}
    for col in data.columns:
        key = str(col).strip().lower()
        if key in ("open", "high", "low", "close"):
            if key in lookup:
                raise ValueError(f"multiple columns match {key!r}: {lookup[key]!r} and {col!r}.")
            lookup[key] = col
    missing = [k for k in ("open", "high", "low", "close") if k not in lookup]
    if missing:
        raise ValueError(
            f"DataFrame is missing required column(s): {', '.join(missing)}. "
            f"Available columns: {list(map(str, data.columns))}."
        )
    return {k: np.asarray(data[v], dtype=float) for k, v in lookup.items()}


def _dispatch(
    method: str,
    ohlc: dict[str, np.ndarray],
    freq: int,
) -> float:
    """Run one estimator on extracted OHLC arrays.

    Parameters
    ----------
    method : str
        Estimator name.
    ohlc : dict
        Arrays keyed by ``open``, ``high``, ``low``, ``close``.
    freq : int
        Periods per year.

    Returns
    -------
    float
        Annualised volatility.
    """
    if method == "close_to_close":
        return close_to_close(ohlc["close"], freq=freq)
    if method == "parkinson":
        return parkinson(ohlc["high"], ohlc["low"], freq=freq)
    if method == "garman_klass":
        return garman_klass(ohlc["open"], ohlc["high"], ohlc["low"], ohlc["close"], freq=freq)
    if method == "rogers_satchell":
        return rogers_satchell(ohlc["open"], ohlc["high"], ohlc["low"], ohlc["close"], freq=freq)
    if method == "yang_zhang":
        return yang_zhang(ohlc["open"], ohlc["high"], ohlc["low"], ohlc["close"], freq=freq)
    raise ValueError(
        f"unknown method {method!r}; choose from {sorted(_METHOD_MIN_BARS)}."
    )


def realised_volatility(
    data: pd.DataFrame,
    method: str = "yang_zhang",
    freq: int = 252,
    window: int | None = None,
    dropna: bool = False,
) -> float | Any:
    """Realised volatility from an OHLC DataFrame.

    The convenience front end for the estimators in this module. Columns
    are matched case-insensitively, so frames straight from a data
    vendor work without renaming.

    Parameters
    ----------
    data : pandas.DataFrame
        Price bars containing open, high, low, and close columns.
    method : str
        One of ``close_to_close``, ``parkinson``, ``garman_klass``,
        ``rogers_satchell``, or ``yang_zhang`` (default).
    freq : int
        Periods per year (default 252).
    window : int, optional
        If given, compute a rolling volatility over this many bars and
        return a Series aligned to the right edge of each window. If
        omitted, return a single full-sample float.
    dropna : bool
        If True, drop rows containing NaN before estimating. The default
        is False: NaN raises, because silently dropped rows are how bad
        numbers acquire good reputations.

    Returns
    -------
    float or pandas.Series
        Annualised volatility, or a rolling Series of it.
    """
    import pandas as pd  # Local import keeps the module importable without pandas.

    if method not in _METHOD_MIN_BARS:
        raise ValueError(
            f"unknown method {method!r}; choose from {sorted(_METHOD_MIN_BARS)}."
        )
    _validate_freq(freq)

    frame = data
    if dropna:
        frame = frame.dropna()

    ohlc = _extract_ohlc(frame)
    n = len(frame)
    min_bars = _METHOD_MIN_BARS[method]

    if window is None:
        return _dispatch(method, ohlc, freq)

    if window < min_bars:
        raise ValueError(
            f"window must be at least {min_bars} bars for {method}, got {window}."
        )
    if window > n:
        raise ValueError(f"window ({window}) exceeds the sample length ({n}).")

    values = np.full(n, np.nan)
    for end in range(window, n + 1):
        sliced = {k: v[end - window: end] for k, v in ohlc.items()}
        values[end - 1] = _dispatch(method, sliced, freq)
    return pd.Series(values, index=frame.index, name=f"{method}_vol")
