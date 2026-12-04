#!/usr/bin/env python3
"""Recompute the crisis specifications from the daily closes they were measured from.

This script needs the network. It downloads daily closes (S&P 500, EEM and KRE
through ``yfinance`` with ``auto_adjust=False`` and the ``Close`` column, bitcoin
from the FRED series CBBTCUSD), so it is not part of any test. Run it to check
the figures in ``quantlite.benchmark.tail_events.CRISES``:

    python examples/measure_crisis_specifications.py

For each crisis it takes the closes from ``start`` to ``end`` inclusive, forms
simple returns, and prints the number of days, the sample volatility times the
square root of the periods per year, the mean, the minimum and its date, the
skewness and the excess kurtosis. The pre-crisis sample is the
``pre_crisis_days + 1`` closes ending at ``start``. Every field is printed
beside the value held in ``CRISES``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
from scipy import stats

from quantlite.benchmark.tail_events import CRISES, CrisisSpec

FRED_BITCOIN = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CBBTCUSD"
YAHOO_TICKERS = {"S&P 500": "^GSPC", "EEM": "EEM", "KRE": "KRE"}


def _yahoo_close(ticker: str, start: str, end: str) -> pd.Series:
    """Unadjusted daily closes from Yahoo Finance."""
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    close = df["Close"]
    close = close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close
    return close.dropna()


def _bitcoin_close() -> pd.Series:
    """Coinbase daily bitcoin close from FRED (CBBTCUSD)."""
    df = pd.read_csv(FRED_BITCOIN, index_col=0, parse_dates=True)
    return pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()


def _closes(spec: CrisisSpec) -> pd.Series:
    """Closes covering the pre-crisis sample and the crisis window of one specification."""
    if "Bitcoin" in spec.source:
        return _bitcoin_close()
    for label, ticker in YAHOO_TICKERS.items():
        if spec.source.startswith(label) or f"({label})" in spec.source:
            lead = int(spec.pre_crisis_days * 1.6) + 30  # calendar days for the pre-crisis sample
            first = pd.Timestamp(spec.start) - pd.Timedelta(days=lead)
            last = pd.Timestamp(spec.end) + pd.Timedelta(days=5)
            return _yahoo_close(ticker, str(first.date()), str(last.date()))
    raise ValueError(f"No source known for {spec.source!r}; add it to YAHOO_TICKERS.")


def _moments(returns: pd.Series, periods_per_year: int) -> dict[str, float]:
    """Days, annualised volatility, mean, minimum, skewness and excess kurtosis."""
    return {
        "days": float(len(returns)),
        "vol": float(returns.std(ddof=1) * np.sqrt(periods_per_year)),
        "mean": float(returns.mean()),
        "worst": float(returns.min()),
        "skew": float(stats.skew(returns)),
        "kurt": float(stats.kurtosis(returns)),
    }


def _row(label: str, measured: float, held: float, digits: int) -> None:
    flag = "" if round(measured, digits) == round(held, digits) else "   <-- differs"
    print(f"  {label:<16}{measured:>12.{digits}f}{held:>12.{digits}f}{flag}")


def measure(spec: CrisisSpec) -> None:
    """Print the measured figures of one crisis beside the figures held in ``CRISES``."""
    close = _closes(spec)
    window = close.loc[spec.start:spec.end]
    returns = window.pct_change().dropna()
    pre = close.loc[:spec.start].iloc[-(spec.pre_crisis_days + 1):].pct_change().dropna()
    print(f"\n{spec.name} ({spec.key}), {spec.source}")
    print(f"  window {spec.start} to {spec.end}")
    print(f"  {'':<16}{'measured':>12}{'held':>12}")
    m = _moments(returns, spec.periods_per_year)
    _row("days", m["days"], spec.duration_days, 0)
    _row("annualised vol", m["vol"], spec.annualised_vol, 4)
    _row("mean daily", m["mean"], spec.mean_daily_return, 5)
    _row("worst day", m["worst"], spec.worst_daily_loss, 4)
    print(f"  {'worst date':<16}{str(returns.idxmin().date()):>12}{spec.worst_date:>12}")
    _row("skewness", m["skew"], spec.skewness, 2)
    _row("excess kurtosis", m["kurt"], spec.kurtosis_excess, 2)
    print(f"  pre-crisis sample from {pre.index[0].date()} to {spec.start}")
    p = _moments(pre, spec.periods_per_year)
    _row("pre days", p["days"], spec.pre_crisis_days, 0)
    _row("pre vol", p["vol"], spec.pre_crisis_vol, 4)
    _row("pre mean daily", p["mean"], spec.pre_crisis_mean, 5)
    _row("pre skewness", p["skew"], spec.pre_crisis_skewness, 2)
    _row("pre kurtosis", p["kurt"], spec.pre_crisis_kurtosis_excess, 2)


def main() -> None:
    """Measure every crisis in ``CRISES``."""
    for spec in CRISES:
        measure(spec)


if __name__ == "__main__":
    main()
