"""Tests for quantlite.data.funding, plus funding analytics on real data.

The fixtures are real settled BTCUSDT funding history pulled from the
Binance and Bybit public endpoints (90 settlements each, 30 days,
timestamps rounded to the second as the fetch layer does). The fetch
layer itself is tested against a stub ccxt module, so nothing here
touches the network. Live smoke tests run only when QUANTLITE_LIVE_DATA=1.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantlite.crypto.funding import funding_differential, hedge_carry
from quantlite.data.funding import fetch_current_funding, fetch_funding_history

FIXTURES = Path(__file__).parent / "fixtures"


def load_rates(name: str) -> pd.Series:
    df = pd.read_csv(FIXTURES / name, parse_dates=["timestamp"], index_col="timestamp")
    return df["rate"]


# ---------------------------------------------------------------------------
# Analytics on real venue data
# ---------------------------------------------------------------------------

class TestRealData:
    def test_fixtures_are_well_formed(self):
        for name in ("funding_binance_btcusdt.csv", "funding_bybit_btcusdt.csv"):
            rates = load_rates(name)
            assert len(rates) == 90
            assert rates.index.tz is not None
            assert rates.index.is_monotonic_increasing

    def test_differential_on_real_data(self):
        binance = load_rates("funding_binance_btcusdt.csv")
        bybit = load_rates("funding_bybit_btcusdt.csv")
        gap = funding_differential(binance, bybit)
        assert len(gap) >= 45  # both grids sit on 00/08/16 UTC
        assert np.isfinite(gap.values).all()
        # Cross-venue BTC funding gaps are basis points per settlement,
        # not percentage points; per hour that is tiny.
        assert np.abs(gap.values).max() < 0.001 / 8

    def test_hedge_carry_on_real_data(self):
        binance = load_rates("funding_binance_btcusdt.csv")
        bybit = load_rates("funding_bybit_btcusdt.csv")
        result = hedge_carry(binance, bybit, 1_000_000.0, "short")
        assert np.isfinite(result.net_carry)
        assert result.span_days == pytest.approx(30.0, abs=0.5)
        # $1m hedged BTC book: funding carry over a month is hundreds
        # of dollars, not tens of thousands. Order-of-magnitude fence.
        assert abs(result.net_carry) < 10_000.0
        assert len(result.house_leg) == len(result.hedge_leg)


# ---------------------------------------------------------------------------
# Fetch layer against a stub ccxt
# ---------------------------------------------------------------------------

class FakeExchange:
    def __init__(self, markets, history=None, current=None):
        self._markets = markets
        self._history = history or []
        self._current = current or {}

    def load_markets(self):
        return self._markets

    def market(self, symbol):
        if symbol not in self._markets:
            raise KeyError(symbol)
        return self._markets[symbol]

    def fetch_funding_rate_history(self, symbol, since=None, limit=None):
        return self._history

    def fetch_funding_rate(self, symbol):
        return self._current


def install_fake_ccxt(monkeypatch, exchange):
    mod = types.ModuleType("ccxt")
    mod.binance = lambda: exchange
    monkeypatch.setitem(sys.modules, "ccxt", mod)


LINEAR = {"BTC/USDT:USDT": {"linear": True, "inverse": False}}
INVERSE = {"BTC/USD:BTC": {"linear": False, "inverse": True}}
UNKNOWN_MARGIN = {"XYZ/USDT:USDT": {}}

EIGHT_H_MS = 8 * 3600 * 1000
T0 = 1704067200000  # 2024-01-01 00:00:00 UTC


def history_rows(n, jitter=(0, 2, -3)):
    return [
        {
            "timestamp": T0 + i * EIGHT_H_MS + jitter[i % len(jitter)],
            "fundingRate": "0.0001",
        }
        for i in range(n)
    ]


class TestFetchFundingHistory:
    def test_happy_path_rounds_and_infers(self, monkeypatch):
        install_fake_ccxt(monkeypatch, FakeExchange(LINEAR, history=history_rows(9)))
        df = fetch_funding_history("BTC/USDT:USDT")
        assert len(df) == 9
        # Millisecond jitter is rounded away to the second.
        assert (df.index == pd.date_range("2024-01-01", periods=9, freq="8h", tz="UTC")).all()
        assert (df["interval_hours"] == 8.0).all()
        assert df["rate"].iloc[0] == pytest.approx(0.0001)

    def test_inverse_contract_refused(self, monkeypatch):
        install_fake_ccxt(monkeypatch, FakeExchange(INVERSE, history=history_rows(9)))
        with pytest.raises(NotImplementedError, match="inverse"):
            fetch_funding_history("BTC/USD:BTC")

    def test_unverifiable_margining_warns(self, monkeypatch):
        install_fake_ccxt(monkeypatch, FakeExchange(UNKNOWN_MARGIN, history=history_rows(9)))
        with pytest.warns(UserWarning, match="could not verify"):
            df = fetch_funding_history("XYZ/USDT:USDT")
        assert len(df) == 9

    def test_empty_history_raises(self, monkeypatch):
        install_fake_ccxt(monkeypatch, FakeExchange(LINEAR, history=[]))
        with pytest.raises(ValueError, match="No funding history"):
            fetch_funding_history("BTC/USDT:USDT")

    def test_unknown_symbol_raises(self, monkeypatch):
        install_fake_ccxt(monkeypatch, FakeExchange(LINEAR, history=history_rows(9)))
        with pytest.raises(ValueError, match="Unknown symbol"):
            fetch_funding_history("DOGE/USDT:USDT")

    def test_unknown_exchange_raises(self, monkeypatch):
        install_fake_ccxt(monkeypatch, FakeExchange(LINEAR))
        with pytest.raises(ValueError, match="Unknown exchange"):
            fetch_funding_history("BTC/USDT:USDT", exchange="nonexchange")


class TestFetchCurrentFunding:
    def test_marked_predicted(self, monkeypatch):
        current = {"fundingRate": "0.00012", "fundingTimestamp": T0 + EIGHT_H_MS}
        install_fake_ccxt(monkeypatch, FakeExchange(LINEAR, current=current))
        out = fetch_current_funding("BTC/USDT:USDT")
        assert out["predicted"] is True
        assert out["rate"] == pytest.approx(0.00012)
        assert out["next_settlement"] == pd.Timestamp("2024-01-01 08:00", tz="UTC")

    def test_missing_next_settlement_is_none(self, monkeypatch):
        current = {"fundingRate": "0.0001", "fundingTimestamp": None}
        install_fake_ccxt(monkeypatch, FakeExchange(LINEAR, current=current))
        out = fetch_current_funding("BTC/USDT:USDT")
        assert out["next_settlement"] is None


# ---------------------------------------------------------------------------
# Live smoke tests: opt-in only, never in CI
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    os.environ.get("QUANTLITE_LIVE_DATA") != "1",
    reason="live venue calls; set QUANTLITE_LIVE_DATA=1 to run",
)
class TestLive:
    def test_binance_history_smoke(self):
        pytest.importorskip("ccxt")
        df = fetch_funding_history("BTC/USDT:USDT", limit=10)
        assert len(df) > 0
        assert np.isfinite(df["rate"]).all()
