"""Tests for quantlite.volatility.realised."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlite.volatility import (
    close_to_close,
    garman_klass,
    parkinson,
    realised_volatility,
    rogers_satchell,
    yang_zhang,
)

TRUE_SIGMA = 0.20  # annualised
N_BARS = 3000
# Fine intraday steps: a coarsely sampled path understates the true high
# and low, which biases every range estimator low. 2000 steps per bar
# keeps that discretisation bias inside the test tolerances.
STEPS_PER_BAR = 2000


def _simulate_ohlc(
    n: int = N_BARS,
    sigma: float = TRUE_SIGMA,
    drift: float = 0.0,
    overnight_sigma: float = 0.0,
    seed: int = 7,
) -> pd.DataFrame:
    """Simulate OHLC bars from a fine-grained GBM with known volatility."""
    rng = np.random.RandomState(seed)
    dt = 1.0 / (252 * STEPS_PER_BAR)
    opens = np.empty(n)
    highs = np.empty(n)
    lows = np.empty(n)
    closes = np.empty(n)
    log_price = 0.0
    for i in range(n):
        if overnight_sigma > 0 and i > 0:
            log_price += rng.normal(0.0, overnight_sigma / np.sqrt(252))
        opens[i] = np.exp(log_price)
        steps = rng.normal(
            (drift - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt), STEPS_PER_BAR,
        )
        path = log_price + np.cumsum(steps)
        highs[i] = np.exp(max(path.max(), log_price))
        lows[i] = np.exp(min(path.min(), log_price))
        closes[i] = np.exp(path[-1])
        log_price = path[-1]
    dates = pd.date_range("2015-01-02", periods=n, freq="B")
    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes}, index=dates,
    )


@pytest.fixture(scope="module")
def ohlc() -> pd.DataFrame:
    return _simulate_ohlc()


class TestRecoversTrueVolatility:
    """Every estimator should land near the simulated sigma."""

    def test_close_to_close(self, ohlc):
        est = close_to_close(ohlc["Close"])
        assert est == pytest.approx(TRUE_SIGMA, rel=0.10)

    def test_parkinson(self, ohlc):
        est = parkinson(ohlc["High"], ohlc["Low"])
        assert est == pytest.approx(TRUE_SIGMA, rel=0.10)

    def test_garman_klass(self, ohlc):
        est = garman_klass(ohlc["Open"], ohlc["High"], ohlc["Low"], ohlc["Close"])
        assert est == pytest.approx(TRUE_SIGMA, rel=0.10)

    def test_rogers_satchell(self, ohlc):
        est = rogers_satchell(ohlc["Open"], ohlc["High"], ohlc["Low"], ohlc["Close"])
        assert est == pytest.approx(TRUE_SIGMA, rel=0.10)

    def test_yang_zhang(self, ohlc):
        est = yang_zhang(ohlc["Open"], ohlc["High"], ohlc["Low"], ohlc["Close"])
        assert est == pytest.approx(TRUE_SIGMA, rel=0.10)


class TestEfficiency:
    """Range estimators should disperse less across samples than close-to-close.

    Efficiency is about sampling variability, so the comparison is the
    spread of estimates across independent simulations, which cancels any
    shared discretisation bias.
    """

    def test_parkinson_disperses_less_than_close_to_close(self):
        cc_estimates, pk_estimates = [], []
        for seed in range(12):
            bars = _simulate_ohlc(n=250, seed=seed)
            cc_estimates.append(close_to_close(bars["Close"]))
            pk_estimates.append(parkinson(bars["High"], bars["Low"]))
        assert np.std(pk_estimates) < np.std(cc_estimates)


class TestDriftRobustness:
    """Rogers-Satchell should not read drift as volatility."""

    def test_rogers_satchell_recovers_sigma_under_strong_drift(self):
        bars = _simulate_ohlc(n=1500, drift=1.0, seed=11)  # 100% annual drift
        rs = rogers_satchell(bars["Open"], bars["High"], bars["Low"], bars["Close"])
        assert rs == pytest.approx(TRUE_SIGMA, rel=0.10)


class TestOvernightGaps:
    def test_yang_zhang_sees_gaps_parkinson_does_not(self):
        gapped = _simulate_ohlc(overnight_sigma=0.15, seed=13)
        yz = yang_zhang(gapped["Open"], gapped["High"], gapped["Low"], gapped["Close"])
        pk = parkinson(gapped["High"], gapped["Low"])
        total = np.sqrt(TRUE_SIGMA**2 + 0.15**2)
        assert yz == pytest.approx(total, rel=0.12)
        assert pk < yz  # Parkinson is blind to the overnight component.


class TestValidation:
    def test_high_below_low_raises(self, ohlc):
        bad = ohlc.copy()
        bad.iloc[10, bad.columns.get_loc("High")] = bad.iloc[10]["Low"] * 0.5
        with pytest.raises(ValueError, match="1 bar"):
            realised_volatility(bad)

    def test_close_outside_range_raises(self, ohlc):
        bad = ohlc.copy()
        bad.iloc[5, bad.columns.get_loc("Close")] = bad.iloc[5]["High"] * 2.0
        with pytest.raises(ValueError, match="inconsistent"):
            realised_volatility(bad)

    def test_negative_price_raises(self, ohlc):
        bad = ohlc.copy()
        bad.iloc[3, bad.columns.get_loc("Low")] = -1.0
        with pytest.raises(ValueError, match="non-positive"):
            realised_volatility(bad)

    def test_nan_raises_by_default(self, ohlc):
        bad = ohlc.copy()
        bad.iloc[7, bad.columns.get_loc("Open")] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            realised_volatility(bad)

    def test_dropna_permits_nan_rows(self, ohlc):
        bad = ohlc.copy()
        bad.iloc[7, bad.columns.get_loc("Open")] = np.nan
        est = realised_volatility(bad, dropna=True)
        assert est == pytest.approx(TRUE_SIGMA, rel=0.10)

    def test_too_few_bars_raises(self):
        bars = _simulate_ohlc(n=2)
        with pytest.raises(ValueError, match="at least 3"):
            yang_zhang(bars["Open"], bars["High"], bars["Low"], bars["Close"])

    def test_mismatched_lengths_raise(self, ohlc):
        with pytest.raises(ValueError, match="equal length"):
            parkinson(ohlc["High"], ohlc["Low"][:-1])

    def test_bad_freq_raises(self, ohlc):
        with pytest.raises(ValueError, match="freq"):
            close_to_close(ohlc["Close"], freq=0)

    def test_unknown_method_raises(self, ohlc):
        with pytest.raises(ValueError, match="unknown method"):
            realised_volatility(ohlc, method="magic")

    def test_missing_column_raises(self, ohlc):
        with pytest.raises(ValueError, match="missing required column"):
            realised_volatility(ohlc[["High", "Low"]])

    def test_limit_locked_bars_are_fine(self):
        bars = _simulate_ohlc(n=100, seed=3)
        flat = bars.copy()
        # A limit-locked day: all four prices equal.
        price = flat.iloc[50]["Open"]
        flat.iloc[50] = [price, price, price, price]
        est = realised_volatility(flat)
        assert np.isfinite(est) and est > 0


class TestDataFrameFrontEnd:
    def test_case_insensitive_columns(self, ohlc):
        renamed = ohlc.rename(columns={"Open": "OPEN", "High": "high", "Low": "Low", "Close": "cLoSe"})
        assert realised_volatility(renamed) == pytest.approx(realised_volatility(ohlc))

    def test_full_sample_matches_direct_call(self, ohlc):
        via_frame = realised_volatility(ohlc, method="garman_klass")
        direct = garman_klass(ohlc["Open"], ohlc["High"], ohlc["Low"], ohlc["Close"])
        assert via_frame == pytest.approx(direct)

    def test_rolling_returns_aligned_series(self, ohlc):
        series = realised_volatility(ohlc, window=21)
        assert isinstance(series, pd.Series)
        assert len(series) == len(ohlc)
        assert series.index.equals(ohlc.index)
        assert series.iloc[:20].isna().all()
        assert series.iloc[20:].notna().all()
        assert (series.dropna() > 0).all()

    def test_rolling_window_too_small_raises(self, ohlc):
        with pytest.raises(ValueError, match="window"):
            realised_volatility(ohlc, window=2)

    def test_rolling_window_exceeds_sample_raises(self, ohlc):
        with pytest.raises(ValueError, match="exceeds"):
            realised_volatility(ohlc.head(10), window=11)


class TestLazyImport:
    def test_root_namespace_resolves_volatility(self):
        import quantlite

        assert quantlite.volatility.realised_volatility is realised_volatility
