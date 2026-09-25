"""Tests for quantlite.crypto.funding."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlite.crypto.funding import (
    annualise_rate,
    cumulative_hedge_cost,
    funding_differential,
    funding_leg_cost,
    hedge_carry,
)


def make_rates(values, interval_hours=8, start="2024-01-01", tz="UTC"):
    """Build a settled funding-rate series on a regular UTC grid."""
    idx = pd.date_range(start=start, periods=len(values), freq=f"{interval_hours}h", tz=tz)
    return pd.Series(list(values), index=idx, dtype=float)


# ---------------------------------------------------------------------------
# Sign convention: the four quadrants, hand-verified
# ---------------------------------------------------------------------------

class TestSignQuadrants:
    @pytest.mark.parametrize(
        ("side", "rate", "expected_per_settlement"),
        [
            ("long", 0.0001, 10.0),     # long pays positive funding
            ("long", -0.0001, -10.0),   # long receives negative funding
            ("short", 0.0001, -10.0),   # short receives positive funding
            ("short", -0.0001, 10.0),   # short pays negative funding
        ],
    )
    def test_quadrant(self, side, rate, expected_per_settlement):
        rates = make_rates([rate, rate])
        cost = funding_leg_cost(rates, 100_000.0, side)
        assert cost.iloc[0] == pytest.approx(expected_per_settlement, abs=1e-9)
        assert cost.iloc[1] == pytest.approx(expected_per_settlement, abs=1e-9)

    def test_worked_example_90_dollars(self):
        """The docstring example, held to the arithmetic.

        0.01% per 8h settlement on a $100k long, held 3 days. Three
        settlements per day, nine in total, $10 each: $90, not the $30
        that treating the 8h rate as daily would suggest. Tolerance is
        1e-6, not equality: 0.0001 * 100000 is 10.000000000000002 in
        binary floating point, and a test that pretended otherwise
        would be lying about how computers multiply.
        """
        rates = make_rates([0.0001] * 9, interval_hours=8)
        cost = funding_leg_cost(rates, 100_000.0, "long")
        assert len(cost) == 9
        assert float(cost.sum()) == pytest.approx(90.0, abs=1e-6)


# ---------------------------------------------------------------------------
# annualise_rate
# ---------------------------------------------------------------------------

class TestAnnualiseRate:
    def test_8h_scaling(self):
        # 0.01% per 8h, three settlements a day, 1095 a year: 10.95%.
        assert annualise_rate(0.0001, 8) == pytest.approx(0.1095, abs=1e-12)

    def test_hourly_scaling(self):
        assert annualise_rate(0.00001, 1) == pytest.approx(0.0876, abs=1e-12)

    def test_equivalent_costs_annualise_equally(self):
        # The same yearly cost quoted per-8h and per-1h must agree.
        assert annualise_rate(0.0008, 8) == pytest.approx(annualise_rate(0.0001, 1), abs=1e-12)

    @pytest.mark.parametrize("bad", [0, -8, float("nan"), float("inf")])
    def test_bad_interval_raises(self, bad):
        with pytest.raises(ValueError, match="interval_hours"):
            annualise_rate(0.0001, bad)


# ---------------------------------------------------------------------------
# Input validation: raise, never paper over
# ---------------------------------------------------------------------------

class TestValidation:
    def test_nan_raises_with_position(self):
        rates = make_rates([0.0001, np.nan, 0.0001])
        with pytest.raises(ValueError, match="NaN"):
            funding_leg_cost(rates, 100_000.0, "long")

    def test_dropna_is_explicit_opt_in(self):
        rates = make_rates([0.0001, np.nan, 0.0001])
        cost = funding_leg_cost(rates, 100_000.0, "long", dropna=True)
        assert len(cost) == 2

    def test_single_observation_raises(self):
        rates = make_rates([0.0001])
        with pytest.raises(ValueError, match="at least 2"):
            funding_leg_cost(rates, 100_000.0, "long")

    def test_empty_raises(self):
        rates = pd.Series([], index=pd.DatetimeIndex([], tz="UTC"), dtype=float)
        with pytest.raises(ValueError):
            funding_leg_cost(rates, 100_000.0, "long")

    @pytest.mark.parametrize("bad", [0.0, -100_000.0, float("nan")])
    def test_nonpositive_notional_raises(self, bad):
        rates = make_rates([0.0001, 0.0001])
        with pytest.raises(ValueError, match="notional"):
            funding_leg_cost(rates, bad, "long")

    def test_bad_side_raises(self):
        rates = make_rates([0.0001, 0.0001])
        with pytest.raises(ValueError, match="side"):
            funding_leg_cost(rates, 100_000.0, "both")

    def test_unsorted_timestamps_raise(self):
        rates = make_rates([0.0001, 0.0002, 0.0003])
        shuffled = rates.iloc[[2, 0, 1]]
        with pytest.raises(ValueError, match="sorted"):
            funding_leg_cost(shuffled, 100_000.0, "long")

    def test_duplicate_timestamps_raise(self):
        rates = make_rates([0.0001, 0.0002])
        doubled = pd.concat([rates, rates.iloc[[0]]]).sort_index()
        with pytest.raises(ValueError, match="duplicate"):
            funding_leg_cost(doubled, 100_000.0, "long")

    def test_inf_raises(self):
        rates = make_rates([0.0001, np.inf])
        with pytest.raises(ValueError, match="non-finite"):
            funding_leg_cost(rates, 100_000.0, "long")

    def test_tz_naive_warns_and_assumes_utc(self):
        naive = make_rates([0.0001, 0.0001], tz=None)
        aware = make_rates([0.0001, 0.0001], tz="UTC")
        with pytest.warns(UserWarning, match="assuming UTC"):
            cost_naive = funding_leg_cost(naive, 100_000.0, "long")
        cost_aware = funding_leg_cost(aware, 100_000.0, "long")
        assert (cost_naive.values == cost_aware.values).all()
        assert (cost_naive.index == cost_aware.index).all()

    def test_percent_confusion_raises(self):
        # 0.01% pasted from a venue UI as "0.01" is a 100x error. A
        # median absolute rate of 1% per settlement does not exist in
        # settled funding; refuse it and say why.
        rates = make_rates([0.01, 0.012, 0.009, 0.011])
        with pytest.raises(ValueError, match="percent"):
            funding_leg_cost(rates, 100_000.0, "long")

    def test_extreme_single_print_warns_but_passes(self):
        # One monster print among normal ones is data, not an error:
        # pass it through with a warning, never silently.
        rates = make_rates([0.0001, 0.0001, 0.04, 0.0001, 0.0001])
        with pytest.warns(UserWarning, match="clamp"):
            cost = funding_leg_cost(rates, 100_000.0, "long")
        assert cost.iloc[2] == pytest.approx(4000.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Interval inference: tolerant of real gaps, intolerant of chaos
# ---------------------------------------------------------------------------

class TestIntervalHandling:
    def test_gaps_tolerated_within_modal_share(self):
        # Real histories have missing settlements (downtime). Dropping a
        # few interior points must not break inference.
        idx = pd.date_range("2024-01-01", periods=100, freq="8h", tz="UTC")
        keep = np.ones(100, dtype=bool)
        keep[[10, 40, 70]] = False
        rates = pd.Series(0.0001, index=idx[keep])
        other = pd.Series(0.0001, index=idx[keep])
        gap = funding_differential(rates, other)
        assert (np.abs(gap.values) < 1e-15).all()

    def test_irregular_spacing_raises(self):
        rng = np.random.RandomState(7)
        stamps = pd.to_datetime("2024-01-01", utc=True) + pd.to_timedelta(
            np.cumsum(rng.uniform(1, 20, 30)), unit="h"
        )
        rates = pd.Series(0.0001, index=stamps)
        with pytest.raises(ValueError, match="irregular"):
            funding_differential(rates, rates.copy())

    def test_millisecond_jitter_tolerated(self):
        # Venue APIs stamp settlements a few milliseconds off the grid
        # (observed on Binance). Inference quantises spacings to the
        # minute, so jitter must not break it.
        base = pd.date_range("2024-01-01", periods=30, freq="8h", tz="UTC")
        jitter = pd.to_timedelta(np.tile([0, 2, -3], 10), unit="ms")
        rates = pd.Series(0.0001, index=base + jitter)
        gap = funding_differential(rates, rates.copy())
        assert (np.abs(gap.values) < 1e-15).all()

    def test_explicit_interval_overrides_inference(self):
        rng = np.random.RandomState(7)
        stamps = pd.to_datetime("2024-01-01", utc=True) + pd.to_timedelta(
            np.cumsum(rng.uniform(1, 20, 30)), unit="h"
        )
        rates = pd.Series(0.0001, index=stamps)
        gap = funding_differential(rates, rates.copy(), 8.0, 8.0)
        assert (np.abs(gap.values) < 1e-15).all()


# ---------------------------------------------------------------------------
# funding_differential
# ---------------------------------------------------------------------------

class TestFundingDifferential:
    def test_same_annualised_cost_zero_gap_across_cadences(self):
        # 0.08% per 8h and 0.01% per 1h are the same per-hour cost; the
        # normalised gap at shared settlement times must be zero.
        eight = make_rates([0.0008] * 10, interval_hours=8)
        hourly = make_rates([0.0001] * 73, interval_hours=1)
        with pytest.warns(UserWarning, match="cadences differ"):
            gap = funding_differential(eight, hourly)
        assert len(gap) == 10
        assert (np.abs(gap.values) < 1e-18).all()

    def test_known_gap(self):
        a = make_rates([0.0002] * 6)
        b = make_rates([0.0001] * 6)
        gap = funding_differential(a, b)
        assert gap.iloc[0] == pytest.approx(0.0001 / 8, abs=1e-15)

    def test_insufficient_overlap_raises(self):
        a = make_rates([0.0001] * 30, start="2024-01-01")
        b = make_rates([0.0001] * 30, start="2024-01-09")  # 8h * 30 spans 10 days
        with pytest.raises(ValueError, match="overlap|coverage"):
            funding_differential(a, b)


# ---------------------------------------------------------------------------
# hedge_carry
# ---------------------------------------------------------------------------

class TestHedgeCarry:
    def test_equals_sum_of_legs_property(self):
        # The invariant from the spec: hedge_carry is nothing more than
        # funding_leg_cost of each leg over the shared window, summed.
        rng = np.random.RandomState(42)
        house = make_rates(rng.normal(1e-4, 5e-5, 90))
        hedge = make_rates(rng.normal(0.5e-4, 5e-5, 90))
        result = hedge_carry(house, hedge, 250_000.0, "short")
        leg_house = funding_leg_cost(house, 250_000.0, "short")
        leg_hedge = funding_leg_cost(hedge, 250_000.0, "long")
        expected = -(float(leg_house.sum()) + float(leg_hedge.sum()))
        assert result.net_carry == pytest.approx(expected, abs=1e-9)
        assert result.house_total == pytest.approx(float(leg_house.sum()), abs=1e-9)
        assert result.hedge_total == pytest.approx(float(leg_hedge.sum()), abs=1e-9)

    def test_flipping_house_side_flips_carry(self):
        rng = np.random.RandomState(1)
        house = make_rates(rng.normal(1e-4, 3e-5, 60))
        hedge = make_rates(rng.normal(1e-4, 3e-5, 60))
        a = hedge_carry(house, hedge, 100_000.0, "short")
        b = hedge_carry(house, hedge, 100_000.0, "long")
        assert a.net_carry == pytest.approx(-b.net_carry, abs=1e-9)

    def test_internalised_book_example(self):
        # Users net long, house short its own book, positive house
        # funding, zero hedge funding: the house receives on its venue
        # and pays nothing on the hedge. Carry is positive.
        house = make_rates([0.0001] * 9)
        hedge = make_rates([0.0] * 9)
        result = hedge_carry(house, hedge, 100_000.0, "short")
        assert result.net_carry == pytest.approx(90.0, abs=1e-6)
        assert result.annualised_net_carry > 0

    def test_divergence_bleeds(self):
        # Hedge venue funding above house venue funding, house short
        # both books' rates positive: house receives less than the
        # hedge pays. The pair bleeds.
        house = make_rates([0.0001] * 9)
        hedge = make_rates([0.0003] * 9)
        result = hedge_carry(house, hedge, 100_000.0, "short")
        assert result.net_carry == pytest.approx(90.0 - 270.0, abs=1e-6)
        assert result.net_carry < 0

    def test_mixed_cadence_legs(self):
        # House settles hourly, hedge settles every 8h, both covering
        # the same 64 accrual hours (a settlement at t pays for the
        # interval ending at t, so the hourly leg's first stamp is
        # 01:00 and the 8h leg's is 08:00). No alignment is needed for
        # P/L; each leg accrues on its own schedule.
        house = make_rates([1e-5] * 64, interval_hours=1, start="2024-01-01 01:00")
        hedge = make_rates([8e-5] * 8, interval_hours=8, start="2024-01-01 08:00")
        result = hedge_carry(house, hedge, 100_000.0, "short")
        # House short receives 64 x $1 = $64; hedge long pays 8 x $8 = $64.
        assert result.net_carry == pytest.approx(0.0, abs=1e-6)
        assert result.span_days == pytest.approx(64 / 24, abs=1e-9)

    def test_no_overlap_raises(self):
        house = make_rates([0.0001] * 9, start="2024-01-01")
        hedge = make_rates([0.0001] * 9, start="2024-06-01")
        with pytest.raises(ValueError, match="overlap"):
            hedge_carry(house, hedge, 100_000.0, "short")

    def test_daily_dispersion_reported(self):
        rng = np.random.RandomState(3)
        house = make_rates(rng.normal(1e-4, 5e-5, 90))
        hedge = make_rates(rng.normal(1e-4, 5e-5, 90))
        result = hedge_carry(house, hedge, 100_000.0, "short")
        assert np.isfinite(result.daily_std)
        assert result.worst_day <= result.best_day
        # Accrual span: 90 settlements at 8h cover 90 x 8 hours, not 89 x 8.
        assert result.span_days == pytest.approx(90 * 8 / 24, abs=1e-9)

    def test_result_is_frozen(self):
        house = make_rates([0.0001] * 9)
        hedge = make_rates([0.0001] * 9)
        result = hedge_carry(house, hedge, 100_000.0, "short")
        with pytest.raises(AttributeError):
            result.net_carry = 0.0


# ---------------------------------------------------------------------------
# cumulative_hedge_cost
# ---------------------------------------------------------------------------

class TestCumulativeHedgeCost:
    def test_fees_charged_on_entry_and_exit(self):
        rates = make_rates([0.0] * 9)
        result = cumulative_hedge_cost(rates, 100_000.0, "long", taker_fee_bps=5.0)
        # 5 bps each way on $100k is $50 in and $50 out.
        assert result.fees_total == pytest.approx(100.0, abs=1e-9)
        assert result.funding_total == pytest.approx(0.0, abs=1e-12)
        assert result.all_in_total == pytest.approx(100.0, abs=1e-9)

    def test_all_in_is_funding_plus_fees_plus_slippage(self):
        rates = make_rates([0.0001] * 9)
        result = cumulative_hedge_cost(
            rates, 100_000.0, "long", taker_fee_bps=5.0, slippage_cost=25.0
        )
        assert result.all_in_total == pytest.approx(90.0 + 100.0 + 25.0, abs=1e-6)

    def test_annualised_bps_agrees_with_annualise_rate(self):
        # $90 of funding on $100k over 3 accrual days (nine 8h
        # settlements) annualises to exactly the annualised rate:
        # 10.95% per year, 1095 bps. If these two paths disagreed,
        # one of them would be lying.
        rates = make_rates([0.0001] * 9)
        result = cumulative_hedge_cost(rates, 100_000.0, "long")
        assert result.span_days == pytest.approx(3.0, abs=1e-12)
        assert result.all_in_annualised_bps == pytest.approx(
            annualise_rate(0.0001, 8) * 1e4, rel=1e-9
        )

    def test_negative_fee_raises(self):
        rates = make_rates([0.0001] * 9)
        with pytest.raises(ValueError, match="taker_fee_bps"):
            cumulative_hedge_cost(rates, 100_000.0, "long", taker_fee_bps=-1.0)

    def test_negative_slippage_raises(self):
        rates = make_rates([0.0001] * 9)
        with pytest.raises(ValueError, match="slippage"):
            cumulative_hedge_cost(rates, 100_000.0, "long", slippage_cost=-5.0)
