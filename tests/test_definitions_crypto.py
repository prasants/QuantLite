"""Definition checks for QuantLite's crypto-native risk and funding analytics.

Every expected value comes from a hand computation written out in the test,
a closed form, or numpy/scipy directly. No network is used: the exchange
fetchers are exercised with a hand-made stub that returns CCXT-shaped rows.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from quantlite.crypto import exchange as ex_mod
from quantlite.crypto import funding as fu
from quantlite.crypto import onchain as oc
from quantlite.crypto import stablecoin as sc
from quantlite.data import funding as dfu

N = 100_000.0  # notional used throughout the funding tests


def stamps(start, n, hours):
    """UTC stamps: n settlements, `hours` apart, the first at `start`."""
    return pd.date_range(start, periods=n, freq=f"{hours}h", tz="UTC")


def ser(values, start, hours):
    return pd.Series(values, index=stamps(start, len(values), hours), dtype=float)


# ---------------------------------------------------------------------------
# quantlite.crypto.funding
# ---------------------------------------------------------------------------


@pytest.mark.checks("quantlite.crypto.funding.annualise_rate")
def test_annualise_rate_simple_scaling_by_interval():
    """Annualised = per-settlement rate x (8760 / interval hours), simple not compounded.

    Definition as stated in the function's docstring (funding does not compound into the
    position). 0.01% per 8h is 3 x 365 x 0.0001 = 0.1095; per 1h it is 24 x 365 x 0.0001;
    per 4h it is 6 x 365 x 0.0001. The daily rate is rate x 24 / interval.
    """
    r = 1e-4
    assert fu.annualise_rate(r, 8) == pytest.approx(3 * 365 * r, rel=1e-12)
    assert fu.annualise_rate(r, 1) == pytest.approx(24 * 365 * r, rel=1e-12)
    assert fu.annualise_rate(r, 4) == pytest.approx(6 * 365 * r, rel=1e-12)
    # 8h -> daily is x3, daily -> annual is x365
    daily = r * 24 / 8
    assert fu.annualise_rate(r, 8) == pytest.approx(daily * 365, rel=1e-12)
    # simple, not compounded: (1 + r)^1095 - 1 is about 0.1157, not 0.1095
    compounded = (1 + r) ** (3 * 365) - 1
    assert abs(fu.annualise_rate(r, 8) - compounded) > 5e-3
    # a negative rate keeps its sign (shorts pay when it is negative)
    assert fu.annualise_rate(-r, 8) == pytest.approx(-0.1095, rel=1e-12)
    for bad in (0, -8, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            fu.annualise_rate(r, bad)


@pytest.mark.checks("quantlite.crypto.funding.funding_leg_cost")
def test_funding_leg_cost_worked_example_and_sign_convention():
    """Positive rate: longs pay shorts. Cashflow per settlement = rate x notional (you pay > 0).

    Definition as stated in the module docstring: $100,000 long at 0.01% per 8h for three
    days is nine settlements of $10, $90 in total. The short receives the same $90.
    """
    rates = ser([1e-4] * 9, "2024-01-01 08:00", 8)
    long_leg = fu.funding_leg_cost(rates, N, "long")
    short_leg = fu.funding_leg_cost(rates, N, "short")
    assert len(long_leg) == 9
    assert np.allclose(long_leg.to_numpy(), 10.0)
    assert long_leg.sum() == pytest.approx(90.0)
    assert short_leg.sum() == pytest.approx(-90.0)
    # negative rate flips who pays: the long receives
    neg = ser([-2e-4, 1e-4, -3e-4], "2024-01-01 08:00", 8)
    out = fu.funding_leg_cost(neg, N, "long").to_numpy()
    assert np.allclose(out, [-20.0, 10.0, -30.0])
    assert np.allclose(fu.funding_leg_cost(neg, N, "short").to_numpy(), [20.0, -10.0, 30.0])


@pytest.mark.checks("quantlite.crypto.funding.funding_leg_cost")
def test_funding_leg_cost_rejects_bad_input():
    """Edge cases stated in the docstring: bad side, non-positive notional, NaN, percent units."""
    good = ser([1e-4, 2e-4, 1e-4], "2024-01-01 08:00", 8)
    with pytest.raises(ValueError):
        fu.funding_leg_cost(good, N, "flat")
    for bad_notional in (-N, 0.0, float("nan")):
        with pytest.raises(ValueError):
            fu.funding_leg_cost(good, bad_notional, "long")
    with_nan = good.copy()
    with_nan.iloc[1] = np.nan
    with pytest.raises(ValueError):
        fu.funding_leg_cost(with_nan, N, "long")
    dropped = fu.funding_leg_cost(with_nan, N, "long", dropna=True)
    assert np.allclose(dropped.to_numpy(), [10.0, 10.0])
    percentages = ser([0.01, 0.01, 0.01], "2024-01-01 08:00", 8)  # 0.01 meant as 0.01%
    with pytest.raises(ValueError):
        fu.funding_leg_cost(percentages, N, "long")
    with pytest.raises(ValueError):
        fu.funding_leg_cost(good.iloc[:1], N, "long")
    naive = good.copy()
    naive.index = naive.index.tz_localize(None)
    with pytest.warns(UserWarning):
        out = fu.funding_leg_cost(naive, N, "long")
    assert str(out.index.tz) == "UTC"


@pytest.mark.checks("quantlite.crypto.funding.funding_differential")
def test_funding_differential_per_hour_gap_same_cadence():
    """Gap = rate_a / interval_a - rate_b / interval_b per shared stamp, in per-hour units.

    Definition as stated in the function's docstring. Hand values: (a - b) / 8.
    """
    a = ser([1e-4, 2e-4, -1e-4, 3e-4], "2024-01-01 00:00", 8)
    b = ser([0.5e-4, 0.5e-4, 0.5e-4, 0.5e-4], "2024-01-01 00:00", 8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gap = fu.funding_differential(a, b)
    assert np.allclose(gap.to_numpy(), np.array([0.5e-4, 1.5e-4, -1.5e-4, 2.5e-4]) / 8.0)
    # annualised gap: multiply by 8760
    assert gap.iloc[0] * 8760 == pytest.approx(0.5e-4 * 3 * 365, rel=1e-12)
    # an explicit interval is honoured, not ignored
    with pytest.warns(UserWarning, match="cadences differ"):
        gap4 = fu.funding_differential(a, b, interval_hours_a=4, interval_hours_b=8)
    assert np.allclose(gap4.to_numpy(), a.to_numpy() / 4 - b.to_numpy() / 8)


@pytest.mark.checks("quantlite.crypto.funding.funding_differential")
def test_funding_differential_mixed_cadence_and_refusals():
    """An 8h venue against a 1h venue is compared on shared stamps, per hour, with a warning.

    Hand value at each shared stamp: a / 8 - 1e-5 / 1. Too little overlap, or an irregular
    index with no interval given, must raise (docstring).
    """
    a = ser([1e-4, 2e-4, -1e-4, 3e-4], "2024-01-01 00:00", 8)  # 00, 08, 16, 24
    b = ser([1e-5] * 25, "2024-01-01 00:00", 1)  # hourly 00..24
    with pytest.warns(UserWarning, match="cadences differ"):
        gap = fu.funding_differential(a, b)
    assert len(gap) == 4
    assert np.allclose(gap.to_numpy(), a.to_numpy() / 8 - 1e-5)
    # overlap below half of the shorter series
    c = ser([1e-4] * 6, "2024-02-01 00:00", 8)
    with pytest.raises(ValueError):
        fu.funding_differential(a, c)
    # irregular spacing with no interval given
    irregular = pd.Series(
        [1e-4] * 6,
        index=pd.to_datetime(
            ["2024-01-01 00:00", "2024-01-01 03:00", "2024-01-01 12:00",
             "2024-01-01 13:00", "2024-01-02 05:00", "2024-01-02 06:00"], utc=True),
    )
    with pytest.raises(ValueError):
        fu.funding_differential(irregular, irregular)


def _carry_inputs():
    house = ser([1e-4, 2e-4, 3e-4, 1e-4, 2e-4, 3e-4, 1e-4, 2e-4, 3e-4], "2024-01-01 08:00", 8)
    hedge = ser([0.5e-4, 1e-4, 0.5e-4, 1e-4, 0.5e-4, 1e-4, 0.5e-4, 1e-4, 0.5e-4],
                "2024-01-01 08:00", 8)
    return house, hedge


@pytest.mark.checks("quantlite.crypto.funding.hedge_carry")
def test_hedge_carry_aligned_hand_sum_and_signs():
    """Net carry = -(house leg cost + hedge leg cost); the hedge is the opposite side.

    Definition as stated in the docstring and class docstring. House long pays
    N x sum(house rates) = 180; hedge short receives N x sum(hedge rates) = 65; net = -115.
    House short earns +115. Annualised = net x 365 / span days (3 days).
    """
    house, hedge = _carry_inputs()
    res = fu.hedge_carry(house, hedge, N, "long")
    assert res.house_total == pytest.approx(180.0)
    assert res.hedge_total == pytest.approx(-65.0)
    assert res.net_carry == pytest.approx(-115.0)
    assert res.span_days == pytest.approx(3.0)
    assert res.annualised_net_carry == pytest.approx(-115.0 * 365 / 3)
    # per-day figures by hand, grouping each settlement by its UTC calendar date
    per_day: dict = {}
    for ts, h, g in zip(house.index, house.to_numpy(), hedge.to_numpy()):
        per_day[ts.date()] = per_day.get(ts.date(), 0.0) + (-(h * N) - (-(g * N)))
    expected_days = np.array([per_day[d] for d in sorted(per_day)])
    assert np.allclose(res.daily_net.to_numpy(), expected_days)
    assert res.worst_day == pytest.approx(expected_days.min())
    assert res.best_day == pytest.approx(expected_days.max())
    assert res.daily_std == pytest.approx(np.std(expected_days, ddof=1))
    flipped = fu.hedge_carry(house, hedge, N, "short")
    assert flipped.net_carry == pytest.approx(115.0)
    with pytest.raises(ValueError):
        fu.hedge_carry(house, hedge, N, "sideways")


@pytest.mark.checks("quantlite.crypto.funding.hedge_carry")
def test_hedge_carry_mixed_cadence_accrual_window():
    """Each settlement pays for the interval ending at its stamp; legs are summed over the overlap.

    Definition as stated in the docstring. House 8h [1,2,3]e-4 at 08:00, 16:00, 00:00; hedge
    hourly 1e-5 for the 24 hours to 00:00. House long pays 60, hedge short receives 24, net -36.
    """
    house = ser([1e-4, 2e-4, 3e-4], "2024-01-01 08:00", 8)
    hedge = ser([1e-5] * 24, "2024-01-01 01:00", 1)
    res = fu.hedge_carry(house, hedge, N, "long")
    assert res.house_total == pytest.approx(60.0)
    assert res.hedge_total == pytest.approx(-24.0)
    assert res.net_carry == pytest.approx(-36.0)
    assert res.span_days == pytest.approx(1.0)
    assert res.annualised_net_carry == pytest.approx(-36.0 * 365)


@pytest.mark.checks("quantlite.crypto.funding.hedge_carry")
def test_hedge_carry_partial_overlap_keeps_only_full_intervals():
    """Docstring: keep settlements whose full accrual interval lies inside the overlap window.

    Hedge hourly 13:00..00:00 starts the window at 12:00; of the house stamps only the 00:00
    one (accrual 16:00 to 00:00) is wholly inside. House pays 30, hedge short receives 12.
    Window of 0.5 day. A series with no overlap raises.
    """
    house = ser([1e-4, 2e-4, 3e-4], "2024-01-01 08:00", 8)
    hedge = ser([1e-5] * 12, "2024-01-01 13:00", 1)
    res = fu.hedge_carry(house, hedge, N, "long")
    assert len(res.house_leg) == 1
    assert res.house_total == pytest.approx(30.0)
    assert res.hedge_total == pytest.approx(-12.0)
    assert res.net_carry == pytest.approx(-18.0)
    assert res.span_days == pytest.approx(0.5)
    later = ser([1e-5] * 12, "2024-03-01 13:00", 1)
    with pytest.raises(ValueError):
        fu.hedge_carry(house, later, N, "long")


@pytest.mark.checks("quantlite.crypto.funding.hedge_carry")
def test_hedge_carry_daily_series_sums_to_net_carry():
    """The daily net series is a partition of the same cashflows, so it sums to net_carry.

    Hand values: house 8h 1e-4 long from 08:00 on the first day, hedge hourly 2e-4 short.
    """
    house = ser([1e-4] * 9, "2024-01-01 00:00", 8)
    hedge = ser([2e-4] * 28, "2024-01-01 21:00", 1)
    res = fu.hedge_carry(house, hedge, N, "long")
    assert res.daily_net.sum() == pytest.approx(res.net_carry)


@pytest.mark.checks("quantlite.crypto.funding.HedgeCarryResult.summary")
def test_hedge_carry_summary_reports_the_stored_numbers():
    """summary() states totals, net, annualised net, std, worst and best day as stored.

    Docstring: positive net carry earned, negative bled; amounts shown with two decimals.
    """
    house, hedge = _carry_inputs()
    res = fu.hedge_carry(house, hedge, N, "long")
    text = res.summary()
    assert "bled 115.00 net" in text
    assert "house leg paid 180.00" in text
    assert "hedge leg paid -65.00" in text
    assert "Over 3.0 days" in text
    assert f"{res.annualised_net_carry:,.2f} annualised" in text
    assert f"{res.worst_day:,.2f}" in text and f"{res.best_day:,.2f}" in text
    earned = fu.hedge_carry(house, hedge, N, "short").summary()
    assert "earned 115.00 net" in earned


@pytest.mark.checks("quantlite.crypto.funding.cumulative_hedge_cost")
def test_cumulative_hedge_cost_hand_computation_with_fees_and_slippage():
    """All-in = funding + 2 x taker fee x notional + slippage; annualised over n x h hours.

    Definition as stated in the docstring. Nine 8h settlements at 1e-4, long: funding 90;
    fees 2 x 5bp x 100,000 = 100; slippage 25; all-in 215 over 3 days:
    215 / 100,000 x 1e4 x 365 / 3 = 2615.8333 bp a year.
    """
    rates = ser([1e-4] * 9, "2024-01-01 08:00", 8)
    res = fu.cumulative_hedge_cost(rates, N, "long", taker_fee_bps=5.0, slippage_cost=25.0)
    assert res.funding_total == pytest.approx(90.0)
    assert res.fees_total == pytest.approx(100.0)
    assert res.slippage_cost == pytest.approx(25.0)
    assert res.all_in_total == pytest.approx(215.0)
    assert res.span_days == pytest.approx(3.0)
    assert res.all_in_annualised_bps == pytest.approx(215.0 / N * 1e4 * 365 / 3)
    short = fu.cumulative_hedge_cost(rates, N, "short")
    assert short.funding_total == pytest.approx(-90.0)
    assert short.all_in_total == pytest.approx(-90.0)


@pytest.mark.checks("quantlite.crypto.funding.cumulative_hedge_cost",
                    "quantlite.crypto.funding.annualise_rate")
def test_cumulative_hedge_cost_agrees_with_annualise_rate_for_constant_rate():
    """With a constant rate and no fees the annualised cost in bp equals annualise_rate x 1e4.

    Docstring invariant: n settlements at h hours cover n x h hours. Checked at 8h, 4h and 1h,
    where the closed form is rate x 8760 / h x 1e4 bp (1095, 2190 and 8760 bp at 1e-4).
    """
    for hours, bp in ((8, 1095.0), (4, 2190.0), (1, 8760.0)):
        rates = ser([1e-4] * 72, "2024-01-01 00:00", hours)
        res = fu.cumulative_hedge_cost(rates, N, "long", interval_hours=hours)
        assert res.all_in_annualised_bps == pytest.approx(bp, rel=1e-9)
        assert res.span_days == pytest.approx(72 * hours / 24.0)
        assert fu.annualise_rate(1e-4, hours) * 1e4 == pytest.approx(bp, rel=1e-12)


@pytest.mark.checks("quantlite.crypto.funding.cumulative_hedge_cost")
def test_cumulative_hedge_cost_rejects_negative_costs():
    """Fees and slippage are one-off non-negative costs (docstring); anything else raises."""
    rates = ser([1e-4] * 4, "2024-01-01 08:00", 8)
    with pytest.raises(ValueError):
        fu.cumulative_hedge_cost(rates, N, "long", taker_fee_bps=-1.0)
    with pytest.raises(ValueError):
        fu.cumulative_hedge_cost(rates, N, "long", slippage_cost=-1.0)
    with pytest.raises(ValueError):
        fu.cumulative_hedge_cost(rates, N, "long", interval_hours=-8.0)


@pytest.mark.checks("quantlite.crypto.funding.HedgeCostResult.summary")
def test_hedge_cost_summary_reports_the_stored_numbers():
    """summary() states all-in, funding, fees, slippage, days and bp per year as stored."""
    rates = ser([1e-4] * 9, "2024-01-01 08:00", 8)
    res = fu.cumulative_hedge_cost(rates, N, "long", taker_fee_bps=5.0, slippage_cost=25.0)
    text = res.summary()
    assert "3.0 days cost 215.00 all in" in text
    assert "90.00 of funding" in text
    assert "100.00 of round-trip fees" in text
    assert "25.00 of slippage" in text
    assert f"{res.all_in_annualised_bps:,.0f} basis points" in text


# ---------------------------------------------------------------------------
# quantlite.crypto.exchange
# ---------------------------------------------------------------------------


@pytest.mark.checks("quantlite.crypto.exchange.concentration_score")
def test_concentration_score_herfindahl_hand_values():
    """HHI = sum of squared shares; normalised = (HHI - 1/n) / (1 - 1/n) (Herfindahl, Hirschman).

    Equal split over four venues: HHI 0.25, normalised 0. One venue: HHI 1. {80,10,10}:
    HHI 0.66, normalised (0.66 - 1/3) / (2/3) = 0.49. {99,1}: HHI 0.9802, normalised 0.9604.
    """
    eq = ex_mod.concentration_score({"a": 25.0, "b": 25.0, "c": 25.0, "d": 25.0})
    assert eq["hhi"] == pytest.approx(0.25)
    assert eq["normalised_hhi"] == pytest.approx(0.0, abs=1e-12)
    assert eq["risk_rating"] == "low"
    assert eq["n_exchanges"] == 4
    one = ex_mod.concentration_score({"a": 10.0})
    assert one["hhi"] == pytest.approx(1.0)
    assert one["normalised_hhi"] == pytest.approx(1.0)
    three = ex_mod.concentration_score({"a": 80.0, "b": 10.0, "c": 10.0})
    assert three["hhi"] == pytest.approx(0.66)
    assert three["normalised_hhi"] == pytest.approx((0.66 - 1 / 3) / (2 / 3))
    assert three["dominant_exchange"] == "a"
    assert three["shares"] == pytest.approx({"a": 0.8, "b": 0.1, "c": 0.1})
    two = ex_mod.concentration_score({"a": 99.0, "b": 1.0})
    assert two["hhi"] == pytest.approx(0.9802)
    assert two["normalised_hhi"] == pytest.approx((0.9802 - 0.5) / 0.5)
    assert two["risk_rating"] == "critical"
    nothing = ex_mod.concentration_score({"a": 0.0, "b": 0.0})
    assert nothing["hhi"] == 1.0 and nothing["risk_rating"] == "critical"
    assert nothing["dominant_exchange"] is None and nothing["n_exchanges"] == 0


@pytest.mark.checks("quantlite.crypto.exchange.concentration_score")
def test_concentration_score_ignores_zero_balances():
    """n_exchanges counts only non-zero balances (docstring); normalised HHI uses that n."""
    res = ex_mod.concentration_score({"a": 50.0, "b": 50.0, "c": 0.0})
    assert res["n_exchanges"] == 2
    assert res["normalised_hhi"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("hot,score,rating", [
    (1, 0.05, "low"), (2, 0.05, "low"), (4, 0.15, "low"), (5, 0.15, "low"),
    (8, 0.30, "medium"), (10, 0.30, "medium"), (15, 0.50, "high"),
    (30, 0.75, "critical"), (60, 0.95, "critical"),
])
@pytest.mark.checks("quantlite.crypto.exchange.wallet_risk_assessment")
def test_wallet_risk_assessment_bands_and_values(hot, score, rating):
    """No outside definition: a step score by hot-wallet share (code comment), higher = riskier.

    Hand values: hot_value = total x hot / 100, cold_value = total x cold / 100.
    """
    res = ex_mod.wallet_risk_assessment(hot, 100 - hot, 1_000_000.0)
    assert res["risk_score"] == pytest.approx(score)
    assert res["risk_rating"] == rating
    assert res["hot_value"] == pytest.approx(1_000_000.0 * hot / 100)
    assert res["cold_value"] == pytest.approx(1_000_000.0 * (100 - hot) / 100)


@pytest.mark.checks("quantlite.crypto.exchange.wallet_risk_assessment")
def test_wallet_risk_assessment_size_scaling_edges_and_ignored_cold():
    """Docstring: larger holdings are riskier (x1.05 above 1e8, x1.15 above 1e9), capped at 1.

    Edge cases: cold_pct does not enter the score (an argument that only feeds a value and a
    recommendation), and hot + cold that do not sum to 100 are accepted without complaint.
    """
    assert ex_mod.wallet_risk_assessment(8, 92, 2e8)["risk_score"] == pytest.approx(0.30 * 1.05)
    assert ex_mod.wallet_risk_assessment(8, 92, 2e9)["risk_score"] == pytest.approx(0.30 * 1.15)
    assert ex_mod.wallet_risk_assessment(60, 40, 2e9)["risk_score"] == pytest.approx(1.0)
    same_a = ex_mod.wallet_risk_assessment(10, 90, 1e6)["risk_score"]
    same_b = ex_mod.wallet_risk_assessment(10, 0, 1e6)["risk_score"]
    assert same_a == same_b  # cold_pct has no influence on the score
    odd = ex_mod.wallet_risk_assessment(30, 30, 1e6)  # sums to 60, accepted
    assert odd["hot_value"] == pytest.approx(3e5) and odd["cold_value"] == pytest.approx(3e5)
    scores = [ex_mod.wallet_risk_assessment(h, 100 - h, 1e6)["risk_score"]
              for h in range(0, 101, 5)]
    assert all(b >= a for a, b in zip(scores, scores[1:]))  # monotone in hot share
    recs = ex_mod.wallet_risk_assessment(15, 85, 1e6)["recommendations"]
    assert any("Reduce hot wallet exposure from 15.0%" in r for r in recs)
    assert ex_mod.wallet_risk_assessment(1, 99, 1e6)["recommendations"] == []


@pytest.mark.checks("quantlite.crypto.exchange.proof_of_reserves_check")
def test_proof_of_reserves_ratio_shortfall_and_rating():
    """overall_ratio = total verified / total claimed (docstring); per-asset ratio and shortfall.

    Fully backed: ratio 1, low. Claimed 100, verified 90: ratio 0.9, shortfall 10, high.
    Claimed 100, verified 40: critical. Over-collateralised assets have zero shortfall.
    """
    ok = ex_mod.proof_of_reserves_check({"BTC": 100.0, "ETH": 50.0}, {"BTC": 100.0, "ETH": 50.0})
    assert ok["overall_ratio"] == pytest.approx(1.0)
    assert ok["fully_verified"] is True and ok["risk_rating"] == "low"
    short = ex_mod.proof_of_reserves_check({"BTC": 100.0}, {"BTC": 90.0})
    assert short["overall_ratio"] == pytest.approx(0.9)
    assert short["per_asset"]["BTC"]["ratio"] == pytest.approx(0.9)
    assert short["per_asset"]["BTC"]["shortfall"] == pytest.approx(10.0)
    assert short["fully_verified"] is False and short["risk_rating"] == "high"
    assert any("90.0% verified" in w for w in short["warnings"])
    crit = ex_mod.proof_of_reserves_check({"BTC": 100.0}, {"BTC": 40.0})
    assert crit["risk_rating"] == "critical"
    over = ex_mod.proof_of_reserves_check({"BTC": 100.0}, {"BTC": 120.0})
    assert over["per_asset"]["BTC"]["shortfall"] == 0.0
    assert over["per_asset"]["BTC"]["ratio"] == pytest.approx(1.2)
    zero = ex_mod.proof_of_reserves_check({"BTC": 100.0}, {})
    assert zero["overall_ratio"] == 0.0 and any("nothing verified" in w for w in zero["warnings"])


@pytest.mark.checks("quantlite.crypto.exchange.proof_of_reserves_check")
def test_proof_of_reserves_empty_input_returns_zero_ratio():
    """Edge: with nothing claimed or verified the ratio is 0.0 by the function's own rule."""
    empty = ex_mod.proof_of_reserves_check({}, {})
    assert empty["overall_ratio"] == 0.0 and empty["per_asset"] == {}


@pytest.mark.checks("quantlite.crypto.exchange.proof_of_reserves_check")
def test_proof_of_reserves_overall_ratio_is_a_raw_sum_across_assets():
    """Literal docstring: overall_ratio = sum(verified) / sum(claimed), over all assets.

    So an unclaimed on-chain asset can offset a real shortfall: claimed A 100, B 100; verified
    A 50, B 50, C 100 gives overall 1.0 although both claimed assets are half backed (the
    function still flags fully_verified False, and the rating falls to medium). Amounts of
    different assets are also added unit-free. Recorded as a design observation.
    """
    res = ex_mod.proof_of_reserves_check({"A": 100.0, "B": 100.0},
                                         {"A": 50.0, "B": 50.0, "C": 100.0})
    assert res["overall_ratio"] == pytest.approx(1.0)
    assert res["fully_verified"] is False
    assert res["risk_rating"] == "medium"
    assert res["per_asset"]["A"]["ratio"] == pytest.approx(0.5)


@pytest.mark.checks("quantlite.crypto.exchange.proof_of_reserves_check")
def test_proof_of_reserves_warns_for_every_unclaimed_asset():
    """Docstring: warnings list specific concerns; unclaimed on-chain assets are one of them."""
    res = ex_mod.proof_of_reserves_check({"B": 10.0}, {"A": 5.0, "B": 10.0})
    assert any("A: found on-chain but not in claimed" in w for w in res["warnings"])


@pytest.mark.checks("quantlite.crypto.exchange.liquidity_risk")
def test_liquidity_risk_hand_values_and_bands():
    """Periods to unwind = position / depth at full participation; recommended uses 10% of depth.

    Depth 1000, position 500: ratio 0.5 (low), 0.5 periods, 100 per period, 5 periods.
    Ratios 2, 10, 20 give medium, high, critical. Zero depth gives infinity and critical.
    """
    res = ex_mod.liquidity_risk(1000.0, 500.0)
    assert res["position_to_depth_ratio"] == pytest.approx(0.5)
    assert res["periods_to_unwind"] == pytest.approx(0.5)
    assert res["daily_participation_rate"] == pytest.approx(100.0)
    assert res["recommended_unwind_periods"] == pytest.approx(5.0)
    assert res["risk_rating"] == "low"
    assert ex_mod.liquidity_risk(1000.0, 600.0)["risk_rating"] == "medium"
    assert ex_mod.liquidity_risk(1000.0, 2000.0)["risk_rating"] == "medium"
    assert ex_mod.liquidity_risk(1000.0, 10000.0)["risk_rating"] == "high"
    assert ex_mod.liquidity_risk(1000.0, 20000.0)["risk_rating"] == "critical"
    assert ex_mod.liquidity_risk(1000.0, 0.0)["periods_to_unwind"] == 0.0
    dead = ex_mod.liquidity_risk(0.0, 10.0)
    assert dead["periods_to_unwind"] == float("inf") and dead["risk_rating"] == "critical"
    assert ex_mod.liquidity_risk(-5.0, 10.0)["risk_rating"] == "critical"


@pytest.mark.checks("quantlite.crypto.exchange.slippage_estimate")
def test_slippage_estimate_walks_the_book():
    """VWAP = sum(price x filled) / sum(filled); slippage % = |VWAP - best| / best x 100.

    Asks [(100,1),(101,2),(102,5)], buy 3: 1 at 100 + 2 at 101 = 302 / 3 = 100.6667,
    slippage 0.6667%, two levels, worst 101. Buy 10 (book holds 8): VWAP 812 / 8 = 101.5,
    unfilled 2. Bids [(100,1),(99,1)], sell 2: VWAP 99.5, slippage 0.5%.
    """
    asks = [(100.0, 1.0), (101.0, 2.0), (102.0, 5.0)]
    res = ex_mod.slippage_estimate(asks, 3.0)
    assert res["vwap"] == pytest.approx(302.0 / 3.0)
    assert res["slippage_pct"] == pytest.approx(302.0 / 3.0 - 100.0)
    assert res["levels_consumed"] == 2 and res["worst_price"] == 101.0
    assert res["best_price"] == 100.0 and res["unfilled"] == 0.0
    assert res["risk_rating"] == "high"
    big = ex_mod.slippage_estimate(asks, 10.0)
    assert big["vwap"] == pytest.approx(812.0 / 8.0)
    assert big["unfilled"] == pytest.approx(2.0) and big["levels_consumed"] == 3
    bids = ex_mod.slippage_estimate([(100.0, 1.0), (99.0, 1.0)], 2.0)
    assert bids["vwap"] == pytest.approx(99.5) and bids["slippage_pct"] == pytest.approx(0.5)
    top = ex_mod.slippage_estimate(asks, 1.0)
    assert top["slippage_pct"] == 0.0 and top["risk_rating"] == "low"
    crit = ex_mod.slippage_estimate([(100.0, 1.0), (95.0, 1.0)], 2.0)
    assert crit["slippage_pct"] == pytest.approx(2.5) and crit["risk_rating"] == "critical"
    empty = ex_mod.slippage_estimate([], 5.0)
    assert empty["unfilled"] == 5.0 and empty["risk_rating"] == "critical"
    zero = ex_mod.slippage_estimate(asks, 0.0)
    assert zero["unfilled"] == 0.0 and zero["risk_rating"] == "low"


def sc_free_warnings(res):
    """Return the warnings of a slippage result."""
    return res["warnings"]


@pytest.mark.checks("quantlite.crypto.exchange.slippage_estimate")
def test_slippage_estimate_rating_ignores_unfilled_quantity():
    """Observation: slippage is computed on the filled part only, so an order the book cannot
    fill still rates 'low' if what filled was at the best price. Book holds 1 at 100, buy 1000:
    VWAP 100, slippage 0, unfilled 999, rating low (docstring defines slippage as price impact,
    so this matches it; the rating is silent about the unfilled size)."""
    res = ex_mod.slippage_estimate([(100.0, 1.0)], 1000.0)
    assert res["slippage_pct"] == 0.0
    assert res["unfilled"] == pytest.approx(999.0)
    assert res["risk_rating"] == "critical"
    assert any("999" in w for w in res["warnings"])
    assert sc_free_warnings(ex_mod.slippage_estimate([(100.0, 5.0)], 1.0)) == []


# ---------------------------------------------------------------------------
# quantlite.crypto.stablecoin
# ---------------------------------------------------------------------------


@pytest.mark.checks("quantlite.crypto.stablecoin.depeg_probability")
def test_depeg_probability_empirical_and_summary_stats():
    """Empirical probability = share of observations with |p - 1| > threshold (docstring).

    Prices [1, 1.001, 0.99, 1.015, 1]: deviations [0, .001, .01, .015, 0]; two exceed 0.005,
    so 0.4. Mean deviation 0.0052, maximum 0.015. The parametric figure is the two-sided tail
    of a normal fitted to the signed deviations (ddof=1).
    """
    prices = [1.0, 1.001, 0.99, 1.015, 1.0]
    res = sc.depeg_probability(prices, threshold=0.005)
    assert res["n_observations"] == 5 and res["n_breaches"] == 2
    assert res["empirical_prob"] == pytest.approx(0.4)
    assert res["mean_deviation"] == pytest.approx(0.0052)
    assert res["max_deviation"] == pytest.approx(0.015)
    signed = np.array([0.0, 0.001, -0.01, 0.015, 0.0])
    mu, sd = signed.mean(), signed.std(ddof=1)
    expected = stats.norm.sf((0.005 - mu) / sd) + stats.norm.cdf((-0.005 - mu) / sd)
    assert res["parametric_prob"] == pytest.approx(expected)
    assert res["risk_rating"] == "critical"  # empirical 0.4 > 0.10
    calm = sc.depeg_probability([1.0] * 10)
    assert calm["empirical_prob"] == 0.0 and calm["parametric_prob"] == 0.0
    assert calm["risk_rating"] == "low"
    # strict inequality: a deviation equal to the threshold is not a breach
    assert sc.depeg_probability([1.25, 1.0], threshold=0.25)["n_breaches"] == 0


@pytest.mark.checks("quantlite.crypto.stablecoin.depeg_probability")
def test_depeg_probability_parametric_matches_normal_tail():
    """For normally distributed prices the fitted tail equals 2(1 - Phi(t / sigma)).

    Simulation: 200,000 draws, seed 0; the empirical share agrees to 0.003 (about six standard
    errors of 0.0005), and the parametric figure should agree to 0.005.
    """
    rng = np.random.default_rng(0)
    prices = 1.0 + rng.normal(0.0, 0.003, 200_000)
    res = sc.depeg_probability(prices, threshold=0.006)
    truth = 2.0 * (1.0 - stats.norm.cdf(2.0))
    assert res["empirical_prob"] == pytest.approx(truth, abs=0.003)
    assert res["parametric_prob"] == pytest.approx(truth, abs=0.005)


@pytest.mark.checks("quantlite.crypto.stablecoin.depeg_probability")
def test_depeg_probability_degenerate_series_parametric_is_one():
    """A stablecoin stuck at 0.99 (threshold 0.005) has parametric breach probability 1."""
    res = sc.depeg_probability([0.99] * 20, threshold=0.005)
    assert res["empirical_prob"] == 1.0
    assert res["parametric_prob"] == pytest.approx(1.0)


@pytest.mark.checks("quantlite.crypto.stablecoin.depeg_probability")
def test_depeg_probability_empty_input_raises():
    """Edge: an empty series has no defined breach share; the function raises ValueError (it
    does not return the 0.0 its n_obs > 0 guard suggests)."""
    with pytest.raises(ValueError):
        sc.depeg_probability([])


@pytest.mark.checks("quantlite.crypto.stablecoin.depeg_probability")
def test_depeg_probability_nan_is_not_silent():
    """A missing price must raise or be excluded; summary statistics must not be NaN."""
    try:
        res = sc.depeg_probability([1.0, np.nan, 1.01])
    except ValueError:
        return
    assert np.isfinite(res["mean_deviation"]) and np.isfinite(res["max_deviation"])


@pytest.mark.checks("quantlite.crypto.stablecoin.peg_deviation_tracker")
def test_peg_deviation_tracker_excursions_by_hand():
    """Excursion = run of consecutive observations with |p - peg| > 0.001 (docstring).

    Prices [1, 1.002, 1.003, 1, 0.99, 0.9995, 0.98, 0.97]: runs at 1-2 (above, max 0.003,
    mean 0.0025), at 4 (below, max 0.01) and 6-7 to the end (below, max 0.03, mean 0.025).
    Longest 2; five of eight off peg = 62.5%; mean absolute deviation 0.0655 / 8.
    """
    p = np.array([1.0, 1.002, 1.003, 1.0, 0.99, 0.9995, 0.98, 0.97])
    res = sc.peg_deviation_tracker(p)
    ex = res["excursions"]
    assert [(e["start"], e["end"], e["duration"]) for e in ex] == [(1, 2, 2), (4, 4, 1), (6, 7, 2)]
    assert [e["direction"] for e in ex] == ["above", "below", "below"]
    assert ex[0]["max_deviation"] == pytest.approx(0.003)
    assert ex[0]["mean_deviation"] == pytest.approx(0.0025)
    assert ex[1]["max_deviation"] == pytest.approx(0.01)
    assert ex[2]["max_deviation"] == pytest.approx(0.03)
    assert ex[2]["mean_deviation"] == pytest.approx(0.025)
    assert res["longest_excursion"] == 2
    assert res["pct_time_off_peg"] == pytest.approx(62.5)
    assert res["mean_deviation"] == pytest.approx(0.0655 / 8)
    assert res["max_deviation"] == pytest.approx(0.03)
    signed = np.array([0.0, 0.002, 0.003, 0.0, -0.01, -0.0005, -0.02, -0.03])
    assert np.allclose(res["deviations"], signed)
    assert res["std_deviation"] == pytest.approx(np.std(signed))
    assert np.allclose(res["abs_deviations"], np.abs(signed))


@pytest.mark.checks("quantlite.crypto.stablecoin.peg_deviation_tracker")
def test_peg_deviation_tracker_peg_argument_and_edges():
    """The peg argument shifts the reference; a constant on-peg series has no excursion.

    Edge cases: a series that crosses the peg inside one run is reported as one excursion
    labelled by its first sign (observation); the 0.001 off-peg threshold is fixed, not a
    parameter; an empty series raises.
    """
    shifted = sc.peg_deviation_tracker([0.5, 0.52, 0.5], peg=0.5)
    assert len(shifted["excursions"]) == 1 and shifted["excursions"][0]["start"] == 1
    assert shifted["excursions"][0]["direction"] == "above"
    flat = sc.peg_deviation_tracker([1.0] * 5)
    assert flat["excursions"] == [] and flat["longest_excursion"] == 0
    assert flat["pct_time_off_peg"] == 0.0
    cross = sc.peg_deviation_tracker([1.01, 0.99, 1.0])
    assert len(cross["excursions"]) == 1 and cross["excursions"][0]["direction"] == "above"
    assert cross["excursions"][0]["duration"] == 2
    with pytest.raises(ValueError):
        sc.peg_deviation_tracker([])


@pytest.mark.checks("quantlite.crypto.stablecoin.depeg_recovery_time")
def test_depeg_recovery_time_events_by_hand():
    """Recovery time = periods from the first breach (|p - peg| > threshold) to the first
    observation back inside the threshold (docstring).

    Prices [1, 1.01, 1.02, 1, 0.98, 1, 0.97], threshold 0.005: breach 1-2 recovers at 3
    (duration 2, max 0.02); breach at 4 recovers at 5 (duration 1, max 0.02); the breach at 6
    never recovers (duration 1, max 0.03). Mean recovery over recovered events 1.5, max 2.
    """
    p = [1.0, 1.01, 1.02, 1.0, 0.98, 1.0, 0.97]
    res = sc.depeg_recovery_time(p, threshold=0.005)
    ev = res["events"]
    assert [(e["start"], e["end"], e["duration"], e["recovered"]) for e in ev] == [
        (1, 3, 2, True), (4, 5, 1, True), (6, None, 1, False)]
    assert [e["max_deviation"] for e in ev] == pytest.approx([0.02, 0.02, 0.03])
    assert res["mean_recovery_time"] == pytest.approx(1.5)
    assert res["max_recovery_time"] == 2
    assert res["unrecovered"] == 1 and res["total_events"] == 3
    # peg argument respected
    shifted = sc.depeg_recovery_time([0.5, 0.52, 0.5], threshold=0.005, peg=0.5)
    assert shifted["total_events"] == 1 and shifted["events"][0]["duration"] == 1
    # a depeg at the first observation is detected
    assert sc.depeg_recovery_time([0.9, 1.0])["events"][0]["start"] == 0
    # no events: zero recovery time (not NaN), zero events
    none = sc.depeg_recovery_time([1.0, 1.001, 0.999])
    assert none["total_events"] == 0 and none["mean_recovery_time"] == 0.0


@pytest.mark.checks("quantlite.crypto.stablecoin.depeg_recovery_time")
def test_depeg_recovery_time_nan_raises():
    """A NaN price must raise, naming the count, in all three stablecoin functions."""
    with pytest.raises(ValueError, match="1 NaN"):
        sc.depeg_recovery_time([1.0, 1.02, np.nan, 1.02], threshold=0.005)
    with pytest.raises(ValueError, match="2 NaN"):
        sc.depeg_probability([1.0, np.nan, np.nan, 1.01])
    with pytest.raises(ValueError, match="1 NaN"):
        sc.peg_deviation_tracker([1.0, np.nan, 1.01])


@pytest.mark.checks("quantlite.crypto.stablecoin.reserve_risk_score")
def test_reserve_risk_score_weighted_average_by_hand():
    """Score = sum(weight x allocation share), normalised if the total is not 100 (docstring).

    Weights (code table): cash 1.0, treasuries 0.95, commercial paper 0.60, crypto 0.25.
    50/50 cash and treasuries: 0.975 (excellent). 60 cash + 40 commercial paper: 0.84 (good).
    Crypto 100%: 0.25 (critical) with the crypto and cash warnings. Total 50 (25 treasuries,
    25 crypto) is rescaled by 100/50: (0.2375 + 0.0625) x 2 = 0.6 (fair) plus an incomplete
    disclosure warning.
    """
    a = sc.reserve_risk_score({"cash": 50.0, "treasuries": 50.0})
    assert a["score"] == pytest.approx(0.975) and a["rating"] == "excellent"
    assert a["total_allocation"] == 100.0
    assert a["breakdown"]["treasuries"]["contribution"] == pytest.approx(0.475)
    b = sc.reserve_risk_score({"cash": 60.0, "commercial_paper": 40.0})
    assert b["score"] == pytest.approx(0.84) and b["rating"] == "good"
    c = sc.reserve_risk_score({"crypto": 100.0})
    assert c["score"] == pytest.approx(0.25) and c["rating"] == "critical"
    assert any("Crypto allocation exceeds 20%" in w for w in c["warnings"])
    assert any("Cash and treasuries below 20%" in w for w in c["warnings"])
    d = sc.reserve_risk_score({"treasuries": 25.0, "crypto": 25.0})
    assert d["score"] == pytest.approx(0.6) and d["rating"] == "fair"
    assert any("incomplete disclosure" in w for w in d["warnings"])
    empty = sc.reserve_risk_score({})
    assert empty["score"] == 0.0 and empty["rating"] == "critical"


@pytest.mark.checks("quantlite.crypto.stablecoin.reserve_risk_score")
def test_reserve_risk_score_unknown_type_is_reported():
    """Unknown asset types must not be absorbed without a trace."""
    try:
        res = sc.reserve_risk_score({"cash": 50.0, "gold": 50.0})
    except ValueError:
        return
    assert any("gold" in w for w in res["warnings"])


@pytest.mark.checks("quantlite.crypto.stablecoin.reserve_risk_score")
def test_reserve_risk_score_warnings_are_case_insensitive_like_weights():
    """The same key spelling must drive the score and the warnings."""
    res = sc.reserve_risk_score({"Crypto": 60.0, "Cash": 40.0})
    assert res["score"] == pytest.approx(0.55)
    assert any("Crypto allocation exceeds 20%" in w for w in res["warnings"])
    assert not any("Cash and treasuries below 20%" in w for w in res["warnings"])


# ---------------------------------------------------------------------------
# quantlite.crypto.onchain
# ---------------------------------------------------------------------------


@pytest.mark.checks("quantlite.crypto.onchain.wallet_exposure")
def test_wallet_exposure_is_synthetic_and_hhi_matches_its_tokens():
    """Skeleton returning mock holdings (docstring). Behaviour only: the HHI of token values.

    Values 450k, 500k, 200k, 250k, 80k, total 1.48M: HHI = 561,400 / 1,480^2 (in thousands) =
    0.2563. Stablecoins 700k = 47.3% (below the 60% flag). The address is ignored: two
    different addresses return identical holdings.
    """
    a = oc.wallet_exposure("0xabc")
    b = oc.wallet_exposure("0xdef", chain="polygon")
    assert a["address"] == "0xabc" and a["chain"] == "ethereum" and b["chain"] == "polygon"
    assert a["total_value_usd"] == pytest.approx(1_480_000.0)
    assert a["concentration"] == pytest.approx(561_400.0 / 1480.0 ** 2)
    assert a["risk_flags"] == []
    assert a["tokens"] == b["tokens"]  # the address plays no part in the result
    assert "Mock" in a["note"]


@pytest.mark.checks("quantlite.crypto.onchain.tvl_tracker")
def test_tvl_tracker_snapshot_hhi_shares_and_flags():
    """HHI = sum of squared TVL shares (docstring). {600, 300, 100}: shares .6/.3/.1,
    HHI 0.36 + 0.09 + 0.01 = 0.46, critical; ten equal protocols: HHI 0.1, low, no flags."""
    res = oc.tvl_tracker({"A": 600.0, "B": 300.0, "C": 100.0})
    assert res["total_tvl"] == pytest.approx(1000.0)
    assert res["hhi"] == pytest.approx(0.46)
    assert res["shares"] == pytest.approx({"A": 0.6, "B": 0.3, "C": 0.1})
    assert res["dominant_protocol"] == "A" and res["risk_rating"] == "critical"
    assert any("A holds 60% of TVL" in f for f in res["risk_flags"])
    even = oc.tvl_tracker({f"p{i}": 10.0 for i in range(10)})
    assert even["hhi"] == pytest.approx(0.1) and even["risk_rating"] == "low"
    assert even["risk_flags"] == []
    zero = oc.tvl_tracker({"A": 0.0, "B": 0.0})
    assert zero["total_tvl"] == 0.0 and zero["risk_rating"] == "critical"
    assert zero["dominant_protocol"] is None


@pytest.mark.checks("quantlite.crypto.onchain.tvl_tracker")
def test_tvl_tracker_time_series_trend_by_hand():
    """Time series (most recent last): total change = last / first - 1, recent = last / prev - 1.

    [100, 110, 120, 150]: +50% total, +25% recent, growing; volatility is the population std of
    period returns (0.1, 10/110, 0.25) in percent. [100, 80, 60]: -40% total, shrinking, and a
    'declined' flag. Snapshot value is the last point.
    """
    res = oc.tvl_tracker({"A": [100.0, 110.0, 120.0, 150.0], "B": np.array([100.0, 80.0, 60.0])})
    ta, tb = res["trends"]["A"], res["trends"]["B"]
    assert ta["total_change_pct"] == pytest.approx(50.0)
    assert ta["recent_change_pct"] == pytest.approx(25.0)
    assert ta["direction"] == "growing"
    assert ta["volatility"] == pytest.approx(np.std([0.1, 10 / 110, 0.25]) * 100)
    assert tb["total_change_pct"] == pytest.approx(-40.0)
    assert tb["direction"] == "shrinking"
    assert any("B: TVL declined 40%" in f for f in res["risk_flags"])
    assert res["total_tvl"] == pytest.approx(150.0 + 60.0)
    assert res["shares"]["A"] == pytest.approx(150.0 / 210.0)


@pytest.mark.checks("quantlite.crypto.onchain.tvl_tracker")
def test_tvl_tracker_rejects_tuples_loudly():
    """Edge: docstring accepts floats or lists/arrays; a tuple is neither and raises rather
    than being misread (observation: a pandas Series is likewise not accepted)."""
    with pytest.raises((TypeError, ValueError)):
        oc.tvl_tracker({"A": (100.0, 110.0, 120.0)})


@pytest.mark.checks("quantlite.crypto.onchain.defi_dependency_graph")
def test_defi_dependency_graph_chain_by_hand():
    """Directed graph (dependent -> dependency); roots have no dependencies, leaves no dependants;
    risk layer = longest dependency path from a root (docstring).

    Yearn -> Aave -> {Chainlink, Ethereum}; Chainlink -> Ethereum (Ethereum is undeclared and
    appended). Layers: Ethereum 0, Chainlink 1, Aave 2, Yearn 3. Ethereum has two direct
    dependants, so it ranks first among critical protocols.
    """
    protos = [
        {"name": "Aave", "dependencies": ["Chainlink", "Ethereum"]},
        {"name": "Yearn", "dependencies": ["Aave"]},
        {"name": "Chainlink", "dependencies": ["Ethereum"]},
    ]
    g = oc.defi_dependency_graph(protos)
    assert g["nodes"] == ["Aave", "Yearn", "Chainlink", "Ethereum"]
    assert sorted(g["edges"]) == sorted([("Aave", "Chainlink"), ("Aave", "Ethereum"),
                                         ("Yearn", "Aave"), ("Chainlink", "Ethereum")])
    assert g["root_protocols"] == ["Ethereum"] and g["leaf_protocols"] == ["Yearn"]
    assert g["reverse_adjacency"]["Ethereum"] == ["Aave", "Chainlink"]
    assert g["adjacency"]["Yearn"] == ["Aave"]
    assert g["critical_protocols"][0] == "Ethereum"
    assert set(g["critical_protocols"]) == {"Aave", "Chainlink", "Ethereum"}
    assert g["risk_layers"] == {0: ["Ethereum"], 1: ["Chainlink"], 2: ["Aave"], 3: ["Yearn"]}
    solo = oc.defi_dependency_graph([{"name": "X"}])
    assert solo["root_protocols"] == ["X"] and solo["leaf_protocols"] == ["X"]
    assert oc.defi_dependency_graph([])["nodes"] == []


@pytest.mark.checks("quantlite.crypto.onchain.defi_dependency_graph")
def test_defi_dependency_graph_critical_counts_direct_dependants_only():
    """Observation: 'critical_protocols' ranks by DIRECT dependants (the source comment says
    transitive). Chain D -> C -> B -> A plus E -> B: B has two direct dependants and ranks
    first, although A is the one every other protocol ultimately rests on (four transitive)."""
    protos = [
        {"name": "A"}, {"name": "B", "dependencies": ["A"]},
        {"name": "C", "dependencies": ["B"]}, {"name": "D", "dependencies": ["C"]},
        {"name": "E", "dependencies": ["B"]},
    ]
    g = oc.defi_dependency_graph(protos)
    assert g["critical_protocols"][0] == "B"


@pytest.mark.checks("quantlite.crypto.onchain.defi_dependency_graph")
def test_defi_dependency_graph_cycle_nodes_are_not_dropped():
    """Every node must appear in some layer or the cycle must raise."""
    protos = [{"name": "A", "dependencies": ["B"]}, {"name": "B", "dependencies": ["A"]},
              {"name": "C"}]
    try:
        g = oc.defi_dependency_graph(protos)
    except ValueError:
        return
    in_layers = {n for layer in g["risk_layers"].values() for n in layer}
    assert in_layers == {"A", "B", "C"}


@pytest.mark.checks("quantlite.crypto.onchain.smart_contract_risk_score")
def test_smart_contract_risk_score_weighted_sum_by_hand():
    """Score = 0.25 age + 0.30 audit + 0.20 TVL + 0.25 stability (weights sum to 1; code table).

    Audited, 800 days, TVL 2e9, stability 0.9: 0.25 + 0.24 + 0.20 + 0.225 = 0.915 (low).
    Unaudited, 30 days, TVL 5e5, stability 0.2: 0.025 + 0.03 + 0.03 + 0.05 = 0.135 (critical).
    Higher is safer (docstring), so audit, age, TVL and stability each raise the score.
    """
    top = oc.smart_contract_risk_score(800, True, 2e9, 0.9)
    assert top["score"] == pytest.approx(0.915) and top["risk_rating"] == "low"
    assert sum(f["weight"] for f in top["factors"].values()) == pytest.approx(1.0)
    bad = oc.smart_contract_risk_score(30, False, 5e5, 0.2)
    assert bad["score"] == pytest.approx(0.135) and bad["risk_rating"] == "critical"
    assert any("No audit" in r for r in bad["recommendations"])
    assert any("only 30 days old" in r for r in bad["recommendations"])
    base = dict(age_days=400, audited=True, tvl=5e7, tvl_stability=0.5)
    s0 = oc.smart_contract_risk_score(**base)["score"]
    assert oc.smart_contract_risk_score(**{**base, "audited": False})["score"] < s0
    assert oc.smart_contract_risk_score(**{**base, "age_days": 800})["score"] > s0
    assert oc.smart_contract_risk_score(**{**base, "tvl": 5e8})["score"] > s0
    assert oc.smart_contract_risk_score(**{**base, "tvl_stability": 0.9})["score"] > s0
    # out-of-range stability is clipped into [0, 1] without complaint (observation)
    clipped = oc.smart_contract_risk_score(400, True, 5e7, 1.7)["factors"]["stability"]["score"]
    assert clipped == 1.0


# ---------------------------------------------------------------------------
# quantlite.data.funding (stubbed exchange, no network)
# ---------------------------------------------------------------------------

BASE_MS = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC
H8 = 8 * 3_600_000


class FakeExchange:
    """Stand-in for a CCXT exchange: returns hand-made, CCXT-shaped responses."""

    def __init__(self, rows=None, info=None, market=None, missing_market=False):
        self.rows, self.info = rows, info
        self._market = {"linear": True, "inverse": False} if market is None else market
        self.missing_market = missing_market
        self.calls = []

    def load_markets(self):
        return None

    def market(self, symbol):
        if self.missing_market:
            raise KeyError(symbol)
        return self._market

    def fetch_funding_rate_history(self, symbol, since=None, limit=None):
        self.calls.append((symbol, since, limit))
        return self.rows

    def fetch_funding_rate(self, symbol):
        return self.info


def _patch(monkeypatch, fake):
    monkeypatch.setattr(dfu, "_exchange", lambda exchange_id: fake)


@pytest.mark.checks("quantlite.data.funding.fetch_funding_history")
def test_fetch_funding_history_parses_rounds_sorts_and_dedupes(monkeypatch):
    """Rows are CCXT dicts (timestamp ms, fundingRate); output is a UTC index rounded to the
    second, sorted, one row per settlement, with the modal spacing in hours (docstring).

    Stub rows for k = 2, 0, 4, 1, 3 and a duplicate of 3, each a few milliseconds off the 8h
    grid; the rate at settlement k is (k + 1) x 1e-4 and the first listed duplicate is kept.
    """
    jitter = {2: 3, 0: 2, 4: -4, 1: 1, 3: 1}
    rows = [{"timestamp": BASE_MS + k * H8 + j, "fundingRate": str((k + 1) * 1e-4)}
            for k, j in jitter.items()]
    rows.append({"timestamp": BASE_MS + 3 * H8 + 2, "fundingRate": 0.0009})
    fake = FakeExchange(rows=rows)
    _patch(monkeypatch, fake)
    df = dfu.fetch_funding_history("BTC/USDT:USDT", exchange="binance", since=BASE_MS, limit=50)
    expected_idx = pd.to_datetime([BASE_MS + k * H8 for k in range(5)], unit="ms", utc=True)
    assert list(df.index) == list(expected_idx)
    assert df.index.name == "timestamp" and str(df.index.tz) == "UTC"
    assert np.allclose(df["rate"].to_numpy(), [1e-4, 2e-4, 3e-4, 4e-4, 5e-4])
    assert (df["interval_hours"] == 8.0).all()
    assert fake.calls == [("BTC/USDT:USDT", BASE_MS, 50)]  # since and limit reach the venue


@pytest.mark.parametrize("hours", [1, 4, 8])
@pytest.mark.checks("quantlite.data.funding.fetch_funding_history")
def test_fetch_funding_history_infers_interval_from_modal_spacing(monkeypatch, hours):
    """interval_hours = modal spacing of the stamps, in hours; one gap does not move the mode."""
    step = hours * 3_600_000
    ks = [0, 1, 2, 3, 5, 6, 7]  # one missing settlement
    rows = [{"timestamp": BASE_MS + k * step, "fundingRate": 1e-4} for k in ks]
    _patch(monkeypatch, FakeExchange(rows=rows))
    df = dfu.fetch_funding_history("BTC/USDT:USDT")
    assert (df["interval_hours"] == float(hours)).all()


@pytest.mark.checks("quantlite.data.funding.fetch_funding_history")
def test_fetch_funding_history_edge_cases(monkeypatch):
    """A single row has no spacing (NaN interval); no rows, an inverse contract, an unknown
    symbol and an unknown exchange all raise (docstring)."""
    _patch(monkeypatch, FakeExchange(rows=[{"timestamp": BASE_MS, "fundingRate": 1e-4}]))
    one = dfu.fetch_funding_history("BTC/USDT:USDT")
    assert len(one) == 1 and np.isnan(one["interval_hours"].iloc[0])
    _patch(monkeypatch, FakeExchange(rows=[]))
    with pytest.raises(ValueError):
        dfu.fetch_funding_history("BTC/USDT:USDT")
    inverse = FakeExchange(rows=[], market={"linear": False, "inverse": True})
    _patch(monkeypatch, inverse)
    with pytest.raises(NotImplementedError):
        dfu.fetch_funding_history("BTC/USD:BTC")
    _patch(monkeypatch, FakeExchange(rows=[], missing_market=True))
    with pytest.raises(ValueError):
        dfu.fetch_funding_history("NOPE/USDT:USDT")
    monkeypatch.undo()
    with pytest.raises(ValueError):
        dfu.fetch_funding_history("BTC/USDT:USDT", exchange="no_such_exchange_xyz")


@pytest.mark.checks("quantlite.data.funding.fetch_funding_history")
def test_fetch_funding_history_feeds_the_funding_functions(monkeypatch):
    """The returned `rate` column plugs straight into funding_leg_cost (docstring): nine
    settlements of 1e-4 on 100,000 cost 90."""
    rows = [{"timestamp": BASE_MS + (k + 1) * H8, "fundingRate": 1e-4} for k in range(9)]
    _patch(monkeypatch, FakeExchange(rows=rows))
    df = dfu.fetch_funding_history("BTC/USDT:USDT")
    assert fu.funding_leg_cost(df["rate"], N, "long").sum() == pytest.approx(90.0)


@pytest.mark.checks("quantlite.data.funding.fetch_current_funding")
def test_fetch_current_funding_parsing(monkeypatch):
    """Result keys: symbol, exchange, rate (float), next_settlement (UTC Timestamp or None),
    predicted True (docstring). Stub: rate '0.0002' as text, stamp 2024-01-01 08:00 UTC.

    Observation: the installed CCXT binance parser fills `fundingRate` from lastFundingRate
    (the last settled rate) and `fundingTimestamp` from nextFundingTime, so on that venue the
    'predicted' flag and the rate do not mean the same thing; not testable without the network.
    """
    info = {"fundingRate": "0.0002", "fundingTimestamp": BASE_MS + H8}
    _patch(monkeypatch, FakeExchange(info=info))
    res = dfu.fetch_current_funding("BTC/USDT:USDT", exchange="bybit")
    assert res["rate"] == pytest.approx(2e-4) and isinstance(res["rate"], float)
    assert res["next_settlement"] == pd.Timestamp("2024-01-01 08:00", tz="UTC")
    assert res["predicted"] is True
    assert res["symbol"] == "BTC/USDT:USDT" and res["exchange"] == "bybit"
    _patch(monkeypatch, FakeExchange(info={"fundingRate": 1e-4, "fundingTimestamp": None}))
    assert dfu.fetch_current_funding("BTC/USDT:USDT")["next_settlement"] is None
    _patch(monkeypatch, FakeExchange(info={}, market={"linear": False, "inverse": True}))
    with pytest.raises(NotImplementedError):
        dfu.fetch_current_funding("BTC/USD:BTC")


@pytest.mark.checks("quantlite.crypto.onchain.defi_dependency_graph")
def test_defi_dependency_graph_cycle_layers_and_cycles_key():
    """Cycle members share a layer one above their deepest outside dependency."""
    protos = [
        {"name": "A", "dependencies": ["B", "R"]},
        {"name": "B", "dependencies": ["A"]},
        {"name": "R"},
        {"name": "D", "dependencies": ["A"]},
        {"name": "C"},
    ]
    g = oc.defi_dependency_graph(protos)
    assert g["cycles"] == [["A", "B"]]
    assert sorted(g["risk_layers"][0]) == ["C", "R"]
    assert sorted(g["risk_layers"][1]) == ["A", "B"]
    assert g["risk_layers"][2] == ["D"]
    acyclic = oc.defi_dependency_graph([{"name": "X", "dependencies": ["Y"]}, {"name": "Y"}])
    assert acyclic["cycles"] == []


@pytest.mark.checks("quantlite.crypto.exchange.proof_of_reserves_check")
def test_proof_of_reserves_unclaimed_asset_has_no_shortfall_line():
    """An unclaimed asset gets the unclaimed warning only."""
    res = ex_mod.proof_of_reserves_check({"B": 10.0}, {"A": 5.0, "B": 10.0})
    assert [w for w in res["warnings"] if w.startswith("A:")] == [
        "A: found on-chain but not in claimed reserves"
    ]


@pytest.mark.checks("quantlite.crypto.stablecoin.reserve_risk_score")
def test_reserve_risk_score_unknown_type_warning_names_type_and_weight():
    """The unknown type is scored as other and the warning says so."""
    res = sc.reserve_risk_score({"cash": 50.0, "gold": 50.0})
    assert res["score"] == pytest.approx(0.575)
    assert any("'gold'" in w and "'other'" in w for w in res["warnings"])
