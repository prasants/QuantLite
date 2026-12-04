"""Perpetual-futures funding analytics: leg costs, venue gaps, hedge carry.

Anyone holding a hedged perpetual position pays or receives funding on
both legs. When two venues' rates diverge, the hedge bleeds a recurring
cost that naive hedge P/L arithmetic omits, and that most operators
discover by eyeballing a position screen rather than computing. These
functions make the cost explicit.

Sign convention, stated once and used everywhere: **a positive funding
rate means longs pay shorts.** This is the convention of BitMEX, Binance,
Bybit, and every major venue. Cashflows are reported from the position
holder's point of view: positive means you pay, negative means you
receive. The rate for one settlement is quoted per settlement interval,
not per day. Treating an 8-hour rate as a daily rate understates the
cost by a factor of three; that mistake is common enough that the worked
example below exists to kill it.

Worked example, verified in the test suite: a $100,000 long position,
funding at 0.01% per 8-hour settlement, held for 3 days. Each settlement
costs $100,000 x 0.0001 = $10. Three settlements per day for three days
is nine settlements: $90 paid, not $30.

Scope: linear (quote-margined) contracts only. Coin-margined inverse
perpetuals settle funding in the base currency; expressing their costs
in quote currency would be quietly wrong, so the fetch layer refuses
them rather than mishandling them. Everything here is pure: series in,
numbers out. No network access; fetching lives in
``quantlite.data.funding``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ..core.types import Explainable

__all__ = [
    "HedgeCarryResult",
    "HedgeCostResult",
    "annualise_rate",
    "cumulative_hedge_cost",
    "funding_differential",
    "funding_leg_cost",
    "hedge_carry",
]

HOURS_PER_YEAR = 8760.0  # 365 x 24; leap years are ignored, and say so.

# A median absolute settled rate above 0.5% per interval has never been
# observed on a mainstream venue; input like that almost always means the
# caller passed percentages instead of decimals (0.01 for 0.01%).
_PERCENT_CONFUSION_MEDIAN = 0.005

# A single settled print above 3% per interval is beyond the funding
# clamp of every mainstream linear perp. Pass it through (it is data),
# but warn, because it usually means bad or mislabelled input.
_EXTREME_PRINT = 0.03

# Interval inference requires this share of index spacings to agree.
_MODAL_SHARE_FLOOR = 0.9

# funding_differential and hedge_carry refuse to compare series whose
# usable overlap is below this share of the shorter input.
_MIN_OVERLAP_SHARE = 0.5


def _opposite(side: str) -> Literal["long", "short"]:
    return "short" if side == "long" else "long"


def _validate_side(side: str) -> None:
    if side not in ("long", "short"):
        raise ValueError(
            f"side must be 'long' or 'short', got {side!r}. Direction comes "
            "from this argument, never from the sign of the notional."
        )


def _validate_notional(notional: float) -> None:
    if not np.isfinite(notional) or notional <= 0:
        raise ValueError(
            f"notional must be a positive finite number, got {notional!r}. "
            "Direction comes from `side`, never from a signed notional."
        )


def _validated_rates(rates: pd.Series, name: str, dropna: bool) -> pd.Series:
    """Validate a funding-rate series and return it indexed in UTC.

    Raises rather than papering over: NaN, non-finite values, duplicate
    or unordered timestamps, and inputs that look like percentages all
    stop the computation with a message naming the problem.
    """
    if not isinstance(rates, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, got {type(rates).__name__}")
    if not isinstance(rates.index, pd.DatetimeIndex):
        raise TypeError(f"{name} must have a DatetimeIndex, got {type(rates.index).__name__}")

    if rates.index.tz is None:
        warnings.warn(
            f"{name} has a timezone-naive index; assuming UTC. Funding "
            "settles on a UTC schedule, so pass tz-aware timestamps to "
            "silence this.",
            UserWarning,
            stacklevel=3,
        )
        rates = rates.tz_localize("UTC")
    else:
        rates = rates.tz_convert("UTC")

    if rates.index.has_duplicates:
        dupes = rates.index[rates.index.duplicated()].unique()
        raise ValueError(
            f"{name} has {len(dupes)} duplicate timestamp(s), first at "
            f"{dupes[0]}. A settlement happens once; deduplicate upstream."
        )
    if not rates.index.is_monotonic_increasing:
        raise ValueError(f"{name} timestamps are not sorted ascending; sort before calling.")

    nan_mask = rates.isna()
    if nan_mask.any():
        if not dropna:
            positions = list(rates.index[nan_mask][:5])
            raise ValueError(
                f"{name} contains {int(nan_mask.sum())} NaN value(s), first at "
                f"{positions[0]}. Pass dropna=True to drop them explicitly; "
                "they are never dropped silently."
            )
        rates = rates.dropna()

    if len(rates) < 2:
        raise ValueError(
            f"{name} has {len(rates)} usable observation(s); at least 2 are "
            "required. A single settlement is a data point, not a history."
        )

    values = rates.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad = rates.index[~np.isfinite(values)][0]
        raise ValueError(f"{name} contains a non-finite value at {bad}.")

    abs_values = np.abs(values)
    if float(np.median(abs_values)) > _PERCENT_CONFUSION_MEDIAN:
        raise ValueError(
            f"{name} has a median absolute rate of {np.median(abs_values):.4f} "
            "per settlement. Settled funding rates are decimals (0.0001 for "
            "0.01%); this input looks like percentages. No mainstream venue "
            "sustains rates this large."
        )
    if float(abs_values.max()) > _EXTREME_PRINT:
        when = rates.index[int(abs_values.argmax())]
        warnings.warn(
            f"{name} contains a settled print of {values[abs_values.argmax()]:.4f} "
            f"at {when}, beyond the funding clamp of every mainstream linear "
            "perp. Passed through as data; check the source and the units.",
            UserWarning,
            stacklevel=3,
        )

    return rates.astype(float)


def _infer_interval_hours(rates: pd.Series, name: str, override: float | None) -> float:
    """Infer the settlement interval from index spacing, or take the override.

    Real funding histories have gaps (exchange downtime, delistings), so a
    strict every-spacing-identical rule would reject most real data. The
    modal spacing is accepted when at least 90% of spacings agree with it;
    anything looser raises and asks for an explicit interval.
    """
    if override is not None:
        if not np.isfinite(override) or override <= 0:
            raise ValueError(f"interval_hours for {name} must be positive, got {override!r}")
        return float(override)

    # Venue APIs stamp settlements with small jitter (Binance funding
    # timestamps are routinely a few milliseconds off the grid), so raw
    # spacings of a perfectly healthy series are not identical. Quantise
    # to the minute before looking for the mode; no venue settles
    # funding at sub-minute cadence.
    index = pd.DatetimeIndex(rates.index)
    if index.tz is not None:
        index = index.tz_convert(None)  # UTC wall time; spacings are unchanged
    stamps = index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    minutes = np.rint(np.diff(stamps) / 6e10).astype(np.int64)
    values, counts = np.unique(minutes, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    share = float(counts[order[0]]) / len(minutes)
    if share < _MODAL_SHARE_FLOOR:
        top = ", ".join(f"{int(values[i])} min x{int(counts[i])}" for i in order[:3])
        raise ValueError(
            f"{name} spacing is too irregular to infer a settlement interval "
            f"(modal spacing covers {share:.0%} of gaps; distribution: {top}). "
            "Pass interval_hours explicitly."
        )
    return float(values[order[0]]) / 60.0


def annualise_rate(rate: float, interval_hours: float) -> float:
    """Scale a per-settlement funding rate to a yearly rate.

    Simple multiplication: ``rate * (8760 / interval_hours)``, with 8760
    being 365 x 24 (leap years ignored). For funding this is the correct
    scaling, not a shortcut: funding settles against the margin balance
    and does not compound into the position, so the yearly cost of a
    constant-notional position really is the per-settlement cost times
    the number of settlements.

    Two honest caveats. First, this is a rate, not a forecast; funding
    resets every interval. Second, venues clamp extreme rates, so
    annualising a clamped print gives a ceiling on that print, nothing
    more.

    Parameters
    ----------
    rate : float
        Funding rate per settlement, as a decimal (0.0001 for 0.01%).
    interval_hours : float
        Settlement interval in hours (8 for most venues, 1 for hourly
        venues such as dYdX and Hyperliquid).

    Returns
    -------
    float
        Annualised rate as a decimal. 0.01% per 8 hours is 0.1095, or
        10.95% per year.
    """
    if not np.isfinite(interval_hours) or interval_hours <= 0:
        raise ValueError(f"interval_hours must be positive, got {interval_hours!r}")
    return rate * (HOURS_PER_YEAR / interval_hours)


def funding_leg_cost(
    rates: pd.Series,
    notional: float,
    side: Literal["long", "short"],
    *,
    dropna: bool = False,
) -> pd.Series:
    """Per-settlement funding cashflow of one position.

    Positive values mean you pay, negative mean you receive. A long
    position pays when the rate is positive (longs pay shorts) and
    receives when it is negative; a short position mirrors both.

    Parameters
    ----------
    rates : pd.Series
        Settled funding rates with a UTC DatetimeIndex, one entry per
        settlement, as decimals. The predicted next rate is a different
        concept and does not belong in this series.
    notional : float
        Position notional in quote currency. Strictly positive;
        direction comes from `side`, never from a sign here.
    side : {"long", "short"}
        The side of the position.
    dropna : bool, optional
        Drop NaN rates explicitly. Default False: NaN raises.

    Returns
    -------
    pd.Series
        Cashflow per settlement in quote currency, positive = you pay.
    """
    _validate_side(side)
    _validate_notional(notional)
    rates = _validated_rates(rates, "rates", dropna)
    sign = 1.0 if side == "long" else -1.0
    out = rates * notional * sign
    out.name = f"funding_cost_{side}"
    return out


def funding_differential(
    rates_a: pd.Series,
    rates_b: pd.Series,
    interval_hours_a: float | None = None,
    interval_hours_b: float | None = None,
    *,
    dropna: bool = False,
) -> pd.Series:
    """Per-hour-normalised funding gap between two venues.

    Venues settle at different cadences (8h standard, 4h and 1h exist),
    so raw rates are not comparable. Each series is divided by its
    settlement interval to a per-hour rate first; the difference is then
    taken on the timestamps the two series share.

    When the cadences differ, only the shared settlement times are
    compared and a warning says so; the faster venue's intermediate
    prints do not enter the gap. If the shared timestamps cover less
    than half of the shorter series, the function refuses: three common
    points are an anecdote, not a differential.

    Returns
    -------
    pd.Series
        ``rate_a/interval_a - rate_b/interval_b`` per shared timestamp,
        in per-hour units. Multiply by ``8760`` for the annualised gap.
    """
    a = _validated_rates(rates_a, "rates_a", dropna)
    b = _validated_rates(rates_b, "rates_b", dropna)
    ia = _infer_interval_hours(a, "rates_a", interval_hours_a)
    ib = _infer_interval_hours(b, "rates_b", interval_hours_b)

    common = a.index.intersection(b.index)
    shorter = min(len(a), len(b))
    if len(common) < _MIN_OVERLAP_SHARE * shorter:
        raise ValueError(
            f"Only {len(common)} shared timestamps against {shorter} in the "
            f"shorter series ({len(common) / shorter:.0%} coverage, floor is "
            f"{_MIN_OVERLAP_SHARE:.0%}). Not enough overlap to call this a "
            "differential."
        )
    if ia != ib:
        warnings.warn(
            f"Settlement cadences differ ({ia:g}h vs {ib:g}h); the gap is "
            f"computed on the {len(common)} shared settlement times only.",
            UserWarning,
            stacklevel=2,
        )

    gap = a.loc[common] / ia - b.loc[common] / ib
    gap.name = "funding_gap_per_hour"
    return gap


@dataclass(frozen=True)
class HedgeCarryResult(Explainable):
    """Net funding P/L of an internalised book plus its opposite-side hedge.

    Sign convention: `house_total` and `hedge_total` are costs (positive =
    that leg paid funding). `net_carry` is the economics of the pair:
    positive = the hedged position earned funding, negative = it bled.

    The per-settlement series for both legs are kept so the arithmetic
    can be audited by hand; the daily series and its dispersion are kept
    because a mean carry without its variability is a half-truth.
    """

    house_leg: pd.Series
    hedge_leg: pd.Series
    house_total: float
    hedge_total: float
    net_carry: float
    annualised_net_carry: float
    daily_net: pd.Series
    daily_std: float
    worst_day: float
    best_day: float
    span_days: float
    notes: tuple[str, ...]

    def summary(self) -> str:
        """The carry in plain English. Positive earns, negative bleeds."""
        verdict = "earned" if self.net_carry >= 0 else "bled"
        return (
            f"Over {self.span_days:.1f} days the house leg paid {self.house_total:,.2f} "
            f"and the hedge leg paid {self.hedge_total:,.2f} in funding (negative means "
            f"received). The hedged pair {verdict} {abs(self.net_carry):,.2f} net, "
            f"{self.annualised_net_carry:,.2f} annualised. Daily net carry varied with a "
            f"standard deviation of {self.daily_std:,.2f}; worst day {self.worst_day:,.2f}, "
            f"best day {self.best_day:,.2f}."
        )


def hedge_carry(
    house_rates: pd.Series,
    hedge_rates: pd.Series,
    notional: float,
    house_side: Literal["long", "short"],
    interval_hours_house: float | None = None,
    interval_hours_hedge: float | None = None,
    *,
    dropna: bool = False,
) -> HedgeCarryResult:
    """Net funding P/L of holding an internalised book and its hedge.

    `house_side` is the house's net exposure on its own venue; the hedge
    is the opposite side by construction. Example: users net long on the
    house venue means the house is effectively short its own book (it
    receives funding from longs when the house rate is positive) and
    long on the hedge venue (it pays when the hedge rate is positive).

    The two legs settle on their own schedules; there is no timestamp
    alignment, because none is needed for P/L. Each leg's cashflows are
    computed at its native cadence over the overlapping accrual window
    and summed. A settlement at time t pays for the interval that ends
    at t, so a leg's accrual window runs from its first stamp minus one
    interval to its last stamp; measuring on stamps instead would drop
    the first interval from every leg, a fencepost error worth a few
    percent on short windows. The invariant, enforced by a property
    test: the totals equal ``funding_leg_cost`` of each leg over that
    window, nothing more.

    Notes
    -----
    Before QuantLite 1.13 the daily series covered only the days on which
    the house leg had a settlement, so hedge cashflows on other days were
    dropped: ``net_carry`` of 530 came with a ``daily_net`` summing to 470.
    The daily series now spans the union of both legs' days and sums to
    ``net_carry``; ``daily_std``, ``worst_day`` and ``best_day`` follow from
    it.
    """
    _validate_side(house_side)
    house_leg = funding_leg_cost(house_rates, notional, house_side, dropna=dropna)
    hedge_leg = funding_leg_cost(hedge_rates, notional, _opposite(house_side), dropna=dropna)

    ih = _infer_interval_hours(house_leg, "house_rates", interval_hours_house)
    ig = _infer_interval_hours(hedge_leg, "hedge_rates", interval_hours_hedge)
    td_h = pd.Timedelta(hours=ih)
    td_g = pd.Timedelta(hours=ig)

    start = max(house_leg.index[0] - td_h, hedge_leg.index[0] - td_g)
    end = min(house_leg.index[-1], hedge_leg.index[-1])
    if end <= start:
        raise ValueError(
            "The two series' accrual windows do not overlap in time "
            f"(computed overlap [{start}, {end}])."
        )
    shorter_span = min(
        house_leg.index[-1] - house_leg.index[0] + td_h,
        hedge_leg.index[-1] - hedge_leg.index[0] + td_g,
    )
    overlap = end - start
    if overlap < _MIN_OVERLAP_SHARE * shorter_span:
        raise ValueError(
            f"Overlapping accrual window covers {overlap / shorter_span:.0%} "
            f"of the shorter series (floor is {_MIN_OVERLAP_SHARE:.0%}). Not "
            "enough shared history to call this a hedge."
        )

    # Keep the settlements whose full accrual interval lies inside the
    # overlap window.
    house_idx = pd.DatetimeIndex(house_leg.index)
    hedge_idx = pd.DatetimeIndex(hedge_leg.index)
    house_leg = house_leg[(house_idx - td_h >= start) & (house_idx <= end)]
    hedge_leg = hedge_leg[(hedge_idx - td_g >= start) & (hedge_idx <= end)]

    house_total = float(house_leg.sum())
    hedge_total = float(hedge_leg.sum())
    net_carry = -(house_total + hedge_total)

    span_days = (end - start).total_seconds() / 86400.0
    annualised = net_carry * 365.0 / span_days

    # Union of both legs' days, so that the daily series sums to net_carry.
    daily_cost = house_leg.resample("D").sum().add(
        hedge_leg.resample("D").sum(), fill_value=0.0
    )
    daily_net = -daily_cost
    daily_net.name = "daily_net_carry"

    notes: list[str] = []
    if len(daily_net) > 1:
        daily_std = float(daily_net.std(ddof=1))
    else:
        daily_std = float("nan")
        notes.append("Fewer than two full days in the window; daily dispersion is undefined.")

    return HedgeCarryResult(
        house_leg=house_leg,
        hedge_leg=hedge_leg,
        house_total=house_total,
        hedge_total=hedge_total,
        net_carry=net_carry,
        annualised_net_carry=annualised,
        daily_net=daily_net,
        daily_std=daily_std,
        worst_day=float(daily_net.min()),
        best_day=float(daily_net.max()),
        span_days=span_days,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class HedgeCostResult(Explainable):
    """All-in realised cost of one hedge leg over its rate series' span.

    `all_in_total` is funding plus round-trip taker fees plus slippage,
    in quote currency; positive = cost. `all_in_annualised_bps` restates
    it as annualised basis points of notional, which is the number to
    compare against the edge the hedge is protecting.
    """

    funding_total: float
    fees_total: float
    slippage_cost: float
    all_in_total: float
    all_in_annualised_bps: float
    span_days: float
    notes: tuple[str, ...]

    def summary(self) -> str:
        """The all-in cost in plain English."""
        return (
            f"Holding the hedge for {self.span_days:.1f} days cost {self.all_in_total:,.2f} "
            f"all in: {self.funding_total:,.2f} of funding, {self.fees_total:,.2f} of "
            f"round-trip fees, and {self.slippage_cost:,.2f} of slippage. That is "
            f"{self.all_in_annualised_bps:,.0f} basis points of notional per year, the "
            "number to set against the edge the hedge protects."
        )


def cumulative_hedge_cost(
    hedge_rates: pd.Series,
    notional: float,
    hedge_side: Literal["long", "short"],
    taker_fee_bps: float = 0.0,
    slippage_cost: float = 0.0,
    interval_hours: float | None = None,
    *,
    dropna: bool = False,
) -> HedgeCostResult:
    """All-in cost of holding a hedge over the rate series' accrual span.

    Funding legs plus round-trip taker fees (charged on entry and exit)
    plus a slippage estimate, for example from
    ``quantlite.crypto.exchange.slippage_estimate``. Fees and slippage
    are one-off; funding recurs, which is why short holding periods are
    fee-dominated and long ones are funding-dominated.

    The span used for annualisation is the accrual span: each settlement
    pays for the interval that ends at its stamp, so n settlements at an
    h-hour cadence cover n x h hours, not (n - 1) x h. With a constant
    rate this makes ``all_in_annualised_bps`` agree exactly with
    ``annualise_rate``.
    """
    if taker_fee_bps < 0 or not np.isfinite(taker_fee_bps):
        raise ValueError(f"taker_fee_bps must be non-negative, got {taker_fee_bps!r}")
    if slippage_cost < 0 or not np.isfinite(slippage_cost):
        raise ValueError(f"slippage_cost must be non-negative, got {slippage_cost!r}")

    leg = funding_leg_cost(hedge_rates, notional, hedge_side, dropna=dropna)
    funding_total = float(leg.sum())
    fees_total = 2.0 * (taker_fee_bps / 1e4) * notional
    all_in = funding_total + fees_total + slippage_cost

    hours = _infer_interval_hours(leg, "hedge_rates", interval_hours)
    accrual_start = leg.index[0] - pd.Timedelta(hours=hours)
    span_days = (leg.index[-1] - accrual_start).total_seconds() / 86400.0
    annualised_bps = (all_in / notional) * 1e4 * 365.0 / span_days

    return HedgeCostResult(
        funding_total=funding_total,
        fees_total=fees_total,
        slippage_cost=slippage_cost,
        all_in_total=all_in,
        all_in_annualised_bps=annualised_bps,
        span_days=span_days,
        notes=(),
    )
