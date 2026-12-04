"""Fixed-income pricing: bond price, duration, and yield to maturity."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "bond_price",
    "bond_duration",
    "bond_yield_to_maturity",
]


def bond_price(
    face_value: float,
    coupon_rate: float,
    market_rate: float,
    maturity: float,
    payments_per_year: int = 1,
) -> float:
    """Calculate the price of a coupon bond.

    Args:
        face_value: Par value of the bond.
        coupon_rate: Annual coupon rate.
        market_rate: Annual market discount rate.
        maturity: Years to maturity. May be fractional; the annuity formula
            is then evaluated at the fractional number of periods.
        payments_per_year: Coupon frequency (1=annual, 2=semi-annual).

    Returns:
        Present value of the bond.
    """
    coupon = face_value * coupon_rate / payments_per_year
    periods = maturity * payments_per_year
    rate = market_rate / payments_per_year

    # Closed-form annuity + principal PV
    if rate == 0:
        return coupon * periods + face_value
    pv_coupons = coupon * (1 - (1 + rate) ** (-periods)) / rate
    pv_face = face_value / (1 + rate) ** periods
    return float(pv_coupons + pv_face)


def bond_duration(
    face_value: float,
    coupon_rate: float,
    market_rate: float,
    maturity: float,
    payments_per_year: int = 1,
) -> float:
    """Compute Macaulay duration for a coupon bond.

    Args:
        face_value: Par value.
        coupon_rate: Annual coupon rate.
        market_rate: Annual market discount rate.
        maturity: Years to maturity. Accepts the same maturities as
            ``bond_price``, including fractional ones. When the number of
            periods (``maturity * payments_per_year``) is not a whole
            number, the duration is the analytic continuation that matches
            ``bond_price``: ``-(1 + i) dP/di`` over ``P``, with the
            period rate ``i``, converted to years.
        payments_per_year: Coupon frequency.

    Returns:
        Macaulay duration in years.

    Notes:
        Before QuantLite 1.13 a float maturity such as 2.5 raised
        ``TypeError`` although ``bond_price`` accepted it.
    """
    coupon = face_value * coupon_rate / payments_per_year
    periods = maturity * payments_per_year
    rate = market_rate / payments_per_year

    total_price = bond_price(face_value, coupon_rate, market_rate, maturity, payments_per_year)

    if abs(periods - round(periods)) < 1e-9:
        n = int(round(periods))
        weighted_sum = sum(
            (t / payments_per_year) * coupon / (1 + rate) ** t
            for t in range(1, n + 1)
        )
        weighted_sum += maturity * face_value / (1 + rate) ** n
        return weighted_sum / total_price

    # Fractional number of periods: -(1 + i) dP/di from the closed-form price.
    n_p = float(periods)
    if abs(rate) < 1e-8:
        # The limit as the rate goes to zero; the general formula cancels badly here.
        time_weighted = coupon * n_p * (n_p + 1) / 2 + face_value * n_p
    else:
        log_growth = np.log1p(rate)
        v_n = np.exp(-n_p * log_growth)
        one_minus_v_n = -np.expm1(-n_p * log_growth)
        d_annuity = n_p * v_n / (1 + rate) / rate - one_minus_v_n / rate**2
        d_price = coupon * d_annuity - face_value * n_p * v_n / (1 + rate)
        time_weighted = -(1 + rate) * d_price
    return time_weighted / (payments_per_year * total_price)


def bond_yield_to_maturity(
    face_value: float,
    coupon_rate: float,
    current_price: float,
    maturity: float,
    payments_per_year: int = 1,
    guess: float = 0.05,
    tol: float = 1e-7,
) -> float:
    """Solve for yield to maturity with a bracketing root finder.

    Searches annual yields in (-0.99, 100), that is from -99% to 10,000%,
    for the rate at which ``bond_price`` equals ``current_price``.

    Args:
        face_value: Par value.
        coupon_rate: Annual coupon rate.
        current_price: Observed market price.
        maturity: Years to maturity.
        payments_per_year: Coupon frequency.
        guess: Not used; kept so existing calls keep working.
        tol: Convergence tolerance on the yield.

    Returns:
        Yield to maturity as a decimal. It can be negative.

    Raises:
        ValueError: If no yield in (-0.99, 100) reprices the bond, for
            example when ``current_price`` is not positive or exceeds the
            price at a yield of -99%.

    Notes:
        Before QuantLite 1.13 the search was confined to [0, 1] and the
        answer was clamped there without warning: a 3-year 5% bond priced
        at 118.4 (a yield of -1%) returned 3e-61, which prices it at 115.0.
    """
    low, high = -0.99, 100.0

    def price_gap(y: float) -> float:
        return bond_price(face_value, coupon_rate, y, maturity, payments_per_year) - current_price

    # On a very long bond the discount factor at either end of the search is
    # beyond what a float holds. Pull each end in until its price is finite.
    while True:
        try:
            price_gap(low)
            break
        except OverflowError:
            low /= 2.0
    while True:
        try:
            price_gap(high)
            break
        except OverflowError:
            high /= 2.0

    gap_low, gap_high = price_gap(low), price_gap(high)
    if gap_low * gap_high > 0 or current_price <= 0:
        raise ValueError(
            f"No yield between {low:.0%} and {high:.0%} gives a price of {current_price}: "
            f"the bond is worth {gap_low + current_price:.6g} at {low:.0%} and "
            f"{gap_high + current_price:.6g} at {high:.0%}. Check the price, the face "
            "value and the maturity."
        )
    return float(brentq(price_gap, low, high, xtol=tol, rtol=1e-12, maxiter=500))
