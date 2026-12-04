"""Ergodicity economics: time-average vs ensemble-average growth rates.

Most of finance assumes ergodicity (time average = ensemble average).
Real markets are non-ergodic: what happens to the average person is
not what happens to any particular person over time.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from ..core.types import ResultDict

__all__ = [
    "RuinReport",
    "ruin_check",
    "time_average",
    "ensemble_average",
    "ergodicity_gap",
    "kelly_fraction",
    "leverage_effect",
    "geometric_mean_dominance",
]


def _to_array(returns: ArrayLike) -> np.ndarray:
    """Convert input to a flat numpy array of floats."""
    arr = np.asarray(returns, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("returns must not be empty")
    return arr


def time_average(returns: ArrayLike) -> float:
    """Compute the time-average (geometric mean) growth rate.

    This is the growth rate experienced by a single individual
    over many periods: the only rate that matters for wealth dynamics.

    Parameters
    ----------
    returns : array-like
        Simple period returns (e.g. 0.05 for 5%).

    Returns
    -------
    float
        Geometric mean growth rate per period.
    """
    r = _to_array(returns)
    log_growth = np.mean(np.log1p(r))
    return float(np.expm1(log_growth))


def ensemble_average(returns: ArrayLike) -> float:
    """Compute the ensemble-average (arithmetic mean) growth rate.

    This is what textbooks report and what misleads: the average
    across many parallel realisations at a single point in time.

    Parameters
    ----------
    returns : array-like
        Simple period returns.

    Returns
    -------
    float
        Arithmetic mean return per period.
    """
    r = _to_array(returns)
    return float(np.mean(r))


def ergodicity_gap(returns: ArrayLike) -> float:
    """Compute the gap between ensemble and time averages.

    A large positive gap means the strategy looks good on paper
    (ensemble average) but is dangerous for any individual over time.

    Parameters
    ----------
    returns : array-like
        Simple period returns.

    Returns
    -------
    float
        ensemble_average - time_average. Positive means non-ergodic danger.
    """
    return ensemble_average(returns) - time_average(returns)


def kelly_fraction(returns: ArrayLike, risk_free: float = 0.0) -> float:
    """Compute the Kelly fraction: the leverage that maximises log growth.

    The Kelly criterion (Kelly, 1956) maximises the expected logarithmic
    growth rate of wealth over the sample:

        f* = argmax_f  E[log(1 + f * (r - r_f))]

    The search covers every leverage at which wealth stays positive in
    every period of the sample: from ``-1 / max(r - r_f)`` to
    ``1 / -min(r - r_f)``. Log growth is concave on that interval, so the
    maximum is unique.

    Parameters
    ----------
    returns : array-like
        Simple period returns.
    risk_free : float
        Risk-free rate per period (default 0).

    Returns
    -------
    float
        Optimal fraction of capital to deploy. Can be < 0 (short) or > 1
        (leveraged). ``inf`` if no period loses and the mean is positive,
        ``-inf`` if no period gains and the mean is negative: the sample
        then sets no limit. 0.0 if every excess return is zero.

    Notes
    -----
    Before QuantLite 1.13 the search stopped at 3.0 (and at -0.5), and a
    result on that edge was returned as though it were the optimum: a
    low-volatility asset whose growth-optimal leverage is 19 reported 3.
    """
    from scipy.optimize import minimize_scalar

    r = _to_array(returns)
    excess = r - risk_free
    if not np.any(excess != 0):
        return 0.0
    worst, best = float(np.min(excess)), float(np.max(excess))
    if worst >= 0:
        return math.inf
    if best <= 0:
        return -math.inf
    # Wealth stays positive strictly inside (lower, upper).
    lower, upper = -1.0 / best, -1.0 / worst
    margin = 1e-9 * (upper - lower)

    def neg_expected_log_growth(f: float) -> float:
        return -float(np.mean(np.log1p(f * excess)))

    result = minimize_scalar(
        neg_expected_log_growth, bounds=(lower + margin, upper - margin), method="bounded",
        options={"xatol": 1e-10 * max(1.0, upper - lower), "maxiter": 1000},
    )
    return float(result.x)


def leverage_effect(
    returns: ArrayLike,
    leverages: list[float] | None = None,
) -> dict[float, float]:
    """Show how leverage affects time-average growth rate.

    Demonstrates why 2x or 3x leverage can destroy wealth even when
    the underlying has positive expected returns: volatility drag
    compounds geometrically.

    Parameters
    ----------
    returns : array-like
        Simple period returns of the underlying.
    leverages : list of float, optional
        Leverage multiples to evaluate (default [1, 2, 3, 5]).

    Returns
    -------
    dict
        Mapping of leverage multiple to time-average growth rate.
    """
    if leverages is None:
        leverages = [1.0, 2.0, 3.0, 5.0]

    r = _to_array(returns)
    result = {}
    for lev in leverages:
        leveraged = lev * r
        # If any period wipes out capital (return <= -100%), growth is -100%
        if np.any(leveraged <= -1.0):
            result[lev] = -1.0
        else:
            log_growth = np.mean(np.log1p(leveraged))
            result[lev] = float(np.expm1(log_growth))
    return result


class DominanceResult(ResultDict):
    """The result of :func:`geometric_mean_dominance`, which explains itself."""

    def summary(self) -> str:
        a, b = self["g_mean_a"], self["g_mean_b"]
        text = f"A compounds at {a:+.3%} a period and B at {b:+.3%}, a margin of {self['margin']:.3%}."
        p = self.get("p_value", float("nan"))
        if isinstance(p, float) and not math.isnan(p):
            winner = self["dominant"]
            n, ahead = self["n_paired"], self["periods_a_ahead"]
            if ahead in (0, n) and winner != "neither":
                return text + f" {winner} was ahead in every one of the {n:,} periods."
            text += f" A was ahead in {ahead:,} of the {n:,} periods."
            if p < 0.05:
                text += (
                    f" Paired period by period, {winner}'s lead is unlikely to be luck (p = {p:.2g})."
                )
            else:
                text += (
                    f" Paired period by period, the lead is within what luck produces "
                    f"(p = {p:.2f}): neither can be said to dominate."
                )
        else:
            text += (
                " The two series have different lengths, so they cannot be paired, and this "
                "compares point estimates only."
            )
        return text


def geometric_mean_dominance(
    returns_a: ArrayLike,
    returns_b: ArrayLike,
) -> DominanceResult:
    """Compare the geometric mean growth of two strategies, with a paired test.

    ``dominant`` names whichever compounds faster in the sample. When the
    two series have the same length, taken to mean the same periods, a
    paired t-test on the per-period difference in log growth says whether
    that lead could be luck.

    Parameters
    ----------
    returns_a : array-like
        Simple period returns for strategy A.
    returns_b : array-like
        Simple period returns for strategy B.

    Returns
    -------
    DominanceResult
        A dict, which also explains itself, with keys 'g_mean_a',
        'g_mean_b', 'dominant' ('A', 'B', or 'neither'), 'margin'
        (absolute difference), and, for paired series, 't_statistic',
        'p_value' (two-sided), 'n_paired' and 'periods_a_ahead' (periods
        in which A's return beat B's); NaN and 0 otherwise.

    Notes
    -----
    The paired test assumes the period differences are independent; with
    strong autocorrelation its p-value is too small.
    """
    g_a = time_average(returns_a)
    g_b = time_average(returns_b)
    margin = abs(g_a - g_b)

    if g_a > g_b:
        dominant = "A"
    elif g_b > g_a:
        dominant = "B"
    else:
        dominant = "neither"

    a, b = _to_array(returns_a), _to_array(returns_b)
    t_stat, p_value, n_paired, ahead = float("nan"), float("nan"), 0, 0
    if len(a) == len(b) and len(a) >= 3:
        diff = np.log1p(a) - np.log1p(b)
        ahead = int(np.sum(diff > 0))
        sd = float(np.std(diff, ddof=1))
        n_paired = len(diff)
        if sd > 0:
            t_stat = float(np.mean(diff) / (sd / math.sqrt(n_paired)))
            p_value = float(2.0 * stats.t.sf(abs(t_stat), df=n_paired - 1))
        else:
            t_stat, p_value = (0.0, 1.0) if np.mean(diff) == 0 else (math.copysign(math.inf, np.mean(diff)), 0.0)

    return DominanceResult(
        g_mean_a=g_a,
        g_mean_b=g_b,
        dominant=dominant,
        margin=margin,
        t_statistic=t_stat,
        p_value=p_value,
        n_paired=n_paired,
        periods_a_ahead=ahead,
    )


from .ruin import RuinReport, ruin_check  # noqa: E402
