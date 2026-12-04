"""Antifragility framework: measuring what gains from disorder.

Fragile things break under stress. Robust things resist it.
Antifragile things get stronger. This module quantifies where
your portfolio sits on that spectrum.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from ..core.types import ResultDict

__all__ = [
    "antifragility_score",
    "convexity_score",
    "fourth_quadrant",
    "barbell_allocation",
    "lindy_estimate",
    "skin_in_game_score",
]


def _to_array(returns: ArrayLike) -> np.ndarray:
    """Convert input to a flat numpy array of floats."""
    arr = np.asarray(returns, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("returns must not be empty")
    return arr


def antifragility_score(returns: ArrayLike) -> float:
    """Measure antifragility via payoff convexity.

    Compares the average gain from positive shocks (above median)
    to the average loss from negative shocks (below median).
    Antifragile entities gain more from upside than they lose
    from downside of equal magnitude.

    Parameters
    ----------
    returns : array-like
        Simple period returns.

    Returns
    -------
    float
        Score > 0 indicates antifragility, < 0 indicates fragility,
        near 0 indicates robustness.
    """
    r = _to_array(returns)
    median = np.median(r)
    above = r[r > median]
    below = r[r < median]

    if above.size == 0 or below.size == 0:
        return 0.0

    avg_gain = np.mean(above - median)
    avg_loss = np.mean(median - below)

    if avg_loss == 0:
        return float(avg_gain)

    # Ratio of convex gain to concave loss, centred at 0
    return float((avg_gain / avg_loss) - 1.0)


def convexity_score(returns: ArrayLike, shocks: ArrayLike) -> float:
    """Measure payoff curvature across the distribution.

    Fits a second-order polynomial to (shock, return) pairs.
    Positive curvature = convex payoff = antifragile.

    Parameters
    ----------
    returns : array-like
        Observed returns (dependent variable).
    shocks : array-like
        Shock magnitudes (independent variable).

    Returns
    -------
    float
        Second-order coefficient of the fitted polynomial.
        Positive = convex, negative = concave.
    """
    r = _to_array(returns)
    s = _to_array(shocks)
    if r.size != s.size:
        raise ValueError("returns and shocks must have the same length")
    if r.size < 3:
        raise ValueError("Need at least 3 observations for curvature estimation")

    coeffs = np.polyfit(s, r, 2)
    return float(coeffs[0])


# The tail-to-body ratio below for normal returns: the mean absolute move
# in each outer tenth, summed, over the mean absolute move in the middle.
_Z90 = float(stats.norm.ppf(0.9))
_NORMAL_TAIL_BODY = float(2 * (stats.norm.pdf(_Z90) / 0.1) / (2 * (stats.norm.pdf(0) - stats.norm.pdf(_Z90)) / 0.8))


class FourthQuadrantResult(ResultDict):
    """The result of :func:`fourth_quadrant`, which explains itself."""

    def summary(self) -> str:
        return str(self["warning"])


def fourth_quadrant(returns: ArrayLike) -> FourthQuadrantResult:
    """Check returns for the fat tails of Taleb's Fourth Quadrant.

    The Fourth Quadrant is where fat tails meet complex payoffs, and
    statistical models fail. A return series can show the first half:
    excess kurtosis, and how much larger the tails' moves are than the
    body's. It cannot show the second, which depends on the exposure
    that produced the returns (options, leverage, other nonlinear
    positions). The flag is raised on fat tails; the explanation says
    what it can and cannot see.

    Parameters
    ----------
    returns : array-like
        Simple period returns.

    Returns
    -------
    FourthQuadrantResult
        A dict, which also explains itself, with keys: 'kurtosis'
        (excess), 'fat_tailed' (excess kurtosis above 1),
        'payoff_nonlinearity' (the outer tenths' mean absolute move, both
        tails summed, over the middle's: despite its name, a tail measure),
        'normal_benchmark' (that ratio for normal returns, about 6.3),
        'fourth_quadrant' (fat-tailed, with tails heavier than normal
        relative to the body), and 'warning' (the explanation).

    Notes
    -----
    Before QuantLite 1.12 'fourth_quadrant' also required
    'payoff_nonlinearity' above 2, which normal returns exceed threefold,
    so the test was on kurtosis alone. It now compares the ratio with its
    value for normal returns.

    Before QuantLite 1.13 'kurtosis' scaled by the sample standard deviation
    (ddof=1) but averaged the fourth power with divisor n, so it matched
    neither the population nor the bias-corrected convention: for 40 points
    it ran about 0.2 below the population excess kurtosis. It is now the
    population excess kurtosis, ``scipy.stats.kurtosis`` with its defaults.
    """
    r = _to_array(returns)

    # Population excess kurtosis, m4 / m2^2 - 3 (normal = 0); 0 for a constant series.
    n = r.size
    kurt = 0.0 if np.ptp(r) == 0 else float(stats.kurtosis(r))

    fat_tailed = kurt > 1.0

    # Tail-to-body ratio of absolute moves
    sorted_r = np.sort(r)
    tail_size = max(1, n // 10)
    left_tail = sorted_r[:tail_size]
    right_tail = sorted_r[-tail_size:]
    body = sorted_r[tail_size:-tail_size] if n > 2 * tail_size else sorted_r

    tail_impact = np.mean(np.abs(right_tail)) + np.mean(np.abs(left_tail))
    body_impact = np.mean(np.abs(body)) if body.size > 0 else 1.0
    nonlinearity = float(tail_impact / body_impact) if body_impact > 0 else 0.0

    in_fourth = bool(fat_tailed and nonlinearity > _NORMAL_TAIL_BODY)

    measured = (
        f"Excess kurtosis is {round(kurt, 1) + 0.0:.1f} (normal is 0), and the outer tenths move "
        f"{nonlinearity:.1f} times as much as the middle ({_NORMAL_TAIL_BODY:.1f} for normal returns)."
    )
    if in_fourth:
        warning = (
            f"Fat tails: the first half of the Fourth Quadrant. {measured} Whether it is the "
            "Fourth Quadrant also depends on how complex the payoff is, which returns cannot "
            "show; with options, leverage or other nonlinear exposure, standard models are "
            "unreliable here."
        )
    else:
        warning = (
            f"Not fat-tailed by this measure. {measured} Returns alone cannot rule out a "
            "complex payoff that has not yet met its tail."
        )

    return FourthQuadrantResult(
        kurtosis=kurt,
        fat_tailed=bool(fat_tailed),
        payoff_nonlinearity=nonlinearity,
        normal_benchmark=_NORMAL_TAIL_BODY,
        fourth_quadrant=in_fourth,
        warning=warning,
    )


class BarbellResult(ResultDict):
    """The result of :func:`barbell_allocation`, which explains itself."""

    def summary(self) -> str:
        return (
            f"{self['conservative_pct']:.0%} in the conservative leg and {self['aggressive_pct']:.0%} "
            f"in the aggressive one, rebalanced every period: a mean return of "
            f"{self['blended_arithmetic']:+.3%} a period, compounding at {self['blended_geometric']:+.3%}. "
            f"The worst period lost {-self['max_loss']:.2%}; the best tenth of periods averaged "
            f"{self['upside_capture']:+.2%}."
        )


def barbell_allocation(
    conservative_returns: ArrayLike,
    aggressive_returns: ArrayLike,
    conservative_pct: float = 0.9,
) -> BarbellResult:
    """Compute barbell allocation metrics.

    The barbell strategy allocates most capital to hyperconservative
    assets and a small fraction to hyperaggressive ones, with nothing
    in the mediocre middle.

    Parameters
    ----------
    conservative_returns : array-like
        Returns from the conservative leg.
    aggressive_returns : array-like
        Returns from the aggressive leg.
    conservative_pct : float
        Fraction allocated to conservative leg (default 0.9).

    Returns
    -------
    dict
        Keys: 'conservative_pct', 'aggressive_pct',
        'blended_arithmetic', 'blended_geometric',
        'max_loss' (worst-case single-period loss),
        'upside_capture' (mean of top 10% of blended returns).
    """
    c = _to_array(conservative_returns)
    a = _to_array(aggressive_returns)

    notes: list[str] = []
    min_len = min(c.size, a.size)
    if c.size != a.size:
        notes.append(
            f"The legs have different lengths ({c.size} and {a.size}); only the first {min_len} "
            "periods of each were used."
        )
    c = c[:min_len]
    a = a[:min_len]

    agg_pct = 1.0 - conservative_pct
    blended = conservative_pct * c + agg_pct * a

    arith = float(np.mean(blended))
    geo = float(np.expm1(np.mean(np.log1p(blended))))

    # Worst-case loss
    max_loss = float(np.min(blended))

    # Upside capture: mean of top 10%
    top_n = max(1, min_len // 10)
    sorted_b = np.sort(blended)
    upside = float(np.mean(sorted_b[-top_n:]))

    result = BarbellResult(
        conservative_pct=conservative_pct,
        aggressive_pct=agg_pct,
        blended_arithmetic=arith,
        blended_geometric=geo,
        max_loss=max_loss,
        upside_capture=upside,
    )
    if notes:
        result["notes"] = tuple(notes)
    return result


class LindyResult(ResultDict):
    """The result of :func:`lindy_estimate`, which explains itself."""

    def summary(self) -> str:
        age, c = self["age"], self["confidence"]
        return (
            f"Having lasted {age:g}, it has even odds of lasting another {self['median_remaining']:g}. "
            f"With {c:.0%} confidence it lasts at least another {self['lower_bound']:.3g}, and with "
            f"{c:.0%} confidence it is gone within another {self['upper_bound']:.3g}. Under this model "
            "the mean remaining life is infinite: a few survivors last almost forever."
        )


def lindy_estimate(age: float, confidence: float = 0.95) -> LindyResult:
    """Estimate remaining life using the Lindy effect.

    Models non-perishable entities (ideas, technologies, institutions)
    with a Pareto survival distribution (alpha = 1). Under this model:

        P(T > age + t | T > age) = age / (age + t)

    Key properties:

    * **Median remaining life** = age: even odds of lasting as long
      again. The mean is infinite for alpha = 1.
    * **Lower bound at confidence c**: the extra time *t* the entity
      survives with probability *c*. Solve ``age / (age + t) = c`` to
      get ``t = age * (1 - c) / c``.
    * **Upper bound at confidence c**: the extra time by which it has
      ended with probability *c*. Solve ``age / (age + t) = 1 - c`` to
      get ``t = age * c / (1 - c)``.

    Parameters
    ----------
    age : float
        Current age of the entity (in any consistent unit).
    confidence : float
        Confidence level for the bounds (default 0.95).

    Returns
    -------
    LindyResult
        A dict, which also explains itself, with keys: 'age',
        'median_remaining', 'expected_remaining' (kept for compatibility;
        it equals the median, since the mean is infinite),
        'lower_bound', 'upper_bound', 'total_expected' (age plus the
        median) and 'confidence'.

    Notes
    -----
    Before QuantLite 1.12 'lower_bound' held ``age * c / (1 - c)``, which
    is the upper bound: for an age of 10 at 95%, 190 more, a span the
    model gives a 5% chance of surviving. It is now the lower bound, 0.53
    in that example, and the old value is 'upper_bound'.
    """
    if age <= 0:
        raise ValueError("age must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    median_remaining = age
    lower_bound = age * (1.0 - confidence) / confidence
    upper_bound = age * confidence / (1.0 - confidence)

    return LindyResult(
        age=age,
        expected_remaining=median_remaining,
        lower_bound=float(lower_bound),
        total_expected=age + median_remaining,
        median_remaining=median_remaining,
        upper_bound=float(upper_bound),
        confidence=confidence,
    )


class SkinInGameResult(ResultDict):
    """The result of :func:`skin_in_game_score`, which explains itself."""

    def summary(self) -> str:
        return (
            f"Manager and fund returns correlate at {self['alignment']:.2f}. When the fund loses, the "
            f"manager's average loss is {self['downside_sharing']:.2f} times the fund's; when it gains, "
            f"the manager's average gain is {self['upside_asymmetry']:.2f} times the fund's. Composite "
            f"score {self['score']:.2f} out of 1, a weighted blend of the three, where 1 means the "
            "manager shares losses and gains in proportion."
        )


def skin_in_game_score(
    manager_returns: ArrayLike,
    fund_returns: ArrayLike,
    alignment_weight: float = 0.4,
    downside_weight: float = 0.4,
    asymmetry_weight: float = 0.2,
) -> SkinInGameResult:
    """Measure principal-agent alignment via payoff asymmetry.

    Compares the manager's exposure to downside vs upside relative
    to the fund.  A good score means the manager shares the pain.

    The composite score weights three components:

    * **Alignment** (default 0.4): correlation between manager and fund
      returns.  Are incentives actually correlated?
    * **Downside sharing** (default 0.4): when the fund loses, does the
      manager bleed proportionally?  This matters as much as alignment:
      asymmetric downside is the hallmark of agency problems.
    * **Upside asymmetry** (default 0.2): does the manager capture
      disproportionate upside?  A secondary check: some asymmetry is
      expected (performance fees), but extreme values signal misalignment.

    Parameters
    ----------
    manager_returns : array-like
        Returns experienced by the manager (compensation-adjusted).
    fund_returns : array-like
        Returns experienced by the fund investors.
    alignment_weight : float
        Weight for the alignment (correlation) component (default 0.4).
    downside_weight : float
        Weight for the downside-sharing component (default 0.4).
    asymmetry_weight : float
        Weight for the upside-asymmetry component (default 0.2).

    Returns
    -------
    dict
        Keys: 'alignment' (correlation), 'downside_sharing' (ratio of
        manager downside to fund downside), 'upside_asymmetry',
        'score' (composite: 1.0 = perfect alignment).

    Raises
    ------
    ValueError
        If the two series differ in length, or either is empty.

    Notes
    -----
    Before QuantLite 1.13 unequal series were cut to the shorter length
    without warning, which pairs each manager return with the wrong fund
    period. A series of 12 months against one of 10 silently dropped the
    last two months of the longer one.
    """
    m = _to_array(manager_returns)
    f = _to_array(fund_returns)
    if m.size != f.size:
        raise ValueError(
            f"manager_returns has {m.size} observations and fund_returns has {f.size}; "
            "they must cover the same periods. Align the two series before scoring."
        )

    # Correlation as alignment measure
    alignment = 0.0 if np.std(m) == 0 or np.std(f) == 0 else float(np.corrcoef(m, f)[0, 1])

    # Downside sharing: when fund loses, does the manager also lose?
    fund_down = f < 0
    if np.sum(fund_down) > 0:
        manager_down_exposure = np.mean(m[fund_down])
        fund_down_mean = np.mean(f[fund_down])
        downside_sharing = float(manager_down_exposure / fund_down_mean) if fund_down_mean != 0 else 0.0
    else:
        downside_sharing = 1.0

    # Upside asymmetry: does the manager capture disproportionate upside?
    fund_up = f > 0
    if np.sum(fund_up) > 0:
        manager_up_mean = np.mean(m[fund_up])
        fund_up_mean = np.mean(f[fund_up])
        upside_asymmetry = float(manager_up_mean / fund_up_mean) if fund_up_mean != 0 else 0.0
    else:
        upside_asymmetry = 1.0

    # Composite score: high alignment + high downside sharing + low upside asymmetry = good
    # Normalise to [0, 1] approximately
    score = (
        alignment * alignment_weight
        + min(downside_sharing, 1.0) * downside_weight
        + max(0, 1.0 - abs(upside_asymmetry - 1.0)) * asymmetry_weight
    )

    return SkinInGameResult(
        alignment=alignment,
        downside_sharing=downside_sharing,
        upside_asymmetry=upside_asymmetry,
        score=float(np.clip(score, 0, 1)),
    )
