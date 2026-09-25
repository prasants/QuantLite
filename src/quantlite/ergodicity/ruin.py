"""The ruin calculator: what leverage does to a single path, not to the average.

Peters' point, as a number you can put in a memo. An investor lives one
path through time, not the average across many parallel ones. Leverage
raises the average return in proportion, but it raises volatility drag
with the square, so past a certain leverage the average keeps rising
while the path that any one investor actually lives shrinks.

``ruin_check`` answers three questions for a return history and a
leverage:

- Does the typical path grow? The time-average (geometric) growth rate
  at this leverage, next to the ensemble (arithmetic) growth rate that
  a textbook would quote.
- Where does leverage stop helping? The growth-optimal leverage (Kelly)
  and the leverage above which time-average growth turns negative, both
  computed from the sample itself.
- How likely is ruin? The probability of falling to a chosen fraction
  of starting capital at any point within the horizon, estimated by a
  moving-block bootstrap of the actual returns so their fat tails and
  volatility clustering are kept, with a Wilson interval on the estimate
  and a normal model's answer alongside for comparison.

Ruin here means a first passage: touching the floor once is enough,
because in practice that is where the margin call, the redemption, or
the loss of nerve arrives. This module imports no pandas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize

from ..core.types import Explainable

__all__ = ["RuinReport", "ruin_check"]

MIN_OBS = 60


@dataclass(frozen=True)
class RuinReport(Explainable):
    """What a leverage does to the path an investor actually lives.

    Growth rates are annualised using ``freq``. Probabilities are over
    the ``horizon`` in periods. Leverages are multiples of capital.
    """

    leverage: float
    horizon: int
    ruin_level: float
    n_paths: int
    block_size: int
    borrow_rate: float
    freq: int
    n_obs: int
    prob_ruin: float
    prob_ruin_lower: float
    prob_ruin_upper: float
    prob_ruin_gaussian: float
    time_average_growth: float
    ensemble_growth: float
    growth_optimal_leverage: float
    zero_growth_leverage: float
    median_terminal_wealth: float
    p5_terminal_wealth: float
    worst_period_return: float
    verdict: str
    notes: tuple[str, ...]

    def __repr__(self) -> str:
        return (
            f"RuinReport(leverage={self.leverage:g}, prob_ruin={self.prob_ruin:.3f}, "
            f"time_average_growth={self.time_average_growth:.4f}, "
            f"zero_growth_leverage={self.zero_growth_leverage:.2f}, verdict={self.verdict!r})"
        )

    def summary(self) -> str:
        """The verdict, then the evidence, one sentence each."""
        floor = f"{self.ruin_level:.0%} of starting capital"
        parts = [
            self.verdict,
            (
                f"At {self.leverage:g}x, the typical path grows at {self.time_average_growth:+.1%} "
                f"a year; the average return, which no single investor earns, is "
                f"{self.ensemble_growth:+.1%} a year."
            ),
            (
                f"Chance of falling to {floor} within {self.horizon} periods: "
                f"{self.prob_ruin:.1%} (95% interval {self.prob_ruin_lower:.1%} to "
                f"{self.prob_ruin_upper:.1%}, from {self.n_paths:,} bootstrap paths). "
                f"A normal model with the same mean and volatility says {self.prob_ruin_gaussian:.1%}."
            ),
        ]
        if self.zero_growth_leverage > 0:
            parts.append(
                f"Growth is highest at {self.growth_optimal_leverage:.2f}x and turns negative "
                f"above {self.zero_growth_leverage:.2f}x."
            )
        else:
            parts.append("This return history does not grow at any positive leverage.")
        parts.append(
            f"After {self.horizon} periods the median path holds "
            f"{self.median_terminal_wealth:.2f} per 1.00 invested; one path in twenty holds "
            f"{self.p5_terminal_wealth:.2f} or less."
        )
        return " ".join(parts)


def _log_growth(r: np.ndarray, leverage: float, cost: float) -> float:
    """Mean log growth per period at a leverage; -inf if any period wipes out."""
    gross = 1.0 + leverage * r - cost * max(leverage - 1.0, 0.0)
    if np.any(gross <= 0.0):
        return -math.inf
    return float(np.mean(np.log(gross)))


def _leverage_bounds(r: np.ndarray) -> float:
    """The leverage at which the worst period in the sample wipes out capital."""
    worst = float(r.min())
    if worst >= 0.0:
        return 50.0
    return min(-1.0 / worst, 50.0)


def _growth_optimal(r: np.ndarray, cost: float) -> tuple[float, float]:
    """Growth-optimal leverage and the leverage where growth turns negative."""
    wipe = _leverage_bounds(r)
    upper = wipe * (1.0 - 1e-9)

    def neg(lev: float) -> float:
        g = _log_growth(r, lev, cost)
        return 1e10 if not math.isfinite(g) else -g

    res = optimize.minimize_scalar(neg, bounds=(0.0, upper), method="bounded",
                                   options={"xatol": 1e-10})
    kelly = float(res.x)
    if _log_growth(r, kelly, cost) <= 0.0:
        return 0.0, 0.0
    # Growth is concave in leverage; it is positive at the optimum and
    # falls to minus infinity at the wipe-out leverage, so it crosses zero
    # exactly once above the optimum.
    if _log_growth(r, upper, cost) > 0.0:
        return kelly, upper
    zero = optimize.brentq(lambda lev: _log_growth(r, lev, cost), kelly, upper, xtol=1e-12)
    return kelly, float(zero)


def _block_paths(r: np.ndarray, horizon: int, n_paths: int, block: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap paths of length ``horizon``."""
    n_blocks = math.ceil(horizon / block)
    starts = rng.integers(0, len(r) - block + 1, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_paths, -1)
    return np.asarray(r[idx[:, :horizon]], dtype=float)


def _ruin_and_terminal(paths: np.ndarray, leverage: float, cost: float,
                       ruin_level: float) -> tuple[np.ndarray, np.ndarray]:
    """First-passage ruin flags and terminal wealth for each path."""
    gross = 1.0 + leverage * paths - cost * max(leverage - 1.0, 0.0)
    wiped = gross <= 0.0
    # Once wealth reaches zero it stays there; clip before taking logs.
    log_gross = np.log(np.where(wiped, 1.0, gross))
    log_wealth = np.cumsum(log_gross, axis=1)
    wealth = np.exp(log_wealth)
    wiped_by = np.maximum.accumulate(wiped, axis=1)
    wealth = np.where(wiped_by, 0.0, wealth)
    ruined = np.any(wealth <= ruin_level, axis=1)
    return ruined, wealth[:, -1]


def _wilson(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def ruin_check(
    returns: Any,
    leverage: float = 1.0,
    *,
    horizon: int = 252,
    ruin_level: float = 0.5,
    borrow_rate: float = 0.0,
    freq: int = 252,
    n_paths: int = 10_000,
    block_size: int | None = None,
    seed: int | None = None,
    dropna: bool = False,
) -> RuinReport:
    """What leverage does to the path an investor actually lives.

    Parameters
    ----------
    returns : array-like
        Simple periodic returns of the unlevered position. At least 60.
    leverage : float
        Exposure as a multiple of capital (default 1). Must be positive;
        short exposure is not modelled here.
    horizon : int
        Periods to simulate (default 252, a trading year of daily data).
    ruin_level : float
        The floor, as a fraction of starting capital (default 0.5: losing
        half). Touching it once counts as ruin.
    borrow_rate : float
        Annual cost of borrowing the levered part of the position,
        charged per period on ``leverage - 1`` (default 0).
    freq : int
        Periods per year, for annualising growth and borrowing.
    n_paths : int
        Bootstrap paths (default 10,000).
    block_size : int, optional
        Block length for the moving-block bootstrap. Defaults to the
        square root of the sample length, at least 5, which keeps the
        short-run clustering of volatility.
    seed : int, optional
        Seed for reproducible paths.
    dropna : bool
        Drop NaN explicitly. Default False: NaN raises.

    Returns
    -------
    RuinReport
        The verdict, the growth rates, the leverage thresholds, the ruin
        probability with its interval, and a normal model's answer.

    Raises
    ------
    ValueError
        On fewer than 60 observations, NaN without ``dropna``, non-finite
        values, constant returns, a non-positive leverage, a ruin level
        outside (0, 1), or a block longer than the sample.
    """
    if not (math.isfinite(leverage) and leverage > 0.0):
        raise ValueError(f"leverage must be a positive multiple of capital, got {leverage!r}")
    if not (0.0 < ruin_level < 1.0):
        raise ValueError(f"ruin_level must lie strictly between 0 and 1, got {ruin_level!r}")
    if int(horizon) != horizon or horizon < 1:
        raise ValueError(f"horizon must be a positive integer number of periods, got {horizon!r}")
    if int(n_paths) != n_paths or n_paths < 100:
        raise ValueError(f"n_paths must be an integer of at least 100, got {n_paths!r}")
    if freq < 1:
        raise ValueError(f"freq must be at least 1 period per year, got {freq!r}")
    if not math.isfinite(borrow_rate) or borrow_rate < 0.0:
        raise ValueError(f"borrow_rate must be a non-negative annual rate, got {borrow_rate!r}")
    horizon, n_paths = int(horizon), int(n_paths)

    arr = np.asarray(returns, dtype=float).ravel()
    nan_mask = np.isnan(arr)
    if nan_mask.any():
        if not dropna:
            raise ValueError(
                f"returns contain {int(nan_mask.sum())} NaN value(s), first at position "
                f"{int(np.argmax(nan_mask))}. Pass dropna=True to drop them explicitly."
            )
        arr = arr[~nan_mask]
    if not np.isfinite(arr).all():
        raise ValueError("returns contain non-finite values.")
    n = len(arr)
    if n < MIN_OBS:
        raise ValueError(
            f"{n} observations is too few to bootstrap paths; at least {MIN_OBS} are needed."
        )
    if float(np.ptp(arr)) == 0.0:
        raise ValueError("returns are constant; there is no risk of ruin to estimate.")

    block = max(5, int(math.sqrt(n))) if block_size is None else int(block_size)
    if block < 1 or block > n:
        raise ValueError(f"block_size must lie between 1 and the sample length {n}, got {block_size!r}")

    notes: list[str] = []
    cost = borrow_rate / freq

    g_pp = _log_growth(arr, leverage, cost)
    time_avg = -1.0 if not math.isfinite(g_pp) else math.expm1(freq * g_pp)
    ens_pp = float(np.mean(leverage * arr - cost * max(leverage - 1.0, 0.0)))
    ensemble = (1.0 + ens_pp) ** freq - 1.0 if ens_pp > -1.0 else -1.0
    kelly, zero = _growth_optimal(arr, cost)
    worst = float(leverage * arr.min())

    rng = np.random.default_rng(seed)
    paths = _block_paths(arr, horizon, n_paths, block, rng)
    ruined, terminal = _ruin_and_terminal(paths, leverage, cost, ruin_level)
    k = int(ruined.sum())
    prob = k / n_paths
    lo, hi = _wilson(k, n_paths)

    mu, sd = float(np.mean(arr)), float(np.std(arr, ddof=1))
    gauss_paths = rng.normal(mu, sd, size=(n_paths, horizon))
    g_ruined, _ = _ruin_and_terminal(gauss_paths, leverage, cost, ruin_level)
    prob_gauss = float(g_ruined.mean())

    if worst <= -1.0:
        verdict = (
            f"Verdict: at {leverage:g}x, the worst period in this sample ({arr.min():.1%} "
            "unlevered) would have wiped out the account on its own."
        )
    elif time_avg < 0.0:
        verdict = (
            f"Verdict: at {leverage:g}x the typical path shrinks ({time_avg:+.1%} a year) "
            f"even though the average return is {ensemble:+.1%}. Growth turns negative above "
            f"{zero:.2f}x."
            if zero > 0 else
            f"Verdict: the typical path shrinks at any positive leverage ({time_avg:+.1%} a "
            f"year at {leverage:g}x)."
        )
    elif prob >= 0.05:
        verdict = (
            f"Verdict: the chance of falling to {ruin_level:.0%} of starting capital within "
            f"{horizon} periods is {prob:.0%}, though the typical path grows {time_avg:+.1%} a year."
        )
    else:
        verdict = (
            f"Verdict: the typical path grows {time_avg:+.1%} a year at {leverage:g}x, with a "
            f"{prob:.1%} chance of falling to {ruin_level:.0%} of starting capital within "
            f"{horizon} periods."
        )

    if zero > 0 and leverage > kelly and time_avg >= 0.0:
        notes.append(
            f"{leverage:g}x is above the growth-optimal {kelly:.2f}x: more risk for less growth."
        )
    if prob > 0 and prob_gauss < prob / 2:
        notes.append(
            "The normal model understates the chance of ruin by more than half; the "
            "difference is the sample's fat tails and clustering."
        )
    if horizon > n:
        notes.append(
            f"The horizon ({horizon}) is longer than the sample ({n}); each path reuses the "
            "same history, so rare events are no rarer in the paths than in the sample."
        )
    if k == 0:
        notes.append(
            f"No path out of {n_paths:,} reached the floor; the true probability is not zero, "
            f"only below about {hi:.2%} on this evidence."
        )

    return RuinReport(
        leverage=float(leverage),
        horizon=horizon,
        ruin_level=float(ruin_level),
        n_paths=n_paths,
        block_size=block,
        borrow_rate=float(borrow_rate),
        freq=int(freq),
        n_obs=n,
        prob_ruin=prob,
        prob_ruin_lower=lo,
        prob_ruin_upper=hi,
        prob_ruin_gaussian=prob_gauss,
        time_average_growth=float(time_avg),
        ensemble_growth=float(ensemble),
        growth_optimal_leverage=kelly,
        zero_growth_leverage=zero,
        median_terminal_wealth=float(np.median(terminal)),
        p5_terminal_wealth=float(np.percentile(terminal, 5)),
        worst_period_return=worst,
        verdict=verdict,
        notes=tuple(notes),
    )
