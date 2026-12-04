"""EVT-based Monte Carlo simulation.

Generates return scenarios using Generalised Pareto Distribution (GPD)
for the tails and empirical or normal distributions for the body.
This produces realistic fat-tailed scenario sets that respect the
observed tail behaviour of financial returns.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import stats

from ..core.types import ResultDict

__all__ = [
    "evt_tail_simulation",
    "parametric_tail_simulation",
    "historical_bootstrap_evt",
    "scenario_fan",
]


def _to_array(returns: np.ndarray | list[float]) -> np.ndarray:
    """Coerce to float64 array, dropping NaNs."""
    arr = np.asarray(returns, dtype=float)
    return arr[~np.isnan(arr)]


_MIN_EXCEEDANCES = 5


def _fit_gpd_tail(excesses: np.ndarray, label: str = "tail") -> tuple[float, float]:
    """Fit a GPD (location fixed at 0) to excesses over a threshold.

    Args:
        excesses: Amounts by which the observations beyond a threshold
            exceed it (all positive).
        label: Name of the tail, used in the error message.

    Returns:
        ``(shape, scale)``.

    Raises:
        ValueError: With fewer than five excesses, naming how many there
            were.
    """
    if len(excesses) < _MIN_EXCEEDANCES:
        raise ValueError(
            f"the {label} has {len(excesses)} observations beyond its threshold and a GPD fit "
            f"needs at least {_MIN_EXCEEDANCES}. Use a longer history or a larger alpha."
        )
    shape, _loc, scale = stats.genpareto.fit(excesses, floc=0)
    return float(shape), float(scale)


def _gpd_rvs(shape: float, scale: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """Vectorised GPD random variates using inverse CDF."""
    u = rng.random(size)
    if abs(shape) < 1e-10:
        return -scale * np.log(1 - u)
    return (scale / shape) * ((1 - u) ** (-shape) - 1)


def evt_tail_simulation(
    returns: np.ndarray | list[float],
    n_scenarios: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> np.ndarray:
    """Generate scenarios using fitted GPD for tails, empirical for body.

    The left and right tails (below the ``alpha`` and above the
    ``1 - alpha`` quantiles) are modelled with separate GPD fits to the
    excesses over each threshold. A tail draw is the threshold plus (right)
    or minus (left) a GPD excess. The body is sampled from the empirical
    distribution.

    Args:
        returns: Historical return series.
        n_scenarios: Number of scenarios to generate.
        alpha: Tail fraction on each side (default 5%).
        seed: Random seed for reproducibility.

    Returns:
        Array of shape ``(n_scenarios,)`` with simulated returns.

    Raises:
        ValueError: If the series is constant, or a tail has fewer than
            five observations beyond its threshold.

    Notes:
        Before QuantLite 1.13 the GPD was fitted to the whole loss sample
        and its draws were added to the tail quantile as if they were
        excesses over it, so the tails were far too heavy: on 20,000
        standard normal returns the simulated 1% quantile was -4.43 where
        -2.33 is right. A constant series, and a tail with fewer than five
        exceedances, used to be given shape 0 and scale 1.0 silently; both
        now raise.
    """
    arr = _to_array(returns)
    if arr.size == 0:
        raise ValueError("returns is empty after dropping NaNs; supply a return series.")
    if np.ptp(arr) == 0:
        raise ValueError(
            f"returns is constant ({arr[0]:g}), so there is no tail to fit. "
            "Supply a series with variation."
        )
    rng = np.random.default_rng(seed)

    lower_q = np.percentile(arr, alpha * 100)
    upper_q = np.percentile(arr, (1 - alpha) * 100)

    body = arr[(arr >= lower_q) & (arr <= upper_q)]

    # Fit a GPD to the excesses over each tail threshold
    left_shape, left_scale = _fit_gpd_tail(lower_q - arr[arr < lower_q], "left tail")
    right_shape, right_scale = _fit_gpd_tail(arr[arr > upper_q] - upper_q, "right tail")

    # Assign regions
    region_idx = rng.choice(3, size=n_scenarios, p=[alpha, 1 - 2 * alpha, alpha])

    left_mask = region_idx == 0
    body_mask = region_idx == 1
    right_mask = region_idx == 2

    n_left = int(left_mask.sum())
    n_body = int(body_mask.sum())
    n_right = int(right_mask.sum())

    result = np.empty(n_scenarios)

    if n_body > 0:
        result[body_mask] = rng.choice(body, size=n_body)
    if n_left > 0:
        exc = _gpd_rvs(left_shape, left_scale, n_left, rng)
        result[left_mask] = lower_q - exc
    if n_right > 0:
        exc = _gpd_rvs(right_shape, right_scale, n_right, rng)
        result[right_mask] = upper_q + exc

    return result


def parametric_tail_simulation(
    shape: float,
    scale: float,
    threshold: float,
    n_body: int | None,
    body_mean: float,
    body_std: float,
    n_scenarios: int = 10000,
    seed: int = 42,
) -> np.ndarray:
    """Simulate from explicit GPD parameters plus a normal body.

    The body is drawn from ``N(body_mean, body_std)`` truncated to
    ``[-threshold, threshold]``, so no probability piles up at the
    thresholds. Beyond each threshold the excess is a GPD draw. The
    probability of each tail is the body normal's own: the left tail has
    ``P(N < -threshold)`` and the right tail ``P(N > threshold)``, with
    no floor.

    Args:
        shape: GPD shape parameter (xi).
        scale: GPD scale parameter (sigma), positive.
        threshold: Tail threshold (positive, applied symmetrically).
        n_body: Has no effect and will be removed. Pass ``None``; any
            other value raises a FutureWarning.
        body_mean: Mean of the normal body.
        body_std: Standard deviation of the normal body, positive.
        n_scenarios: Number of scenarios.
        seed: Random seed.

    Returns:
        Array of ``n_scenarios`` simulated returns.

    Raises:
        ValueError: If ``threshold``, ``scale`` or ``body_std`` is not
            positive.

    Notes:
        Before QuantLite 1.13 the body was clipped to the thresholds, which
        put about 2.2% of the draws exactly on each threshold (threshold
        0.03, body standard deviation 0.015), and each tail had a floor of
        0.5% probability: at a 4-sigma threshold the normal gives 3.2e-5
        per tail and the simulation gave 0.0048.
    """
    if n_body is not None:
        warnings.warn(
            "n_body has no effect on parametric_tail_simulation and will be removed; "
            "pass n_body=None.",
            FutureWarning,
            stacklevel=2,
        )
    if threshold <= 0 or scale <= 0 or body_std <= 0:
        raise ValueError(
            f"threshold, scale and body_std must be positive, got threshold={threshold!r}, "
            f"scale={scale!r}, body_std={body_std!r}."
        )
    rng = np.random.default_rng(seed)

    p_left = float(stats.norm.cdf(-threshold, loc=body_mean, scale=body_std))
    p_right = float(stats.norm.sf(threshold, loc=body_mean, scale=body_std))

    u = rng.random(n_scenarios)
    left_mask = u < p_left
    right_mask = u > (1.0 - p_right)
    body_mask = ~left_mask & ~right_mask

    n_left = int(left_mask.sum())
    n_right = int(right_mask.sum())
    n_mid = int(body_mask.sum())

    result = np.empty(n_scenarios)

    if n_left > 0:
        exc = _gpd_rvs(shape, scale, n_left, rng)
        result[left_mask] = -threshold - exc
    if n_right > 0:
        exc = _gpd_rvs(shape, scale, n_right, rng)
        result[right_mask] = threshold + exc
    if n_mid > 0:
        a = (-threshold - body_mean) / body_std
        b = (threshold - body_mean) / body_std
        result[body_mask] = stats.truncnorm.rvs(
            a, b, loc=body_mean, scale=body_std, size=n_mid, random_state=rng,
        )

    return result


def historical_bootstrap_evt(
    returns: np.ndarray | list[float],
    n_scenarios: int = 10000,
    tail_fraction: float = 0.05,
    seed: int = 42,
) -> np.ndarray:
    """Hybrid bootstrap: empirical body, GPD-sampled tails.

    Bootstraps from the body of the distribution and uses GPD
    sampling for tail scenarios. This preserves the empirical
    centre while allowing tail extrapolation beyond observed data.

    Args:
        returns: Historical return series.
        n_scenarios: Number of scenarios.
        tail_fraction: Fraction of each tail (default 5%).
        seed: Random seed.

    Returns:
        Array of ``n_scenarios`` simulated returns.

    Raises:
        ValueError: On a constant series, or when either tail holds fewer
            than five observations beyond its threshold.
    """
    arr = _to_array(returns)
    rng = np.random.default_rng(seed)

    lower_q = np.percentile(arr, tail_fraction * 100)
    upper_q = np.percentile(arr, (1 - tail_fraction) * 100)

    body = arr[(arr >= lower_q) & (arr <= upper_q)]

    # Fit a GPD to each tail's excesses over its threshold. Too few points
    # in a tail raises: a default shape and scale would be an invention.
    if np.ptp(arr) == 0:
        raise ValueError("returns are constant; there is no tail to fit.")
    left_shape, left_scale = _fit_gpd_tail(lower_q - arr[arr < lower_q], "left tail")
    right_shape, right_scale = _fit_gpd_tail(arr[arr > upper_q] - upper_q, "right tail")

    region_idx = rng.choice(
        3, size=n_scenarios,
        p=[tail_fraction, 1 - 2 * tail_fraction, tail_fraction],
    )

    left_mask = region_idx == 0
    body_mask = region_idx == 1
    right_mask = region_idx == 2

    n_left = int(left_mask.sum())
    n_body = int(body_mask.sum())
    n_right = int(right_mask.sum())

    result = np.empty(n_scenarios)

    if n_body > 0:
        result[body_mask] = rng.choice(body, size=n_body)
    if n_left > 0:
        exc = _gpd_rvs(left_shape, left_scale, n_left, rng)
        result[left_mask] = lower_q - np.abs(exc)
    if n_right > 0:
        exc = _gpd_rvs(right_shape, right_scale, n_right, rng)
        result[right_mask] = upper_q + np.abs(exc)

    return result


class ScenarioFan(ResultDict):
    """The result of :func:`scenario_fan`, which explains itself."""

    def summary(self) -> str:
        parts = []
        for h in self["horizons"]:
            f = self["fans"][h]
            parts.append(
                f"over {h} periods, a median of {f['50']:+.1%}, with 90% of scenarios between "
                f"{f['5']:+.1%} and {f['95']:+.1%}"
            )
        return "Cumulative returns from the fat-tailed simulation: " + "; ".join(parts) + "."


def scenario_fan(
    returns: np.ndarray | list[float],
    horizons: list[int] | np.ndarray,
    n_scenarios: int = 5000,
    seed: int = 42,
) -> ScenarioFan:
    """Project return distributions at multiple horizons.

    For each horizon, simulates cumulative returns by drawing daily
    returns from an EVT-based model and compounding over the horizon.

    Args:
        returns: Daily return series.
        horizons: List of horizons in days (e.g. [1, 5, 21, 63, 252]).
        n_scenarios: Number of scenarios per horizon.
        seed: Random seed.

    Returns:
        Dictionary with keys:

        - ``"horizons"``: the input horizons
        - ``"percentiles"``: list of percentile levels [5, 25, 50, 75, 95]
        - ``"fans"``: dict mapping each horizon to a dict of
            ``{percentile: cumulative_return_value}``
        - ``"scenarios"``: dict mapping each horizon to the full
            array of cumulative returns
    """
    arr = _to_array(returns)
    horizons_list = list(horizons)

    max_horizon = max(horizons_list)
    total_draws = n_scenarios * max_horizon
    daily_scenarios = evt_tail_simulation(arr, n_scenarios=total_draws, seed=seed)

    percentile_levels = [5, 25, 50, 75, 95]
    fans = {}
    scenarios = {}

    for h in horizons_list:
        n_usable = (total_draws // h) * h
        if n_usable < n_scenarios * h:
            extra = evt_tail_simulation(
                arr, n_scenarios=n_scenarios * h, seed=seed + h,
            )
            block = extra[: n_scenarios * h].reshape(n_scenarios, h)
        else:
            block = daily_scenarios[: n_scenarios * h].reshape(n_scenarios, h)

        cum_returns = np.prod(1 + block, axis=1) - 1
        scenarios[h] = cum_returns

        fan = {}
        for p in percentile_levels:
            fan[str(p)] = float(np.percentile(cum_returns, p))
        fans[h] = fan

    return ScenarioFan(
        horizons=horizons_list,
        percentiles=percentile_levels,
        fans=fans,
        scenarios=scenarios,
    )
