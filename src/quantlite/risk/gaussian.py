"""What the data says about your tail, next to what a normal model would say.

Most risk tools assume returns are normally distributed because the
arithmetic is convenient. Markets are not. The gap between the two is
not a footnote; it is the risk. This module puts the two numbers side
by side, on every call, with the ratio between them: "Your 99% CVaR is
-6.8%. A normal model would have told you -3.1%. The normal model
understates your tail by 2.2x."

Four comparisons are available, all from the same mean and volatility
that a normal model would use:

- ``"var"``: the loss threshold at a given alpha.
- ``"cvar"``: the average loss beyond that threshold (expected shortfall).
- ``"sigma_move"``: how often a move of at least k standard deviations
  actually happens, against how often the normal says it should.
- ``"worst_loss"``: the average worst single-period return across
  windows of a given length, against the normal model's expectation.

The data's number is not adjusted, smoothed, or clamped. If a sample is
thinner-tailed than normal, the ratio comes back below one and says so.
This module imports no pandas; it sits on the score path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import integrate, stats

from ..core.types import Explainable
from .metrics import _evt_gpd_var

__all__ = ["VersusGaussian", "versus_gaussian"]

MIN_OBS = 30
_METRICS = ("var", "cvar", "sigma_move", "worst_loss")

# Below this many observations in the tail, a historical quantile is a
# handful of points; the EVT estimate takes over for VaR and CVaR notes
# the thinness.
_MIN_TAIL_OBS = 10


@dataclass(frozen=True)
class VersusGaussian(Explainable):
    """The data's tail number beside the normal model's, with the ratio.

    Attributes
    ----------
    metric : str
        ``"var"``, ``"cvar"``, ``"sigma_move"``, or ``"worst_loss"``.
    alpha : float
        Tail probability used for ``var`` and ``cvar`` (0.01 for 99%).
    k : float
        Threshold in standard deviations for ``sigma_move``.
    horizon : int
        Window length in periods for ``worst_loss``.
    n_obs : int
        Observations used after validation.
    fat_tail : float
        The data's number. A return (negative for a loss) for ``var``,
        ``cvar``, and ``worst_loss``; a frequency for ``sigma_move``.
    gaussian : float
        What a normal model with the sample's mean and volatility says.
    ratio : float
        ``fat_tail / gaussian``. Above one, the normal model understates
        the tail; below one, the sample is thinner-tailed than normal.
        NaN when the sample cannot resolve it, with a note saying why.
    method : str
        How the data's number was obtained.
    ci_lower, ci_upper, confidence : float
        Block-bootstrap interval on ``fat_tail`` when requested, else NaN.
    notes : tuple of str
        Caveats raised by the computation itself.
    """

    metric: str
    alpha: float
    k: float
    horizon: int
    n_obs: int
    fat_tail: float
    gaussian: float
    ratio: float
    mean: float
    volatility: float
    skewness: float
    excess_kurtosis: float
    method: str
    ci_lower: float = math.nan
    ci_upper: float = math.nan
    confidence: float = math.nan
    notes: tuple[str, ...] = ()

    def __repr__(self) -> str:
        return (
            f"VersusGaussian(metric={self.metric!r}, fat_tail={self.fat_tail:.4f}, "
            f"gaussian={self.gaussian:.4f}, ratio={self.ratio:.2f}, n={self.n_obs})"
        )

    def _verdict(self) -> str:
        if math.isnan(self.ratio):
            return "The ratio is unresolved in this sample."
        if abs(self.ratio - 1.0) <= 0.05:
            return "The normal model and the data agree here."
        if self.ratio > 1.0:
            return f"The normal model understates your tail by {self.ratio:.1f}x."
        return (
            "This sample is thinner-tailed than normal: the normal model "
            f"overstates the tail by {1.0 / self.ratio:.1f}x."
        )

    def summary(self) -> str:
        """The comparison in plain English."""
        level = f"{(1.0 - self.alpha):.0%}"
        if self.metric == "var":
            head = (
                f"Your {level} VaR is {self.fat_tail:.2%} per period. A normal model "
                f"would have told you {self.gaussian:.2%}."
            )
        elif self.metric == "cvar":
            head = (
                f"Your {level} CVaR (expected shortfall) is {self.fat_tail:.2%} per "
                f"period. A normal model would have told you {self.gaussian:.2%}."
            )
        elif self.metric == "sigma_move":
            count = int(round(self.fat_tail * self.n_obs))
            head = (
                f"Moves of at least {self.k:g} standard deviations occurred in "
                f"{self.fat_tail:.2%} of periods ({count:,} of {self.n_obs:,}). A normal "
                f"model says {self.gaussian:.3%}."
            )
        else:
            head = (
                f"Across {self.horizon}-period windows, the average worst single-period "
                f"return was {self.fat_tail:.2%}. A normal model with this mean and "
                f"volatility expects {self.gaussian:.2%}."
            )
        sample = (
            f"Sample: {self.n_obs:,} observations, volatility {self.volatility:.2%} per "
            f"period, skew {self.skewness:+.2f}, excess kurtosis {self.excess_kurtosis:.2f}."
        )
        parts = [head, self._verdict(), sample]
        if not math.isnan(self.ci_lower):
            parts.append(
                f"{self.confidence:.0%} bootstrap interval on the data's number: "
                f"[{self.ci_lower:.2%}, {self.ci_upper:.2%}]."
            )
        return " ".join(parts)


def _expected_max_of_normals(n: int) -> float:
    """E[max of n iid standard normals], by quadrature."""
    if n == 1:
        return 0.0

    def integrand(x: float) -> float:
        return float(x * n * stats.norm.pdf(x) * stats.norm.cdf(x) ** (n - 1))

    value, _ = integrate.quad(integrand, -np.inf, np.inf)
    return float(value)


def _fat_tail_number(
    arr: np.ndarray, metric: str, alpha: float, k: float, horizon: int
) -> tuple[float, str, list[str]]:
    """The data's number for one metric, with the method used and notes."""
    notes: list[str] = []
    n = len(arr)

    if metric == "var":
        tail_obs = int(math.floor(alpha * n))
        if tail_obs >= _MIN_TAIL_OBS:
            return float(np.percentile(arr, alpha * 100)), "historical", notes
        notes.append(
            f"Only {tail_obs} observations lie in the {alpha:.0%} tail, too few for a "
            "historical quantile; the VaR is an extreme-value (peaks-over-threshold) estimate."
        )
        return _evt_gpd_var(arr, alpha), "evt", notes

    if metric == "cvar":
        var = float(np.percentile(arr, alpha * 100))
        tail = arr[arr <= var]
        if len(tail) < _MIN_TAIL_OBS:
            notes.append(
                f"The {alpha:.0%} CVaR rests on {len(tail)} tail observations; "
                "treat it as indicative, not precise."
            )
        value = float(np.mean(tail)) if len(tail) else var
        return value, "historical", notes

    if metric == "sigma_move":
        mu, sigma = float(np.mean(arr)), float(np.std(arr, ddof=1))
        count = int(np.sum(np.abs(arr - mu) >= k * sigma))
        return count / n, "empirical frequency", notes

    # worst_loss: non-overlapping block minima over the most recent blocks.
    n_blocks = n // horizon
    if n_blocks < 1:
        raise ValueError(
            f"horizon ({horizon}) is longer than the sample ({n} observations); "
            "no complete window exists."
        )
    if n_blocks < 5:
        notes.append(
            f"Only {n_blocks} complete {horizon}-period window(s) in the sample; the "
            "average worst loss is a thin estimate."
        )
    blocks = arr[-(n_blocks * horizon):].reshape(n_blocks, horizon)
    return float(blocks.min(axis=1).mean()), "block minima", notes


def _gaussian_number(mu: float, sigma: float, metric: str, alpha: float, k: float, horizon: int) -> float:
    """What a normal model with this mean and volatility says."""
    if metric == "var":
        return mu + sigma * float(stats.norm.ppf(alpha))
    if metric == "cvar":
        z = float(stats.norm.ppf(alpha))
        return mu - sigma * float(stats.norm.pdf(z)) / alpha
    if metric == "sigma_move":
        return 2.0 * (1.0 - float(stats.norm.cdf(k)))
    return mu - sigma * _expected_max_of_normals(horizon)


def versus_gaussian(
    returns: Any,
    alpha: float = 0.01,
    metric: str = "cvar",
    *,
    k: float = 3.0,
    horizon: int = 252,
    with_ci: bool = False,
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int | None = None,
    dropna: bool = False,
) -> VersusGaussian:
    """Compare the data's tail to what a normal model would have said.

    Parameters
    ----------
    returns : array-like
        Simple periodic returns. At least 30 observations.
    alpha : float
        Tail probability for ``var`` and ``cvar``; 0.01 means the 99%
        level. Must lie strictly between 0 and 0.5.
    metric : str
        ``"var"``, ``"cvar"`` (default), ``"sigma_move"``, or
        ``"worst_loss"``.
    k : float
        Threshold in standard deviations for ``sigma_move`` (default 3).
    horizon : int
        Window length in periods for ``worst_loss`` (default 252).
    with_ci : bool
        Attach a block-bootstrap confidence interval to the data's
        number. Slow for ``var`` on small samples, where each resample
        refits a Generalised Pareto Distribution.
    confidence, n_bootstrap, seed
        Bootstrap settings, used only when ``with_ci`` is True.
    dropna : bool
        Drop NaN explicitly. Default False: NaN raises.

    Returns
    -------
    VersusGaussian
        Both numbers, the ratio, the sample moments, and an
        :meth:`~VersusGaussian.explain` method.

    Raises
    ------
    ValueError
        On an unknown metric, an alpha outside (0, 0.5), fewer than 30
        observations, NaN without ``dropna``, non-finite values,
        constant returns, or a ``worst_loss`` horizon longer than the
        sample. For ``var`` with fewer than 10 observations in the tail,
        also when fewer than 10 losses exceed the 90th percentile of
        losses (a sample of about 100 or more is needed), because the
        peaks-over-threshold estimate cannot be fitted.
    """
    if metric not in _METRICS:
        raise ValueError(f"metric must be one of {_METRICS}, got {metric!r}")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must lie strictly between 0 and 0.5, got {alpha!r}")
    if not (k > 0 and math.isfinite(k)):
        raise ValueError(f"k must be a positive number of standard deviations, got {k!r}")
    if int(horizon) != horizon or horizon < 1:
        raise ValueError(f"horizon must be a positive integer number of periods, got {horizon!r}")
    horizon = int(horizon)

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
            f"{n} observations is too few to compare tails; at least {MIN_OBS} are needed, "
            "and the comparison only becomes informative well beyond that."
        )

    mu = float(np.mean(arr))
    sigma = float(np.std(arr, ddof=1))
    # Peak-to-peak is exact where a floating-point std of identical values
    # is a rounding residue of order 1e-19.
    if sigma <= 0.0 or float(np.ptp(arr)) == 0.0:
        raise ValueError("returns are constant; there is no tail to compare.")

    fat, method, notes = _fat_tail_number(arr, metric, alpha, k, horizon)
    gauss = _gaussian_number(mu, sigma, metric, alpha, k, horizon)

    if metric == "sigma_move":
        if fat == 0.0:
            notes.append(
                f"No move of {k:g} standard deviations or more in {n:,} observations. "
                f"The sample can only say the frequency is below {1.0 / n:.3%}, against "
                f"the normal model's {gauss:.3%}; the ratio is unresolved, not zero."
            )
            ratio = math.nan
        else:
            ratio = fat / gauss
    elif gauss >= 0.0 or fat >= 0.0:
        notes.append(
            "At this level the threshold is not a loss for one of the two models, so "
            "the ratio has no meaning; compare the raw numbers instead."
        )
        ratio = math.nan
    else:
        ratio = fat / gauss

    if not math.isnan(ratio) and ratio < 1.0:
        notes.append(
            "The data are thinner-tailed than normal in this sample. That is reported "
            "as found; it is not clamped to one."
        )

    ci_lower = ci_upper = conf_out = math.nan
    if with_ci:
        from ..resample import bootstrap_confidence_interval

        def metric_fn(sample: np.ndarray) -> float:
            return _fat_tail_number(sample, metric, alpha, k, horizon)[0]

        ci = bootstrap_confidence_interval(
            arr, metric_fn, n_samples=n_bootstrap, confidence=confidence, seed=seed
        )
        ci_lower, ci_upper, conf_out = ci["ci_lower"], ci["ci_upper"], confidence

    return VersusGaussian(
        metric=metric,
        alpha=alpha,
        k=k,
        horizon=horizon,
        n_obs=n,
        fat_tail=fat,
        gaussian=gauss,
        ratio=ratio,
        mean=mu,
        volatility=sigma,
        skewness=float(stats.skew(arr)),
        excess_kurtosis=float(stats.kurtosis(arr)),
        method=method,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        confidence=conf_out,
        notes=tuple(notes),
    )
