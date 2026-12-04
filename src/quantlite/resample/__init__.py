"""Resampled backtesting: bootstrap methods for robust performance estimation.

Provides block and stationary bootstrap implementations, along with
convenience wrappers for computing confidence intervals on common
performance metrics such as Sharpe ratio and maximum drawdown.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from ..core.types import ResultDict

__all__ = [
    "BootstrapResult",
    "block_bootstrap",
    "stationary_bootstrap",
    "bootstrap_confidence_interval",
    "bootstrap_sharpe_distribution",
    "bootstrap_drawdown_distribution",
]


def block_bootstrap(
    returns: np.ndarray | Sequence[float],
    block_size: int,
    n_samples: int = 1000,
    seed: int | None = None,
) -> np.ndarray:
    """Moving-block bootstrap preserving autocorrelation.

    Resamples blocks of consecutive returns, each starting at a random
    position (so blocks may overlap; Kunsch, 1989), to generate
    synthetic return series that keep the serial dependence within each
    block.

    Parameters
    ----------
    returns : array-like
        Original return series.
    block_size : int
        Size of each block.
    n_samples : int
        Number of bootstrap samples to generate (default 1000).
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    numpy.ndarray
        Array of shape (n_samples, len(returns)).

    Raises
    ------
    ValueError
        If ``block_size`` is below 1 or exceeds the length of ``returns``.
    """
    if block_size < 1:
        raise ValueError(f"block_size must be at least 1, got {block_size!r}.")
    ret = np.asarray(returns, dtype=float)
    n = len(ret)
    rng = np.random.RandomState(seed)

    n_blocks = int(math.ceil(n / block_size))
    max_start = n - block_size

    if max_start < 0:
        raise ValueError("block_size must not exceed the length of returns.")

    result = np.empty((n_samples, n), dtype=float)
    for i in range(n_samples):
        starts = rng.randint(0, max_start + 1, size=n_blocks)
        pieces = [ret[s: s + block_size] for s in starts]
        sample = np.concatenate(pieces)[:n]
        result[i] = sample

    return result


def stationary_bootstrap(
    returns: np.ndarray | Sequence[float],
    avg_block_size: int,
    n_samples: int = 1000,
    seed: int | None = None,
) -> np.ndarray:
    """Stationary bootstrap with geometrically distributed block lengths.

    Better suited than the fixed-block bootstrap when the autocorrelation
    structure is unknown, as block lengths vary randomly.

    Parameters
    ----------
    returns : array-like
        Original return series.
    avg_block_size : int
        Average block size (the probability of ending a block at each
        step is 1 / avg_block_size).
    n_samples : int
        Number of bootstrap samples to generate (default 1000).
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    numpy.ndarray
        Array of shape (n_samples, len(returns)).
    """
    ret = np.asarray(returns, dtype=float)
    n = len(ret)
    rng = np.random.RandomState(seed)

    if avg_block_size < 1:
        raise ValueError("avg_block_size must be at least 1.")

    p = 1.0 / avg_block_size
    result = np.empty((n_samples, n), dtype=float)

    for i in range(n_samples):
        sample = np.empty(n, dtype=float)
        pos = 0
        idx = rng.randint(0, n)
        while pos < n:
            sample[pos] = ret[idx % n]
            pos += 1
            if rng.random() < p:
                idx = rng.randint(0, n)
            else:
                idx += 1
        result[i] = sample

    return result


class BootstrapResult(ResultDict):
    """A bootstrap confidence interval that explains itself.

    A dict with ``point_estimate``, ``ci_lower``, ``ci_upper`` and
    ``distribution`` (every resample's value), plus the settings that
    produced them: ``confidence``, ``method``, ``block_size`` and
    ``n_samples``.
    """

    def summary(self) -> str:
        label = getattr(self, "_label", None) or "The statistic"
        fmt = getattr(self, "_fmt", "{:.4g}")
        method = "moving-block" if self.get("method") == "block" else "stationary"
        size = self.get("block_size")
        text = (
            f"{label}: {fmt.format(self['point_estimate'])}, with a "
            f"{self.get('confidence', 0.95):.0%} bootstrap interval of "
            f"[{fmt.format(self['ci_lower'])}, {fmt.format(self['ci_upper'])}], from "
            f"{int(self.get('n_samples', len(self['distribution']))):,} {method} resamples"
        )
        text += f" in blocks of {'about ' if method == 'stationary' else ''}{size}." if size else "."
        low, high = self["ci_lower"], self["ci_upper"]
        if getattr(self, "_zero_matters", False) and low < 0 < high:
            text += " The interval includes zero: the data cannot rule out no effect at all."
        return text


def _labelled(result: BootstrapResult, label: str, fmt: str, zero_matters: bool) -> BootstrapResult:
    object.__setattr__(result, "_label", label)
    object.__setattr__(result, "_fmt", fmt)
    object.__setattr__(result, "_zero_matters", zero_matters)
    return result


def bootstrap_confidence_interval(
    returns: np.ndarray | Sequence[float],
    metric_fn: Callable[[np.ndarray], float],
    n_samples: int = 1000,
    confidence: float = 0.95,
    method: str = "block",
    block_size: int | None = None,
    seed: int | None = None,
) -> BootstrapResult:
    """Confidence interval for any metric via bootstrap.

    Parameters
    ----------
    returns : array-like
        Original return series.
    metric_fn : callable
        Function that takes a returns array and returns a float metric.
    n_samples : int
        Number of bootstrap samples (default 1000).
    confidence : float
        Confidence level (default 0.95).
    method : str
        Bootstrap method: "block" or "stationary" (default "block").
    block_size : int, optional
        Block size. Defaults to int(sqrt(len(returns))).
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    BootstrapResult
        A dict with keys:

        - ``point_estimate``: metric computed on original returns.
        - ``ci_lower``: lower bound of confidence interval.
        - ``ci_upper``: upper bound of confidence interval.
        - ``distribution``: array of bootstrap metric values.
        - ``confidence``, ``method``, ``block_size``, ``n_samples``: the
          settings used.

    Raises
    ------
    ValueError
        On an unknown method, a confidence outside (0, 1), fewer than one
        sample, or returns that contain NaN or infinite values.
    """
    if method not in ("block", "stationary"):
        raise ValueError(f"method must be 'block' or 'stationary', got {method!r}.")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie strictly between 0 and 1, got {confidence!r}.")
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples!r}.")
    ret = np.asarray(returns, dtype=float)
    if not np.isfinite(ret).all():
        raise ValueError("returns contain NaN or infinite values; drop or fill them first.")
    if block_size is None:
        block_size = max(1, int(math.sqrt(len(ret))))

    if method == "stationary":
        samples = stationary_bootstrap(ret, block_size, n_samples, seed)
    else:
        samples = block_bootstrap(ret, block_size, n_samples, seed)

    distribution = np.array([metric_fn(samples[i]) for i in range(n_samples)])
    point_estimate = float(metric_fn(ret))

    alpha = 1.0 - confidence
    ci_lower = float(np.percentile(distribution, 100 * alpha / 2))
    ci_upper = float(np.percentile(distribution, 100 * (1 - alpha / 2)))

    name = getattr(metric_fn, "__name__", "")
    label = "The statistic" if name in ("", "<lambda>") else name.replace("_", " ").strip().capitalize()
    return _labelled(
        BootstrapResult(
            point_estimate=point_estimate,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            distribution=distribution,
            confidence=confidence,
            method=method,
            block_size=int(block_size),
            n_samples=int(n_samples),
        ),
        label, "{:.4g}", zero_matters=False,
    )


def _sharpe(returns: np.ndarray, freq: int = 252) -> float:
    """Compute annualised Sharpe ratio from a returns array.

    Parameters
    ----------
    returns : numpy.ndarray
        Array of returns.
    freq : int
        Periods per year.

    Returns
    -------
    float
        Annualised Sharpe ratio.
    """
    if len(returns) < 2:
        return 0.0
    std = float(np.std(returns, ddof=1))
    if std < 1e-15:
        return 0.0
    return float(np.mean(returns) / std * math.sqrt(freq))


def _max_drawdown(returns: np.ndarray) -> float:
    """Compute maximum drawdown from a returns array.

    Parameters
    ----------
    returns : numpy.ndarray
        Array of returns.

    Returns
    -------
    float
        Maximum drawdown as a positive fraction.
    """
    cumret = np.cumprod(1.0 + returns)
    peak = np.maximum(np.maximum.accumulate(cumret), 1.0)
    dd = (peak - cumret) / peak
    return float(np.max(dd)) if len(dd) > 0 else 0.0


def bootstrap_sharpe_distribution(
    returns: np.ndarray | Sequence[float],
    n_samples: int = 1000,
    block_size: int | None = None,
    seed: int | None = None,
    *,
    freq: int = 252,
    confidence: float = 0.95,
) -> BootstrapResult:
    """Bootstrap confidence interval for the Sharpe ratio.

    Convenience wrapper around ``bootstrap_confidence_interval`` using
    the annualised Sharpe ratio as the metric.

    Parameters
    ----------
    returns : array-like
        Original return series.
    n_samples : int
        Number of bootstrap samples (default 1000).
    block_size : int, optional
        Block size for block bootstrap.
    seed : int, optional
        Random seed for reproducibility.
    freq : int
        Periods per year, for annualising (252 daily, 52 weekly, 12
        monthly). Earlier versions assumed daily data.
    confidence : float
        Confidence level (default 0.95).

    Returns
    -------
    BootstrapResult
        Same structure as ``bootstrap_confidence_interval``.
    """
    result = bootstrap_confidence_interval(
        returns, lambda r: _sharpe(r, freq), n_samples=n_samples, confidence=confidence,
        block_size=block_size, seed=seed,
    )
    return _labelled(result, "Sharpe ratio (annualised)", "{:.2f}", zero_matters=True)


def bootstrap_drawdown_distribution(
    returns: np.ndarray | Sequence[float],
    n_samples: int = 1000,
    block_size: int | None = None,
    seed: int | None = None,
    *,
    confidence: float = 0.95,
) -> BootstrapResult:
    """Bootstrap confidence interval for maximum drawdown.

    Convenience wrapper around ``bootstrap_confidence_interval`` using
    maximum drawdown as the metric.

    Parameters
    ----------
    returns : array-like
        Original return series.
    n_samples : int
        Number of bootstrap samples (default 1000).
    block_size : int, optional
        Block size for block bootstrap.
    seed : int, optional
        Random seed for reproducibility.
    confidence : float
        Confidence level (default 0.95).

    Returns
    -------
    BootstrapResult
        Same structure as ``bootstrap_confidence_interval``. Drawdowns are
        positive fractions.
    """
    result = bootstrap_confidence_interval(
        returns, _max_drawdown, n_samples=n_samples, confidence=confidence,
        block_size=block_size, seed=seed,
    )
    return _labelled(result, "Maximum drawdown", "{:.1%}", zero_matters=False)
