"""Regime-conditional risk analytics.

Computes VaR, CVaR, and summary statistics broken down by market regime.
Also estimates transition risk (probability of moving to worse regimes).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..core.types import ResultDict

__all__ = [
    "regime_conditional_var",
    "regime_conditional_cvar",
    "regime_risk_summary",
    "regime_transition_risk",
]


def _to_array(returns: np.ndarray | pd.Series | list[float]) -> np.ndarray:
    """Coerce returns to a float64 array (NaNs kept)."""
    return np.asarray(returns, dtype=float)


def _to_regime_array(
    regimes: np.ndarray | pd.Series | list[Any],
) -> np.ndarray:
    """Coerce regimes to a numpy array."""
    return np.asarray(regimes)


def _aligned(
    returns: np.ndarray | pd.Series | list[float],
    regimes: np.ndarray | pd.Series | list[Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (returns, regimes) with NaN returns dropped from both together.

    The lengths are checked before anything is dropped, so a missing value
    is never reported as a length mismatch.

    Raises:
        ValueError: If returns and regimes have different lengths.
    """
    arr = _to_array(returns)
    reg = _to_regime_array(regimes)
    if len(arr) != len(reg):
        raise ValueError(
            f"returns ({len(arr)}) and regimes ({len(reg)}) must have the same length"
        )
    keep = ~np.isnan(arr)
    return arr[keep], reg[keep]


def regime_conditional_var(
    returns: np.ndarray | pd.Series | list[float],
    regimes: np.ndarray | pd.Series | list[Any],
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute Value at Risk separately for each regime.

    For each unique regime label, the historical VaR is computed at the
    given confidence level using only observations belonging to that regime.

    A NaN return is dropped together with its regime label.

    Args:
        returns: Simple periodic returns.
        regimes: Regime labels, same length as *returns*.
        alpha: Significance level (0.05 = 95% VaR).

    Returns:
        Dictionary mapping regime labels (as strings) to VaR values
        (negative floats representing losses).

    Raises:
        ValueError: If *returns* and *regimes* have different lengths.
    """
    arr, reg = _aligned(returns, regimes)

    result: dict[str, float] = {}
    for label in np.unique(reg):
        mask = reg == label
        regime_returns = arr[mask]
        if len(regime_returns) < 2:
            result[str(label)] = float("nan")
        else:
            result[str(label)] = float(np.percentile(regime_returns, alpha * 100))
    return result


def regime_conditional_cvar(
    returns: np.ndarray | pd.Series | list[float],
    regimes: np.ndarray | pd.Series | list[Any],
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute Conditional Value at Risk (Expected Shortfall) per regime.

    For each regime, CVaR is the mean of returns below the VaR threshold.
    A NaN return is dropped together with its regime label.

    Args:
        returns: Simple periodic returns.
        regimes: Regime labels, same length as *returns*.
        alpha: Significance level (0.05 = 95% CVaR).

    Returns:
        Dictionary mapping regime labels (as strings) to CVaR values.

    Raises:
        ValueError: If *returns* and *regimes* have different lengths.
    """
    arr, reg = _aligned(returns, regimes)

    result: dict[str, float] = {}
    for label in np.unique(reg):
        mask = reg == label
        regime_returns = arr[mask]
        if len(regime_returns) < 2:
            result[str(label)] = float("nan")
        else:
            var_threshold = float(np.percentile(regime_returns, alpha * 100))
            tail = regime_returns[regime_returns <= var_threshold]
            if len(tail) == 0:
                result[str(label)] = var_threshold
            else:
                result[str(label)] = float(np.mean(tail))
    return result


def regime_risk_summary(
    returns: np.ndarray | pd.Series | list[float],
    regimes: np.ndarray | pd.Series | list[Any],
    alpha: float = 0.05,
    *,
    freq: int = 252,
) -> dict[str, dict[str, float]]:
    """One-call risk summary per regime, plus overall.

    Computes VaR, CVaR, annualised volatility, skewness, and kurtosis
    for each regime and for the full sample. A NaN return is dropped
    together with its regime label.

    Args:
        returns: Simple periodic returns.
        regimes: Regime labels, same length as *returns*.
        alpha: Significance level for VaR and CVaR.
        freq: Periods per year, used to annualise the volatility (252 for
            daily data, 12 for monthly).

    Returns:
        Dictionary of dictionaries. Outer keys are regime labels plus
        ``"overall"``. Inner keys: ``"var"``, ``"cvar"``, ``"volatility"``,
        ``"skewness"``, ``"kurtosis"``, ``"count"``. ``"volatility"`` is
        annualised (the standard deviation per period times
        ``sqrt(freq)``), whereas ``regimes.conditional.conditional_metrics``
        reports it per period. ``"kurtosis"`` is excess kurtosis (0 for a
        normal distribution).

    Raises:
        ValueError: If returns and regimes differ in length, or ``freq`` is
            below 1.
    """
    if freq < 1:
        raise ValueError(f"freq must be a positive number of periods per year, got {freq}.")
    arr, reg = _aligned(returns, regimes)

    def _compute_stats(r: np.ndarray) -> dict[str, float]:
        if len(r) < 2:
            return {
                "var": float("nan"),
                "cvar": float("nan"),
                "volatility": float("nan"),
                "skewness": float("nan"),
                "kurtosis": float("nan"),
                "count": float(len(r)),
            }
        var_val = float(np.percentile(r, alpha * 100))
        tail = r[r <= var_val]
        cvar_val = float(np.mean(tail)) if len(tail) > 0 else var_val
        return {
            "var": var_val,
            "cvar": cvar_val,
            "volatility": float(np.std(r, ddof=1) * np.sqrt(freq)),
            "skewness": float(stats.skew(r)),
            "kurtosis": float(stats.kurtosis(r)),
            "count": float(len(r)),
        }

    result: dict[str, dict[str, float]] = {}
    for label in np.unique(reg):
        mask = reg == label
        result[str(label)] = _compute_stats(arr[mask])
    result["overall"] = _compute_stats(arr)
    return result


class TransitionRiskResult(ResultDict):
    """The result of :func:`regime_transition_risk`, which explains itself."""

    def summary(self) -> str:
        worse = getattr(self, "_worse", None)
        if worse is not None and not worse:
            return "No regime counts as worse than the current one, so there is nothing to enter."
        return (
            f"From regime {getattr(self, '_current', '?')}, the chance of having entered a worse regime "
            f"is {self['1_step']:.1%} within 1 step, {self['5_step']:.1%} within 5 and "
            f"{self['21_step']:.1%} within 21."
        )


def regime_transition_risk(
    transition_matrix: np.ndarray,
    current_regime: int,
    worse_regimes: list[int] | None = None,
) -> TransitionRiskResult:
    """Probability of entering a worse regime within 1, 5 and 21 steps.

    By default, regimes with lower indices are considered "worse"
    (matching the convention where regime 0 = crisis, sorted by mean
    return). Override with *worse_regimes*.

    Args:
        transition_matrix: Row-stochastic transition matrix of shape
            ``(n_regimes, n_regimes)``.
        current_regime: Index of the current regime.
        worse_regimes: Indices of regimes considered "worse". Defaults to
            all regimes with index less than *current_regime*.

    Returns:
        A dict, which also explains itself, with keys ``"1_step"``,
        ``"5_step"`` and ``"21_step"``: the probability of having entered
        a worse regime at any point within that many steps.

    Notes:
        Before QuantLite 1.12 these were the probabilities of being in a
        worse regime at exactly that step, which understates the risk of
        entering one: a path can enter a crisis and leave it again before
        step 21. They are now first-passage probabilities, as documented.
    """
    tm = np.asarray(transition_matrix, dtype=float)

    if worse_regimes is None:
        worse_regimes = [i for i in range(current_regime)]

    def labelled(result: TransitionRiskResult) -> TransitionRiskResult:
        object.__setattr__(result, "_current", current_regime)
        object.__setattr__(result, "_worse", list(worse_regimes or []))
        return result

    if not worse_regimes:
        return labelled(TransitionRiskResult({"1_step": 0.0, "5_step": 0.0, "21_step": 0.0}))
    if current_regime in worse_regimes:
        return labelled(TransitionRiskResult({"1_step": 1.0, "5_step": 1.0, "21_step": 1.0}))

    # Make the worse regimes absorbing: once entered, a path stays counted.
    absorbing = tm.copy()
    for w in worse_regimes:
        absorbing[w] = 0.0
        absorbing[w, w] = 1.0
    result = TransitionRiskResult()
    for label, steps in [("1_step", 1), ("5_step", 5), ("21_step", 21)]:
        mat_k = np.linalg.matrix_power(absorbing, steps)
        prob = sum(float(mat_k[current_regime, w]) for w in worse_regimes)
        result[label] = min(prob, 1.0)
    return labelled(result)
