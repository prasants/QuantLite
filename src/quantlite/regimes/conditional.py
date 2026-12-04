"""Regime-conditional risk metrics.

Computes risk metrics, correlations, and VaR separately for each
market regime, enabling regime-aware risk management.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..core.types import ResultDict
from ..risk.metrics import cvar, sortino_ratio, value_at_risk

__all__ = [
    "conditional_metrics",
    "regime_transition_risk",
    "conditional_correlation",
    "regime_aware_var",
]


def conditional_metrics(
    returns: np.ndarray | pd.Series,
    regimes: np.ndarray,
) -> dict[int, dict[str, float]]:
    """Compute risk metrics separately for each regime.

    For each unique regime label, calculates VaR, CVaR, mean,
    volatility, Sortino ratio, and observation count.

    ``"volatility"`` is the standard deviation of the regime's returns per
    period, not annualised. (``regime_integration.risk.regime_risk_summary``
    reports ``"volatility"`` annualised; multiply by ``sqrt(freq)`` to
    compare.)

    Args:
        returns: Simple periodic returns.
        regimes: Array of integer regime labels (same length as returns).

    Returns:
        Dict mapping regime label to a dict of metric name to value.
    """
    arr = np.asarray(returns, dtype=float)
    reg = np.asarray(regimes, dtype=int)

    result: dict[int, dict[str, float]] = {}

    for label in sorted(np.unique(reg)):
        mask = reg == label
        r = arr[mask]
        n = len(r)

        metrics: dict[str, float] = {
            "n_observations": float(n),
            "mean": float(np.mean(r)),
            "volatility": float(np.std(r, ddof=1)) if n > 1 else 0.0,
        }

        if n >= 2:
            metrics["var_95"] = value_at_risk(r, alpha=0.05)
            metrics["cvar_95"] = cvar(r, alpha=0.05)
        if n >= 10:
            metrics["sortino"] = sortino_ratio(r)

        result[int(label)] = metrics

    return result


class RegimeRiskResult(ResultDict):
    """The result of :func:`regime_transition_risk`, which explains itself."""

    def summary(self) -> str:
        calm, crisis = self["calm_regime"], self["crisis_regime"]
        d = self["expected_durations"]
        within = self.get("calm_to_crisis_within", {})
        text = (
            f"From the calm regime ({calm}), the chance of moving straight to the crisis regime "
            f"({crisis}) in one period is {self['calm_to_crisis_prob']:.1%}"
        )
        if within:
            parts = ", ".join(f"{p:.0%} within {k}" for k, p in within.items())
            text += f"; of reaching it at some point, {parts}"
        return text + (
            f". Regimes last {d[calm]:.1f} periods on average when calm and {d[crisis]:.1f} "
            "in crisis."
        )


def regime_transition_risk(
    model: Any,
) -> RegimeRiskResult:
    """Compute regime transition risk measures.

    Calculates the probability of transitioning from the calmest
    regime (highest mean) to the most volatile regime (lowest mean),
    and the expected duration in each regime.

    Args:
        model: A ``RegimeModel`` from ``quantlite.regimes.hmm``.

    Returns:
        A dict, which also explains itself, with ``"calm_to_crisis_prob"``
        (in one step), ``"calm_to_crisis_within"`` (the chance of reaching
        the crisis regime at some point within 5, 21 and 63 steps),
        ``"expected_durations"``, ``"crisis_regime"`` and
        ``"calm_regime"``.
    """
    trans = model.transition_matrix
    n = model.n_regimes

    # Regime 0 is crisis (lowest mean, sorted by fit_regime_model)
    crisis_regime = 0
    calm_regime = n - 1

    # Expected duration = 1 / (1 - p_ii)
    durations = {}
    for i in range(n):
        p_stay = trans[i, i]
        durations[i] = 1.0 / (1.0 - p_stay) if p_stay < 1.0 else float("inf")

    absorbing = np.array(trans, dtype=float).copy()
    absorbing[crisis_regime] = 0.0
    absorbing[crisis_regime, crisis_regime] = 1.0
    within = {
        k: float(np.linalg.matrix_power(absorbing, k)[calm_regime, crisis_regime]) for k in (5, 21, 63)
    }

    return RegimeRiskResult(
        calm_to_crisis_prob=float(trans[calm_regime, crisis_regime]),
        expected_durations=durations,
        crisis_regime=crisis_regime,
        calm_regime=calm_regime,
        calm_to_crisis_within=within,
    )


def conditional_correlation(
    returns_df: pd.DataFrame,
    regimes: np.ndarray,
) -> dict[int, pd.DataFrame]:
    """Compute the correlation matrix separately for each regime.

    A regime with fewer than 3 rows is left out of the result, because a
    correlation from so few points is not defined usefully.

    Args:
        returns_df: DataFrame of asset returns.
        regimes: Array of regime labels.

    Returns:
        Dict mapping regime label to correlation DataFrame. Regimes with
        fewer than 3 rows do not appear.
    """
    reg = np.asarray(regimes, dtype=int)
    result: dict[int, pd.DataFrame] = {}

    for label in sorted(np.unique(reg)):
        mask = reg == label
        sub = returns_df.iloc[mask]
        if len(sub) >= 3:
            result[int(label)] = sub.corr()

    return result


def regime_aware_var(
    returns: np.ndarray | pd.Series,
    regimes: np.ndarray,
    alpha: float = 0.05,
    current_probs: np.ndarray | None = None,
    *,
    method: str = "mixture",
) -> float:
    """Compute VaR for a portfolio whose regime is described by probabilities.

    The weights are ``current_probs``, one per regime in sorted label order.
    If ``current_probs`` is not given, the weights are each regime's
    frequency in the sample.

    Args:
        returns: Simple periodic returns.
        regimes: Array of regime labels.
        alpha: Significance level.
        current_probs: Optional probability vector over regimes, in sorted
            label order. For ``method="mixture"`` it must be non-negative
            and sum to one.
        method: ``"mixture"`` (the default) returns the ``alpha`` quantile
            of the regime mixture: a weighted empirical quantile in which
            each observation in regime ``k`` carries weight ``p_k / n_k``.
            ``"average"`` returns the probability-weighted average of the
            per-regime VaRs.

    Returns:
        VaR as a float (a negative number for a loss).

    Raises:
        ValueError: On an unknown ``method``, a ``current_probs`` of the
            wrong length or that is not a probability vector, or returns
            and regimes of different lengths.

    Notes:
        Before QuantLite 1.13 the function returned the probability-weighted
        average of the per-regime VaRs, which is not the VaR of the mixture
        and understates it. With two equally likely regimes, N(0, 1%) and
        N(0, 5%), the mixture's 5% VaR is -6.41% and the average gave
        -4.94%. Pass ``method="average"`` for the old number.
    """
    if method not in ("mixture", "average"):
        raise ValueError(f"Unknown method: {method!r}. Use 'mixture' or 'average'.")

    arr = np.asarray(returns, dtype=float)
    reg = np.asarray(regimes, dtype=int)
    if len(arr) != len(reg):
        raise ValueError(
            f"returns ({len(arr)}) and regimes ({len(reg)}) must have the same length."
        )
    labels = sorted(np.unique(reg))

    if current_probs is None:
        probs = np.array([np.sum(reg == lbl) / len(reg) for lbl in labels])
    else:
        probs = np.asarray(current_probs, dtype=float)
        if probs.shape != (len(labels),):
            raise ValueError(
                f"current_probs needs one entry per regime ({len(labels)}), "
                f"got shape {probs.shape}."
            )
        if method == "mixture" and (np.any(probs < 0) or not np.isclose(probs.sum(), 1.0)):
            raise ValueError(
                "current_probs must be non-negative and sum to one for method='mixture'."
            )

    if method == "average":
        weighted_var = 0.0
        for i, label in enumerate(labels):
            r = arr[reg == label]
            if len(r) >= 2:
                var_i = value_at_risk(r, alpha=alpha)
            else:
                var_i = float(np.min(r)) if len(r) > 0 else 0.0
            weighted_var += probs[i] * var_i
        return float(weighted_var)

    # Weighted empirical quantile of the mixture: the observation in regime k
    # carries weight p_k / n_k, so each regime contributes its probability.
    weights = np.zeros(len(arr))
    for i, label in enumerate(labels):
        mask = reg == label
        weights[mask] = probs[i] / mask.sum()
    order = np.argsort(arr, kind="stable")
    sorted_r = arr[order]
    cum = np.cumsum(weights[order])
    total = cum[-1]
    # A relative tolerance, so rounding in the running sum cannot move the
    # answer to the next observation when alpha lands exactly on a step.
    idx = int(np.searchsorted(cum, alpha * total * (1.0 - 1e-12), side="left"))
    return float(sorted_r[min(idx, len(sorted_r) - 1)])
