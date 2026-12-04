"""What-if analysis: explore hypothetical portfolio scenarios.

Supports asset removal, correlation stress testing, weight constraints,
and side-by-side scenario comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "WhatIfResult",
    "ScenarioMetrics",
    "remove_asset",
    "stress_correlations",
    "cap_weights",
    "compare_scenarios",
]


@dataclass(frozen=True)
class ScenarioMetrics:
    """Portfolio metrics for a single scenario.

    Attributes:
        name: Scenario name.
        weights: Portfolio weights.
        annual_return: Annualised return.
        annual_vol: Annualised volatility.
        sharpe: Sharpe ratio.
        var_95: Value at Risk (95%).
        cvar_95: Conditional VaR (95%).
        max_drawdown: Maximum drawdown.
    """

    name: str
    weights: dict[str, float]
    annual_return: float
    annual_vol: float
    sharpe: float
    var_95: float
    cvar_95: float
    max_drawdown: float


@dataclass(frozen=True)
class WhatIfResult:
    """Container for what-if analysis results.

    Attributes:
        base: Metrics for the base case.
        scenarios: List of scenario metrics.
        comparison_table: DataFrame comparing all scenarios side by side.
    """

    base: ScenarioMetrics
    scenarios: list[ScenarioMetrics]
    comparison_table: pd.DataFrame


def _compute_metrics(
    returns_df: pd.DataFrame,
    weights: dict[str, float],
    name: str,
    freq: int = 252,
) -> ScenarioMetrics:
    """Compute portfolio metrics for a given weight set."""
    names = list(returns_df.columns)
    w = np.array([weights.get(n, 0.0) for n in names])
    port_ret = returns_df.values @ w

    ann_ret = float(np.mean(port_ret)) * freq
    ann_vol = float(np.std(port_ret)) * np.sqrt(freq)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0

    var_95 = -float(np.percentile(port_ret, 5))
    tail = port_ret[port_ret <= np.percentile(port_ret, 5)]
    cvar_95 = -float(np.mean(tail)) if len(tail) > 0 else var_95

    # Max drawdown
    cumulative = np.cumprod(1 + port_ret)
    running_max = np.maximum(np.maximum.accumulate(cumulative), 1.0)
    drawdowns = (cumulative - running_max) / running_max
    max_dd = float(-np.min(drawdowns))

    return ScenarioMetrics(
        name=name,
        weights=weights,
        annual_return=ann_ret,
        annual_vol=ann_vol,
        sharpe=sharpe,
        var_95=var_95,
        cvar_95=cvar_95,
        max_drawdown=max_dd,
    )


def remove_asset(
    returns_df: pd.DataFrame,
    weights: dict[str, float],
    asset: str,
    freq: int = 252,
) -> WhatIfResult:
    """What-if: remove an asset and redistribute weights proportionally.

    Args:
        returns_df: DataFrame of asset returns.
        weights: Base portfolio weights.
        asset: Name of the asset to remove.
        freq: Annualisation frequency.

    Returns:
        ``WhatIfResult`` comparing base case to the asset-removal scenario.

    Raises:
        ValueError: If the asset is not in the portfolio.

    Example:
        >>> result = remove_asset(returns_df, weights, "Crypto")
        >>> print(result.comparison_table)
    """
    if asset not in weights:
        raise ValueError(f"Asset '{asset}' not found in weights.")

    base = _compute_metrics(returns_df, weights, "Base Case", freq)

    # Remove and renormalise
    new_weights = {k: v for k, v in weights.items() if k != asset}
    total = sum(new_weights.values())
    if total > 0:
        new_weights = {k: v / total for k, v in new_weights.items()}

    # Use only remaining columns
    remaining_cols = [c for c in returns_df.columns if c != asset]
    scenario_df = returns_df[remaining_cols]
    scenario = _compute_metrics(scenario_df, new_weights, f"Remove {asset}", freq)

    return _build_result(base, [scenario])


def stress_correlations(
    returns_df: pd.DataFrame,
    weights: dict[str, float],
    stress_factor: float = 2.0,
    freq: int = 252,
) -> WhatIfResult:
    """What-if: stress the correlation matrix toward crisis levels.

    Multiplies the off-diagonal correlations by the stress factor, capped
    at the valid correlation range (the stressed matrix is moved to the
    nearest positive semi-definite matrix if needed). The scenario is the
    actual return history transformed to have the stressed covariance: the
    mean is removed, the returns are whitened with the Cholesky factor of
    the sample covariance, recoloured with the Cholesky factor of the
    stressed covariance (sample volatilities, stressed correlations) and
    the mean is added back. With ``stress_factor=1.0`` the scenario equals
    the base returns.

    Args:
        returns_df: DataFrame of asset returns.
        weights: Portfolio weights.
        stress_factor: Multiplier for off-diagonal correlations.
        freq: Annualisation frequency.

    Returns:
        ``WhatIfResult`` comparing normal vs stressed correlations.

    Raises:
        ValueError: If the sample covariance is not positive definite, for
            example when two assets are perfectly correlated.

    Notes:
        The rule multiplies, so a positive correlation moves towards +1
        and a negative correlation moves further negative: -0.5 becomes
        -0.99 at a factor of 2. A hedged pair therefore looks safer under
        this stress. Use a factor below 1 or supply your own stressed
        covariance if that is not the scenario you want.

        Before QuantLite 1.13 the scenario was a fresh Gaussian draw, so
        even at ``stress_factor=1.0`` the stressed annual return differed
        from the base (-13.4% against -9.8% on one example).
    """
    from scipy.linalg import solve_triangular

    base = _compute_metrics(returns_df, weights, "Base Case", freq)

    values = returns_df.to_numpy(dtype=float)
    means = values.mean(axis=0)
    cov = np.cov(values, rowvar=False, ddof=1)
    cov = np.atleast_2d(cov)
    stds = np.sqrt(np.diag(cov))
    corr = cov / np.outer(stds, stds)
    n = corr.shape[0]
    if np.linalg.eigvalsh(corr).min() < 1e-10:
        raise ValueError(
            "stress_correlations needs a positive definite sample covariance: two assets "
            "may be perfectly correlated or constant. Remove the duplicate asset."
        )

    off_diag = ~np.eye(n, dtype=bool)
    limit = max(0.99, float(np.max(np.abs(corr[off_diag])))) if n > 1 else 0.99
    stressed_corr = corr.copy()
    stressed_corr[off_diag] = np.clip(corr[off_diag] * stress_factor, -limit, limit)

    # Nearest positive semi-definite matrix, only when needed.
    eigvals, eigvecs = np.linalg.eigh(stressed_corr)
    if eigvals.min() < 1e-10:
        eigvals = np.maximum(eigvals, 1e-8)
        stressed_corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
        d = np.sqrt(np.diag(stressed_corr))
        stressed_corr = stressed_corr / np.outer(d, d)
        np.fill_diagonal(stressed_corr, 1.0)

    stressed_cov = np.outer(stds, stds) * stressed_corr
    try:
        l_base = np.linalg.cholesky(cov)
        l_stress = np.linalg.cholesky(stressed_cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "stress_correlations needs a positive definite sample covariance: two assets "
            "may be perfectly correlated or constant. Remove the duplicate asset."
        ) from exc

    centred = values - means
    whitened = solve_triangular(l_base, centred.T, lower=True).T
    stressed_returns = whitened @ l_stress.T + means

    stressed_df = pd.DataFrame(
        stressed_returns, columns=returns_df.columns, index=returns_df.index
    )
    scenario = _compute_metrics(stressed_df, weights, f"Stressed (x{stress_factor})", freq)

    return _build_result(base, [scenario])


def cap_weights(
    returns_df: pd.DataFrame,
    weights: dict[str, float],
    max_weight: float = 0.20,
    freq: int = 252,
) -> WhatIfResult:
    """What-if: cap any single position at a maximum weight.

    Excess weight is redistributed pro rata among the assets still below
    the cap, and the step repeats until no asset exceeds the cap, so the
    total weight is unchanged.

    Args:
        returns_df: DataFrame of asset returns.
        weights: Base (unconstrained) portfolio weights.
        max_weight: Maximum allowed weight per asset.
        freq: Annualisation frequency.

    Returns:
        ``WhatIfResult`` comparing unconstrained vs capped portfolios.

    Raises:
        ValueError: If ``max_weight`` times the number of assets is below
            the total weight, so no allocation can respect the cap.

    Notes:
        Before QuantLite 1.13 a second pass of the redistribution lost
        weight: ``{A: 0.6, B: 0.3, C: 0.1}`` capped at 0.4 summed to
        0.9636 instead of 1. An infeasible cap (0.25 on three assets) was
        accepted and returned weights summing to 0.75.
    """
    total = float(sum(weights.values()))
    if max_weight * len(weights) < total - 1e-12:
        raise ValueError(
            f"max_weight={max_weight} is infeasible: {len(weights)} assets can hold at most "
            f"{max_weight * len(weights):.4f} in total but the weights sum to {total:.4f}. "
            f"Raise max_weight to at least {total / len(weights):.4f}."
        )

    base = _compute_metrics(returns_df, weights, "Unconstrained", freq)

    capped = {k: float(v) for k, v in weights.items()}
    for _ in range(len(capped) + 1):
        over = [k for k, v in capped.items() if v > max_weight + 1e-15]
        if not over:
            break
        excess = sum(capped[k] - max_weight for k in over)
        for k in over:
            capped[k] = max_weight
        room = [k for k, v in capped.items() if v < max_weight - 1e-15]
        room_total = sum(capped[k] for k in room)
        for k in room:
            share = capped[k] / room_total if room_total > 0 else 1.0 / len(room)
            capped[k] += excess * share

    scenario = _compute_metrics(returns_df, capped, f"Capped at {max_weight:.0%}", freq)
    return _build_result(base, [scenario])


def compare_scenarios(
    returns_df: pd.DataFrame,
    base_weights: dict[str, float],
    scenarios: dict[str, dict[str, float]],
    freq: int = 252,
) -> WhatIfResult:
    """Compare multiple what-if scenarios against a base case.

    Args:
        returns_df: DataFrame of asset returns.
        base_weights: Base portfolio weights.
        scenarios: Dictionary mapping scenario names to weight dicts.
        freq: Annualisation frequency.

    Returns:
        ``WhatIfResult`` with all scenarios compared.

    Notes:
        Neither the base weights nor the scenario weights are rescaled:
        weights that sum to less than one leave the remainder in cash, and
        weights above one are leverage. A scenario identical to the base
        therefore reports identical numbers.

        Before QuantLite 1.13 scenario weights were rescaled to sum to one
        and the base weights were not: base weights of 0.3 each on three
        assets (sum 0.9) passed as a scenario reported an annual return of
        -8.9% against -8.0% for the base.
    """
    base = _compute_metrics(returns_df, base_weights, "Base Case", freq)
    scenario_list = []
    for name, w in scenarios.items():
        # Filter to available columns
        available = [c for c in returns_df.columns if c in w]
        if available:
            sub_df = returns_df[available]
            sub_w = {k: v for k, v in w.items() if k in available}
            scenario_list.append(_compute_metrics(sub_df, sub_w, name, freq))
        else:
            scenario_list.append(_compute_metrics(returns_df, w, name, freq))

    return _build_result(base, scenario_list)


def _build_result(
    base: ScenarioMetrics, scenarios: list[ScenarioMetrics]
) -> WhatIfResult:
    """Build a WhatIfResult with comparison table."""
    all_scenarios = [base] + scenarios
    rows = []
    for s in all_scenarios:
        rows.append({
            "Scenario": s.name,
            "Annual Return": s.annual_return,
            "Annual Vol": s.annual_vol,
            "Sharpe": s.sharpe,
            "VaR (95%)": s.var_95,
            "CVaR (95%)": s.cvar_95,
            "Max Drawdown": s.max_drawdown,
        })

    table = pd.DataFrame(rows).set_index("Scenario")
    return WhatIfResult(base=base, scenarios=scenarios, comparison_table=table)
