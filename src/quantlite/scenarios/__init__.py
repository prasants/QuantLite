"""Composable scenario engine for stress testing and fragility analysis.

Two kinds of scenario live here. Hypothetical ones you write by hand
with :class:`Scenario` and apply with :func:`stress_test`. Historical
ones are real crises with exact dates, replayed on your own returns
with :func:`replay` and :func:`replay_all`; see
:mod:`quantlite.scenarios.historical`.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ..core.types import ResultDict
from .historical import (
    HISTORICAL_SCENARIOS,
    HistoricalScenario,
    ReplaySummary,
    ScenarioReplay,
    historical_scenarios,
    replay,
    replay_all,
)

__all__ = [
    "StressTestResult",
    "Scenario",
    "SCENARIO_LIBRARY",
    "stress_test",
    "fragility_heatmap",
    "shock_propagation",
    "HISTORICAL_SCENARIOS",
    "HistoricalScenario",
    "ReplaySummary",
    "ScenarioReplay",
    "historical_scenarios",
    "replay",
    "replay_all",
]


class Scenario:
    """A composable crisis scenario with a fluent API.

    Example
    -------
    >>> scenario = Scenario("China crisis") \\
    ...     .shock("CNY", -0.15) \\
    ...     .shock("BTC", -0.40) \\
    ...     .correlations(spike_to=0.85) \\
    ...     .duration(days=30)
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.shocks: dict[str, float] = {}
        self.correlation_spike: float | None = None
        self.duration_days: int | None = None
        self.metadata: dict[str, Any] = {}

    def shock(self, asset: str, magnitude: float) -> Scenario:
        """Add a shock to an asset.

        Parameters
        ----------
        asset : str
            Asset identifier.
        magnitude : float
            Shock magnitude (e.g. -0.40 for a 40% drop).
        """
        self.shocks[asset] = magnitude
        return self

    def correlations(self, spike_to: float) -> Scenario:
        """Set the correlation spike level during the scenario.

        Parameters
        ----------
        spike_to : float
            Target correlation level (typically 0.7 to 0.95). It is stored
            on the scenario and not used by :func:`stress_test` or
            :func:`fragility_heatmap`.
        """
        self.correlation_spike = spike_to
        return self

    def duration(self, days: int) -> Scenario:
        """Set the scenario duration.

        Parameters
        ----------
        days : int
            Number of trading days the scenario persists. It is stored
            on the scenario and not used by :func:`stress_test` or
            :func:`fragility_heatmap`.
        """
        self.duration_days = days
        return self

    def __repr__(self) -> str:
        shocks_str = ", ".join(f"{k}: {v:+.1%}" for k, v in self.shocks.items())
        return f"Scenario('{self.name}', shocks=[{shocks_str}])"


def _build_library() -> dict[str, Scenario]:
    """Construct the pre-built scenario library."""
    scenarios = {}

    gfc = Scenario("2008 GFC")
    gfc.shock("SPX", -0.55).shock("HY_CREDIT", -0.30).shock("COMMODITIES", -0.40)
    gfc.correlations(spike_to=0.90).duration(days=250)
    scenarios["2008 GFC"] = gfc

    covid = Scenario("2020 COVID")
    covid.shock("SPX", -0.34).shock("OIL", -0.65).shock("BTC", -0.50)
    covid.correlations(spike_to=0.85).duration(days=30)
    scenarios["2020 COVID"] = covid

    luna = Scenario("2022 Luna/FTX")
    luna.shock("BTC", -0.65).shock("ETH", -0.70).shock("SOL", -0.95)
    luna.correlations(spike_to=0.92).duration(days=60)
    scenarios["2022 Luna/FTX"] = luna

    usdt = Scenario("USDT depeg")
    usdt.shock("USDT", -0.10).shock("BTC", -0.25).shock("ETH", -0.30)
    usdt.correlations(spike_to=0.80).duration(days=14)
    scenarios["USDT depeg"] = usdt

    rates = Scenario("rates +200bps")
    rates.shock("BONDS_10Y", -0.15).shock("SPX", -0.20).shock("GROWTH", -0.30)
    rates.correlations(spike_to=0.70).duration(days=90)
    scenarios["rates +200bps"] = rates

    return scenarios


SCENARIO_LIBRARY: dict[str, Scenario] = _build_library()


class StressTestResult(ResultDict):
    """The result of :func:`stress_test`, which explains itself."""

    def summary(self) -> str:
        impact = self["portfolio_impact"]
        text = f"Under '{self['scenario_name']}', this portfolio moves {impact:+.1%}"
        text += "." if self["survival"] else ", and does not survive."
        impacts = self["asset_impacts"]
        if impacts and self["worst_asset"] is not None and impacts[self["worst_asset"]] < 0:
            worst = self["worst_asset"]
            text += f" The largest contribution is {worst}'s, {impacts[worst]:+.1%} of the portfolio."
        unshocked = self.get("unshocked", [])
        if unshocked:
            text += (
                f" The scenario does not name {', '.join(unshocked)}, so "
                f"{'it is' if len(unshocked) == 1 else 'they are'} assumed unchanged; check the "
                "names match (SPY is not SPX)."
            )
        return text


def stress_test(
    weights: dict[str, float],
    scenario: Scenario,
    returns: dict[str, ArrayLike] | None = None,
) -> StressTestResult:
    """Apply a scenario to a portfolio and return impact metrics.

    Parameters
    ----------
    weights : dict
        Mapping of asset names to portfolio weights.
    scenario : Scenario
        The crisis scenario to apply.
    returns : dict of array-like, optional
        Ignored, and deprecated. Earlier versions scaled each shock up by
        the asset's volatility, up to 1.5 times, which turned a specified
        -40% into as much as -60%. A shock is now the move you specify.
        To see what a real crisis did to assets you hold, use
        :func:`replay`.

    Returns
    -------
    StressTestResult
        A dict, which also explains itself, with keys 'scenario_name',
        'portfolio_impact' (weighted shock), 'asset_impacts' (per-asset),
        'worst_asset', 'best_asset', 'survival' (bool: whether portfolio
        survives with > 0 value) and 'unshocked' (holdings the scenario
        does not name, assumed unchanged).
    """
    if returns is not None:
        warnings.warn(
            "stress_test no longer scales shocks by volatility, so `returns` is ignored and "
            "will be removed. A shock is the move you specify; to replay a real crisis on "
            "your own data, use quantlite.scenarios.replay.",
            FutureWarning,
            stacklevel=2,
        )
    asset_impacts: dict[str, float] = {}
    for asset, weight in weights.items():
        asset_impacts[asset] = weight * scenario.shocks.get(asset, 0.0)

    portfolio_impact = sum(asset_impacts.values())

    # Find worst and best assets
    if asset_impacts:
        worst_asset = min(asset_impacts, key=asset_impacts.get)  # type: ignore[arg-type]
        best_asset = max(asset_impacts, key=asset_impacts.get)  # type: ignore[arg-type]
    else:
        worst_asset = None
        best_asset = None

    survival = (1.0 + portfolio_impact) > 0

    return StressTestResult(
        scenario_name=scenario.name,
        portfolio_impact=portfolio_impact,
        asset_impacts=asset_impacts,
        worst_asset=worst_asset,
        best_asset=best_asset,
        survival=survival,
        unshocked=[a for a, w in weights.items() if a not in scenario.shocks and w != 0],
    )


def fragility_heatmap(
    weights: dict[str, float],
    scenarios: list[Scenario],
    returns: dict[str, ArrayLike] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute a fragility heatmap across scenarios.

    For each scenario, returns the impact on each position (weight times
    shock). It reports impact values only and does not classify positions
    as fragile, robust or antifragile.

    Parameters
    ----------
    weights : dict
        Portfolio weights per asset.
    scenarios : list of Scenario
        Scenarios to test against.
    returns : dict of array-like, optional
        Ignored, and deprecated; see :func:`stress_test`.

    Returns
    -------
    dict
        Nested dict: scenario_name -> asset -> impact value.
    """
    if returns is not None:
        warnings.warn(
            "fragility_heatmap ignores `returns`, which will be removed; see stress_test.",
            FutureWarning,
            stacklevel=2,
        )
    heatmap: dict[str, dict[str, float]] = {}
    for scenario in scenarios:
        result = stress_test(weights, scenario)
        heatmap[scenario.name] = result["asset_impacts"]
    return heatmap


def shock_propagation(
    returns: dict[str, ArrayLike],
    initial_shock: dict[str, float],
    correlation_matrix: np.ndarray | None = None,
) -> dict[str, float]:
    """Model how an initial shock cascades through correlated assets.

    Shocked assets keep their shock. Each unshocked asset receives the
    conditional expectation of its return given the shocked returns,
    under the sample covariance (Kupiec 1998, "Stress testing in a value
    at risk framework"): ``E[r_U | r_S = s] = Cov_US Cov_SS^-1 s``. A
    volatile asset therefore passes more to a calm one than the reverse,
    and shocks to correlated assets are not counted twice.

    Parameters
    ----------
    returns : dict of array-like
        Historical returns per asset, aligned by position, all of the
        same length. Used to estimate the covariance.
    initial_shock : dict
        Asset -> shock magnitude for the initial event.
    correlation_matrix : ndarray, optional
        Pre-computed correlation matrix, in the order of ``returns``. It
        is combined with the sample volatilities of ``returns`` to form
        the covariance. If None, the sample covariance is used.

    Returns
    -------
    dict
        Asset -> propagated shock magnitude after cascade.

    Raises
    ------
    ValueError
        If the return series differ in length, hold fewer than two
        observations or non-finite values, if ``correlation_matrix`` has
        the wrong shape, or if the shocked assets' covariance is singular
        (for example two identical series, or a constant one): shock one
        of them.

    Notes
    -----
    Before QuantLite 1.13 each unshocked asset received the sum of
    correlation times shock over the shocked assets. That ignored
    volatility, and over-counted correlated shocks: shocks of -0.10 to two
    assets correlated 0.8 gave a third asset, correlated 0.9 with both,
    -0.18, more than either shock. The conditional expectation gives -0.10.
    Series of different lengths were also silently truncated to the
    shortest; they now raise.
    """
    assets = list(returns.keys())
    n = len(assets)

    columns = [np.asarray(returns[a], dtype=float).ravel() for a in assets]
    lengths = {a: c.size for a, c in zip(assets, columns)}
    if len(set(lengths.values())) > 1:
        raise ValueError(
            f"return series must have the same length, got {lengths}. "
            "Align them first, for example by date."
        )
    ret_matrix = np.column_stack(columns)
    if ret_matrix.shape[0] < 2:
        raise ValueError("need at least two observations per asset to estimate a covariance.")
    if not np.isfinite(ret_matrix).all():
        raise ValueError("returns contain NaN or infinite values; clean them first.")

    shock_vec = np.array([initial_shock.get(a, 0.0) for a in assets])
    shocked = np.array([a in initial_shock for a in assets])
    if n < 2 or shocked.all() or not shocked.any():
        return {a: float(shock_vec[i]) for i, a in enumerate(assets)}

    if correlation_matrix is None:
        cov = np.atleast_2d(np.cov(ret_matrix, rowvar=False))
    else:
        corr = np.asarray(correlation_matrix, dtype=float)
        if corr.shape != (n, n):
            raise ValueError(f"correlation_matrix must be {n} by {n}, got {corr.shape}.")
        vols = np.std(ret_matrix, axis=0, ddof=1)
        cov = corr * np.outer(vols, vols)

    s_idx = np.flatnonzero(shocked)
    u_idx = np.flatnonzero(~shocked)
    cov_ss = cov[np.ix_(s_idx, s_idx)]
    cov_us = cov[np.ix_(u_idx, s_idx)]
    if np.linalg.matrix_rank(cov_ss) < len(s_idx):
        raise ValueError(
            "the shocked assets' covariance is singular (identical, perfectly correlated or "
            "constant series); shock only one of each such group."
        )

    propagated = shock_vec.copy()
    propagated[u_idx] = cov_us @ np.linalg.solve(cov_ss, shock_vec[s_idx])
    return {asset: float(propagated[i]) for i, asset in enumerate(assets)}
