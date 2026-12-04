"""Regime-switching Monte Carlo simulation, stress testing, and reverse stress tests.

Simulates return paths where the underlying distribution shifts
between regimes (e.g. calm, volatile, crisis) according to a
Markov transition matrix. Also provides stress testing frameworks
and simulation summary statistics.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from ..core.types import ResultDict

__all__ = [
    "regime_switching_simulation",
    "stress_test_scenario",
    "reverse_stress_test",
    "simulation_summary",
]


def _to_array(returns: np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(returns, dtype=float)
    return arr[~np.isnan(arr)]


def _stationary(trans: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eig(trans.T)
    v = np.real(vectors[:, int(np.argmin(np.abs(values - 1.0)))])
    v = np.abs(v)
    return np.asarray(v / v.sum(), dtype=float)


class RegimeSimulation(ResultDict):
    """The result of :func:`regime_switching_simulation`, which explains itself."""

    def summary(self) -> str:
        cum = np.asarray(self["cumulative_returns"])
        regimes = np.asarray(self["regimes"])
        n_paths, n_steps = cum.shape
        start = self.get("start_regime", 0)
        stationary = np.asarray(self.get("stationary_distribution", []), dtype=float)
        text = f"{n_paths:,} paths of {n_steps} steps across {len(self['regime_params'])} regimes, "
        if start == "stationary":
            text += "each starting in a regime drawn from the long-run distribution. "
        else:
            share = f" (it holds {stationary[int(start)]:.0%} of the time in the long run)" if stationary.size else ""
            text += f"all starting in regime {start}{share}. "
        end = cum[:, -1]
        text += (
            f"The median path ends {np.median(end):+.1%}; 5% end below {np.percentile(end, 5):+.1%} and "
            f"5% above {np.percentile(end, 95):+.1%}. Regime 0 takes {np.mean(regimes == 0):.0%} of "
            "all steps."
        )
        return text


def regime_switching_simulation(
    regime_params: list[dict[str, float]],
    transition_matrix: np.ndarray | list[list[float]],
    n_steps: int = 252,
    n_scenarios: int = 5000,
    seed: int = 42,
    start_regime: int | str = 0,
) -> RegimeSimulation:
    """Simulate return paths with regime-switching dynamics.

    Each regime has its own mean and volatility. At each step, the
    regime may change according to the Markov transition matrix.

    Args:
        regime_params: List of dicts, each with keys ``"mu"`` (daily
            mean return) and ``"sigma"`` (daily volatility). One dict
            per regime.
        transition_matrix: Square matrix of shape ``(n_regimes, n_regimes)``
            where entry ``[i][j]`` is the probability of transitioning
            from regime ``i`` to regime ``j``.
        n_steps: Number of time steps per path (default 252 = 1 year).
        n_scenarios: Number of simulation paths.
        seed: Random seed.
        start_regime: The regime every path starts in (default 0, as in
            earlier versions), or ``"stationary"`` to draw each path's
            start from the long-run distribution. Models fitted by
            :mod:`quantlite.regimes` order regimes by mean return, so for
            their parameters regime 0 is the worst, and the default
            starts every path in it.

    Returns:
        Dictionary with:

        - ``"returns"``: array of shape ``(n_scenarios, n_steps)``
        - ``"regimes"``: array of shape ``(n_scenarios, n_steps)``
            with regime index at each step
        - ``"cumulative_returns"``: array of shape ``(n_scenarios, n_steps)``
        - ``"regime_params"``: the input regime parameters
        - ``"start_regime"``: how paths started
        - ``"stationary_distribution"``: the long-run share of time in
            each regime
    """
    rng = np.random.default_rng(seed)
    trans = np.asarray(transition_matrix, dtype=float)
    n_regimes = len(regime_params)

    # Validate transition matrix rows sum to 1
    row_sums = trans.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        raise ValueError(
            f"Transition matrix rows must sum to 1.0, got {row_sums}"
        )

    stationary = _stationary(trans)
    if start_regime == "stationary":
        starts = rng.choice(n_regimes, size=n_scenarios, p=stationary)
    elif isinstance(start_regime, (int, np.integer)) and 0 <= int(start_regime) < n_regimes:
        starts = np.full(n_scenarios, int(start_regime))
    else:
        raise ValueError(f"start_regime must be a regime index below {n_regimes} or 'stationary', got {start_regime!r}.")

    returns_out = np.empty((n_scenarios, n_steps))
    regimes_out = np.empty((n_scenarios, n_steps), dtype=int)

    for s in range(n_scenarios):
        regime = int(starts[s])
        for t in range(n_steps):
            regimes_out[s, t] = regime
            mu = regime_params[regime]["mu"]
            sigma = regime_params[regime]["sigma"]
            returns_out[s, t] = rng.normal(mu, sigma)
            # Transition
            regime = int(rng.choice(n_regimes, p=trans[regime]))

    cum_returns = np.cumprod(1 + returns_out, axis=1) - 1

    return RegimeSimulation(
        returns=returns_out,
        regimes=regimes_out,
        cumulative_returns=cum_returns,
        regime_params=regime_params,
        start_regime=start_regime,
        stationary_distribution=stationary.tolist(),
    )


class StressScenarioResult(ResultDict):
    """The result of :func:`stress_test_scenario`, which explains itself."""

    def summary(self) -> str:
        return (
            f"A stylised '{self['shock_type'].replace('_', ' ')}' of magnitude {self['magnitude']:g} over "
            f"{self['horizon']} periods: the path returns {self['cumulative_impact']:+.1%}, with a worst "
            f"fall of {-self['max_drawdown']:.1%}. This is one illustrative path built from the "
            "shock's shape and the history's volatility, not an estimate of how likely it is; for "
            "what real crises did, see quantlite.scenarios.replay."
        )


def stress_test_scenario(
    returns: np.ndarray | list[float],
    shock_type: str,
    magnitude: float,
    horizon: int = 21,
) -> StressScenarioResult:
    """Apply predefined stress scenarios to a return series.

    Supported shock types:

    - ``"market_crash"``: sudden drop of ``magnitude`` spread over horizon,
      front-loaded, so that with no noise the compounded return is exactly
      ``-magnitude``
    - ``"vol_spike"``: volatility multiplied by ``magnitude``. The mean
      return is also halved, which is part of the scenario.
    - ``"correlation_breakdown"``: not applicable to single series;
      returns impact assuming diversification fails
    - ``"liquidity_freeze"``: returns compressed toward zero with
      occasional large drops

    Args:
        returns: Historical return series (used to calibrate baseline).
        shock_type: One of ``"market_crash"``, ``"vol_spike"``,
            ``"correlation_breakdown"``, ``"liquidity_freeze"``.
        magnitude: Severity of the shock. For crash: total loss fraction,
            at least 0 and below 1. For vol_spike: volatility multiplier.
            For others: scaling.
        horizon: Number of periods over which the shock unfolds.

    Returns:
        Dictionary with:

        - ``"stressed_returns"``: array of stressed return path
        - ``"cumulative_impact"``: total cumulative return
        - ``"max_drawdown"``: worst peak-to-trough within the scenario
        - ``"shock_type"``: echo of input
        - ``"magnitude"``: echo of input
        - ``"horizon"``: echo of input

    Raises:
        ValueError: For an unknown ``shock_type``, or a market crash whose
            magnitude is not below 1 in absolute value.

    Notes:
        Before QuantLite 1.13 a market crash split the loss arithmetically
        and then compounded it, so a magnitude of 0.2 with no noise gave a
        path return of -18.23%, not -20%. The split is now made in log
        space and the compounded return is exactly ``-magnitude`` before
        noise is added.
    """
    arr = _to_array(returns)
    hist_mean = float(np.mean(arr))
    hist_std = float(np.std(arr))

    valid_types = ("market_crash", "vol_spike", "correlation_breakdown", "liquidity_freeze")
    if shock_type not in valid_types:
        raise ValueError(
            f"shock_type must be one of {valid_types}, got {shock_type!r}"
        )

    rng = np.random.default_rng(0)  # deterministic stress

    if shock_type == "market_crash":
        # Distribute the crash over the horizon with front-loading
        weights = np.exp(-np.linspace(0, 2, horizon))
        weights /= weights.sum()
        if abs(magnitude) >= 1.0:
            raise ValueError(
                f"a market_crash magnitude is a loss fraction below 1, got {magnitude!r}; "
                "use 0.2 for a 20% loss."
            )
        daily_shocks = np.exp(weights * np.log1p(-abs(magnitude))) - 1.0
        noise = rng.normal(0, hist_std * 0.5, horizon)
        stressed = daily_shocks + noise

    elif shock_type == "vol_spike":
        stressed = rng.normal(hist_mean * 0.5, hist_std * magnitude, horizon)

    elif shock_type == "correlation_breakdown":
        # Assume diversification benefit disappears; returns become
        # more negative with higher variance
        stressed = rng.normal(
            -abs(hist_mean) * magnitude,
            hist_std * (1 + magnitude * 0.5),
            horizon,
        )

    elif shock_type == "liquidity_freeze":
        # Mostly zero returns with occasional large drops
        stressed = np.zeros(horizon)
        n_drops = max(1, int(horizon * 0.15))
        drop_indices = rng.choice(horizon, size=n_drops, replace=False)
        stressed[drop_indices] = -abs(magnitude) / n_drops * rng.uniform(0.5, 1.5, n_drops)

    cum = float(np.prod(1 + stressed) - 1)

    # Max drawdown
    prices = np.cumprod(1 + stressed)
    peak = np.maximum(np.maximum.accumulate(prices), 1.0)
    drawdowns = (prices - peak) / peak
    max_dd = float(np.min(drawdowns))

    return StressScenarioResult(
        stressed_returns=stressed,
        cumulative_impact=cum,
        max_drawdown=max_dd,
        shock_type=shock_type,
        magnitude=magnitude,
        horizon=horizon,
    )


class ReverseStressResult(ResultDict):
    """The result of :func:`reverse_stress_test`, which explains itself."""

    def summary(self) -> str:
        target, horizon = self["target_loss"], self.get("horizon", 21)
        n = self["n_scenarios_searched"]
        closest = np.asarray(self["closest_cumulative"], dtype=float)
        text = (
            f"Bootstrapping {horizon}-period paths from the history, {self['probability']:.2%} of "
            f"{n:,} end with a loss at least as large as {-target:.0%}."
        )
        if closest.size and np.max(np.abs(closest - target)) > 0.25 * abs(target):
            text += (
                f" No path came close: the nearest ended at {closest[0]:+.1%}, so this history "
                "cannot produce that loss in that time without larger moves than it contains."
            )
        else:
            text += (
                f" The {closest.size} paths closest to exactly {target:+.0%} lose on their worst "
                f"period {-self['worst_day_mean']:.1%} on average: that is what such a stretch looks like."
            )
        return text + (
            " Periods are drawn independently, so runs of bad days are rarer here than in markets "
            "and the probability is likely understated."
        )


def reverse_stress_test(
    returns: np.ndarray | list[float],
    target_loss: float,
    n_scenarios: int = 50000,
    seed: int = 42,
    *,
    horizon: int = 21,
) -> ReverseStressResult:
    """Find scenarios that produce a specific loss level.

    Simulates many paths and identifies the ones closest to the
    target loss, revealing what combination of moves would cause
    (for example) a 20% drawdown.

    Args:
        returns: Historical return series.
        target_loss: Target cumulative loss (negative, e.g. -0.20
            for a 20% drawdown).
        n_scenarios: Number of scenarios to simulate.
        seed: Random seed.
        horizon: Path length in periods (default 21).

    Returns:
        Dictionary with:

        - ``"target_loss"``: echo of input
        - ``"closest_scenarios"``: array of shape ``(n_closest, horizon)``
            with the scenarios nearest to the target
        - ``"closest_cumulative"``: cumulative returns of closest scenarios
        - ``"mean_path"``: average of the closest scenario paths
        - ``"n_scenarios_searched"``: total simulated
        - ``"worst_day_mean"``: average worst single-day return in
            matching scenarios
        - ``"probability"``: share of simulated paths ending with a loss
            at least as large as the target
        - ``"horizon"``: path length in periods

    Raises:
        ValueError: With fewer than 100 scenarios, a horizon below 1, or a
            target that is not a loss between 0 and -100%.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1 period, got {horizon}.")
    if n_scenarios < 100:
        raise ValueError(f"n_scenarios must be at least 100, got {n_scenarios}.")
    if not -1.0 < target_loss < 0.0:
        raise ValueError(f"target_loss must be a loss between 0 and -1 (e.g. -0.20), got {target_loss!r}.")
    arr = _to_array(returns)
    rng = np.random.default_rng(seed)

    n_closest = min(50, n_scenarios // 100)

    # Bootstrap daily returns
    paths = np.empty((n_scenarios, horizon))
    for t in range(horizon):
        paths[:, t] = rng.choice(arr, size=n_scenarios)

    cum_returns = np.prod(1 + paths, axis=1) - 1

    # Find scenarios closest to target
    distances = np.abs(cum_returns - target_loss)
    closest_idx = np.argsort(distances)[:n_closest]

    closest_paths = paths[closest_idx]
    closest_cum = cum_returns[closest_idx]
    mean_path = np.mean(closest_paths, axis=0)
    worst_days = np.min(closest_paths, axis=1)

    return ReverseStressResult(
        target_loss=target_loss,
        closest_scenarios=closest_paths,
        closest_cumulative=closest_cum,
        mean_path=mean_path,
        n_scenarios_searched=n_scenarios,
        worst_day_mean=float(np.mean(worst_days)),
        probability=float(np.mean(cum_returns <= target_loss)),
        horizon=horizon,
    )


class SimulationSummary(ResultDict):
    """The result of :func:`simulation_summary`, which explains itself."""

    def summary(self) -> str:
        var, cvar = self["var"], self["cvar"]
        ruin, terminal = self["probability_of_ruin"], self.get("probability_of_terminal_loss", {})
        dd = self["max_drawdown"]
        text = (
            f"Across the simulated scenarios the median return is {round(self['median_return'], 3) + 0.0:+.1%} "
            f"and the mean {round(self['mean_return'], 3) + 0.0:+.1%}. In the worst 5%, the loss is at least {var['95%']:.1%} "
            f"and averages {cvar['95%']:.1%} (99%: {var['99%']:.1%} and {cvar['99%']:.1%})."
        )
        if self.get("n_steps", 1) > 1:
            text += f" The median path's worst fall is {max(0.0, -dd['median']):.1%}."
        if terminal and terminal != ruin:
            text += (
                f" {ruin['20%']:.0%} of paths fall 20% below their start at some point, though only "
                f"{terminal['20%']:.0%} end there; {ruin['50%']:.1%} touch a 50% loss."
            )
        else:
            text += f" {ruin['20%']:.0%} of scenarios lose more than 20%; {ruin['50%']:.1%} lose more than half."
        return text


def simulation_summary(
    simulated_returns: np.ndarray,
) -> SimulationSummary:
    """Compute comprehensive risk statistics from simulation output.

    Calculates VaR, CVaR, max drawdown distribution, and probability
    of ruin at various confidence levels.

    Args:
        simulated_returns: Array of simulated returns. Can be 1-D
            (single-period scenarios) or 2-D ``(n_scenarios, n_steps)``
            for path-based simulations.

    Returns:
        Dictionary with:

        - ``"var"``: dict of VaR at 90%, 95%, 99% confidence
        - ``"cvar"``: dict of CVaR at 90%, 95%, 99%
        - ``"max_drawdown"``: dict with mean, median, worst, best
        - ``"probability_of_ruin"``: dict of the probability that a path
            falls 10%, 20% or 50% below its start at any point (for 1-D
            input, that the single period loses that much)
        - ``"probability_of_terminal_loss"``: the same levels, for the
            loss at the end of the path only
        - ``"mean_return"``: mean of terminal returns
        - ``"median_return"``: median of terminal returns
        - ``"std_return"``: standard deviation
        - ``"skewness"``: skewness of returns
        - ``"kurtosis"``: excess kurtosis
    """
    arr = np.asarray(simulated_returns, dtype=float)

    if arr.ndim == 1:
        terminal = arr
        # For max drawdown, treat each value as a single-step path
        max_dds = -np.abs(np.minimum(arr, 0))
    else:
        # 2-D: (n_scenarios, n_steps)
        terminal = np.prod(1 + arr, axis=1) - 1
        # Compute max drawdown for each path
        prices = np.cumprod(1 + arr, axis=1)
        peak = np.maximum(np.maximum.accumulate(prices, axis=1), 1.0)
        dd = (prices - peak) / np.where(peak > 0, peak, 1.0)
        max_dds = np.min(dd, axis=1)

    # VaR (loss quantiles, reported as positive losses)
    var_levels = {"90%": 0.10, "95%": 0.05, "99%": 0.01}
    var_dict = {}
    cvar_dict = {}
    for label, alpha in var_levels.items():
        q = float(np.percentile(terminal, alpha * 100))
        var_dict[label] = -q  # positive number = loss
        tail = terminal[terminal <= q]
        cvar_dict[label] = -float(np.mean(tail)) if len(tail) > 0 else -q

    # Max drawdown stats
    dd_stats = {
        "mean": float(np.mean(max_dds)),
        "median": float(np.median(max_dds)),
        "worst": float(np.min(max_dds)),
        "best": float(np.max(max_dds)),
    }

    # Probability of ruin: touching the loss level at any point, as ruin
    # means. Before 1.12 this counted only paths that ended below it,
    # which, over a year of daily steps, can miss half the paths that
    # touched it; that figure is kept as probability_of_terminal_loss.
    lowest = arr if arr.ndim == 1 else np.cumprod(1 + arr, axis=1).min(axis=1) - 1.0
    ruin_levels = {"10%": -0.10, "20%": -0.20, "50%": -0.50}
    ruin_probs = {}
    terminal_probs = {}
    for label, threshold in ruin_levels.items():
        ruin_probs[label] = float(np.mean(lowest <= threshold))
        terminal_probs[label] = float(np.mean(terminal <= threshold))

    return SimulationSummary(
        var=var_dict,
        cvar=cvar_dict,
        max_drawdown=dd_stats,
        probability_of_ruin=ruin_probs,
        probability_of_terminal_loss=terminal_probs,
        mean_return=float(np.mean(terminal)),
        median_return=float(np.median(terminal)),
        std_return=float(np.std(terminal)),
        skewness=float(stats.skew(terminal)),
        kurtosis=float(stats.kurtosis(terminal)),
        n_steps=1 if arr.ndim == 1 else int(arr.shape[1]),
    )
