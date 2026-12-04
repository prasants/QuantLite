"""Monte Carlo simulation utilities for backtesting and scenario analysis."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from .backtesting.legacy import legacy_run_backtest as run_backtest

__all__ = ["run_monte_carlo_sims"]


def run_monte_carlo_sims(
    price_data: pd.Series,
    signal_function: Callable[[int, pd.Series], int],
    n_sims: int = 100,
    noise_scale: float | None = None,
    mode: str = "perturb",
    rng_seed: int | None = None,
    *,
    freq: int = 252,
) -> list[dict[str, Any]]:
    """Run multiple backtests on perturbed or synthetic price paths.

    Args:
        price_data: Base price series.
        signal_function: Signal callable ``(idx, price_data) -> {-1, 0, 1}``.
        n_sims: Number of simulations.
        noise_scale: Scale of the noise. In ``"perturb"`` mode it is the
            standard deviation of the proportional noise on each price. In
            ``"replace"`` mode it is the standard deviation of each
            period's return. In ``"gbm"`` mode it multiplies the
            volatility estimated from ``price_data``: 1.0 simulates at the
            data's own volatility, 0.5 at half of it. If ``None`` (the
            default) it is 0.01 in ``"perturb"`` and ``"replace"`` modes
            and 1.0 in ``"gbm"`` mode.
        mode: One of ``"perturb"``, ``"gbm"``, or ``"replace"``. In
            ``"gbm"`` mode the paths are geometric Brownian motion
            starting at the first price, with the drift and volatility
            estimated from the log returns of ``price_data``: the
            volatility is their sample standard deviation (ddof=1)
            times ``sqrt(freq)`` times ``noise_scale``, and the drift is
            set so that the expected log growth per year of the paths
            equals the data's mean log return times ``freq``, whatever
            the ``noise_scale``.
        rng_seed: Seed for reproducibility.
        freq: Periods per year, used to annualise the drift and
            volatility in ``"gbm"`` mode.

    Returns:
        List of backtest result dicts.

    Raises:
        ValueError: On invalid ``mode`` (checked before any simulation, so
            also when ``n_sims`` is 0) or non-Series input. In ``"gbm"``
            mode also when the series has fewer than 3 prices or a price
            that is not positive, since the drift and volatility cannot be
            estimated.

    Notes:
        Before QuantLite 1.13 ``"gbm"`` mode ignored ``noise_scale`` and
        simulated with a fixed drift of 5% and volatility of 20% whatever
        the input data were, and an unknown mode with ``n_sims=0`` returned
        an empty list without error. It now simulates at the drift and
        volatility of the data.
    """
    rng = np.random.default_rng(rng_seed)

    if not isinstance(price_data, pd.Series):
        raise ValueError("price_data must be a pandas Series")
    if mode not in ("perturb", "gbm", "replace"):
        raise ValueError(f"Unknown mode {mode!r}. Choose from ['perturb', 'gbm', 'replace'].")
    if noise_scale is None:
        noise_scale = 1.0 if mode == "gbm" else 0.01

    results: list[dict[str, Any]] = []
    base_index = price_data.index
    base_values = price_data.to_numpy(dtype=float)

    gbm_mu = gbm_sigma = 0.0
    if mode == "gbm":
        if len(base_values) < 3 or not np.all(base_values > 0):
            raise ValueError(
                "gbm mode needs at least 3 prices, all positive, to estimate the drift "
                f"and volatility; got {len(base_values)} prices."
            )
        log_ret = np.diff(np.log(base_values))
        gbm_sigma = float(np.std(log_ret, ddof=1)) * np.sqrt(freq) * noise_scale
        gbm_mu = float(np.mean(log_ret)) * freq + 0.5 * gbm_sigma**2

    for _ in range(n_sims):
        if mode == "perturb":
            noise = rng.normal(loc=0.0, scale=noise_scale, size=len(base_values))
            sim_vals = base_values * (1 + noise)
        elif mode == "gbm":
            sim_vals = _simulate_gbm_series(
                base_values[0],
                len(base_values),
                mu=gbm_mu,
                sigma=gbm_sigma,
                dt=1.0 / freq,
                rng=rng,
            )
        elif mode == "replace":
            daily_returns = rng.normal(loc=0.0, scale=noise_scale, size=len(base_values) - 1)
            cum_returns = np.concatenate([[0.0], np.cumsum(np.log1p(daily_returns))])
            sim_vals = base_values[0] * np.exp(cum_returns)
        else:  # pragma: no cover - the mode was validated above
            raise ValueError(f"Unknown mode {mode!r}.")

        sim_prices = pd.Series(sim_vals, index=base_index)
        result = run_backtest(sim_prices, signal_function)
        results.append(result)

    return results


def _simulate_gbm_series(
    S0: float,
    n_points: int,
    mu: float = 0.05,
    sigma: float = 0.2,
    dt: float = 1 / 252,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a single GBM path (helper for MC sims)."""
    if rng is None:
        rng = np.random.default_rng()
    steps = n_points - 1
    if steps <= 0:
        return np.array([S0])
    dW = rng.normal(0, np.sqrt(dt), size=steps)
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * dW
    prices = np.empty(n_points)
    prices[0] = S0
    prices[1:] = S0 * np.exp(np.cumsum(log_returns))
    return prices
