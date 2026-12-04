"""Monte Carlo pricing for exotic options (barrier, Asian).

All simulations are fully vectorised using NumPy broadcasting.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "barrier_option_knock_out",
    "asian_option_arithmetic",
]


_BARRIER_TYPES = ("down-and-out", "up-and-out")
_OPTION_TYPES = ("call", "put")


def _check_inputs(option_type: str, T: float, sigma: float, steps: int, sims: int) -> None:
    if option_type not in _OPTION_TYPES:
        raise ValueError(f"option_type must be one of {_OPTION_TYPES}, got {option_type!r}.")
    if T <= 0:
        raise ValueError(f"T must be positive, got {T!r}.")
    if sigma < 0:
        raise ValueError(f"sigma must not be negative, got {sigma!r}.")
    if steps < 1 or sims < 1:
        raise ValueError(f"steps and sims must be at least 1, got {steps!r} and {sims!r}.")


def barrier_option_knock_out(
    S0: float,
    K: float,
    H: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    barrier_type: str = "down-and-out",
    steps: int = 1000,
    sims: int = 10000,
    rng_seed: int | None = None,
) -> float:
    """Price a knock-out barrier option via vectorised Monte Carlo.

    The option pays as a plain call or put at maturity unless the price
    touches the barrier first, in which case it pays nothing. The barrier
    is watched at each of the ``steps`` dates, so the price is that of a
    discretely monitored option: with daily monitoring it is worth more
    than the continuously monitored closed form of Reiner and Rubinstein
    (1991), because the price can cross and return between two dates
    unseen. Broadie, Glasserman and Kou (1997) show the two agree when the
    closed form's barrier is moved away from the spot by a factor of
    ``exp(0.5826 * sigma * sqrt(T / steps))``.

    Args:
        S0: Initial spot price.
        K: Strike price.
        H: Barrier level.
        T: Time to maturity in years.
        r: Risk-free rate.
        sigma: Volatility.
        option_type: ``"call"`` or ``"put"``.
        barrier_type: ``"down-and-out"`` (knocked out at or below ``H``) or
            ``"up-and-out"`` (knocked out at or above ``H``).
        steps: Monitoring dates per path.
        sims: Number of simulated paths.
        rng_seed: Seed for reproducibility.

    Returns:
        Estimated option price. Zero if the spot starts at or beyond the
        barrier, since the option is knocked out at inception.

    Raises:
        ValueError: On an unknown ``option_type`` or ``barrier_type``, or
            on a non-positive maturity, a negative volatility, or fewer
            than one step or path.

    Notes:
        Before QuantLite 1.13 only ``"down-and-out"`` was implemented and
        any other ``barrier_type`` returned the plain option's price: an
        up-and-out call with spot and strike 100 and a barrier at 120
        priced at 10.39 where 1.32 is right.
    """
    _check_inputs(option_type, T, sigma, steps, sims)
    if barrier_type not in _BARRIER_TYPES:
        raise ValueError(f"barrier_type must be one of {_BARRIER_TYPES}, got {barrier_type!r}.")
    down = barrier_type == "down-and-out"
    if (down and S0 <= H) or (not down and S0 >= H):
        return 0.0

    rng = np.random.default_rng(rng_seed)
    dt = T / steps
    disc_factor = math.exp(-r * T)

    # Vectorised path generation: (sims, steps)
    Z = rng.normal(size=(sims, steps))
    log_increments = (r - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * Z
    log_paths = np.cumsum(log_increments, axis=1)
    paths = S0 * np.exp(log_paths)  # (sims, steps)

    knocked_out = np.any(paths <= H, axis=1) if down else np.any(paths >= H, axis=1)

    final_prices = paths[:, -1]

    if option_type == "call":
        payoffs = np.maximum(final_prices - K, 0.0)
    else:
        payoffs = np.maximum(K - final_prices, 0.0)

    payoffs[knocked_out] = 0.0
    return float(disc_factor * np.mean(payoffs))


def asian_option_arithmetic(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    steps: int = 1000,
    sims: int = 10000,
    rng_seed: int | None = None,
) -> float:
    """Price an arithmetic average Asian option via vectorised Monte Carlo.

    Args:
        S0: Initial spot price.
        K: Strike price.
        T: Time to maturity in years.
        r: Risk-free rate.
        sigma: Volatility.
        option_type: ``"call"`` or ``"put"``.
        steps: Time steps per path.
        sims: Number of simulated paths.
        rng_seed: Seed for reproducibility.

    Returns:
        Estimated option price.

    Raises:
        ValueError: On an unknown ``option_type``, a non-positive maturity,
            a negative volatility, or fewer than one step or path.
    """
    _check_inputs(option_type, T, sigma, steps, sims)
    rng = np.random.default_rng(rng_seed)
    dt = T / steps
    disc_factor = math.exp(-r * T)

    Z = rng.normal(size=(sims, steps))
    log_increments = (r - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * Z
    log_paths = np.cumsum(log_increments, axis=1)
    paths = S0 * np.exp(log_paths)

    # Include S0 in average
    full_paths = np.column_stack([np.full(sims, S0), paths])
    avg_prices = np.mean(full_paths, axis=1)

    if option_type == "call":
        payoffs = np.maximum(avg_prices - K, 0.0)
    else:
        payoffs = np.maximum(K - avg_prices, 0.0)

    return float(disc_factor * np.mean(payoffs))
