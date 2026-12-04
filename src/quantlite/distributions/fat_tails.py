"""Fat-tailed return generators: Student-t, Levy stable, regime-switching, and Kou's model.

These processes generate return series with realistic tail behaviour,
unlike Gaussian models that systematically underestimate extreme events.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "student_t_process",
    "levy_stable_process",
    "regime_switching_gbm",
    "kou_double_exponential_jump",
    "RegimeParams",
]


@dataclass(frozen=True)
class RegimeParams:
    """Parameters for a single regime in a Markov-switching model.

    Args:
        mu: Annualised drift.
        sigma: Annualised volatility.
    """

    mu: float
    sigma: float

    def __repr__(self) -> str:
        return f"RegimeParams(mu={self.mu:.4f}, sigma={self.sigma:.4f})"


def student_t_process(
    nu: float = 4.0,
    mu: float = 0.0,
    sigma: float = 0.01,
    n_steps: int = 252,
    rng_seed: int | None = None,
) -> np.ndarray:
    """Generate returns from a scaled Student-t distribution.

    Student-t returns exhibit power-law tails with tail index
    approximately equal to ``nu``. Lower ``nu`` means fatter tails;
    ``nu > 30`` approximates Gaussian behaviour.

    Args:
        nu: Degrees of freedom (controls tail heaviness).
        mu: Location (mean return per step).
        sigma: Scale (volatility per step).
        n_steps: Number of return observations.
        rng_seed: Seed for reproducibility.

    Returns:
        Array of ``n_steps`` returns.

    Raises:
        ValueError: If ``nu <= 2`` (variance undefined).
    """
    if nu <= 2:
        raise ValueError("nu must be > 2 for finite variance")

    rng = np.random.default_rng(rng_seed)
    # Scale so that the variance equals sigma^2
    scale = sigma * np.sqrt((nu - 2) / nu)
    raw = rng.standard_t(df=nu, size=n_steps)
    return np.asarray(mu + scale * raw)


def levy_stable_process(
    alpha: float = 1.7,
    beta: float = 0.0,
    mu: float = 0.0,
    sigma: float = 0.01,
    n_steps: int = 252,
    rng_seed: int | None = None,
) -> np.ndarray:
    """Generate returns from a Levy alpha-stable distribution.

    Stable distributions generalise the Gaussian and allow for
    infinite variance (when ``alpha < 2``) and skewness. The draws use
    scipy's default parameterisation, Nolan's S1.

    Args:
        alpha: Stability parameter (0 < alpha <= 2). Lower = fatter tails.
        beta: Skewness parameter (-1 <= beta <= 1).
        mu: Location parameter (S1 location; the mean when ``alpha > 1``).
        sigma: Stable scale parameter. It is not the standard deviation,
            which is infinite for ``alpha < 2``; for ``alpha = 2`` the
            standard deviation is ``sigma * sqrt(2)``.
        n_steps: Number of return observations.
        rng_seed: Seed for reproducibility.

    Returns:
        Array of ``n_steps`` returns.

    Raises:
        ValueError: On invalid alpha or beta.
    """
    if not (0 < alpha <= 2):
        raise ValueError("alpha must be in (0, 2]")
    if not (-1 <= beta <= 1):
        raise ValueError("beta must be in [-1, 1]")

    from scipy.stats import levy_stable

    rng = np.random.default_rng(rng_seed)
    # scipy's levy_stable defaults to Nolan's S1 parameterisation (not the S0 or M forms)
    samples = levy_stable.rvs(
        alpha, beta, loc=mu, scale=sigma, size=n_steps, random_state=rng
    )
    return np.asarray(samples)


def regime_switching_gbm(
    params_by_regime: list[RegimeParams],
    transition_matrix: np.ndarray,
    n_steps: int = 252,
    dt: float = 1 / 252,
    S0: float = 100.0,
    rng_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a Markov regime-switching GBM.

    Each regime has its own drift and volatility. Regime transitions
    follow a discrete Markov chain with the given transition matrix.

    Args:
        params_by_regime: List of ``RegimeParams``, one per regime.
        transition_matrix: Row-stochastic matrix of shape
            ``(n_regimes, n_regimes)``.
        n_steps: Number of time steps.
        dt: Time increment in years.
        S0: Initial price.
        rng_seed: Seed for reproducibility.

    Returns:
        Tuple of (prices array of length ``n_steps + 1``,
        regimes array of length ``n_steps``).

    Raises:
        ValueError: On dimension mismatches, on a transition matrix with a
            negative entry, or on one whose rows do not each sum to one.
    """
    n_regimes = len(params_by_regime)
    transition_matrix = np.asarray(transition_matrix, dtype=float)
    if transition_matrix.shape != (n_regimes, n_regimes):
        raise ValueError("transition_matrix shape must match number of regimes")
    if np.any(transition_matrix < 0):
        raise ValueError("transition_matrix must not contain negative probabilities")
    row_sums = transition_matrix.sum(axis=1)
    if not np.allclose(row_sums, 1.0, rtol=0.0, atol=1e-8):
        raise ValueError(
            f"Each row of transition_matrix must sum to 1; the row sums are "
            f"{np.round(row_sums, 6).tolist()}. Normalise each row."
        )

    rng = np.random.default_rng(rng_seed)

    # Pre-draw all random variates
    dW = rng.normal(0, np.sqrt(dt), size=n_steps)
    regime_draws = rng.random(size=n_steps)

    prices = np.empty(n_steps + 1)
    prices[0] = S0
    regimes = np.empty(n_steps, dtype=int)

    # Start in regime 0
    current_regime = 0

    for t in range(n_steps):
        regimes[t] = current_regime
        p = params_by_regime[current_regime]
        drift = (p.mu - 0.5 * p.sigma**2) * dt
        diffusion = p.sigma * dW[t]
        prices[t + 1] = prices[t] * np.exp(drift + diffusion)

        # Transition
        cum_probs = np.cumsum(transition_matrix[current_regime])
        current_regime = int(np.searchsorted(cum_probs, regime_draws[t]))
        current_regime = min(current_regime, n_regimes - 1)

    return prices, regimes


def kou_double_exponential_jump(
    S0: float = 100.0,
    mu: float = 0.05,
    sigma: float = 0.2,
    lam: float = 1.0,
    p: float = 0.4,
    eta1: float = 10.0,
    eta2: float = 5.0,
    dt: float = 1 / 252,
    n_steps: int = 252,
    rng_seed: int | None = None,
    *,
    compensated: bool = False,
) -> np.ndarray:
    """Simulate Kou's double-exponential jump-diffusion model.

    Unlike Merton's model (Gaussian jumps), Kou uses asymmetric
    double-exponential jump sizes, producing a better fit to the
    leptokurtic, asymmetric returns observed in practice.

    Args:
        S0: Initial price.
        mu: Annualised drift. With ``compensated=False`` it is the drift
            of the continuous part only, and the expected price grows at
            ``mu + lam * kappa``. With ``compensated=True`` it is the
            expected growth of the price, ``E[S_T] = S0 * exp(mu * T)``.
        sigma: Annualised diffusion volatility.
        lam: Jump intensity (expected jumps per year).
        p: Probability of an upward jump (0 to 1).
        eta1: Rate parameter for upward jumps (mean = 1/eta1).
            Must be > 1 for finite expectation of exp(J).
        eta2: Rate parameter for downward jumps (mean = 1/eta2). Must
            be > 0.
        dt: Time increment in years.
        n_steps: Number of time steps.
        rng_seed: Seed for reproducibility.
        compensated: If ``True``, subtract ``lam * kappa`` from the drift,
            where ``kappa = E[exp(J)] - 1 = p * eta1 / (eta1 - 1) +
            (1 - p) * eta2 / (eta2 + 1) - 1``, so that ``mu`` is the
            expected growth rate of the price (Kou, 2002). If ``False``
            (the default) the paths are the same as in earlier versions.

    Returns:
        Price path of length ``n_steps + 1``.

    Raises:
        ValueError: If ``eta1 <= 1`` (required for finite moments), if
            ``eta2 <= 0``, or if ``p`` is outside [0, 1].

    Notes:
        Before QuantLite 1.13 there was no compensator, so ``mu`` was not
        the expected growth of the price. With ``p=0.4``, ``eta1=10``,
        ``eta2=5`` and ``lam=3``, ``kappa`` is -0.056 and the expected price
        grew about 16.7 points a year more slowly than ``mu`` suggested.
        The default ``compensated=False`` keeps those paths unchanged.
    """
    if eta1 <= 1:
        raise ValueError("eta1 must be > 1 for finite E[exp(J)]")
    if eta2 <= 0:
        raise ValueError("eta2 must be > 0")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p must lie in [0, 1]")

    rng = np.random.default_rng(rng_seed)

    dW = rng.normal(0, np.sqrt(dt), size=n_steps)
    N_jumps = rng.poisson(lam * dt, size=n_steps)

    drift = mu - 0.5 * sigma**2
    if compensated:
        kappa = p * eta1 / (eta1 - 1) + (1 - p) * eta2 / (eta2 + 1) - 1
        drift -= lam * kappa
    log_increments = drift * dt + sigma * dW

    for t in range(n_steps):
        if N_jumps[t] > 0:
            for _ in range(N_jumps[t]):
                if rng.random() < p:
                    # Upward jump: exponential with rate eta1
                    jump = rng.exponential(1.0 / eta1)
                else:
                    # Downward jump: negative exponential with rate eta2
                    jump = -rng.exponential(1.0 / eta2)
                log_increments[t] += jump

    prices = np.empty(n_steps + 1)
    prices[0] = S0
    prices[1:] = S0 * np.exp(np.cumsum(log_increments))

    return prices
