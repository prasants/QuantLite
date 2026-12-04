"""Copula fitting, simulation, and tail dependence analysis.

Provides Gaussian, Student-t, Clayton, Gumbel, and Frank copulas with
a common interface for fitting, simulation, log-likelihood, and tail
dependence measurement. All copulas work in the bivariate case.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy import optimize, special, stats
from scipy.stats import kendalltau, rankdata, spearmanr

__all__ = [
    "GaussianCopula",
    "StudentTCopula",
    "ClaytonCopula",
    "GumbelCopula",
    "FrankCopula",
    "CopulaFitResult",
    "select_best_copula",
]


def _to_uniform(data: np.ndarray) -> np.ndarray:
    """Transform data columns to pseudo-uniform margins via rank transform.

    Args:
        data: Array of shape ``(n, 2)`` with raw observations.

    Returns:
        Array of shape ``(n, 2)`` with values in ``(0, 1)``.
    """
    n = data.shape[0]
    u = np.column_stack([
        rankdata(data[:, j], method="ordinal") / (n + 1)
        for j in range(data.shape[1])
    ])
    return u


@dataclass(frozen=True)
class CopulaFitResult:
    """Result of copula model selection.

    Attributes:
        name: Family name of the chosen copula.
        copula: The fitted copula object.
        log_likelihood: Log-likelihood of the data under the fitted copula.
        aic: Akaike information criterion.
        bic: Bayesian information criterion.
        n_params: Number of fitted parameters.
        failures: Families that could not be fitted, mapped to the reason.
            Empty when every family fitted.
    """

    name: str
    copula: Any
    log_likelihood: float
    aic: float
    bic: float
    n_params: int
    failures: dict[str, str] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"CopulaFitResult(name={self.name!r}, "
            f"AIC={self.aic:.2f}, BIC={self.bic:.2f})"
        )


class BaseCopula(ABC):
    """Abstract base class for bivariate copulas."""

    @abstractmethod
    def fit(self, data: np.ndarray) -> None:
        """Fit copula parameters from bivariate data.

        Args:
            data: Array of shape ``(n, 2)`` with raw observations.
        """

    @abstractmethod
    def simulate(self, n: int, rng_seed: int | None = None) -> np.ndarray:
        """Simulate ``n`` samples from the fitted copula.

        Args:
            n: Number of samples.
            rng_seed: Seed for reproducibility.

        Returns:
            Array of shape ``(n, 2)`` with uniform marginals.
        """

    @abstractmethod
    def log_likelihood(self, data: np.ndarray) -> float:
        """Compute log-likelihood on uniform-transformed data.

        Args:
            data: Array of shape ``(n, 2)`` with raw observations.

        Returns:
            Total log-likelihood.
        """

    @abstractmethod
    def n_params(self) -> int:
        """Number of fitted parameters."""

    def tail_dependence(self) -> dict[str, float]:
        """Return lower and upper tail dependence coefficients.

        Returns:
            Dict with keys ``"lower"`` and ``"upper"``.
        """
        return {
            "lower": self.lower_tail_dependence(),
            "upper": self.upper_tail_dependence(),
        }

    @abstractmethod
    def lower_tail_dependence(self) -> float:
        """Lower tail dependence coefficient."""

    @abstractmethod
    def upper_tail_dependence(self) -> float:
        """Upper tail dependence coefficient."""

    def aic(self, data: np.ndarray) -> float:
        """Akaike Information Criterion."""
        return 2 * self.n_params() - 2 * self.log_likelihood(data)

    def bic(self, data: np.ndarray) -> float:
        """Bayesian Information Criterion."""
        n = data.shape[0]
        return float(self.n_params() * np.log(n) - 2 * self.log_likelihood(data))


class GaussianCopula(BaseCopula):
    """Bivariate Gaussian copula.

    Parametrised by the Pearson correlation of the Gaussian latent
    variables. Has zero tail dependence for all correlations < 1.
    """

    def __init__(self) -> None:
        self.rho: float = 0.0

    def fit(self, data: np.ndarray) -> None:
        """Fit via Spearman rank correlation (consistent estimator).

        Args:
            data: Array of shape ``(n, 2)``.
        """
        u = _to_uniform(data)
        rho_s, _ = spearmanr(u[:, 0], u[:, 1])
        # Convert Spearman to Pearson for Gaussian copula
        self.rho = float(2 * np.sin(np.pi * rho_s / 6))

    def simulate(self, n: int, rng_seed: int | None = None) -> np.ndarray:
        """Simulate from bivariate Gaussian copula.

        Args:
            n: Number of samples.
            rng_seed: Random seed.

        Returns:
            Array of shape ``(n, 2)`` with uniform marginals.
        """
        rng = np.random.default_rng(rng_seed)
        cov = np.array([[1.0, self.rho], [self.rho, 1.0]])
        z = rng.multivariate_normal([0, 0], cov, size=n)
        return np.asarray(stats.norm.cdf(z))

    def log_likelihood(self, data: np.ndarray) -> float:
        """Log-likelihood of the Gaussian copula density.

        Args:
            data: Array of shape ``(n, 2)``.

        Returns:
            Total log-likelihood.
        """
        u = _to_uniform(data)
        u = np.clip(u, 1e-10, 1 - 1e-10)
        z = stats.norm.ppf(u)
        rho = self.rho
        if abs(rho) > 0.9999:
            rho = np.sign(rho) * 0.9999

        det = 1 - rho**2
        n_obs = z.shape[0]
        ll = -0.5 * n_obs * np.log(det) - (1 / (2 * det)) * np.sum(
            rho**2 * (z[:, 0]**2 + z[:, 1]**2) - 2 * rho * z[:, 0] * z[:, 1]
        )
        return float(ll)

    def n_params(self) -> int:
        return 1

    def lower_tail_dependence(self) -> float:
        """Gaussian copula has zero tail dependence (unless rho = 1)."""
        return 0.0

    def upper_tail_dependence(self) -> float:
        """Gaussian copula has zero tail dependence (unless rho = 1)."""
        return 0.0

    def __repr__(self) -> str:
        return f"GaussianCopula(rho={self.rho:.4f})"


class StudentTCopula(BaseCopula):
    """Bivariate Student-t copula.

    Has symmetric tail dependence that increases with lower degrees
    of freedom and higher correlation. This is the key advantage
    over the Gaussian copula for modelling joint extremes.
    """

    def __init__(self) -> None:
        self.rho: float = 0.0
        self.nu: float = 10.0

    def fit(self, data: np.ndarray) -> None:
        """Fit rho from Kendall's tau and nu by maximum likelihood.

        The correlation is ``rho = sin(pi * tau / 2)``, which holds for every
        elliptical copula. The degrees of freedom are found by maximum
        likelihood given rho, within the bounds ``2.1 <= nu <= 100``; a
        sample that is closer to Gaussian than nu = 100 is fitted at 100.

        Args:
            data: Array of shape ``(n, 2)``.

        Notes:
            Before QuantLite 1.13 rho was set from Spearman's rho with the
            Gaussian-copula relation ``2 sin(pi rho_s / 6)``, which is not
            consistent for a t copula. On 20,000 draws with rho = 0.7 and
            nu = 4 it returned 0.685; Kendall's tau returns 0.700.
        """
        u = _to_uniform(data)
        tau, _ = kendalltau(u[:, 0], u[:, 1])
        self.rho = float(np.sin(np.pi * float(tau) / 2))

        # MLE for nu, conditional on rho
        u_clipped = np.clip(u, 1e-10, 1 - 1e-10)

        def neg_ll(log_nu: float) -> float:
            nu = np.exp(log_nu)
            if nu < 2.01 or nu > 200:
                return 1e10
            z = stats.t.ppf(u_clipped, df=nu)
            rho = self.rho
            if abs(rho) > 0.9999:
                rho = np.sign(rho) * 0.9999
            det = 1 - rho**2

            # t-copula density
            n_obs = z.shape[0]
            quad = (z[:, 0]**2 + z[:, 1]**2 - 2 * rho * z[:, 0] * z[:, 1]) / det
            ll = n_obs * (
                special.gammaln((nu + 2) / 2)
                - special.gammaln(nu / 2)
                - np.log(np.pi * nu)
                - 0.5 * np.log(det)
            )
            ll += -(nu + 2) / 2 * np.sum(np.log(1 + quad / nu))
            # Subtract marginal t densities
            ll -= np.sum(stats.t.logpdf(z[:, 0], df=nu))
            ll -= np.sum(stats.t.logpdf(z[:, 1], df=nu))
            return float(-ll)

        result = optimize.minimize_scalar(neg_ll, bounds=(np.log(2.1), np.log(100)), method="bounded")
        self.nu = float(np.exp(result.x))

    def simulate(self, n: int, rng_seed: int | None = None) -> np.ndarray:
        """Simulate from bivariate Student-t copula.

        Args:
            n: Number of samples.
            rng_seed: Random seed.

        Returns:
            Array of shape ``(n, 2)`` with uniform marginals.
        """
        rng = np.random.default_rng(rng_seed)
        cov = np.array([[1.0, self.rho], [self.rho, 1.0]])
        z = rng.multivariate_normal([0, 0], cov, size=n)
        chi2 = rng.chisquare(df=self.nu, size=n)
        t_samples = z / np.sqrt(chi2[:, np.newaxis] / self.nu)
        return np.asarray(stats.t.cdf(t_samples, df=self.nu))

    def log_likelihood(self, data: np.ndarray) -> float:
        """Log-likelihood of the Student-t copula density.

        Args:
            data: Array of shape ``(n, 2)``.

        Returns:
            Total log-likelihood.
        """
        u = _to_uniform(data)
        u = np.clip(u, 1e-10, 1 - 1e-10)
        z = stats.t.ppf(u, df=self.nu)
        rho = self.rho
        if abs(rho) > 0.9999:
            rho = np.sign(rho) * 0.9999
        det = 1 - rho**2
        nu = self.nu

        n_obs = z.shape[0]
        quad = (z[:, 0]**2 + z[:, 1]**2 - 2 * rho * z[:, 0] * z[:, 1]) / det
        ll = n_obs * (
            special.gammaln((nu + 2) / 2)
            - special.gammaln(nu / 2)
            - np.log(np.pi * nu)
            - 0.5 * np.log(det)
        )
        ll += -(nu + 2) / 2 * np.sum(np.log(1 + quad / nu))
        ll -= np.sum(stats.t.logpdf(z[:, 0], df=nu))
        ll -= np.sum(stats.t.logpdf(z[:, 1], df=nu))
        return float(ll)

    def n_params(self) -> int:
        return 2

    def lower_tail_dependence(self) -> float:
        """Analytical lower tail dependence for Student-t copula.

        lambda_L = 2 * t_{nu+1}(-sqrt((nu+1)(1-rho)/(1+rho)))
        """
        nu, rho = self.nu, self.rho
        if abs(1 + rho) < 1e-10:
            return 0.0
        arg = -np.sqrt((nu + 1) * (1 - rho) / (1 + rho))
        return float(2 * stats.t.cdf(arg, df=nu + 1))

    def upper_tail_dependence(self) -> float:
        """Student-t copula has symmetric tail dependence."""
        return self.lower_tail_dependence()

    def __repr__(self) -> str:
        return f"StudentTCopula(rho={self.rho:.4f}, nu={self.nu:.2f})"


class ClaytonCopula(BaseCopula):
    """Clayton copula: lower tail dependence, no upper tail dependence.

    Particularly useful for modelling joint crashes in financial markets.
    """

    def __init__(self) -> None:
        self.theta: float = 1.0

    def fit(self, data: np.ndarray) -> None:
        """Fit via Kendall's tau inversion: theta = 2*tau / (1 - tau).

        Args:
            data: Array of shape ``(n, 2)``.
        """
        u = _to_uniform(data)
        tau, _ = kendalltau(u[:, 0], u[:, 1])
        tau = float(tau)
        if tau <= 0:
            warnings.warn(
                f"ClaytonCopula.fit: the data's Kendall tau is {tau:.4f}, which is not "
                "positive. The Clayton family cannot represent negative or zero dependence, "
                "so the fit is at its independence limit (theta = 0.01).",
                UserWarning,
                stacklevel=2,
            )
            self.theta = 0.01  # independence limit
        else:
            self.theta = max(2 * tau / (1 - tau), 0.01)

    def simulate(self, n: int, rng_seed: int | None = None) -> np.ndarray:
        """Simulate from Clayton copula using conditional method.

        Args:
            n: Number of samples.
            rng_seed: Random seed.

        Returns:
            Array of shape ``(n, 2)`` with uniform marginals.
        """
        rng = np.random.default_rng(rng_seed)
        u1 = rng.uniform(size=n)
        w = rng.uniform(size=n)
        # Conditional inverse: u2 = (u1^{-theta} * (w^{-theta/(1+theta)} - 1) + 1)^{-1/theta}
        theta = self.theta
        u2 = (u1**(-theta) * (w**(-theta / (1 + theta)) - 1) + 1) ** (-1 / theta)
        return np.column_stack([u1, u2])

    def log_likelihood(self, data: np.ndarray) -> float:
        """Log-likelihood of the Clayton copula density.

        Args:
            data: Array of shape ``(n, 2)``.

        Returns:
            Total log-likelihood.
        """
        u = _to_uniform(data)
        u = np.clip(u, 1e-10, 1 - 1e-10)
        theta = self.theta
        n_obs = u.shape[0]

        ll = n_obs * np.log(1 + theta)
        ll += -(1 + theta) * np.sum(np.log(u[:, 0]) + np.log(u[:, 1]))
        ll += -(2 + 1 / theta) * np.sum(
            np.log(u[:, 0]**(-theta) + u[:, 1]**(-theta) - 1)
        )
        return float(ll)

    def n_params(self) -> int:
        return 1

    def lower_tail_dependence(self) -> float:
        """lambda_L = 2^{-1/theta} for Clayton copula."""
        return float(2 ** (-1 / self.theta))

    def upper_tail_dependence(self) -> float:
        """Clayton copula has zero upper tail dependence."""
        return 0.0

    def __repr__(self) -> str:
        return f"ClaytonCopula(theta={self.theta:.4f})"


class GumbelCopula(BaseCopula):
    """Gumbel copula: upper tail dependence, no lower tail dependence.

    Models joint booms or simultaneous upside extremes.
    """

    def __init__(self) -> None:
        self.theta: float = 1.5

    def fit(self, data: np.ndarray) -> None:
        """Fit via Kendall's tau inversion: theta = 1 / (1 - tau).

        Args:
            data: Array of shape ``(n, 2)``.
        """
        u = _to_uniform(data)
        tau, _ = kendalltau(u[:, 0], u[:, 1])
        tau = float(tau)
        if tau <= 0:
            warnings.warn(
                f"GumbelCopula.fit: the data's Kendall tau is {tau:.4f}, which is not "
                "positive. The Gumbel family cannot represent negative or zero dependence, "
                "so the fit is at its independence limit (theta = 1.01).",
                UserWarning,
                stacklevel=2,
            )
            self.theta = 1.01  # independence limit
        else:
            self.theta = max(1 / (1 - tau), 1.01)

    def simulate(self, n: int, rng_seed: int | None = None) -> np.ndarray:
        """Simulate from Gumbel copula via Marshall-Olkin method.

        Uses a stable distribution to generate the frailty variable.

        Args:
            n: Number of samples.
            rng_seed: Random seed.

        Returns:
            Array of shape ``(n, 2)`` with uniform marginals.
        """
        rng = np.random.default_rng(rng_seed)
        theta = self.theta
        alpha = 1.0 / theta

        # Generate stable(alpha) variate via Chambers-Mallows-Stuck
        v = rng.uniform(-np.pi / 2, np.pi / 2, size=n)
        w = rng.exponential(1.0, size=n)

        if abs(alpha - 1.0) < 1e-10:
            s = np.ones(n)
        else:
            num = np.sin(alpha * (v + np.pi / 2))
            den = (np.cos(v)) ** (1 / alpha)
            frac = np.cos(v - alpha * (v + np.pi / 2)) / w
            s = num / den * frac ** ((1 - alpha) / alpha)

        # Generate exponentials and transform
        e1 = rng.exponential(1.0, size=n)
        e2 = rng.exponential(1.0, size=n)

        u1 = np.exp(-(e1 / s) ** alpha)
        u2 = np.exp(-(e2 / s) ** alpha)
        return np.column_stack([u1, u2])

    def log_likelihood(self, data: np.ndarray) -> float:
        """Log-likelihood of the Gumbel copula density.

        Args:
            data: Array of shape ``(n, 2)``.

        Returns:
            Total log-likelihood.
        """
        u = _to_uniform(data)
        u = np.clip(u, 1e-10, 1 - 1e-10)
        theta = self.theta

        # c(u, v) = exp(-A) (x y)^(theta-1) / (u v) * s^(1/theta - 2) * (A + theta - 1)
        # with x = -ln u, y = -ln v, s = x^theta + y^theta, A = s^(1/theta).
        lx = np.log(-np.log(u[:, 0]))
        ly = np.log(-np.log(u[:, 1]))
        log_s = np.logaddexp(theta * lx, theta * ly)
        big_a = np.exp(log_s / theta)
        log_c = (
            -big_a
            + (theta - 1) * (lx + ly)
            + np.exp(lx) + np.exp(ly)
            + (1 / theta - 2) * log_s
            + np.log(big_a + theta - 1)
        )
        return float(np.sum(log_c))

    def n_params(self) -> int:
        return 1

    def lower_tail_dependence(self) -> float:
        """Gumbel copula has zero lower tail dependence."""
        return 0.0

    def upper_tail_dependence(self) -> float:
        """lambda_U = 2 - 2^{1/theta} for Gumbel copula."""
        return float(2 - 2 ** (1 / self.theta))

    def __repr__(self) -> str:
        return f"GumbelCopula(theta={self.theta:.4f})"


class FrankCopula(BaseCopula):
    """Frank copula: symmetric, zero tail dependence.

    Useful as a null model or when dependence is symmetric and
    concentrated in the interior rather than the tails.
    """

    def __init__(self) -> None:
        self.theta: float = 1.0

    def fit(self, data: np.ndarray) -> None:
        """Fit via Kendall's tau inversion (numerical).

        Solves ``tau(theta) = tau`` for ``|theta|`` up to 1000, which covers
        ``|tau|`` up to 0.99. For ``|tau| < 0.01`` the small-tau relation
        ``theta = 9 * tau`` is used. For ``|tau| > 0.99`` theta is set to
        +/-1000 and a ``UserWarning`` is raised.

        Args:
            data: Array of shape ``(n, 2)``.

        Raises:
            ValueError: If Kendall's tau is undefined (a constant column).

        Notes:
            Before QuantLite 1.13 the search stopped at theta = 50 and, when
            no root was found (Kendall tau above about 0.92), set theta to
            0.01, which is independence. Data with tau 0.94 were fitted with
            theta = 0.01 where the inversion gives about 60.
        """
        u = _to_uniform(data)
        tau, _ = kendalltau(u[:, 0], u[:, 1])
        tau = float(tau)
        if not np.isfinite(tau):
            raise ValueError(
                "FrankCopula.fit: Kendall's tau is undefined, usually because a column is "
                "constant. Pass data with variation in both columns."
            )

        if abs(tau) < 0.01:
            self.theta = 9.0 * tau
        elif abs(tau) > 0.99:
            warnings.warn(
                f"FrankCopula.fit: |Kendall tau| = {abs(tau):.4f} is above 0.99, beyond what "
                f"the fit resolves. Theta is set to {np.sign(tau) * _FRANK_THETA_MAX:.0f}, "
                "the end of the search bracket.",
                UserWarning,
                stacklevel=2,
            )
            self.theta = float(np.sign(tau) * _FRANK_THETA_MAX)
        else:
            root = optimize.brentq(
                lambda t: _frank_tau(t) - abs(tau), 0.05, _FRANK_THETA_MAX, xtol=1e-12
            )
            self.theta = float(np.sign(tau) * root)

    def simulate(self, n: int, rng_seed: int | None = None) -> np.ndarray:
        """Simulate from Frank copula using conditional method.

        Args:
            n: Number of samples.
            rng_seed: Random seed.

        Returns:
            Array of shape ``(n, 2)`` with uniform marginals.
        """
        rng = np.random.default_rng(rng_seed)
        u1 = rng.uniform(size=n)
        w = rng.uniform(size=n)
        theta = self.theta

        if abs(theta) < 1e-10:
            return np.column_stack([u1, rng.uniform(size=n)])

        # Conditional inverse, written in logs so that large |theta| does not
        # overflow. A negative theta is the positive-theta copula with the
        # second margin reflected.
        t = abs(theta)
        with np.errstate(divide="ignore"):
            log_num = np.logaddexp(np.log1p(-w) - t * u1, np.log(w) - t)
            log_den = np.logaddexp(np.log(w), np.log1p(-w) - t * u1)
        u2 = -(log_num - log_den) / t
        u2 = np.clip(u2, 0, 1)
        if theta < 0:
            u2 = 1 - u2
        return np.column_stack([u1, u2])

    def log_likelihood(self, data: np.ndarray) -> float:
        """Log-likelihood of the Frank copula density.

        Args:
            data: Array of shape ``(n, 2)``.

        Returns:
            Total log-likelihood.
        """
        u = _to_uniform(data)
        u = np.clip(u, 1e-10, 1 - 1e-10)
        theta = self.theta

        if abs(theta) < 1e-10:
            return 0.0

        # c = t (1 - e^-t) e^{-t(u+v)} / D^2 with
        # D = e^{-tu} (1 - e^{-tv}) + e^{-tv} (1 - e^{-t(1-v)}); a negative theta
        # is the positive-theta density at (u, 1 - v).
        t = abs(theta)
        a = u[:, 0]
        b = 1 - u[:, 1] if theta < 0 else u[:, 1]
        log_d = np.logaddexp(
            -t * a + np.log(-np.expm1(-t * b)),
            -t * b + np.log(-np.expm1(-t * (1 - b))),
        )
        log_c = np.log(t) + np.log(-np.expm1(-t)) - t * (a + b) - 2 * log_d
        return float(np.sum(log_c))

    def n_params(self) -> int:
        return 1

    def lower_tail_dependence(self) -> float:
        """Frank copula has zero tail dependence."""
        return 0.0

    def upper_tail_dependence(self) -> float:
        """Frank copula has zero tail dependence."""
        return 0.0

    def __repr__(self) -> str:
        return f"FrankCopula(theta={self.theta:.4f})"


_FRANK_THETA_MAX = 1000.0


def _frank_debye1(t: float) -> float:
    """First Debye function ``D_1(t) = (1/t) int_0^t x / (e^x - 1) dx`` for ``t > 0``."""
    if t < 2.0:
        from scipy.integrate import quad

        value, _ = quad(lambda x: 1.0 if x < 1e-12 else x / np.expm1(x), 0.0, t)
        return float(value / t)
    # Closed form from the tail integral: pi^2 / 6 - [-t ln(1 - e^-t) + Li2(e^-t)].
    z = np.exp(-t)
    tail = -t * np.log1p(-z) + special.spence(1 - z)
    return float((np.pi**2 / 6 - tail) / t)


def _frank_tau(t: float) -> float:
    """Kendall's tau of the Frank copula for ``t > 0``: ``1 - 4 (1 - D_1(t)) / t``."""
    return 1 - 4 * (1 - _frank_debye1(t)) / t


def select_best_copula(data: np.ndarray) -> CopulaFitResult:
    """Fit all copulas and return the best by AIC.

    The Student-t copula's degrees of freedom are searched within
    ``2.1 <= nu <= 100``.

    Args:
        data: Array of shape ``(n, 2)`` with raw observations.

    Returns:
        A ``CopulaFitResult`` for the best-fitting copula. Its ``failures``
        field lists any family that could not be fitted and why.

    Raises:
        RuntimeError: If no family could be fitted; the message lists the
            reason for each.
    """
    copulas: list[tuple[str, BaseCopula]] = [
        ("Gaussian", GaussianCopula()),
        ("Student-t", StudentTCopula()),
        ("Clayton", ClaytonCopula()),
        ("Gumbel", GumbelCopula()),
        ("Frank", FrankCopula()),
    ]

    results: list[CopulaFitResult] = []
    failures: dict[str, str] = {}
    n = data.shape[0]

    for name, cop in copulas:
        try:
            with warnings.catch_warnings():
                # A family at its independence limit is reported by its AIC.
                warnings.simplefilter("ignore", UserWarning)
                cop.fit(data)
            ll = cop.log_likelihood(data)
            k = cop.n_params()
            aic = 2 * k - 2 * ll
            bic = k * np.log(n) - 2 * ll
            results.append(CopulaFitResult(
                name=name, copula=cop, log_likelihood=ll,
                aic=aic, bic=bic, n_params=k,
            ))
        except Exception as exc:
            failures[name] = f"{type(exc).__name__}: {exc}"

    if not results:
        reasons = "; ".join(f"{k}: {v}" for k, v in failures.items())
        raise RuntimeError(f"No copula could be fitted to the data. Reasons: {reasons}")

    best = min(results, key=lambda r: r.aic)
    return replace(best, failures=failures)
