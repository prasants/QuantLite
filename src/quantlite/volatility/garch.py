"""GARCH-family conditional volatility with fat-tailed innovations.

Volatility clusters: quiet days follow quiet days, and violent days
follow violent ones. A GARCH model turns that observation into a
conditional variance you can fit, inspect, and forecast. Three models
are provided: GARCH(1,1) (Bollerslev, 1986), GJR-GARCH(1,1) (Glosten,
Jagannathan, and Runkle, 1993), which lets bad news move volatility
more than good news, and EGARCH(1,1) (Nelson, 1991), which models log
variance and needs no positivity constraints.

Innovations are Student-t by default, not Gaussian. Standardised
residuals of real returns are reliably fat-tailed; fitting a Gaussian
GARCH quietly launders those tails into overstated persistence. The
Gaussian is available, but you must ask for it.

The fitting machinery makes the choices that decide whether GARCH MLE
works in practice: returns are scaled internally so the optimiser is
well conditioned, parameters are estimated through unconstrained
transforms that respect stationarity by construction, variance
targeting pins the unconditional level by default, and fits that fail
to converge say so rather than returning plausible noise.

    from quantlite.volatility import fit_garch

    fit = fit_garch(returns)                  # GARCH(1,1), Student-t
    fit = fit_garch(returns, model="gjr")     # leverage asymmetry
    vols = fit.forecast(horizon=10)           # annualised vol path
    paths = fit.simulate(n_periods=252, n_paths=1000, seed=7)
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, signal, special, stats

from ..core.types import Explainable

__all__ = [
    "GARCHFit",
    "fit_garch",
    "arch_lm_test",
    "ljung_box_test",
]

_MODELS = ("garch", "gjr", "egarch")
_DISTS = ("t", "normal")

# Returns are scaled by 100 before fitting: daily returns near 1e-2 give
# variances near 1e-4, which flattens the likelihood surface; in
# percentage units the optimiser is well conditioned.
_SCALE = 100.0

_MIN_OBS = 50
_SOFT_MIN_OBS = 250
_SIGMA2_FLOOR = 1e-8
_LOG_SIGMA2_CLIP = 30.0
_PERSISTENCE_CAP = 0.999
_NU_MIN = 2.05
_NU_MAX = 200.0


def _sigmoid(x: float) -> float:
    """Numerically stable logistic function.

    Parameters
    ----------
    x : float
        Unconstrained input.

    Returns
    -------
    float
        Value in (0, 1).
    """
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _abs_moment(dist: str, nu: float) -> float:
    """E|z| for a unit-variance innovation, needed by EGARCH.

    Parameters
    ----------
    dist : str
        ``"t"`` or ``"normal"``.
    nu : float
        Degrees of freedom (ignored for the normal).

    Returns
    -------
    float
        Expected absolute value of the standardised innovation.
    """
    if dist == "normal":
        return math.sqrt(2.0 / math.pi)
    return (
        2.0
        * math.sqrt(nu - 2.0)
        * math.exp(special.gammaln((nu + 1.0) / 2.0) - special.gammaln(nu / 2.0))
        / ((nu - 1.0) * math.sqrt(math.pi))
    )


def _egarch_log_mgf_terms(
    alpha: float, beta: float, gamma: float, n_terms: int,
) -> np.ndarray:
    """Log of ``m_i = E[exp(beta^i g(z))]`` for Gaussian EGARCH, i = 0 .. n_terms - 1.

    With ``g(z) = alpha (|z| - E|z|) + gamma z`` and ``z`` standard normal,
    ``E[exp(a |z| + b z)] = exp((a + b)^2 / 2) Phi(a + b) + exp((a - b)^2 / 2) Phi(a - b)``,
    evaluated in logs. Here ``a = beta^i alpha`` and ``b = beta^i gamma``.

    Parameters
    ----------
    alpha, beta, gamma : float
        EGARCH parameters.
    n_terms : int
        Number of terms to return.

    Returns
    -------
    numpy.ndarray
        The log moment-generating terms.
    """
    powers = np.power(beta, np.arange(n_terms, dtype=float))
    a = powers * alpha
    b = powers * gamma
    log_mgf = np.logaddexp(
        (a + b) ** 2 / 2.0 + special.log_ndtr(a + b),
        (a - b) ** 2 / 2.0 + special.log_ndtr(a - b),
    )
    return np.asarray(log_mgf - a * math.sqrt(2.0 / math.pi), dtype=float)


def _egarch_log_mean_shift(alpha: float, beta: float, gamma: float) -> float:
    """Sum of ``ln m_i`` over all i >= 0: the Jensen term of Gaussian EGARCH.

    The long-run variance is ``exp(omega / (1 - beta))`` times ``exp`` of this
    sum. Terms shrink like ``beta^(2i)``; the sum stops once they are below
    1e-14 in absolute value. Returns NaN when ``abs(beta) >= 1``.

    Parameters
    ----------
    alpha, beta, gamma : float
        EGARCH parameters.

    Returns
    -------
    float
        The sum of the log terms.
    """
    if abs(beta) >= 1.0:
        return float("nan")
    if beta == 0.0:
        n_terms = 1
    else:
        n_terms = min(int(math.ceil(math.log(1e-9) / math.log(abs(beta)))) + 2, 2_000_000)
    terms = _egarch_log_mgf_terms(alpha, beta, gamma, n_terms)
    return float(np.sum(terms[np.abs(terms) >= 1e-14]))


def _unpack(
    x: np.ndarray,
    model: str,
    dist: str,
    variance_targeting: bool,
    sample_var: float,
) -> dict[str, float]:
    """Map the unconstrained optimiser vector to model parameters.

    The transforms enforce the constraints by construction: persistence
    below one for GARCH and GJR, beta inside (-1, 1) for EGARCH, and
    degrees of freedom above 2 so the innovation variance exists.

    Parameters
    ----------
    x : numpy.ndarray
        Unconstrained parameter vector.
    model : str
        ``"garch"``, ``"gjr"``, or ``"egarch"``.
    dist : str
        ``"t"`` or ``"normal"``.
    variance_targeting : bool
        Whether omega is implied by the sample variance.
    sample_var : float
        Sample variance of the scaled returns.

    Returns
    -------
    dict
        Parameter dictionary with keys omega, alpha, beta, and, where
        relevant, gamma and nu.
    """
    i = 0
    params: dict[str, float] = {}
    if model in ("garch", "gjr"):
        if not variance_targeting:
            params["omega"] = math.exp(x[i])
            i += 1
        p = _sigmoid(x[i]) * _PERSISTENCE_CAP
        i += 1
        beta_share = _sigmoid(x[i])
        i += 1
        beta = p * beta_share
        rest = p - beta
        if model == "gjr":
            gamma_share = _sigmoid(x[i])
            i += 1
            alpha = rest * (1.0 - gamma_share)
            gamma = 2.0 * rest * gamma_share  # rest = alpha + gamma / 2
            params["gamma"] = gamma
        else:
            alpha = rest
        params["alpha"] = alpha
        params["beta"] = beta
        if variance_targeting:
            params["omega"] = sample_var * (1.0 - p)
    else:  # egarch
        params["beta"] = math.tanh(x[i])
        i += 1
        params["alpha"] = x[i]
        i += 1
        params["gamma"] = x[i]
        i += 1
        if variance_targeting:
            if dist == "normal":
                # Long-run variance equals the sample variance, including the
                # Jensen term of the log-variance recursion.
                shift = _egarch_log_mean_shift(params["alpha"], params["beta"], params["gamma"])
                params["omega"] = (1.0 - params["beta"]) * (math.log(sample_var) - shift)
            else:
                params["omega"] = math.log(sample_var) * (1.0 - params["beta"])
        else:
            params["omega"] = x[i]
            i += 1
    if dist == "t":
        params["nu"] = 2.0 + math.exp(x[i])
    return params


def _recursion(
    r: np.ndarray, params: dict[str, float], model: str, dist: str,
) -> np.ndarray:
    """Run the conditional variance recursion over demeaned scaled returns.

    Parameters
    ----------
    r : numpy.ndarray
        Demeaned returns in percentage units.
    params : dict
        Model parameters.
    model : str
        ``"garch"``, ``"gjr"``, or ``"egarch"``.
    dist : str
        Innovation distribution, needed for the EGARCH E|z| term.

    Returns
    -------
    numpy.ndarray
        Conditional variances, floored away from zero.
    """
    n = len(r)
    sigma2 = np.empty(n)
    backcast = max(float(np.mean(r**2)), _SIGMA2_FLOOR)
    omega = params["omega"]
    alpha = params["alpha"]
    beta = params["beta"]
    gamma = params.get("gamma", 0.0)

    if model == "egarch":
        e_abs = _abs_moment(dist, params.get("nu", 0.0))
        log_s2 = math.log(backcast)
        for t in range(n):
            log_s2 = max(-_LOG_SIGMA2_CLIP, min(_LOG_SIGMA2_CLIP, log_s2))
            sigma2[t] = math.exp(log_s2)
            z = r[t] / math.sqrt(sigma2[t])
            log_s2 = omega + alpha * (abs(z) - e_abs) + gamma * z + beta * log_s2
        return np.maximum(sigma2, _SIGMA2_FLOOR)

    # GARCH and GJR are linear recursions in the variance given the shock
    # series, so the whole path is one IIR filter pass instead of a
    # Python loop: sigma2_t = u_{t-1} + beta * sigma2_{t-1}, where
    # u_t = omega + (alpha + gamma * 1[r_t < 0]) * r_t^2.
    shock = alpha + gamma * (r < 0.0) if model == "gjr" else alpha
    u = omega + shock * r**2
    sigma2[0] = backcast
    if n > 1:
        filtered, _ = signal.lfilter(
            [1.0], [1.0, -beta], u[:-1], zi=np.array([beta * backcast]),
        )
        sigma2[1:] = filtered
    return np.maximum(sigma2, _SIGMA2_FLOOR)


def _loglik(
    r: np.ndarray, sigma2: np.ndarray, dist: str, nu: float | None,
) -> float:
    """Log-likelihood of demeaned scaled returns under the fitted variances.

    Parameters
    ----------
    r : numpy.ndarray
        Demeaned returns in percentage units.
    sigma2 : numpy.ndarray
        Conditional variances.
    dist : str
        ``"t"`` or ``"normal"``.
    nu : float or None
        Degrees of freedom for the Student-t.

    Returns
    -------
    float
        Total log-likelihood.
    """
    if dist == "normal":
        return float(
            -0.5 * np.sum(np.log(2.0 * math.pi * sigma2) + r**2 / sigma2)
        )
    assert nu is not None
    const = (
        special.gammaln((nu + 1.0) / 2.0)
        - special.gammaln(nu / 2.0)
        - 0.5 * math.log(math.pi * (nu - 2.0))
    )
    return float(
        np.sum(
            const
            - 0.5 * np.log(sigma2)
            - ((nu + 1.0) / 2.0) * np.log1p(r**2 / (sigma2 * (nu - 2.0)))
        )
    )


def _neg_loglik(
    x: np.ndarray,
    r: np.ndarray,
    model: str,
    dist: str,
    variance_targeting: bool,
    sample_var: float,
) -> float:
    """Objective for the optimiser: negative log-likelihood.

    Parameters
    ----------
    x : numpy.ndarray
        Unconstrained parameter vector.
    r : numpy.ndarray
        Demeaned scaled returns.
    model, dist : str
        Model and innovation distribution.
    variance_targeting : bool
        Whether omega is implied by the sample variance.
    sample_var : float
        Sample variance of the scaled returns.

    Returns
    -------
    float
        Negative log-likelihood, large when parameters are pathological.
    """
    try:
        params = _unpack(x, model, dist, variance_targeting, sample_var)
        if params["omega"] <= 0 and model != "egarch":
            return 1e10
        sigma2 = _recursion(r, params, model, dist)
        ll = _loglik(r, sigma2, dist, params.get("nu"))
    except (OverflowError, FloatingPointError, ValueError):
        return 1e10
    if not math.isfinite(ll):
        return 1e10
    return -ll


def _starting_points(model: str, dist: str, variance_targeting: bool) -> list[list[float]]:
    """Build the multi-start grid in unconstrained coordinates.

    GARCH likelihoods have flat ridges and the occasional false summit;
    starting from several sensible places and keeping the best fit is
    cheap insurance against reporting one of them.

    Parameters
    ----------
    model, dist : str
        Model and innovation distribution.
    variance_targeting : bool
        Whether omega is a free parameter.

    Returns
    -------
    list of list of float
        Unconstrained starting vectors.
    """

    def logit(p: float) -> float:
        return math.log(p / (1.0 - p))

    starts: list[list[float]] = []
    if model in ("garch", "gjr"):
        for p, beta_share in ((0.95, 0.9), (0.98, 0.85), (0.85, 0.7)):
            x: list[float] = []
            if not variance_targeting:
                x.append(math.log(0.05))
            x.append(logit(p / _PERSISTENCE_CAP))
            x.append(logit(beta_share))
            if model == "gjr":
                x.append(logit(0.33))
            starts.append(x)
    else:
        for beta, alpha, gamma in ((0.95, 0.15, -0.08), (0.90, 0.20, 0.0)):
            x = [math.atanh(beta), alpha, gamma]
            if not variance_targeting:
                x.append(0.0)
            starts.append(x)
    if dist == "t":
        expanded = []
        for base in starts:
            for nu in (6.0, 12.0):
                expanded.append([*base, math.log(nu - 2.0)])
        starts = expanded
    return starts


@dataclass(frozen=True)
class GARCHFit(Explainable):
    """A fitted GARCH-family model.

    All volatilities exposed here are annualised and in return units;
    the internal percentage scaling never leaks out.

    Attributes
    ----------
    model : str
        ``"garch"``, ``"gjr"``, or ``"egarch"``.
    dist : str
        Innovation distribution: ``"t"`` or ``"normal"``.
    params : dict
        Fitted parameters in percentage units: omega, alpha, beta, and,
        where relevant, gamma and nu.
    mean : float
        Fitted constant mean of the returns (per period, return units).
    loglik : float
        Maximised log-likelihood of the returns in percent (the returns
        times 100), so it is lower than the log-likelihood in return units
        by ``n_obs * ln(100)``.
    aic, bic : float
        Information criteria. They carry the same shift as ``loglik``, which
        does not change any comparison between fits to the same data.
    n_obs : int
        Number of observations used.
    freq : int
        Periods per year used for annualisation.
    converged : bool
        Whether the optimiser reported convergence. A False here means
        the numbers below are the best failure available, not a fit.
    persistence : float
        Volatility persistence: alpha + beta for GARCH, alpha + beta +
        gamma / 2 for GJR, beta for EGARCH.
    half_life : float
        Periods for a variance shock to decay halfway; infinite when
        persistence reaches one.
    unconditional_vol : float
        Annualised long-run volatility implied by the parameters, the square
        root of the long-run mean of the variance. For EGARCH with Student-t
        innovations that mean does not exist (``E[exp(c |z|)]`` is infinite
        for a t variable; Nelson, 1991, chose the GED for this reason), so
        ``unconditional_vol`` is the level of the mean of the log variance,
        and the simulated forecast sits above it.
    conditional_volatility : numpy.ndarray
        Annualised in-sample conditional volatility, one per observation.
    standardised_residuals : numpy.ndarray
        Demeaned returns divided by conditional sigma; the model claims
        these are i.i.d. draws from the innovation distribution.
    notes : tuple of str
        Caveats the fit wants you to read: near-integrated
        persistence, degrees of freedom at a bound, short samples, or
        extreme residuals.
    """

    model: str
    dist: str
    params: dict[str, float]
    mean: float
    loglik: float
    aic: float
    bic: float
    n_obs: int
    freq: int
    converged: bool
    persistence: float
    half_life: float
    unconditional_vol: float
    conditional_volatility: np.ndarray
    standardised_residuals: np.ndarray
    notes: tuple[str, ...] = field(default=())

    def summary(self) -> str:
        """The fit in plain English."""
        names = {"garch": "GARCH(1,1)", "gjr": "GJR-GARCH(1,1)", "egarch": "EGARCH(1,1)"}
        model = names.get(self.model, self.model)
        if self.dist == "t" and "nu" in self.params:
            innovations = f"Student-t innovations (nu = {self.params['nu']:.1f})"
        else:
            innovations = "Gaussian innovations"
        if math.isfinite(self.half_life):
            half_life = f"half-life {self.half_life:.1f} periods"
        else:
            half_life = "infinite half-life (integrated variance, the IGARCH boundary)"
        state = (
            "The optimiser converged."
            if self.converged
            else "The optimiser did not converge; do not use these parameters."
        )
        return (
            f"{model} with {innovations}, fitted to {self.n_obs:,} observations. "
            f"Persistence {self.persistence:.3f}, {half_life}, unconditional volatility "
            f"{self.unconditional_vol:.2%} annualised. {state}"
        )

    def forecast(
        self,
        horizon: int,
        n_paths: int = 10_000,
        seed: int | None = 0,
    ) -> np.ndarray:
        """Forecast annualised volatility over a horizon.

        GARCH and GJR use the closed-form multi-step variance recursion.
        EGARCH with Gaussian innovations is exact too: the expected variance
        h periods ahead is ``exp(omega (1 - beta^(h-1)) / (1 - beta) +
        beta^(h-1) s) * prod_{j=0}^{h-2} m_j``, where ``s`` is the log of
        the next period's variance and ``m_j = E[exp(beta^j g(z))]``. It
        tends to ``unconditional_vol``. EGARCH with Student-t innovations has
        no closed form, so its forecast is the average of simulated variance
        paths, and it sits above ``unconditional_vol``.

        Parameters
        ----------
        horizon : int
            Number of periods ahead; must be positive.
        n_paths : int
            Simulation paths for the EGARCH forecast with Student-t
            innovations (default 10,000). Not used otherwise.
        seed : int, optional
            Random seed for that simulation. The default of 0 makes the
            forecast repeatable; pass ``None`` to draw fresh numbers.

        Notes
        -----
        Before QuantLite 1.13 the EGARCH forecast was always simulated and
        the default seed was ``None``, so two calls gave different numbers.

        Returns
        -------
        numpy.ndarray
            Annualised volatility forecasts, one per period ahead.
        """
        if horizon <= 0:
            raise ValueError(f"horizon must be positive, got {horizon}.")
        ann = math.sqrt(self.freq) / _SCALE

        if self.model in ("garch", "gjr"):
            omega = self.params["omega"]
            p = self.persistence
            next_s2 = self._next_sigma2()
            long_run = omega / (1.0 - p) if p < 1.0 else next_s2
            out = np.empty(horizon)
            s2 = next_s2
            for h in range(horizon):
                out[h] = s2
                s2 = long_run + p * (s2 - long_run)
            return np.asarray(np.sqrt(out) * ann, dtype=float)

        if self.dist == "normal":
            alpha = self.params["alpha"]
            beta = self.params["beta"]
            gamma = self.params.get("gamma", 0.0)
            omega = self.params["omega"]
            s_next = math.log(self._next_sigma2())
            steps = np.arange(horizon, dtype=float)  # h - 1
            beta_pow = np.power(beta, steps)
            log_m = _egarch_log_mgf_terms(alpha, beta, gamma, horizon)
            cum_log_m = np.concatenate([[0.0], np.cumsum(log_m)[:-1]])
            log_ev = omega * (1.0 - beta_pow) / (1.0 - beta) + beta_pow * s_next + cum_log_m
            return np.asarray(np.sqrt(np.exp(log_ev)) * ann, dtype=float)

        sim = self._simulate_scaled(horizon, n_paths, seed)
        return np.asarray(np.sqrt(sim["sigma2"].mean(axis=0)) * ann, dtype=float)

    def simulate(
        self,
        n_periods: int,
        n_paths: int = 1,
        seed: int | None = None,
    ) -> np.ndarray:
        """Simulate return paths from the fitted model.

        Parameters
        ----------
        n_periods : int
            Length of each simulated path; must be positive.
        n_paths : int
            Number of independent paths (default 1).
        seed : int, optional
            Random seed for reproducibility.

        Returns
        -------
        numpy.ndarray
            Simulated returns of shape (n_paths, n_periods), in return
            units with the fitted mean included.
        """
        if n_periods <= 0:
            raise ValueError(f"n_periods must be positive, got {n_periods}.")
        if n_paths <= 0:
            raise ValueError(f"n_paths must be positive, got {n_paths}.")
        sim = self._simulate_scaled(n_periods, n_paths, seed)
        return sim["returns"] / _SCALE + self.mean

    def forecast_var(self, alpha: float = 0.05) -> float:
        """One-step-ahead value at risk from the conditional forecast.

        Parameters
        ----------
        alpha : float
            Tail probability (default 0.05).

        Returns
        -------
        float
            The alpha-quantile of the next period's return distribution,
            in return units; a negative number in any market worth
            modelling.
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
        sigma_next = math.sqrt(self._next_sigma2()) / _SCALE
        if self.dist == "normal":
            q = float(stats.norm.ppf(alpha))
        else:
            nu = self.params["nu"]
            q = float(stats.t.ppf(alpha, nu)) * math.sqrt((nu - 2.0) / nu)
        return self.mean + sigma_next * q

    def diagnostics(self, lags: int = 12) -> dict[str, float]:
        """Post-fit residual diagnostics.

        Parameters
        ----------
        lags : int
            Lags for the Ljung-Box test (default 12).

        Returns
        -------
        dict
            ``ljung_box_stat`` and ``ljung_box_pvalue`` on squared
            standardised residuals (a small p-value means volatility
            clustering the model failed to capture), and
            ``max_abs_residual``, the largest standardised residual in
            absolute value.

        Notes
        -----
        The Ljung-Box p-value uses ``lags`` degrees of freedom, with no
        reduction for the fitted GARCH parameters, so it is slightly
        generous (too high) for a given statistic.
        """
        z = self.standardised_residuals
        stat, pvalue = ljung_box_test(z**2, lags=lags)
        return {
            "ljung_box_stat": stat,
            "ljung_box_pvalue": pvalue,
            "max_abs_residual": float(np.max(np.abs(z))),
        }

    def _next_sigma2(self) -> float:
        """One-step-ahead conditional variance in scaled units.

        Returns
        -------
        float
            The variance the recursion implies for the next period.
        """
        sigma_last = self.conditional_volatility[-1] / math.sqrt(self.freq) * _SCALE
        s2_last = max(sigma_last**2, _SIGMA2_FLOOR)
        eps_last = self.standardised_residuals[-1] * sigma_last
        omega = self.params["omega"]
        alpha = self.params["alpha"]
        beta = self.params["beta"]
        gamma = self.params.get("gamma", 0.0)
        if self.model == "egarch":
            e_abs = _abs_moment(self.dist, self.params.get("nu", 0.0))
            z = eps_last / math.sqrt(s2_last)
            log_s2 = omega + alpha * (abs(z) - e_abs) + gamma * z + beta * math.log(s2_last)
            return math.exp(max(-_LOG_SIGMA2_CLIP, min(_LOG_SIGMA2_CLIP, log_s2)))
        shock = alpha + (gamma if eps_last < 0 else 0.0)
        return float(max(omega + shock * eps_last**2 + beta * s2_last, _SIGMA2_FLOOR))

    def _simulate_scaled(
        self, n_periods: int, n_paths: int, seed: int | None,
    ) -> dict[str, np.ndarray]:
        """Simulate scaled demeaned returns and variances from the fit.

        Parameters
        ----------
        n_periods : int
            Path length.
        n_paths : int
            Number of paths.
        seed : int, optional
            Random seed.

        Returns
        -------
        dict
            ``returns`` and ``sigma2`` arrays of shape
            (n_paths, n_periods) in scaled units.
        """
        rng = np.random.RandomState(seed)
        if self.dist == "normal":
            z = rng.standard_normal((n_paths, n_periods))
        else:
            nu = self.params["nu"]
            z = rng.standard_t(nu, (n_paths, n_periods)) * math.sqrt((nu - 2.0) / nu)

        omega = self.params["omega"]
        alpha = self.params["alpha"]
        beta = self.params["beta"]
        gamma = self.params.get("gamma", 0.0)
        returns = np.empty((n_paths, n_periods))
        sigma2 = np.empty((n_paths, n_periods))
        s2 = np.full(n_paths, self._next_sigma2())

        if self.model == "egarch":
            e_abs = _abs_moment(self.dist, self.params.get("nu", 0.0))
            log_s2 = np.log(s2)
            for t in range(n_periods):
                log_s2 = np.clip(log_s2, -_LOG_SIGMA2_CLIP, _LOG_SIGMA2_CLIP)
                s2 = np.exp(log_s2)
                sigma2[:, t] = s2
                eps = np.sqrt(s2) * z[:, t]
                returns[:, t] = eps
                zt = z[:, t]
                log_s2 = omega + alpha * (np.abs(zt) - e_abs) + gamma * zt + beta * log_s2
            return {"returns": returns, "sigma2": sigma2}

        for t in range(n_periods):
            sigma2[:, t] = s2
            eps = np.sqrt(s2) * z[:, t]
            returns[:, t] = eps
            shock = alpha + np.where(eps < 0, gamma, 0.0)
            s2 = np.maximum(omega + shock * eps**2 + beta * s2, _SIGMA2_FLOOR)
        return {"returns": returns, "sigma2": sigma2}


def fit_garch(
    returns: np.ndarray | Sequence[float],
    model: str = "garch",
    dist: str = "t",
    freq: int = 252,
    variance_targeting: bool = True,
) -> GARCHFit:
    """Fit a GARCH-family model by maximum likelihood.

    Parameters
    ----------
    returns : array-like
        Simple periodic returns. At least 50 observations are required;
        below 250 the fit carries a note, because a conditional variance
        estimated from a few months of data deserves your suspicion.
    model : str
        ``"garch"`` (default), ``"gjr"``, or ``"egarch"``.
    dist : str
        Innovation distribution: ``"t"`` (default) or ``"normal"``.
    freq : int
        Periods per year for annualisation (default 252).
    variance_targeting : bool
        If True (default), omega is implied by the sample variance,
        which removes a parameter and stabilises the optimisation. Set
        False to estimate omega freely.

    Returns
    -------
    GARCHFit
        The fitted model. Check ``converged`` and ``notes`` before
        believing anything else on it.

    Raises
    ------
    ValueError
        On unknown model or distribution names, non-finite returns,
        constant returns, or samples shorter than 50 observations.

    Notes
    -----
    ``loglik``, ``aic`` and ``bic`` are computed on returns in percent (the
    returns times 100), so ``loglik`` is lower than the log-likelihood in
    return units by ``n * ln(100)``. Comparisons between fits to the same
    data are not affected.

    For EGARCH with Gaussian innovations, ``unconditional_vol`` is the
    square root of the long-run mean of the variance, including the Jensen
    term, and variance targeting sets omega so that this long-run variance
    equals the sample variance. For EGARCH with Student-t innovations the
    mean of the variance does not exist (the mean of ``exp(c |z|)`` is
    infinite for a t variable; Nelson, 1991, chose the GED for this reason).
    There ``unconditional_vol`` and variance targeting use the level of the
    mean of the log variance, ``exp(omega / (1 - beta))``, and the simulated
    forecast sits above it.

    Before QuantLite 1.13 EGARCH with normal innovations used
    ``exp(omega / (1 - beta))`` for ``unconditional_vol`` and for variance
    targeting. That is the geometric mean of the variance and omits the
    Jensen term, so the fit reported 2.94% annualised where the closed form
    gives 3.11%, and variance targeting produced a model whose implied
    variance (3.32%) sat above the sample's (3.12%). The fitted parameters,
    log-likelihood, ``unconditional_vol`` and ``forecast`` all change for
    EGARCH with ``dist="normal"`` under the default variance targeting.
    """
    if model not in _MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {_MODELS}.")
    if dist not in _DISTS:
        raise ValueError(f"unknown dist {dist!r}; choose from {_DISTS}.")
    if freq <= 0:
        raise ValueError(f"freq must be positive, got {freq}.")

    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"returns must be one-dimensional, got shape {arr.shape}.")
    bad = ~np.isfinite(arr)
    if bad.any():
        positions = np.flatnonzero(bad)[:5].tolist()
        raise ValueError(
            f"returns contain {int(bad.sum())} NaN or infinite value(s), "
            f"first at position(s) {positions}."
        )
    n = len(arr)
    if n < _MIN_OBS:
        raise ValueError(f"need at least {_MIN_OBS} observations to fit a GARCH model, got {n}.")

    mean = float(np.mean(arr))
    r = (arr - mean) * _SCALE
    sample_var = float(np.var(r, ddof=1))
    if sample_var < 1e-12:
        raise ValueError("returns are constant; there is no volatility to model.")

    notes: list[str] = []
    if n < _SOFT_MIN_OBS:
        notes.append(
            f"only {n} observations; GARCH parameters from short samples are "
            "imprecise, treat the fit as indicative."
        )

    best_result = None
    best_nll = math.inf
    for start in _starting_points(model, dist, variance_targeting):
        result = optimize.minimize(
            _neg_loglik,
            np.asarray(start, dtype=float),
            args=(r, model, dist, variance_targeting, sample_var),
            method="L-BFGS-B",
        )
        if result.fun < best_nll:
            best_nll = float(result.fun)
            best_result = result

    assert best_result is not None
    converged = bool(best_result.success) and best_nll < 1e9
    if not converged:
        warnings.warn(
            "GARCH fit did not converge; the returned parameters are the best "
            "point found, not a maximum likelihood estimate.",
            RuntimeWarning,
            stacklevel=2,
        )
        notes.append("optimiser did not converge.")

    params = _unpack(best_result.x, model, dist, variance_targeting, sample_var)
    sigma2 = _recursion(r, params, model, dist)
    loglik = _loglik(r, sigma2, dist, params.get("nu"))

    n_params = len(best_result.x) + 1  # + fitted mean
    aic = 2.0 * n_params - 2.0 * loglik
    bic = n_params * math.log(n) - 2.0 * loglik

    if model == "egarch":
        persistence = params["beta"]
        if abs(params["beta"]) < 1:
            log_uncond = params["omega"] / (1.0 - params["beta"])
            if dist == "normal":
                log_uncond += _egarch_log_mean_shift(
                    params["alpha"], params["beta"], params["gamma"]
                )
        else:
            log_uncond = float("nan")
        uncond_var = (
            math.exp(min(log_uncond, _LOG_SIGMA2_CLIP))
            if math.isfinite(log_uncond)
            else float("nan")
        )
        if dist == "t":
            notes.append(
                "EGARCH with Student-t innovations has no finite long-run variance, so "
                "unconditional_vol is the level of the mean log variance and the "
                "simulated forecast sits above it."
            )
    else:
        persistence = params["alpha"] + params["beta"] + params.get("gamma", 0.0) / 2.0
        uncond_var = params["omega"] / (1.0 - persistence) if persistence < 1.0 else float("nan")

    half_life = (
        math.log(0.5) / math.log(persistence) if 0.0 < persistence < 1.0 else float("inf")
    )

    if persistence >= _PERSISTENCE_CAP - 1e-6:
        notes.append(
            "persistence is at the stationarity boundary; shocks effectively "
            "never decay and the long-run variance is undefined."
        )
    nu = params.get("nu")
    if nu is not None and nu >= _NU_MAX * 0.98:
        notes.append(
            "degrees of freedom hit the upper bound; the innovations are "
            "effectively Gaussian on this sample."
        )
    if nu is not None and nu <= _NU_MIN + 0.05:
        notes.append(
            "degrees of freedom are at the lower bound; tails this heavy "
            "usually mean outliers or structural breaks, not a clean t."
        )

    cond_vol = np.sqrt(sigma2) / _SCALE * math.sqrt(freq)
    z = r / np.sqrt(sigma2)
    max_z = float(np.max(np.abs(z)))
    if max_z > 8.0:
        notes.append(
            f"largest standardised residual is {max_z:.1f} sigma; the model "
            "did not explain that day, and no model should pretend to."
        )

    uncond_vol = (
        math.sqrt(uncond_var) / _SCALE * math.sqrt(freq)
        if math.isfinite(uncond_var)
        else float("nan")
    )

    return GARCHFit(
        model=model,
        dist=dist,
        params={k: float(v) for k, v in params.items()},
        mean=mean,
        loglik=float(loglik),
        aic=float(aic),
        bic=float(bic),
        n_obs=n,
        freq=freq,
        converged=converged,
        persistence=float(persistence),
        half_life=float(half_life),
        unconditional_vol=float(uncond_vol),
        conditional_volatility=cond_vol,
        standardised_residuals=z,
        notes=tuple(notes),
    )


def arch_lm_test(
    returns: np.ndarray | Sequence[float], lags: int = 12,
) -> tuple[float, float]:
    """Engle's ARCH-LM test: is there conditional heteroskedasticity at all?

    Run this before fitting. If the p-value is large, the returns show no
    volatility clustering worth modelling, and a GARCH fit would be an
    exercise in decorating noise.

    Parameters
    ----------
    returns : array-like
        Simple periodic returns.
    lags : int
        Number of lags in the auxiliary regression (default 12).

    Returns
    -------
    tuple of float
        The LM statistic and its p-value under the chi-squared null.
    """
    arr = np.asarray(returns, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns contain NaN or infinite values.")
    if lags <= 0:
        raise ValueError(f"lags must be positive, got {lags}.")
    if len(arr) < lags + 2:
        raise ValueError(f"need more than {lags + 1} observations for {lags} lags.")
    e2 = (arr - np.mean(arr)) ** 2
    n = len(e2) - lags
    y = e2[lags:]
    x_cols = [np.ones(n)] + [e2[lags - k: len(e2) - k] for k in range(1, lags + 1)]
    x_mat = np.column_stack(x_cols)
    coef, _, _, _ = np.linalg.lstsq(x_mat, y, rcond=None)
    fitted = x_mat @ coef
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    lm = n * r_squared
    pvalue = float(stats.chi2.sf(lm, lags))
    return float(lm), pvalue


def ljung_box_test(
    values: np.ndarray | Sequence[float], lags: int = 12,
) -> tuple[float, float]:
    """Ljung-Box test for autocorrelation up to a given lag.

    Applied to squared standardised residuals after a fit, a small
    p-value says the model left volatility clustering on the table.

    Parameters
    ----------
    values : array-like
        The series to test.
    lags : int
        Number of lags (default 12).

    Returns
    -------
    tuple of float
        The Q statistic and its p-value under the chi-squared null.
    """
    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("values contain NaN or infinite entries.")
    if lags <= 0:
        raise ValueError(f"lags must be positive, got {lags}.")
    n = len(arr)
    if n <= lags + 1:
        raise ValueError(f"need more than {lags + 1} observations for {lags} lags.")
    centred = arr - np.mean(arr)
    denom = float(np.sum(centred**2))
    if denom < 1e-300:
        raise ValueError("values are constant; autocorrelation is undefined.")
    q = 0.0
    for k in range(1, lags + 1):
        rho_k = float(np.sum(centred[k:] * centred[:-k])) / denom
        q += rho_k**2 / (n - k)
    q *= n * (n + 2.0)
    pvalue = float(stats.chi2.sf(q, lags))
    return float(q), pvalue
