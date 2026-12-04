"""Dynamic conditional correlation: how correlated, and when.

Diversification is a promise made in calm markets and tested in bad
ones. A correlation estimated over a whole sample averages the two, and
understates how much assets move together exactly when it matters. The
DCC model of Engle (2002) lets correlations move through time:

1. Each asset gets its own GARCH-family volatility model (Student-t by
   default, from :func:`quantlite.volatility.fit_garch`), and its returns
   are standardised by that volatility.
2. The standardised residuals drive a correlation recursion,

       Q_t = (1 - a - b) * Qbar + a * z_{t-1} z_{t-1}' + b * Q_{t-1}
       R_t = diag(Q_t)^(-1/2) Q_t diag(Q_t)^(-1/2)

   with ``a`` (how strongly yesterday's shock moves today's correlation)
   and ``b`` (how long the effect lasts) estimated by quasi-maximum
   likelihood, the standard two-step method. The correlation step uses
   the Gaussian quasi-likelihood, which is consistent even when, as here,
   the innovations are fat-tailed.

When correlations do not in fact move, the model should say so rather
than invent dynamics: ``a`` then sits near zero, and a likelihood-ratio
test against constant correlation is reported, with its caveat.

    from quantlite.volatility import fit_dcc

    fit = fit_dcc(returns_df)            # one column per asset
    print(fit.explain())
    fit.correlation("equity", "crypto")  # the correlation path
    fit.portfolio_volatility(weights)    # with today's correlations
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import optimize, signal, stats

from ..core.types import Explainable
from .garch import GARCHFit, fit_garch

__all__ = ["DCCFit", "fit_dcc"]

MIN_OBS = 100
MAX_ASSETS = 30
_COLLINEAR = 0.999


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def _unpack(theta: np.ndarray) -> tuple[float, float]:
    """Unconstrained parameters to (a, b) with a, b >= 0 and a + b < 1."""
    persistence = 0.9999 * _sigmoid(float(theta[0]))
    share = _sigmoid(float(theta[1]))
    return persistence * share, persistence * (1.0 - share)


def _correlation_path(
    z: np.ndarray, qbar: np.ndarray, a: float, b: float, outer: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """R_t for every t, and Q for the period after the sample.

    The recursion is linear in Q element by element, so the whole path is
    one filter pass rather than a Python loop over time.
    """
    t_len, n = z.shape
    s = np.einsum("ti,tj->tij", z, z) if outer is None else outer
    u = (1.0 - a - b) * qbar[None, :, :] + a * s
    y, _ = signal.lfilter([1.0], [1.0, -b], u, axis=0, zi=(b * qbar)[None, :, :])
    q_path = np.concatenate([qbar[None, :, :], y[:-1]], axis=0)
    d = 1.0 / np.sqrt(np.einsum("tii->ti", q_path))
    r_path = q_path * d[:, :, None] * d[:, None, :]
    # Floating-point products are not associative, so R[i, j] and R[j, i]
    # can differ in the last bits; make the correlation of a pair not
    # depend on the order it is asked in.
    r_path = 0.5 * (r_path + np.transpose(r_path, (0, 2, 1)))
    return r_path, y[-1]


def _neg_loglik(theta: np.ndarray, z: np.ndarray, qbar: np.ndarray, outer: np.ndarray | None = None) -> float:
    a, b = _unpack(theta)
    r_path, _ = _correlation_path(z, qbar, a, b, outer)
    sign, logdet = np.linalg.slogdet(r_path)
    if np.any(sign <= 0):
        return 1e12
    quad = np.einsum("ti,ti->t", z, np.linalg.solve(r_path, z[:, :, None])[:, :, 0])
    return float(0.5 * np.sum(logdet + quad))


def _average_offdiag(r: np.ndarray) -> np.ndarray:
    """Mean of the off-diagonal elements, for one matrix or a stack."""
    n = r.shape[-1]
    mask = ~np.eye(n, dtype=bool)
    return np.asarray(r[..., mask].mean(axis=-1), dtype=float)


@dataclass(frozen=True)
class DCCFit(Explainable):
    """A fitted DCC model: every asset's volatility and their correlations.

    Correlations are indexed ``[t, i, j]``. Volatilities are annualised;
    ``a`` and ``b`` are per period. ``dates`` is the DataFrame's index
    (after any ``dropna``), or None for an array, so
    ``fit.dates[fit.stress_periods()]`` names the worst days.
    ``long_run_correlation`` is the level
    correlations revert to: the correlation of the standardised returns.
    It is not the time average of the correlation path, which spends its
    long calm spells below that level and its short crises above it.

    ``loglik`` and ``loglik_constant`` hold only the correlation part of the
    log-likelihood, without the ``z'z`` term and constants. Their difference
    (the likelihood-ratio statistic) is right; the levels are not a full
    log-likelihood and should not be compared with other models' figures.
    """

    names: tuple[str, ...]
    a: float
    b: float
    n_obs: int
    freq: int
    converged: bool
    loglik: float
    loglik_constant: float
    lr_statistic: float
    constant_correlation_pvalue: float
    long_run_correlation: np.ndarray
    conditional_correlation: np.ndarray
    conditional_volatility: np.ndarray
    marginals: tuple[GARCHFit, ...]
    notes: tuple[str, ...] = ()
    _next_q: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    dates: Any = field(default=None, repr=False, compare=False)

    def __repr__(self) -> str:
        return (
            f"DCCFit(assets={len(self.names)}, n_obs={self.n_obs}, a={self.a:.4f}, "
            f"b={self.b:.4f}, persistence={self.persistence:.3f})"
        )

    @property
    def persistence(self) -> float:
        return self.a + self.b

    @property
    def half_life(self) -> float:
        """Periods for a correlation shock to decay halfway."""
        p = self.persistence
        if self.a <= 0 or p <= 0:
            return 0.0
        if p >= 1.0:
            return math.inf
        return math.log(0.5) / math.log(p)

    def _index(self, asset: str | int) -> int:
        if isinstance(asset, (int, np.integer)):
            if not 0 <= int(asset) < len(self.names):
                raise IndexError(f"asset index {asset} out of range for {len(self.names)} assets")
            return int(asset)
        try:
            return self.names.index(asset)
        except ValueError:
            raise KeyError(f"unknown asset {asset!r}; assets are {list(self.names)}") from None

    def correlation(self, first: str | int, second: str | int) -> np.ndarray:
        """The conditional correlation path between two assets."""
        i, j = self._index(first), self._index(second)
        if i == j:
            raise ValueError("choose two different assets; an asset's correlation with itself is 1.")
        return np.asarray(self.conditional_correlation[:, i, j], dtype=float)

    def correlation_matrix(self, t: int = -1) -> np.ndarray:
        """The conditional correlation matrix at one period (default: the last)."""
        return np.asarray(self.conditional_correlation[t], dtype=float)

    def _weights(self, weights: Any) -> np.ndarray:
        if isinstance(weights, dict):
            unknown = set(weights) - set(self.names)
            if unknown:
                raise KeyError(f"weights name unknown assets {sorted(unknown)}")
            w = np.array([float(weights.get(n, 0.0)) for n in self.names])
        else:
            w = np.asarray(weights, dtype=float).ravel()
        if w.shape != (len(self.names),):
            raise ValueError(f"weights need one entry per asset ({len(self.names)}), got {w.shape[0]}")
        if not np.isfinite(w).all():
            raise ValueError("weights must be finite.")
        return w

    def portfolio_volatility(self, weights: Any, correlation: str = "dynamic") -> np.ndarray:
        """Annualised conditional volatility of a portfolio, period by period.

        Parameters
        ----------
        weights : sequence or dict
            One weight per asset, or a mapping of asset name to weight.
            Weights are used as given; they need not sum to one.
        correlation : {"dynamic", "constant"}
            Use each period's conditional correlation, or hold correlation
            constant at its long-run level (the constant-correlation model
            the likelihood-ratio test compares against). Volatilities stay
            dynamic either way, so the gap between the two is what ignoring
            correlation dynamics alone costs.
        """
        w = self._weights(weights)
        if correlation not in ("dynamic", "constant"):
            raise ValueError(f"correlation must be 'dynamic' or 'constant', got {correlation!r}")
        vol = self.conditional_volatility
        r = self.conditional_correlation if correlation == "dynamic" else self.long_run_correlation[None, :, :]
        wv = vol * w
        variance = np.einsum("ti,tij,tj->t", wv, np.broadcast_to(r, (len(vol),) + r.shape[1:]), wv)
        return np.asarray(np.sqrt(np.maximum(variance, 0.0)), dtype=float)

    def stress_periods(self, quantile: float = 0.05, weights: Any = None) -> np.ndarray:
        """Which periods were the worst for a portfolio.

        A boolean mask marking the ``quantile`` of periods with the lowest
        portfolio returns (equal weights unless given), measured from the
        demeaned returns the model saw.
        """
        if not 0.0 < quantile < 0.5:
            raise ValueError(f"quantile must lie strictly between 0 and 0.5, got {quantile!r}")
        w = np.full(len(self.names), 1.0 / len(self.names)) if weights is None else self._weights(weights)
        per_period_vol = self.conditional_volatility / math.sqrt(self.freq)
        z = np.column_stack([m.standardised_residuals for m in self.marginals])
        port = (z * per_period_vol) @ w
        return np.asarray(port <= np.quantile(port, quantile), dtype=bool)

    def stress_correlation(self, quantile: float = 0.05, weights: Any = None) -> tuple[float, float]:
        """Average pairwise correlation overall, and on the worst days.

        This is one of three quantities called stress correlation in
        QuantLite. Here the stress days are the worst 5% (by default) for
        the portfolio, equal-weight unless ``weights`` is given. The other two
        are ``quantlite.dependency.correlation.stress_correlation`` (periods
        when any asset is in its own tail) and
        ``correlation_breakdown_test`` (the worst 25% of the equal-weight
        portfolio).

        Returns
        -------
        (overall, in_stress) : tuple of float
            The in-stress figure averages over :meth:`stress_periods`.
        """
        worst = self.stress_periods(quantile, weights)
        avg = _average_offdiag(self.conditional_correlation)
        return float(avg.mean()), float(avg[worst].mean())

    def forecast(self, horizon: int) -> dict[str, np.ndarray]:
        """Correlation and volatility forecasts, one per period ahead.

        Correlations revert from the next period's value towards
        :attr:`long_run_correlation` at rate ``a + b``, using the approximation of
        Engle and Sheppard (2001); volatilities come from each asset's
        own GARCH forecast.

        Returns
        -------
        dict
            ``"correlation"``: array ``[horizon, n, n]``;
            ``"volatility"``: annualised, ``[horizon, n]``.
        """
        if int(horizon) != horizon or horizon < 1:
            raise ValueError(f"horizon must be a positive integer, got {horizon!r}")
        horizon = int(horizon)
        d = 1.0 / np.sqrt(np.diag(self._next_q))
        r_next = self._next_q * np.outer(d, d)
        rbar = self.long_run_correlation
        out = np.empty((horizon, len(self.names), len(self.names)))
        for k in range(horizon):
            weight = self.persistence**k
            out[k] = (1.0 - weight) * rbar + weight * r_next
        vols = np.column_stack([m.forecast(horizon) for m in self.marginals])
        return {"correlation": out, "volatility": np.asarray(vols, dtype=float)}

    def summary(self) -> str:
        """The fit in plain English."""
        overall, stressed = self.stress_correlation()
        today = float(_average_offdiag(self.conditional_correlation[-1]))
        n = len(self.names)
        pair_word = "correlation between the two assets" if n == 2 else "pairwise correlation"
        if self.constant_correlation_pvalue > 0.05 or self.a < 1e-3:
            dynamics = (
                "The data give little evidence that correlations move: a constant-correlation "
                f"model fits about as well (likelihood-ratio p = {self.constant_correlation_pvalue:.2f}, "
                "approximate)."
            )
        else:
            dynamics = (
                f"Correlations move: a shock lifts them with weight {self.a:.3f} and the effect "
                f"halves in about {self.half_life:.0f} periods (constant correlation rejected, "
                f"likelihood-ratio p = {self.constant_correlation_pvalue:.3g}, approximate)."
            )
        return (
            f"DCC fitted to {n} assets over {self.n_obs:,} observations. {dynamics} "
            f"Average {pair_word}: {overall:.2f}; on the worst 5% of days for an equal-weight "
            f"portfolio, {stressed:.2f}; in the latest period, {today:.2f}."
        )


def fit_dcc(
    returns: Any,
    *,
    model: str = "garch",
    dist: str = "t",
    freq: int = 252,
    variance_targeting: bool = True,
    dropna: bool = False,
) -> DCCFit:
    """Fit a DCC model: per-asset GARCH volatility and dynamic correlation.

    Parameters
    ----------
    returns : pandas.DataFrame or 2D array
        Simple periodic returns, one column per asset, at least two assets
        and at most 30, and at least 100 observations. Column names become
        the asset names.
    model, dist : str
        The univariate model for each asset (``"garch"``, ``"gjr"``,
        ``"egarch"``) and its innovations (``"t"`` or ``"normal"``).
    freq : int
        Periods per year, for annualised volatilities.
    variance_targeting : bool
        Passed to each univariate fit.
    dropna : bool
        Drop rows with any NaN explicitly. Default False: NaN raises.

    Returns
    -------
    DCCFit

    Raises
    ------
    ValueError
        On one asset (use ``fit_garch``), more than 30, fewer than 100
        observations, NaN without ``dropna``, non-finite values, a constant
        column, or two columns so nearly identical that their correlation
        matrix is singular.
    """
    names: tuple[str, ...]
    dates: Any = None
    if hasattr(returns, "columns"):
        names = tuple(str(c) for c in returns.columns)
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(f"asset names must be unique; repeated: {repeated}.")
        data = np.asarray(returns.to_numpy(dtype=float), dtype=float)
        dates = returns.index
    else:
        data = np.asarray(returns, dtype=float)
        if data.ndim != 2:
            raise ValueError("returns must be two-dimensional: one column per asset.")
        names = tuple(f"asset_{i}" for i in range(data.shape[1]))
    if data.ndim != 2:
        raise ValueError("returns must be two-dimensional: one column per asset.")
    n_assets = data.shape[1]
    if n_assets < 2:
        raise ValueError("DCC needs at least two assets; for one, use fit_garch.")
    if n_assets > MAX_ASSETS:
        raise ValueError(
            f"{n_assets} assets is more than {MAX_ASSETS}. A single pair (a, b) governing every "
            "correlation is a poor model at that size, and the correlation path grows with the "
            "square of the asset count. Fit groups of related assets separately."
        )
    nan_rows = np.isnan(data).any(axis=1)
    if nan_rows.any():
        if not dropna:
            first = int(np.argmax(nan_rows))
            raise ValueError(
                f"returns contain NaN in {int(nan_rows.sum())} row(s), first at row {first}. "
                "Pass dropna=True to drop those rows explicitly."
            )
        data = data[~nan_rows]
        if dates is not None:
            dates = dates[~nan_rows]
    if not np.isfinite(data).all():
        raise ValueError("returns contain non-finite values.")
    t_len = data.shape[0]
    if t_len < MIN_OBS:
        raise ValueError(f"{t_len} observations is too few for DCC; at least {MIN_OBS} are needed.")
    flat = np.flatnonzero(np.ptp(data, axis=0) == 0.0)
    if flat.size:
        raise ValueError(f"asset {names[int(flat[0])]!r} has constant returns; it has no volatility to model.")

    notes: list[str] = []
    if t_len < 500:
        notes.append(
            f"{t_len} observations is short for correlation dynamics, which need more data than "
            "volatility does; treat a and b as rough."
        )

    marginals = tuple(
        fit_garch(data[:, i], model=model, dist=dist, freq=freq, variance_targeting=variance_targeting)
        for i in range(n_assets)
    )
    for name, m in zip(names, marginals):
        if not m.converged:
            notes.append(f"The volatility model for {name!r} did not converge; its residuals are approximate.")

    z = np.column_stack([m.standardised_residuals for m in marginals])
    qbar = z.T @ z / t_len
    qbar = 0.5 * (qbar + qbar.T)
    d = 1.0 / np.sqrt(np.diag(qbar))
    rbar = qbar * np.outer(d, d)
    off = np.abs(rbar[~np.eye(n_assets, dtype=bool)])
    if off.size and off.max() > _COLLINEAR:
        i, j = np.argwhere((np.abs(rbar) > _COLLINEAR) & ~np.eye(n_assets, dtype=bool))[0]
        raise ValueError(
            f"assets {names[i]!r} and {names[j]!r} are almost perfectly correlated "
            f"({rbar[i, j]:.4f}); their correlation matrix is singular. Drop one of them."
        )

    outer = np.einsum("ti,tj->tij", z, z)
    ll_constant = -_neg_loglik(np.array([-30.0, 0.0]), z, qbar, outer)
    best: optimize.OptimizeResult | None = None
    for persistence, share in ((0.97, 0.03), (0.95, 0.05), (0.90, 0.10), (0.99, 0.01), (0.5, 0.5)):
        start = np.array([math.log(persistence / 0.9999 / (1 - persistence / 0.9999)),
                          math.log(share / (1 - share))])
        res = optimize.minimize(_neg_loglik, start, args=(z, qbar, outer), method="Nelder-Mead",
                                options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000})
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    a, b = _unpack(best.x)
    ll = -float(best.fun)
    if ll < ll_constant:
        a, b, ll = 0.0, 0.0, ll_constant
    converged = bool(best.success) or ll == ll_constant
    if not converged:
        notes.append("The correlation optimiser did not report convergence; treat a and b as approximate.")

    lr = max(0.0, 2.0 * (ll - ll_constant))
    pvalue = float(stats.chi2.sf(lr, df=2))
    if a + b > 0.995 and a > 0:
        notes.append(
            f"Correlation persistence is {a + b:.4f}, close to one: shocks to correlation barely "
            "fade within the sample, so forecasts revert very slowly."
        )
    if 0.01 < pvalue < 0.2:
        notes.append(
            "The constant-correlation p-value is near the usual thresholds, and it is approximate: "
            "when a is zero, b is not identified, so the reference distribution is not exactly "
            "chi-square. Read it as a guide, not a verdict."
        )

    r_path, q_next = _correlation_path(z, qbar, a, b, outer)
    vols = np.column_stack([m.conditional_volatility for m in marginals])
    return DCCFit(
        names=names,
        a=float(a),
        b=float(b),
        n_obs=t_len,
        freq=int(freq),
        converged=converged,
        loglik=ll,
        loglik_constant=ll_constant,
        lr_statistic=lr,
        constant_correlation_pvalue=pvalue,
        long_run_correlation=rbar,
        conditional_correlation=r_path,
        conditional_volatility=vols,
        marginals=marginals,
        notes=tuple(notes),
        _next_q=q_next,
        dates=dates,
    )
