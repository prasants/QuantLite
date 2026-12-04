"""Portfolio optimisation: Markowitz, CVaR, risk parity, HRP, Black-Litterman, Kelly.

All optimisation functions return a ``PortfolioWeights`` dataclass for
consistent downstream consumption.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..dependency.clustering import hrp_weights as _hrp_weights_raw
from ..metrics import sharpe_ratio as _sharpe_ratio
from ..risk.metrics import cvar as _cvar

__all__ = [
    "PortfolioWeights",
    "mean_variance_weights",
    "min_variance_weights",
    "mean_cvar_weights",
    "risk_parity_weights",
    "hrp_weights",
    "black_litterman",
    "kelly_criterion",
    "half_kelly",
    "max_sharpe_weights",
]


@dataclass(frozen=True)
class PortfolioWeights:
    """Result container for portfolio weight optimisation.

    Attributes:
        weights: Mapping of asset name to weight.
        method: Optimisation method used.
        expected_return: Annualised expected return, if computed. The
            compounded return ``(1 + mean period return) ** freq - 1``.
        expected_risk: Annualised volatility (standard deviation of the
            period return times ``sqrt(freq)``) for every optimiser except
            ``mean_cvar_weights``, where it is the per-period CVaR of the
            portfolio at the chosen ``alpha``, as a negative number (a loss).
        sharpe: Sharpe ratio as in :func:`quantlite.metrics.sharpe_ratio`:
            the mean period return less ``risk_free_rate / freq``, over the
            standard deviation of the period return, times ``sqrt(freq)``.
    """

    weights: dict[str, float]
    method: str
    expected_return: float | None = None
    expected_risk: float | None = None
    sharpe: float | None = None

    def __repr__(self) -> str:
        n = len(self.weights)
        return (
            f"PortfolioWeights(method={self.method!r}, assets={n}, "
            f"ret={self.expected_return}, risk={self.expected_risk})"
        )


def _annualise(mean_ret: float, std_ret: float, freq: int = 252) -> tuple[float, float]:
    """Annualise mean and standard deviation of periodic returns."""
    ann_ret = float((1 + mean_ret) ** freq - 1)
    ann_vol = float(std_ret * np.sqrt(freq))
    return ann_ret, ann_vol


def _portfolio_sharpe(
    returns_df: pd.DataFrame,
    w: np.ndarray,
    risk_free_rate: float,
    freq: int,
) -> float:
    """Sharpe ratio of the portfolio's period returns (the metrics definition).

    Rows with a missing return (the first row of ``prices.pct_change()``,
    for one) are left out, as they are from the means and covariances.
    """
    period_returns = returns_df.dropna().to_numpy(dtype=float) @ w
    return float(_sharpe_ratio(period_returns, risk_free_rate, freq))


def _check_views(
    names: list[str],
    views: dict[str, float],
    view_confidences: dict[str, float],
) -> None:
    """Check that Black-Litterman views and confidences match each other and the assets.

    Args:
        names: Asset names in the data.
        views: View per asset.
        view_confidences: Confidence per asset.

    Raises:
        KeyError: If a view or a confidence names an asset that is not in the data.
        ValueError: If a view has no confidence or a confidence has no view.
    """
    unknown = [a for a in list(views) + list(view_confidences) if a not in names]
    if unknown:
        raise KeyError(
            f"Black-Litterman view or confidence for {sorted(set(map(str, unknown)))} but the "
            f"returns have only {names}; correct the asset name or drop the view"
        )
    no_conf = [a for a in views if a not in view_confidences]
    if no_conf:
        raise ValueError(
            f"view without a confidence for {no_conf}; add it to view_confidences"
        )
    no_view = [a for a in view_confidences if a not in views]
    if no_view:
        raise ValueError(
            f"confidence without a view for {no_view}; add it to views or drop it"
        )


def mean_variance_weights(
    returns_df: pd.DataFrame,
    target_return: float | None = None,
    risk_free_rate: float = 0.0,
    long_only: bool = True,
    freq: int = 252,
) -> PortfolioWeights:
    """Classic Markowitz mean-variance optimisation.

    Minimises portfolio variance subject to a target return constraint.
    If ``target_return`` is None, minimises variance without a return target
    (equivalent to ``min_variance_weights``).

    Args:
        returns_df: DataFrame of asset returns (assets as columns).
        target_return: Target annualised return. If None, no return constraint.
        risk_free_rate: Annualised risk-free rate for Sharpe computation.
        long_only: If True, constrain weights >= 0.
        freq: Trading periods per year.

    Returns:
        ``PortfolioWeights`` with optimised allocations.

    Raises:
        ValueError: If the optimiser fails, or ``target_return`` cannot be
            reached (the message gives the reachable range of annualised
            returns for a long-only portfolio).

    Notes:
        Before QuantLite 1.13 an unreachable ``target_return`` was accepted:
        a target of 500% a year on assets earning 10 to 20% returned 100% in
        the best asset with an expected return of 22.33%, and no error. It
        now raises. The ``sharpe`` field was the compounded annual return over
        the annualised volatility and is now the Sharpe ratio of the period
        returns: 0.9063 became 0.8563 on a three-asset test set.
    """
    n = returns_df.shape[1]
    mu = returns_df.mean().to_numpy(dtype=float)
    cov = returns_df.cov().values
    names = list(returns_df.columns)

    x0 = np.ones(n) / n

    def portfolio_var(w: np.ndarray) -> float:
        return float(w @ cov @ w)

    constraints: list[dict] = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    periodic_target = 0.0
    if target_return is not None:
        # Convert annualised target to periodic
        periodic_target = (1 + target_return) ** (1 / freq) - 1
        constraints.append(
            {"type": "eq", "fun": lambda w: w @ mu - periodic_target}
        )

    bounds = [(0.0, 1.0)] * n if long_only else [(None, None)] * n

    result = minimize(
        portfolio_var,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )

    w = result.x
    port_ret = float(w @ mu)
    if target_return is not None:
        reach = (
            f"a long-only portfolio can reach annualised returns from "
            f"{(1 + np.min(mu)) ** freq - 1:.4f} to {(1 + np.max(mu)) ** freq - 1:.4f}"
            if long_only
            else "the optimiser found no portfolio on the target"
        )
        outside = long_only and not np.min(mu) - 1e-12 <= periodic_target <= np.max(mu) + 1e-12
        missed = abs(port_ret - periodic_target) > 1e-7 * max(1.0, abs(periodic_target))
        if outside or missed or not result.success:
            raise ValueError(
                f"target_return {target_return} cannot be reached: {reach}. "
                f"Choose a target inside that range."
            )
    elif not result.success:
        raise ValueError(
            f"mean_variance_weights: the optimiser did not converge ({result.message})"
        )
    port_vol = float(np.sqrt(w @ cov @ w))
    ann_ret, ann_vol = _annualise(port_ret, port_vol, freq)
    sharpe = _portfolio_sharpe(returns_df, w, risk_free_rate, freq)

    return PortfolioWeights(
        weights=dict(zip(names, w.tolist())),  # noqa: B905,
        method="mean_variance",
        expected_return=ann_ret,
        expected_risk=ann_vol,
        sharpe=sharpe,
    )


def min_variance_weights(
    returns_df: pd.DataFrame,
    long_only: bool = True,
    freq: int = 252,
) -> PortfolioWeights:
    """Compute the minimum variance portfolio.

    Args:
        returns_df: DataFrame of asset returns (assets as columns).
        long_only: If True, constrain weights >= 0.
        freq: Trading periods per year.

    Returns:
        ``PortfolioWeights`` for the minimum variance portfolio.

    Notes:
        Before QuantLite 1.13 the ``sharpe`` field was the compounded annual
        return over the annualised volatility; it is now the Sharpe ratio of
        the period returns (see :func:`mean_variance_weights`).
    """
    return mean_variance_weights(
        returns_df, target_return=None, long_only=long_only, freq=freq
    )


def mean_cvar_weights(
    returns_df: pd.DataFrame,
    alpha: float = 0.05,
    target_return: float | None = None,
    long_only: bool = True,
    freq: int = 252,
    risk_free_rate: float = 0.0,
) -> PortfolioWeights:
    """Optimise portfolio weights using CVaR as the risk measure.

    Minimises Conditional Value at Risk (Expected Shortfall) at the
    given significance level, optionally subject to a return constraint.

    Args:
        returns_df: DataFrame of asset returns (assets as columns).
        alpha: Significance level for CVaR (e.g. 0.05 for 95%).
        target_return: Target annualised return. If None, no constraint.
        long_only: If True, constrain weights >= 0.
        freq: Trading periods per year.
        risk_free_rate: Annualised risk-free rate for Sharpe computation.

    Returns:
        ``PortfolioWeights`` with CVaR-optimised allocations. For this
        optimiser ``expected_risk`` holds the portfolio's CVaR at ``alpha``
        per period (not annualised), as a negative number: a CVaR of 1.41% of
        capital in the worst ``alpha`` of periods is stored as -0.0141.
        ``expected_return`` is annualised and ``sharpe`` uses the volatility
        of the period returns.

    Notes:
        Before QuantLite 1.13 the ``sharpe`` field was the compounded annual
        return over the annualised volatility; on a three-asset test set it
        returned 0.8979 where 0.8486 is right.
    """
    n = returns_df.shape[1]
    mu = returns_df.mean().values
    returns_arr = returns_df.values
    names = list(returns_df.columns)

    x0 = np.ones(n) / n

    def portfolio_cvar(w: np.ndarray) -> float:
        port_rets = returns_arr @ w
        return -_cvar(port_rets, alpha=alpha)  # negate: cvar returns negative, we minimise loss

    constraints: list[dict] = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    if target_return is not None:
        periodic_target = (1 + target_return) ** (1 / freq) - 1
        constraints.append(
            {"type": "eq", "fun": lambda w: w @ mu - periodic_target}
        )

    bounds = [(0.0, 1.0)] * n if long_only else [(None, None)] * n

    result = minimize(
        portfolio_cvar,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )

    w = result.x
    port_rets = returns_arr @ w
    port_ret = float(w @ mu)
    port_vol = float(np.std(port_rets, ddof=1))
    ann_ret, _ = _annualise(port_ret, port_vol, freq)
    cvar_val = float(_cvar(port_rets, alpha=alpha))
    sharpe = _portfolio_sharpe(returns_df, w, risk_free_rate, freq)

    return PortfolioWeights(
        weights=dict(zip(names, w.tolist())),  # noqa: B905,
        method="mean_cvar",
        expected_return=ann_ret,
        expected_risk=cvar_val,
        sharpe=sharpe,
    )


def risk_parity_weights(
    returns_df: pd.DataFrame,
    freq: int = 252,
    risk_free_rate: float = 0.0,
) -> PortfolioWeights:
    """Compute risk parity (equal risk contribution) weights.

    Each asset contributes equally to total portfolio variance.
    Uses numerical optimisation to find the weight vector where
    marginal risk contributions are equalised.

    Args:
        returns_df: DataFrame of asset returns (assets as columns).
        freq: Trading periods per year.
        risk_free_rate: Annualised risk-free rate for Sharpe computation.

    Returns:
        ``PortfolioWeights`` with risk parity allocations.

    Notes:
        Before QuantLite 1.13 the ``sharpe`` field was the compounded annual
        return over the annualised volatility; on a three-asset test set it
        returned 0.9256 where 0.8690 is right.
    """
    n = returns_df.shape[1]
    cov = returns_df.cov().values
    mu = returns_df.mean().values
    names = list(returns_df.columns)

    x0 = np.ones(n) / n

    def risk_parity_obj(w: np.ndarray) -> float:
        port_vol = np.sqrt(w @ cov @ w)
        if port_vol < 1e-12:
            return 0.0
        mrc = (cov @ w) / port_vol  # marginal risk contributions
        rc = w * mrc  # risk contributions
        target_rc = port_vol / n
        return float(np.sum((rc - target_rc) ** 2))

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 1.0)] * n

    result = minimize(
        risk_parity_obj,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-15, "maxiter": 1000},
    )

    w = result.x
    port_ret = float(w @ mu)
    port_vol = float(np.sqrt(w @ cov @ w))
    ann_ret, ann_vol = _annualise(port_ret, port_vol, freq)
    sharpe = _portfolio_sharpe(returns_df, w, risk_free_rate, freq)

    return PortfolioWeights(
        weights=dict(zip(names, w.tolist())),  # noqa: B905,
        method="risk_parity",
        expected_return=ann_ret,
        expected_risk=ann_vol,
        sharpe=sharpe,
    )


def hrp_weights(
    returns_df: pd.DataFrame,
    freq: int = 252,
    risk_free_rate: float = 0.0,
) -> PortfolioWeights:
    """Hierarchical Risk Parity weights (convenience wrapper).

    Delegates to ``dependency.clustering.hrp_weights`` and wraps the
    result in a ``PortfolioWeights`` dataclass.

    Args:
        returns_df: DataFrame of asset returns (assets as columns).
        freq: Trading periods per year.
        risk_free_rate: Annualised risk-free rate for Sharpe computation.

    Returns:
        ``PortfolioWeights`` with HRP allocations.

    Notes:
        Before QuantLite 1.13 the ``sharpe`` field was the compounded annual
        return over the annualised volatility; on a three-asset test set it
        returned 0.9426 where 0.8869 is right.
    """
    raw: OrderedDict[str, float] = _hrp_weights_raw(returns_df)
    w = np.array(list(raw.values()))
    mu = returns_df.mean().values
    cov = returns_df.cov().values

    port_ret = float(w @ mu)
    port_vol = float(np.sqrt(w @ cov @ w))
    ann_ret, ann_vol = _annualise(port_ret, port_vol, freq)
    sharpe = _portfolio_sharpe(returns_df, w, risk_free_rate, freq)

    return PortfolioWeights(
        weights=dict(raw),
        method="hrp",
        expected_return=ann_ret,
        expected_risk=ann_vol,
        sharpe=sharpe,
    )


def black_litterman(
    returns_df: pd.DataFrame,
    market_caps: dict[str, float],
    views: dict[str, float],
    view_confidences: dict[str, float],
    tau: float = 0.05,
    risk_aversion: float = 2.5,
    freq: int = 252,
) -> tuple[pd.Series, pd.DataFrame]:
    """Black-Litterman model: combine equilibrium with investor views.

    Computes posterior expected returns and covariance matrix by blending
    market-implied equilibrium returns with subjective views weighted
    by confidence.

    Args:
        returns_df: DataFrame of asset returns (assets as columns).
        market_caps: Market capitalisation per asset.
        views: Absolute view on expected return per asset (annualised).
        view_confidences: Confidence in each view (0 to 1, where 1 = certain).
        tau: Scaling parameter for uncertainty in equilibrium.
        risk_aversion: Market risk aversion coefficient (lambda).
        freq: Trading periods per year.

    Returns:
        Tuple of (posterior_returns as Series, posterior_cov as DataFrame).

    Raises:
        KeyError: If a view or a confidence names an asset that is not a
            column of ``returns_df``.
        ValueError: If a view has no confidence, or a confidence has no view.

    Notes:
        Before QuantLite 1.13 a view on an asset that was not in the data was
        dropped without a message, so a mistyped name returned the equilibrium
        returns unchanged as if no view had been given; a view without a
        confidence silently took 0.5. Both now raise.
    """
    names = list(returns_df.columns)
    n = len(names)
    _check_views(names, views, view_confidences)
    cov = returns_df.cov().values * freq  # annualised

    # Market-implied equilibrium returns
    caps = np.array([market_caps[name] for name in names])
    w_mkt = caps / caps.sum()
    pi = risk_aversion * cov @ w_mkt  # equilibrium excess returns

    # Build P (pick matrix) and Q (view vector)
    view_assets = [a for a in names if a in views]
    k = len(view_assets)
    if k == 0:
        return pd.Series(pi, index=names), pd.DataFrame(cov, index=names, columns=names)

    P = np.zeros((k, n))
    Q = np.zeros(k)
    omega_diag = np.zeros(k)

    for i, asset in enumerate(view_assets):
        j = names.index(asset)
        P[i, j] = 1.0
        Q[i] = views[asset]
        conf = max(min(view_confidences[asset], 0.999), 0.001)
        omega_diag[i] = (1.0 / conf - 1.0) * (P[i] @ (tau * cov) @ P[i])

    Omega = np.diag(omega_diag)

    # Posterior
    tau_cov = tau * cov
    tau_cov_inv = np.linalg.inv(tau_cov)
    Pt_Omega_inv = P.T @ np.linalg.inv(Omega)

    posterior_cov = np.linalg.inv(tau_cov_inv + Pt_Omega_inv @ P)
    posterior_mu = posterior_cov @ (tau_cov_inv @ pi + Pt_Omega_inv @ Q)

    return (
        pd.Series(posterior_mu, index=names),
        pd.DataFrame(posterior_cov + cov, index=names, columns=names),
    )


def kelly_criterion(
    returns: np.ndarray | pd.Series | list[float] | None = None,
    win_prob: float | None = None,
    win_loss_ratio: float | None = None,
    *,
    method: str = "growth",
) -> float:
    """Compute the optimal Kelly fraction for position sizing.

    Two ways to state the bet:

    - ``win_prob`` and ``win_loss_ratio``: the classic formula for a bet
      that loses the whole stake, ``f* = p - q / b`` with ``p`` the win
      probability, ``q = 1 - p`` and ``b`` the win/loss ratio (Kelly, 1956).
    - ``returns``: the leverage that maximises the mean log growth of the
      return series, found exactly; the same number as
      :func:`quantlite.ergodicity.kelly_fraction`.

    Args:
        returns: Historical returns (used if win_prob is not provided).
        win_prob: Probability of a winning trade, in [0, 1].
        win_loss_ratio: Ratio of average win to average loss, positive.
        method: For ``returns``: ``"growth"`` (default) maximises log
            growth exactly; ``"continuous"`` returns ``mean / variance``,
            the continuous-time approximation (Thorp, 2006), which is
            close for small symmetric returns and drifts from the exact
            answer as returns grow or skew.

    Returns:
        Optimal Kelly fraction (can be > 1 for levered bets).

    Raises:
        ValueError: If neither form of the bet is given, on a probability
            outside [0, 1], a non-positive ratio, or an unknown method.

    Notes:
        A return series that never loses sets no limit on the bet, so both
        methods return ``inf`` for it (``-inf`` for one that never gains),
        as ``ergodicity.kelly_fraction`` does. A series of zeros returns 0.0.

        Before QuantLite 1.13 a return series always gave
        ``mean / variance``, which disagreed with
        ``ergodicity.kelly_fraction`` on the same data: 2.22 against 2.50
        for a coin paying +20% or -10%. Pass ``method="continuous"`` for
        the old number.
    """
    if method not in ("growth", "continuous"):
        raise ValueError(f"method must be 'growth' or 'continuous', got {method!r}.")
    if win_prob is not None or win_loss_ratio is not None:
        if win_prob is None or win_loss_ratio is None:
            raise ValueError("give both win_prob and win_loss_ratio, or neither.")
        if not 0.0 <= win_prob <= 1.0:
            raise ValueError(f"win_prob must lie in [0, 1], got {win_prob!r}.")
        if win_loss_ratio <= 0:
            raise ValueError(f"win_loss_ratio must be positive, got {win_loss_ratio!r}.")
        q = 1.0 - win_prob
        return float(win_prob - q / win_loss_ratio)
    if returns is None:
        raise ValueError("give returns, or both win_prob and win_loss_ratio.")

    arr = np.asarray(returns, dtype=float)
    arr = arr[~np.isnan(arr)]
    if method == "continuous":
        mu = float(np.mean(arr))
        var = float(np.var(arr, ddof=1))
        if arr.size == 0 or np.ptp(arr) == 0:
            # No spread to size against: the sign of the mean decides.
            return 0.0 if arr.size == 0 or mu == 0 else float(np.copysign(np.inf, mu))
        return mu / var

    if arr.size == 0:
        return 0.0

    from ..ergodicity import kelly_fraction

    return kelly_fraction(arr)


def half_kelly(
    returns: np.ndarray | pd.Series | list[float] | None = None,
    win_prob: float | None = None,
    win_loss_ratio: float | None = None,
    *,
    method: str = "growth",
) -> float:
    """Half-Kelly: half the full Kelly fraction.

    At half the growth-optimal fraction the growth rate is about three
    quarters of the maximum and the variance of outcomes about a quarter:
    exact for the continuous approximation, where growth at a fraction
    ``c`` of Kelly is ``c * (2 - c)`` times the maximum.

    Args:
        returns: Historical returns.
        win_prob: Probability of a winning trade.
        win_loss_ratio: Ratio of average win to average loss.
        method: As for :func:`kelly_criterion`.

    Returns:
        Half-Kelly fraction.
    """
    return kelly_criterion(returns, win_prob, win_loss_ratio, method=method) / 2.0


def max_sharpe_weights(
    returns_df: pd.DataFrame,
    risk_free_rate: float = 0.0,
    long_only: bool = True,
    freq: int = 252,
) -> PortfolioWeights:
    """Find the tangency (maximum Sharpe ratio) portfolio.

    Args:
        returns_df: DataFrame of asset returns (assets as columns).
        risk_free_rate: Annualised risk-free rate.
        long_only: If True, constrain weights >= 0.
        freq: Trading periods per year.

    Returns:
        ``PortfolioWeights`` for the maximum Sharpe ratio portfolio.

    Notes:
        Before QuantLite 1.13 the ``sharpe`` field was the compounded annual
        return over the annualised volatility; on a three-asset test set it
        returned 0.9903 where 0.9266 is right. The weights are unchanged.
    """
    n = returns_df.shape[1]
    mu = returns_df.mean().values
    cov = returns_df.cov().values
    names = list(returns_df.columns)
    rf_periodic = (1 + risk_free_rate) ** (1 / freq) - 1

    x0 = np.ones(n) / n

    def neg_sharpe(w: np.ndarray) -> float:
        port_ret = float(w @ mu)
        port_vol = float(np.sqrt(w @ cov @ w))
        if port_vol < 1e-12:
            return 0.0
        return float(-(port_ret - rf_periodic) / port_vol)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 1.0)] * n if long_only else [(None, None)] * n

    result = minimize(
        neg_sharpe,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )

    w = result.x
    port_ret = float(w @ mu)
    port_vol = float(np.sqrt(w @ cov @ w))
    ann_ret, ann_vol = _annualise(port_ret, port_vol, freq)
    sharpe = _portfolio_sharpe(returns_df, w, risk_free_rate, freq)

    return PortfolioWeights(
        weights=dict(zip(names, w.tolist())),  # noqa: B905,
        method="max_sharpe",
        expected_return=ann_ret,
        expected_risk=ann_vol,
        sharpe=sharpe,
    )
