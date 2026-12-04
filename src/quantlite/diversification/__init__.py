"""Concentration and diversification analysis.

Provides measures of portfolio diversification including effective
number of bets, entropy-based diversification, tail diversification,
marginal tail risk contributions, diversification ratio, and the
Herfindahl index.
"""

import numpy as np


def effective_number_of_bets(weights, covariance_matrix):
    """Compute the Effective Number of Bets (ENB) of a portfolio.

    Meucci (2009), "Managing Diversification". With the covariance
    ``Sigma = E Lambda E'``, the exposures to the principal portfolios are
    ``w~ = E'w`` and each carries the share of portfolio variance
    ``p_i = w~_i^2 lambda_i / (w' Sigma w)``. ENB is the exponential of the
    entropy of those shares, ``exp(-sum p_i ln p_i)``. Identity covariance
    with equal weights on ``n`` assets gives ``n``; a portfolio whose
    variance sits in one principal portfolio gives 1.

    Parameters
    ----------
    weights : array-like
        Portfolio weights, one per asset.
    covariance_matrix : array-like
        Covariance matrix of asset returns.

    Returns
    -------
    float
        Effective number of bets. 1.0 when the portfolio has no variance.

    Raises
    ------
    ValueError
        If the weights and the covariance matrix differ in size, or the
        covariance matrix is not square.

    Notes
    -----
    Before QuantLite 1.13 the ``weights`` were ignored and the result was the
    entropy of the covariance eigenvalue shares, the same for every
    portfolio. For covariance ``diag(0.04, 0.01)`` and weights ``(0.9, 0.1)``
    it returned 1.65; the portfolio's own ENB is 1.0211.
    """
    cov = np.asarray(covariance_matrix, dtype=float)
    w = np.asarray(weights, dtype=float).ravel()
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"covariance_matrix must be square, got shape {cov.shape}")
    if cov.shape[0] != w.shape[0]:
        raise ValueError(
            f"weights has {w.shape[0]} entries but covariance_matrix is "
            f"{cov.shape[0]} by {cov.shape[0]}; give one weight per asset"
        )

    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    exposures = eigenvectors.T @ w
    contributions = exposures ** 2 * eigenvalues
    total = contributions.sum()

    if total <= 1e-15:
        return 1.0

    props = contributions / total
    props = props[props > 1e-15]
    entropy = -np.sum(props * np.log(props))

    return float(np.exp(entropy))


def entropy_diversification(weights):
    """Compute information-theoretic diversification measure.

    Shannon entropy of the weight distribution, normalised to [0, 1] by the
    log of the number of positions held (the non-zero weights), not of all
    assets in the vector. Uniform weights across the held positions yield
    maximum diversification (1.0); a single concentrated position yields
    minimum (0.0). Weights of ``[0.5, 0.5, 0, 0]`` give 1.0, the same as
    ``[0.5, 0.5]``: two equal positions, however many assets were available.

    Parameters
    ----------
    weights : array-like
        Portfolio weights (must be non-negative).

    Returns
    -------
    float
        Normalised entropy in [0, 1].
    """
    w = np.asarray(weights, dtype=float)
    w = w[w > 1e-15]
    n = len(w)

    if n <= 1:
        return 0.0

    # Normalise
    w = w / w.sum()

    entropy = -np.sum(w * np.log(w))
    max_entropy = np.log(n)

    if max_entropy < 1e-15:
        return 0.0

    return float(entropy / max_entropy)


def _cvar(series, alpha):
    """Positive loss: mean of the worst ``ceil(alpha * n)`` values, negated."""
    n = len(series)
    k = max(1, int(np.ceil(round(alpha * n, 9))))
    worst = np.sort(series)[:k]
    return float(-worst.mean())


def tail_diversification(returns_df, weights, alpha=0.05):
    """Compare diversification in normal times versus the tail.

    ``normal_diversification`` is the diversification ratio of Choueifaty and
    Coignard (2008), ``sum(w_i sigma_i) / sigma_p``, the same number as
    :func:`diversification_ratio`. ``tail_diversification`` is the same ratio
    for expected shortfall: ``sum(w_i CVaR_i) / CVaR_p``, each CVaR taken on
    that series' own worst ``alpha`` fraction (the standalone tail risks over
    the portfolio's tail risk). Both are 1.0 for identical assets and above 1
    when diversification reduces risk.

    Parameters
    ----------
    returns_df : pandas.DataFrame
        DataFrame of asset returns, one column per asset.
    weights : array-like
        Portfolio weights.
    alpha : float, optional
        Tail fraction (default 0.05): the worst ``ceil(alpha * n)``
        observations of each series.

    Returns
    -------
    dict
        Dictionary with 'normal_diversification',
        'tail_diversification', and 'tail_concentration_ratio'
        (tail divided by normal; above 1 means the tails diversify more than
        the bulk). A ratio is 1.0 when its denominator is zero.

    Notes
    -----
    Before QuantLite 1.13 ``normal_diversification`` was
    ``sqrt(sum(w_i^2 var_i)) / sigma_p``, which is not the diversification
    ratio: two identical assets at 50/50 gave 0.707 where 1.0 is right. The
    tail figure was the same statistic measured inside a sample selected on
    the portfolio's own loss. Both keys now follow the definitions above, so
    their values change for every caller; the keys are unchanged.
    """
    w = np.asarray(weights, dtype=float)
    returns = returns_df.values
    port_returns = returns @ w

    # Normal times: full-sample diversification ratio
    individual_vol = float(np.dot(np.abs(w), np.std(returns, axis=0)))
    portfolio_vol = np.std(port_returns)
    normal_div = float(individual_vol / portfolio_vol) if portfolio_vol > 1e-15 else 1.0

    # Tail: standalone CVaRs over the portfolio's CVaR
    port_cvar = _cvar(port_returns, alpha)
    if port_cvar > 1e-15:
        # Each position's own CVaR: for a short it is the tail of the asset's gains.
        position_cvars = [_cvar(w[j] * returns[:, j], alpha) for j in range(returns.shape[1])]
        tail_div = float(np.sum(position_cvars) / port_cvar)
    else:
        tail_div = 1.0

    ratio = float(tail_div / normal_div) if normal_div > 1e-15 else 1.0

    return {
        "normal_diversification": normal_div,
        "tail_diversification": tail_div,
        "tail_concentration_ratio": ratio,
    }


def marginal_tail_risk_contribution(returns_df, weights, alpha=0.05):
    """Decompose the portfolio's mean tail return into per-asset contributions.

    The tail is the portfolio's own worst ``alpha`` fraction of periods. Each
    value is the asset's weight times its mean return over those periods, so
    the values are component contributions that add up to the portfolio's
    mean tail return (a negative number for a loss). They are not marginal
    contributions per unit of weight.

    Parameters
    ----------
    returns_df : pandas.DataFrame
        DataFrame of asset returns, one column per asset.
    weights : array-like
        Portfolio weights.
    alpha : float, optional
        Tail percentile (default 0.05).

    Returns
    -------
    dict
        Mapping of asset names to their component contribution to the
        portfolio's mean tail return.
    """
    w = np.asarray(weights, dtype=float)
    returns = returns_df.values
    port_returns = returns @ w

    threshold = np.percentile(port_returns, alpha * 100)
    tail_mask = port_returns <= threshold

    if tail_mask.sum() == 0:
        return {col: 0.0 for col in returns_df.columns}

    tail_returns = returns[tail_mask]
    # Mean return of each asset in the tail
    mean_tail = tail_returns.mean(axis=0)

    # Marginal contribution = weight * mean tail return of that asset
    contributions = w * mean_tail
    result = {}
    for i, col in enumerate(returns_df.columns):
        result[col] = float(contributions[i])

    return result


def diversification_ratio(weights, volatilities, covariance_matrix):
    """Compute the classic diversification ratio.

    DR = weighted average volatility / portfolio volatility. A ratio
    greater than 1 means diversification is reducing risk.

    Parameters
    ----------
    weights : array-like
        Portfolio weights.
    volatilities : array-like
        Individual asset volatilities (standard deviations).
    covariance_matrix : array-like
        Covariance matrix of asset returns.

    Returns
    -------
    float
        Diversification ratio.
    """
    w = np.asarray(weights, dtype=float)
    vol = np.asarray(volatilities, dtype=float)
    cov = np.asarray(covariance_matrix, dtype=float)

    weighted_avg_vol = float(np.dot(w, vol))
    port_var = float(w @ cov @ w)
    port_vol = np.sqrt(port_var)

    if port_vol < 1e-15:
        return 1.0

    return float(weighted_avg_vol / port_vol)


def herfindahl_index(weights):
    """Compute the Herfindahl-Hirschman Index (concentration measure).

    Sum of squared weights. Equals 1/n for equal-weighted portfolios
    and 1.0 for a single-asset portfolio.

    Parameters
    ----------
    weights : array-like
        Portfolio weights.

    Returns
    -------
    float
        Herfindahl index.
    """
    w = np.asarray(weights, dtype=float)
    return float(np.sum(w ** 2))
