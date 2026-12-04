"""Contagion metrics for systemic risk analysis.

Provides tools for measuring how financial distress propagates between
assets and across systems: CoVaR, delta CoVaR, marginal expected
shortfall, Granger causality testing, and causal network construction.
"""

import numpy as np
from scipy import stats


def _pair(returns_a, returns_b, alpha):
    a = np.asarray(returns_a, dtype=float).ravel()
    b = np.asarray(returns_b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(f"the two series must have the same length, got {a.size} and {b.size}.")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("returns contain NaN or infinite values; drop or fill them first.")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha!r}.")
    return a, b


def _quantile_regression(x, y, q):
    """Intercept and slope of the q-th quantile regression of y on x.

    Minimises the check loss of Koenker and Bassett (1978). For any slope
    the best intercept is the q-th quantile of ``y - slope * x``, so the
    problem reduces to a convex search over the slope alone.
    """
    from scipy.optimize import minimize_scalar

    def intercept(slope):
        return float(np.quantile(y - slope * x, q, method="inverted_cdf"))

    def loss(slope):
        resid = y - slope * x
        resid = resid - np.quantile(resid, q, method="inverted_cdf")
        return float(np.sum(resid * (q - (resid < 0))))

    # Range, not standard deviation: a constant series leaves a tiny
    # floating-point residue in its standard deviation.
    if np.ptp(x) == 0:
        raise ValueError("the conditioning series is constant; there is nothing to condition on.")
    sx, sy = float(np.std(x)), float(np.std(y))
    centre = float(np.cov(x, y)[0, 1] / sx**2)
    width = 20.0 * max(sy / sx, abs(centre), 1e-12)
    result = minimize_scalar(
        loss, bounds=(centre - width, centre + width), method="bounded",
        options={"xatol": 1e-10 * width, "maxiter": 500},
    )
    slope = float(result.x)
    return intercept(slope), slope


def covar(returns_a, returns_b, alpha=0.05, method="quantile"):
    """Compute CoVaR: the VaR of asset B conditional on asset A being in distress.

    Two published definitions are offered; they condition on different
    events and so give different numbers.

    - ``"quantile"``: B's ``alpha`` quantile over the periods in which A
      is at or below its own VaR, the conditioning of Girardi and Ergun
      (2013). Its benchmark state for ``delta_covar`` is the periods in
      which A is within half a standard deviation of its median.
    - ``"regression"``: B's ``alpha`` quantile given A exactly at its
      VaR, from the quantile regression of B on A, the definition of
      Adrian and Brunnermeier (2016):
      ``CoVaR = a_q + b_q * VaR(A)`` and
      ``delta_covar = b_q * (VaR(A) - median(A))``.

    All figures are returns, so losses are negative: a CoVaR of -0.04
    means B's conditional VaR is a 4% loss, and a more negative
    ``delta_covar`` means A's distress moves B's tail further.

    Parameters
    ----------
    returns_a : array-like
        Return series for the conditioning asset.
    returns_b : array-like
        Return series for the target asset, same length.
    alpha : float, optional
        Significance level for VaR (default 0.05).
    method : str, optional
        ``"quantile"`` (default) or ``"regression"``.

    Returns
    -------
    dict
        Dictionary with keys: covar, var_a, var_b, delta_covar.

    Raises
    ------
    ValueError
        On an unknown method, series of different lengths, NaN, an alpha
        outside (0, 1), or too few periods of distress to take a quantile.

    Notes
    -----
    Before QuantLite 1.13 ``method="regression"`` fitted ordinary least
    squares, which gives B's conditional mean, not a quantile: for two
    standard normal series correlated at 0.5 it returned -0.82 where the
    CoVaR is -2.25.
    """
    a, b = _pair(returns_a, returns_b, alpha)

    var_a = float(np.percentile(a, alpha * 100))
    var_b = float(np.percentile(b, alpha * 100))

    if method == "quantile":
        # Conditional: B returns when A <= VaR(A)
        mask = a <= var_a
        if mask.sum() < 2:
            raise ValueError(
                f"only {int(mask.sum())} period(s) have A at or below its VaR; too few to take a "
                "quantile. Use more data or a larger alpha."
            )
        covar_value = float(np.percentile(b[mask], alpha * 100))

        # Benchmark state for delta: A within half a standard deviation of its median
        mask_median = np.abs(a - np.median(a)) <= np.std(a) * 0.5
        if mask_median.sum() < 2:
            raise ValueError("too few periods with A near its median to form the benchmark state.")
        covar_median = float(np.percentile(b[mask_median], alpha * 100))

    elif method == "regression":
        intercept, slope = _quantile_regression(a, b, alpha)
        covar_value = float(intercept + slope * var_a)
        covar_median = float(intercept + slope * np.median(a))
    else:
        raise ValueError(f"Unknown method: {method}. Use 'quantile' or 'regression'.")

    delta = covar_value - covar_median

    return {
        "covar": covar_value,
        "var_a": var_a,
        "var_b": var_b,
        "delta_covar": delta,
    }


def delta_covar(returns_a, returns_b, alpha=0.05, method="quantile"):
    """Compute Delta CoVaR: the systemic risk contribution of asset A to asset B.

    The difference between B's CoVaR when A is in distress and B's CoVaR
    when A is in its median state (Adrian and Brunnermeier, 2016). It is
    in returns, so it is negative when A's distress deepens B's losses,
    and the more negative, the larger A's contribution to B's tail risk.

    Parameters
    ----------
    returns_a : array-like
        Return series for the conditioning asset.
    returns_b : array-like
        Return series for the target asset.
    alpha : float, optional
        Significance level (default 0.05).
    method : str, optional
        As for :func:`covar` (default ``"quantile"``).

    Returns
    -------
    float
        Delta CoVaR value.
    """
    result = covar(returns_a, returns_b, alpha=alpha, method=method)
    return result["delta_covar"]


def marginal_expected_shortfall(returns_system, returns_asset, alpha=0.05):
    """Compute Marginal Expected Shortfall (MES).

    Average return of the asset on days when the system is in its worst
    alpha-percentile. Shows each asset's contribution to system-wide
    tail risk.

    Parameters
    ----------
    returns_system : array-like
        System-level return series (e.g., equal-weighted portfolio).
    returns_asset : array-like
        Individual asset return series.
    alpha : float, optional
        Tail percentile (default 0.05).

    Returns
    -------
    float
        MES value (typically negative; more negative means higher
        contribution to systemic risk).
    """
    sys_r = np.asarray(returns_system, dtype=float)
    asset_r = np.asarray(returns_asset, dtype=float)

    threshold = np.percentile(sys_r, alpha * 100)
    mask = sys_r <= threshold
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(asset_r[mask]))


def systemic_risk_contributions(returns_df, alpha=0.05):
    """Compute MES for every asset relative to an equal-weighted system portfolio.

    Parameters
    ----------
    returns_df : pandas.DataFrame
        DataFrame of asset returns, one column per asset.
    alpha : float, optional
        Tail percentile (default 0.05).

    Returns
    -------
    dict
        Mapping of asset names to their MES values, sorted by
        contribution (most negative first).
    """
    system_returns = returns_df.mean(axis=1).values
    contributions = {}
    for col in returns_df.columns:
        mes = marginal_expected_shortfall(system_returns, returns_df[col].values, alpha)
        contributions[col] = mes

    # Sort by MES (most negative = highest contribution)
    sorted_items = sorted(contributions.items(), key=lambda x: x[1])
    return dict(sorted_items)


def granger_causality(returns_a, returns_b, max_lag=5):
    """Test Granger causality in both directions between two return series.

    For each direction, regresses one series on ``max_lag`` of its own lags
    and ``max_lag`` lags of the other, and tests with an F-test whether the
    other series' lags are jointly zero (Granger, 1969). All ``max_lag``
    lags are tested together at the lag order given, so the p-value means
    what it says: under no causality it falls below 0.05 about 5% of the
    time.

    Parameters
    ----------
    returns_a : array-like
        First return series.
    returns_b : array-like
        Second return series, same length.
    max_lag : int, optional
        Number of lags of each series in the regression (default 5).

    Returns
    -------
    dict
        Dictionary with keys 'a_to_b' and 'b_to_a', each containing
        f_statistic, p_value, direction, lag (the lag order tested) and
        optimal_lag (the same number, kept for compatibility).

    Raises
    ------
    ValueError
        On series of different lengths, NaN, a lag below 1, or too few
        observations for the lag order.

    Notes
    -----
    Before QuantLite 1.13 the lag was chosen, per direction, as the one
    whose unrestricted regression had the lowest AIC, and that lag's
    p-value was reported. Choosing the lag with the regression under test
    favours lags at which the other series happens to help, and on
    independent noise the test rejected 8% to 10% of the time at the 5%
    level. Testing the lags jointly keeps 5%, and on a signal three
    periods back keeps the power the old search had.
    """
    a = np.asarray(returns_a, dtype=float).ravel()
    b = np.asarray(returns_b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(f"the two series must have the same length, got {a.size} and {b.size}.")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("returns contain NaN or infinite values; drop or fill them first.")
    if int(max_lag) != max_lag or max_lag < 1:
        raise ValueError(f"max_lag must be a whole number of at least 1, got {max_lag!r}.")
    lag = int(max_lag)
    n = len(a) - lag
    if n - (2 * lag + 1) < 1:
        raise ValueError(
            f"{len(a)} observations is too few for {lag} lags of each series; "
            f"at least {3 * lag + 2} are needed."
        )

    def _test_direction(x, y):
        """Test if x Granger-causes y."""
        Y = y[lag:]
        own = np.column_stack([y[lag - i - 1:n + lag - i - 1] for i in range(lag)])
        other = np.column_stack([x[lag - i - 1:n + lag - i - 1] for i in range(lag)])
        X_r = np.column_stack([np.ones(n), own])   # restricted: y's own lags
        X_u = np.column_stack([X_r, other])        # unrestricted: plus x's lags

        ssr_r = float(np.sum((Y - X_r @ np.linalg.lstsq(X_r, Y, rcond=None)[0]) ** 2))
        ssr_u = float(np.sum((Y - X_u @ np.linalg.lstsq(X_u, Y, rcond=None)[0]) ** 2))

        df1 = lag
        df2 = n - X_u.shape[1]
        if ssr_u <= 0:
            # The unrestricted model fits exactly: x's lags explain everything left.
            f_stat, p_val = (float("inf"), 0.0) if ssr_r > 0 else (0.0, 1.0)
        else:
            f_stat = ((ssr_r - ssr_u) / df1) / (ssr_u / df2)
            p_val = float(stats.f.sf(f_stat, df1, df2))
        return {
            "f_statistic": float(f_stat),
            "p_value": p_val,
            "lag": lag,
            "optimal_lag": lag,
        }

    a_to_b = _test_direction(a, b)
    a_to_b["direction"] = "a_to_b"

    b_to_a = _test_direction(b, a)
    b_to_a["direction"] = "b_to_a"

    return {"a_to_b": a_to_b, "b_to_a": b_to_a}


def _significant(p_values, level, correction):
    """Which of a family of p-values pass at ``level`` under ``correction``."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    keep = np.zeros(m, dtype=bool)
    if m == 0:
        return keep
    if correction == "none":
        return p < level
    if correction == "bonferroni":
        return p < level / m
    order = np.argsort(p)
    if correction == "holm":
        # Step down: stop at the first p-value that fails its own threshold.
        for rank, idx in enumerate(order):
            if p[idx] < level / (m - rank):
                keep[idx] = True
            else:
                break
        return keep
    if correction == "fdr_bh":
        # Step up: keep everything up to the largest rank that passes.
        passed = [rank for rank, idx in enumerate(order) if p[idx] <= level * (rank + 1) / m]
        if passed:
            keep[order[: passed[-1] + 1]] = True
        return keep
    raise ValueError(
        f"Unknown correction: {correction}. Use 'holm', 'bonferroni', 'fdr_bh' or 'none'."
    )


def causal_network(returns_df, max_lag=5, significance=0.05, *, correction="holm"):
    """Build a directed causal graph from pairwise Granger causality tests.

    With ``n`` assets there are ``n * (n - 1)`` tests. Testing each at 5%
    finds edges among unrelated series: with 6 independent assets (30
    tests) about four samples in five contain at least one. ``correction``
    sets how the tests are judged together.

    Parameters
    ----------
    returns_df : pandas.DataFrame
        DataFrame of asset returns, one column per asset.
    max_lag : int, optional
        Number of lags in each test (default 5).
    significance : float, optional
        Error rate for the whole network (default 0.05). Its meaning
        depends on ``correction``.
    correction : str, optional
        - ``"holm"`` (default): Holm's step-down rule. The chance of one
          or more false edges anywhere in the network is at most
          ``significance``.
        - ``"bonferroni"``: each test at ``significance / n_tests``; the
          same guarantee, slightly fewer edges.
        - ``"fdr_bh"``: Benjamini and Hochberg (1995). The expected share
          of false edges among those drawn is at most ``significance``
          for independent tests; more edges than Holm in a network
          that has many real ones.
        - ``"none"``: each test at ``significance`` on its own, with no
          allowance for the number of tests.

    Returns
    -------
    dict
        Dictionary with 'edges' (list of (source, target, p_value, lag)
        tuples; the p-value is the test's own, before any correction),
        'adjacency_matrix' (numpy array), 'nodes' (list of column
        names), 'p_values' (numpy array of every test's p-value, row
        causing column, NaN on the diagonal), 'correction' and 'n_tests'.

    Raises
    ------
    ValueError
        On an unknown ``correction`` or a ``significance`` outside (0, 1).

    Notes
    -----
    Before QuantLite 1.13 every edge was tested at ``significance`` on
    its own, which is ``correction="none"``. On 6 independent series of
    250 returns, about 80% of samples then showed one or more edges; with
    Holm's rule about 5% do.
    """
    if not 0.0 < significance < 1.0:
        raise ValueError(f"significance must be between 0 and 1, got {significance}.")
    if correction not in ("holm", "bonferroni", "fdr_bh", "none"):
        raise ValueError(
            f"Unknown correction: {correction}. Use 'holm', 'bonferroni', 'fdr_bh' or 'none'."
        )
    cols = list(returns_df.columns)
    n = len(cols)
    adj = np.zeros((n, n))
    p_values = np.full((n, n), np.nan)
    tests = []

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            result = granger_causality(
                returns_df.iloc[:, i].values,
                returns_df.iloc[:, j].values,
                max_lag=max_lag,
            )
            r = result["a_to_b"]
            p_values[i, j] = r["p_value"]
            tests.append((i, j, r["p_value"], r["optimal_lag"]))

    keep = _significant([t[2] for t in tests], significance, correction)
    edges = []
    for (i, j, p_value, lag), kept in zip(tests, keep):
        if kept:
            adj[i, j] = 1.0
            edges.append((cols[i], cols[j], p_value, lag))

    return {
        "edges": edges,
        "adjacency_matrix": adj,
        "nodes": cols,
        "p_values": p_values,
        "correction": correction,
        "n_tests": len(tests),
    }
