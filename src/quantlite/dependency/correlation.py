"""Dynamic and stress correlation analysis.

Provides rolling, exponentially-weighted, stress-conditional, and
rank-based correlation measures for robustly capturing time-varying
dependence in financial returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..core.types import ResultDict

__all__ = [
    "rolling_correlation",
    "exponential_weighted_correlation",
    "stress_correlation",
    "correlation_breakdown_test",
    "rank_correlation",
]


def rolling_correlation(
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    window: int = 60,
) -> pd.Series:
    """Compute rolling Pearson correlation between two return series.

    Args:
        x: First return series.
        y: Second return series.
        window: Rolling window size in periods.

    Returns:
        A pandas Series of rolling correlations (NaN for initial periods).
        The index is positional (a ``RangeIndex``), even for a dated input.
    """
    sx = pd.Series(np.asarray(x, dtype=float))
    sy = pd.Series(np.asarray(y, dtype=float))
    return sx.rolling(window).corr(sy)


def exponential_weighted_correlation(
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    halflife: int = 30,
) -> pd.Series:
    """Compute exponentially-weighted moving average correlation.

    Recent observations receive exponentially more weight, making
    this estimator more responsive to regime changes than simple
    rolling correlation.

    Args:
        x: First return series.
        y: Second return series.
        halflife: Decay halflife in periods.

    Returns:
        A pandas Series of EWMA correlations.
    """
    sx = pd.Series(np.asarray(x, dtype=float))
    sy = pd.Series(np.asarray(y, dtype=float))

    ewm_cov = sx.ewm(halflife=halflife).cov(sy)
    ewm_var_x = sx.ewm(halflife=halflife).var()
    ewm_var_y = sy.ewm(halflife=halflife).var()

    denom = (ewm_var_x * ewm_var_y).pow(0.5)
    denom = denom.replace(0, np.nan)
    return ewm_cov / denom


def stress_correlation(
    returns_df: pd.DataFrame,
    threshold_percentile: float = 10.0,
) -> pd.DataFrame:
    """Compute correlation matrix conditional on stress periods.

    A period is classified as "stress" if any asset's return falls
    below its threshold percentile. This describes how assets moved
    together in those periods; it is not a test. Choosing periods by
    their returns changes measured correlation by itself, so compare it
    with calm periods through :func:`correlation_breakdown_test`, which
    accounts for that.

    This is one of three quantities called stress correlation in
    QuantLite. Here a period is stress when any asset is in its own tail.
    ``DCCFit.stress_correlation`` (in ``quantlite.volatility.dcc``) uses the
    worst 5% of days for the equal-weight portfolio, and
    :func:`correlation_breakdown_test` splits on the worst 25% of the
    portfolio.

    Args:
        returns_df: DataFrame with assets as columns.
        threshold_percentile: Percentile below which an observation
            is considered stressed (applied per asset).

    Returns:
        Correlation matrix of returns during stress periods.

    Raises:
        ValueError: If fewer than 10 stress observations are found.
    """
    thresholds = returns_df.quantile(threshold_percentile / 100)
    stress_mask = (returns_df <= thresholds).any(axis=1)
    stress_returns = returns_df.loc[stress_mask]

    if len(stress_returns) < 10:
        raise ValueError(
            f"Only {len(stress_returns)} stress observations found; "
            "consider raising the threshold percentile."
        )

    return stress_returns.corr()


class CorrelationBreakdownResult(ResultDict):
    """The result of :func:`correlation_breakdown_test`, which explains itself."""

    def summary(self) -> str:
        q = self["threshold_percentile"]
        gap = self["stress_corr"] - self["calm_corr"]
        text = (
            f"On the worst {q:g}% of days for an equal-weight portfolio, the average correlation "
            f"between assets was {self['stress_corr']:.2f}, against {self['calm_corr']:.2f} on the "
            f"other days, a gap of {gap:+.2f}. Choosing days by portfolio losses changes measured "
            f"correlation by itself: a normal distribution with the same overall correlation, "
            f"filtered the same way, shows a gap of {self['expected_gap']:+.2f}."
        )
        excess, p = self["excess_gap"], self["p_value"]
        floor = 1.0 / (self["n_simulations"] + 1)
        p_text = f"p < {1.0 / self['n_simulations']:.2g}" if p <= floor * (1 + 1e-9) else f"p = {p:.3g}"
        if p < 0.05 and excess > 0:
            text += (
                f" The observed gap is {excess:.2f} wider ({p_text}): these assets move together "
                "in bad days more than a normal model with their correlation implies."
            )
        elif p < 0.05:
            text += (
                f" The observed gap is {-excess:.2f} narrower ({p_text}): in bad days these "
                "assets move together less than a normal model implies."
            )
        else:
            text += (
                f" The observed gap is within what that model produces (p = {p:.2f}): no evidence "
                "that correlation rises in bad days beyond it."
            )
        return text


def _stress_gap(x: np.ndarray, quantile: float) -> tuple[float, float]:
    port = x.mean(axis=1)
    stress = port <= np.quantile(port, quantile)
    upper = np.triu_indices(x.shape[1], k=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cs = float(np.corrcoef(x[stress].T)[upper].mean())
        cc = float(np.corrcoef(x[~stress].T)[upper].mean())
    return cs, cc


def correlation_breakdown_test(
    returns_df: pd.DataFrame,
    threshold_percentile: float = 25.0,
    *,
    n_simulations: int = 1000,
    seed: int | None = 0,
) -> CorrelationBreakdownResult:
    """Test whether assets move together in bad days more than a normal model implies.

    Days are split by an equal-weight portfolio: the worst
    ``threshold_percentile`` percent are stress, the rest calm, and the
    average pairwise correlation is measured in each. The raw gap is not
    the answer, because choosing days by portfolio losses changes measured
    correlation by itself (Boyer, Gibson and Loretan, 1999; Forbes and
    Rigobon, 2002): with correlation held constant, the stress days show
    markedly lower correlation than the calm ones. So the gap is compared
    with the gap the same selection produces in simulated data drawn from
    a normal distribution with the sample's own means and covariances.

    This is one of three quantities called stress correlation in
    QuantLite. Here stress days are the worst 25% of the equal-weight
    portfolio by default. :func:`stress_correlation` uses periods when any
    asset is in its own tail, and ``DCCFit.stress_correlation`` uses the
    worst 5% of days for the portfolio.

    A significant positive excess says the assets move together in bad
    days more than a normal model with their overall correlation
    implies: rising correlation, tail dependence, or both. Fat-tailed
    distributions show some of this even when their correlation matrix is
    constant, which is the point: a normal covariance matrix understates
    how these assets fall together.

    Args:
        returns_df: DataFrame with at least two assets as columns. Rows
            with any NaN are dropped.
        threshold_percentile: Percentile of the equal-weight portfolio's
            return below which a day counts as stress.
        n_simulations: Simulated samples for the reference distribution.
        seed: Seed for those simulations; the default makes the result
            reproducible.

    Returns:
        A dict, which also explains itself, with ``"stress_corr"`` and
        ``"calm_corr"`` (average pairwise correlations), ``"expected_gap"``
        (the stress-minus-calm gap under the normal model),
        ``"excess_gap"`` (observed gap minus expected), ``"test_statistic"``
        (excess over its simulated standard deviation), ``"p_value"``
        (two-sided, from the simulations), ``"threshold_percentile"`` and
        ``"n_simulations"``.

    Raises:
        ValueError: With fewer than two assets, fewer than 10 stress or
            calm days, or a threshold outside (0, 100).

    Notes:
        Before QuantLite 1.12 the test compared the raw gap with a Fisher
        z-test, ignoring the selection effect. Under constant correlation
        it rejected at the 5% level between 82% and 100% of the time, and
        reported correlation falling in stress when nothing had changed.
    """
    if not 0.0 < threshold_percentile < 100.0:
        raise ValueError(f"threshold_percentile must lie in (0, 100), got {threshold_percentile!r}.")
    frame = pd.DataFrame(returns_df).dropna()
    if frame.shape[1] < 2:
        raise ValueError("correlation needs at least two assets.")
    x = frame.to_numpy(dtype=float)
    q = threshold_percentile / 100.0
    port = x.mean(axis=1)
    n_stress = int(np.sum(port <= np.quantile(port, q)))
    if n_stress < 10 or len(x) - n_stress < 10:
        raise ValueError("Insufficient observations in stress or calm regime")

    stress_corr, calm_corr = _stress_gap(x, q)
    observed = stress_corr - calm_corr

    rng = np.random.default_rng(seed)
    mean = x.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(x.T))
    root = vectors * np.sqrt(np.clip(values, 0.0, None))
    gaps = np.empty(n_simulations)
    for i in range(n_simulations):
        z = mean + rng.standard_normal(x.shape) @ root.T
        a, b = _stress_gap(z, q)
        gaps[i] = a - b
    gaps = gaps[np.isfinite(gaps)]
    expected = float(gaps.mean())
    spread = float(gaps.std(ddof=1)) if gaps.size > 1 else float("nan")
    excess = observed - expected
    stat = excess / spread if spread > 0 else float("nan")
    p_value = float((1 + np.sum(np.abs(gaps - expected) >= abs(excess))) / (gaps.size + 1))

    return CorrelationBreakdownResult(
        test_statistic=float(stat),
        p_value=p_value,
        calm_corr=calm_corr,
        stress_corr=stress_corr,
        expected_gap=expected,
        excess_gap=float(excess),
        threshold_percentile=float(threshold_percentile),
        n_simulations=int(gaps.size),
    )


def rank_correlation(
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    method: str = "spearman",
) -> tuple[float, float]:
    """Compute rank-based correlation (more robust than Pearson for fat tails).

    Args:
        x: First series.
        y: Second series.
        method: ``"spearman"`` or ``"kendall"``.

    Returns:
        Tuple of (correlation, p-value).

    Raises:
        ValueError: On unknown method.
    """
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)

    if method == "spearman":
        corr, p = stats.spearmanr(ax, ay)
    elif method == "kendall":
        corr, p = stats.kendalltau(ax, ay)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'spearman' or 'kendall'.")

    return float(corr), float(p)
