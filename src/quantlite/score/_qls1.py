"""Sharpe-ratio statistics exactly as frozen in methodology QLS-1.0.

Attested scores are verified by recomputing them, so a QLS-1.0 score,
its grade, components and flags must come out the same in every later
library version, and ``verify_artifact`` checks exactly those. These
are the formulas QLS-1.0 was published with, and QLS-1.1 uses them
unchanged. They are knowingly not the corrected forms now in
:mod:`quantlite.forensics`: this standard error omits Mertens' SR^2/2
term and divides by n rather than n - 1, which makes it slightly too
small. Correcting it here would change every score issued under these
versions and fail their verification; that correction belongs in a
later methodology version.
"""

from __future__ import annotations

import math

from scipy import stats as sp_stats

__all__ = ["qls1_deflated_sharpe_ratio", "qls1_min_track_record_length"]


def _qls1_sharpe_std(n_obs: int, skewness: float, kurtosis: float, sharpe: float) -> float:
    variance = (1.0 - skewness * sharpe + ((kurtosis - 3.0) / 4.0) * sharpe**2) / n_obs
    # The frozen expression goes negative for a large per-period Sharpe with
    # thin tails (a monthly record earning its volatility every month).
    # Before 1.13 that raised "math domain error" and the record could not
    # be scored at all, so no issued score depends on it. A standard error
    # of zero lets the caller's own rule apply: certainty either way.
    return math.sqrt(variance) if variance > 0.0 else 0.0


def _qls1_psr(observed: float, benchmark: float, n_obs: int, skewness: float, kurtosis: float) -> float:
    se = _qls1_sharpe_std(n_obs, skewness, kurtosis, observed)
    if se <= 0:
        return 1.0 if observed > benchmark else 0.0
    return float(sp_stats.norm.cdf((observed - benchmark) / se))


def qls1_deflated_sharpe_ratio(
    observed_sharpe: float,
    n_trials: int,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Deflated Sharpe ratio as computed by QLS-1.0."""
    if n_trials <= 0:
        raise ValueError("n_trials must be positive.")
    if n_obs <= 1:
        raise ValueError("n_obs must be greater than 1.")
    if n_trials == 1:
        benchmark = 0.0
    else:
        euler_mascheroni = 0.5772156649015329
        e_max_z = (
            (1.0 - euler_mascheroni) * sp_stats.norm.ppf(1.0 - 1.0 / n_trials)
            + euler_mascheroni * sp_stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        )
        benchmark = float(e_max_z * _qls1_sharpe_std(n_obs, skewness, kurtosis, 0.0))
    return _qls1_psr(observed_sharpe, benchmark, n_obs, skewness, kurtosis)


def qls1_min_track_record_length(
    observed_sharpe: float,
    benchmark_sharpe: float = 0.0,
    confidence: float = 0.95,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Minimum track record length as computed by QLS-1.0."""
    diff = observed_sharpe - benchmark_sharpe
    if abs(diff) < 1e-15:
        raise ValueError("observed_sharpe must differ from benchmark_sharpe.")
    z_c = sp_stats.norm.ppf(confidence)
    numerator = (
        1.0 - skewness * observed_sharpe + ((kurtosis - 3.0) / 4.0) * observed_sharpe**2
    )
    return float(max(numerator * (z_c / diff) ** 2, 1.0))
