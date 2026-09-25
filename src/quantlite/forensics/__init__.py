"""Strategy forensics: tools for detecting spurious backtesting results.

Implements Lopez de Prado's framework for honest backtesting, including
the Deflated Sharpe Ratio, Probabilistic Sharpe Ratio, haircut adjustments,
minimum track record length, and signal decay analysis.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import optimize
from scipy import stats as sp_stats

from ..core.types import ResultDict

__all__ = [
    "expected_max_sharpe",
    "deflated_sharpe_ratio",
    "probabilistic_sharpe_ratio",
    "haircut_sharpe_ratio",
    "min_track_record_length",
    "signal_decay",
]


def _to_per_period(sharpe: float, periods_per_year: float | None) -> float:
    """Convert an annualised Sharpe ratio to per period, if a frequency is given."""
    if periods_per_year is None:
        return sharpe
    if not (math.isfinite(periods_per_year) and periods_per_year >= 1):
        raise ValueError(f"periods_per_year must be at least 1, got {periods_per_year!r}")
    return sharpe / math.sqrt(periods_per_year)


def _warn_if_annualised(sharpe: float, n_obs: int, periods_per_year: float | None) -> None:
    # A per-period Sharpe above 1 over 100+ observations is about 16
    # annualised on daily data: almost always an annualised figure passed
    # where a per-period one was expected.
    if periods_per_year is None and abs(sharpe) > 1.0 and n_obs >= 100:
        warnings.warn(
            f"A per-period Sharpe ratio of {sharpe:g} over {n_obs} observations is "
            "extraordinary. If it is annualised, pass periods_per_year (252 for daily, "
            "52 weekly, 12 monthly) and it will be converted.",
            UserWarning,
            stacklevel=3,
        )


def _sharpe_ratio_std(n_obs: int, skewness: float = 0.0, kurtosis: float = 3.0,
                      sharpe: float = 0.0) -> float:
    """Standard deviation of the per-period Sharpe ratio estimator.

    Mertens (2002), as used by Bailey and Lopez de Prado (2012, 2014):

        sd(SR) = sqrt((1 - skew * SR + (kurtosis - 1) / 4 * SR^2) / (n - 1))

    The ``(kurtosis - 1) / 4`` term already contains the ``SR^2 / 2`` that
    applies even to normal returns (kurtosis 3). Non-negative for any real
    distribution, because kurtosis is at least ``1 + skew^2``.

    Parameters
    ----------
    n_obs : int
        Number of observations; at least 2.
    skewness : float
        Skewness of returns.
    kurtosis : float
        Kurtosis of returns (not excess kurtosis; normal = 3).
    sharpe : float
        Per-period Sharpe ratio.

    Returns
    -------
    float
        Standard deviation of the Sharpe ratio estimator.
    """
    if n_obs < 2:
        raise ValueError(f"n_obs must be at least 2, got {n_obs}.")
    term = 1.0 - skewness * sharpe + ((kurtosis - 1.0) / 4.0) * sharpe**2
    return math.sqrt(max(term, 0.0) / (n_obs - 1))


def probabilistic_sharpe_ratio(
    observed_sharpe: float,
    benchmark_sharpe: float,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    *,
    periods_per_year: float | None = None,
) -> float:
    """Probabilistic Sharpe Ratio (PSR).

    Computes the probability that the true Sharpe ratio exceeds a given
    benchmark, accounting for the estimation error of the Sharpe ratio
    and non-normality of returns.

    Parameters
    ----------
    observed_sharpe : float
        Observed (in-sample) Sharpe ratio.
    benchmark_sharpe : float
        Benchmark Sharpe ratio to test against.
    n_obs : int
        Number of return observations.
    skewness : float
        Skewness of returns (default 0).
    kurtosis : float
        Kurtosis of returns (default 3, i.e. normal).

    Returns
    -------
    float
        Probability in [0, 1] that the true Sharpe exceeds the benchmark.

    Sharpe ratios are per period unless ``periods_per_year`` is given, in
    which case both are taken as annualised and converted.
    """
    observed_sharpe = _to_per_period(observed_sharpe, periods_per_year)
    benchmark_sharpe = _to_per_period(benchmark_sharpe, periods_per_year)
    _warn_if_annualised(observed_sharpe, n_obs, periods_per_year)
    se = _sharpe_ratio_std(n_obs, skewness, kurtosis, observed_sharpe)
    if se <= 0:
        return 1.0 if observed_sharpe > benchmark_sharpe else 0.0
    z = (observed_sharpe - benchmark_sharpe) / se
    return float(sp_stats.norm.cdf(z))


def expected_max_sharpe(
    n_trials: int,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    sharpe_variance: float | None = None,
    *,
    periods_per_year: float | None = None,
) -> float:
    """Expected best Sharpe among ``n_trials`` strategies with no true edge.

    The luck benchmark behind the deflated Sharpe ratio (Bailey and Lopez
    de Prado, 2014): how high the best of ``n_trials`` zero-Sharpe
    strategies would be expected to reach by chance alone, in per-period
    units,

        sqrt(V) * ((1 - g) * Z^-1(1 - 1/N) + g * Z^-1(1 - 1/(N e)))

    where ``g`` is the Euler-Mascheroni constant and ``V`` the variance of
    the Sharpe estimates across trials. Pass ``sharpe_variance`` when the
    trials' own Sharpe ratios are known, as the paper does; otherwise the
    variance under the null of independent no-skill trials, ``1/(n - 1)``,
    is used. One trial has nothing to be the best of, so the expectation
    is zero.

    Parameters
    ----------
    n_trials : int
        Number of independent strategy trials.
    n_obs : int
        Number of return observations per trial.
    skewness, kurtosis : float
        Moments of returns. Under the null the Sharpe ratio is zero, so
        they do not enter; accepted for a uniform signature.
    sharpe_variance : float, optional
        Variance of the per-period Sharpe ratios across the trials.
    periods_per_year : float, optional
        When given, ``sharpe_variance`` is taken as the variance of
        annualised Sharpe ratios and the result is annualised too.

    Returns
    -------
    float
        Expected maximum Sharpe under the null: per period, or annualised
        when ``periods_per_year`` is given.
    """
    if n_trials <= 0:
        raise ValueError("n_trials must be positive.")
    if n_obs <= 1:
        raise ValueError("n_obs must be greater than 1.")
    if sharpe_variance is not None and not (math.isfinite(sharpe_variance) and sharpe_variance >= 0):
        raise ValueError(f"sharpe_variance must be a non-negative number, got {sharpe_variance!r}")
    if periods_per_year is not None:
        _to_per_period(1.0, periods_per_year)  # validates the frequency
        if sharpe_variance is not None:
            sharpe_variance = sharpe_variance / periods_per_year
    if n_trials == 1:
        return 0.0
    euler_mascheroni = 0.5772156649015329
    e_max_z = (
        (1.0 - euler_mascheroni) * sp_stats.norm.ppf(1.0 - 1.0 / n_trials)
        + euler_mascheroni * sp_stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    )
    sd = math.sqrt(sharpe_variance) if sharpe_variance is not None else math.sqrt(1.0 / (n_obs - 1))
    per_period = float(e_max_z * sd)
    return per_period * math.sqrt(periods_per_year) if periods_per_year is not None else per_period


def deflated_sharpe_ratio(
    observed_sharpe: float,
    n_trials: int,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    sharpe_variance: float | None = None,
    *,
    periods_per_year: float | None = None,
) -> float:
    """Deflated Sharpe Ratio (DSR).

    Adjusts the observed Sharpe ratio for the number of strategies tried
    (multiple testing bias). Returns the probability that the best strategy's
    Sharpe is genuine after accounting for how many strategies were tested.

    Uses the expected maximum Sharpe ratio under the null hypothesis
    (all strategies have zero true Sharpe) as the benchmark for PSR.

    Parameters
    ----------
    observed_sharpe : float
        Best observed Sharpe ratio among all trials.
    n_trials : int
        Number of independent strategy trials conducted.
    n_obs : int
        Number of return observations per trial.
    skewness : float
        Skewness of returns (default 0).
    kurtosis : float
        Kurtosis of returns (default 3, i.e. normal).
    sharpe_variance : float, optional
        Variance of the per-period Sharpe ratios across the trials. When
        given, the luck benchmark uses it, exactly as in Bailey and Lopez
        de Prado (2014); otherwise it uses the no-skill null.
    periods_per_year : float, optional
        When given, ``observed_sharpe`` and ``sharpe_variance`` are taken
        as annualised and converted. The paper's own example is
        ``deflated_sharpe_ratio(2.5, 100, 1250, -3, 10, sharpe_variance=0.5,
        periods_per_year=250)``, which gives 0.9004.

    Returns
    -------
    float
        Probability in [0, 1] that the observed Sharpe is genuine.
    """
    if n_trials <= 0:
        raise ValueError("n_trials must be positive.")
    if n_obs <= 1:
        raise ValueError("n_obs must be greater than 1.")

    observed_sharpe = _to_per_period(observed_sharpe, periods_per_year)
    if periods_per_year is not None and sharpe_variance is not None:
        sharpe_variance = sharpe_variance / periods_per_year
    _warn_if_annualised(observed_sharpe, n_obs, periods_per_year)
    benchmark_sharpe = expected_max_sharpe(n_trials, n_obs, skewness, kurtosis, sharpe_variance)
    se = _sharpe_ratio_std(n_obs, skewness, kurtosis, observed_sharpe)
    if se <= 0:
        return 1.0 if observed_sharpe > benchmark_sharpe else 0.0
    return float(sp_stats.norm.cdf((observed_sharpe - benchmark_sharpe) / se))


def _two_sided_p(sharpe: float, n_obs: int, skewness: float, kurtosis: float) -> float:
    se = _sharpe_ratio_std(n_obs, skewness, kurtosis, sharpe)
    if se <= 0:
        return 0.0 if sharpe != 0 else 1.0
    return float(2.0 * sp_stats.norm.sf(abs(sharpe) / se))


def _sharpe_for_p(p_value: float, n_obs: int, skewness: float, kurtosis: float, upper: float) -> float:
    """The non-negative Sharpe ratio whose two-sided p-value is ``p_value``."""
    if p_value >= 1.0:
        return 0.0
    target = float(sp_stats.norm.isf(p_value / 2.0))

    def gap(h: float) -> float:
        return h / _sharpe_ratio_std(n_obs, skewness, kurtosis, h) - target

    if gap(upper) <= 0:
        return upper
    return float(optimize.brentq(gap, 0.0, upper, xtol=1e-14, rtol=1e-12))


def _adjusted_p(p_values: np.ndarray, index: int, method: str) -> float:
    """Multiple-testing adjusted p-value of test ``index`` among ``p_values``."""
    m = len(p_values)
    order = np.argsort(p_values, kind="stable")
    ranked = p_values[order]
    rank = int(np.flatnonzero(order == index)[0])  # 0-based position
    if method == "bonferroni":
        return float(min(1.0, m * p_values[index]))
    if method == "holm":
        steps = np.minimum(1.0, (m - np.arange(m)) * ranked)
        return float(np.maximum.accumulate(steps)[rank])
    c_m = float(np.sum(1.0 / np.arange(1, m + 1)))
    steps = np.minimum(1.0, m * c_m * ranked / np.arange(1, m + 1))
    return float(np.minimum.accumulate(steps[::-1])[::-1][rank])


def haircut_sharpe_ratio(
    observed_sharpe: float,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    method: str = "holm",
    *,
    n_trials: int | None = None,
    trial_sharpes: Any = None,
    periods_per_year: float | None = None,
) -> float:
    """Haircut Sharpe ratio: the Sharpe left after accounting for the search.

    The method of Harvey and Liu (2015). The Sharpe ratio becomes a
    t-statistic and a two-sided p-value; the p-value is adjusted for the
    number of strategies tried, by Bonferroni, Holm (1979) or
    Benjamini, Hochberg and Yekutieli (2001); and the adjusted p-value is
    turned back into the Sharpe ratio that would have earned it. The
    haircut is the difference.

    The standard error is the one the rest of this module uses (Mertens,
    2002), so skewness and fat tails widen it, and the haircut agrees with
    the probabilistic and deflated Sharpe ratios. Harvey and Liu use
    ``SR * sqrt(T)`` for the t-statistic, which omits the ``SR^2 / 2`` term;
    the two differ noticeably only for large per-period Sharpe ratios.

    Give the search one of two ways:

    - ``trial_sharpes``: every strategy's Sharpe ratio, this one included.
      All three methods are then exact.
    - ``n_trials``: only the count. This strategy is then taken to be the
      best of trials that were otherwise noise. Holm then equals Bonferroni
      exactly, and BHY is its conservative bound, ``M c(M) p``.

    Parameters
    ----------
    observed_sharpe : float
        The Sharpe ratio to haircut; per period unless ``periods_per_year``
        is given.
    n_obs : int
        Number of return observations.
    skewness, kurtosis : float
        Of the returns (kurtosis not excess; normal is 3).
    method : str
        ``"bonferroni"``, ``"holm"`` or ``"bhy"``.
    n_trials : int, optional
        How many strategies were tried, this one included.
    trial_sharpes : array-like, optional
        The Sharpe ratios of all strategies tried, in the same units as
        ``observed_sharpe``. If this one is not among them it is added,
        with a warning.
    periods_per_year : float, optional
        If given, Sharpe ratios in and out are annualised.

    Returns
    -------
    float
        The haircut Sharpe ratio, in the units of ``observed_sharpe``, with
        its sign; zero when the adjusted p-value reaches one.

    Raises
    ------
    ValueError
        On an unknown method, fewer than 2 observations, a trial count
        below one, a count that disagrees with ``trial_sharpes``, or
        non-finite trial Sharpe ratios.

    Notes
    -----
    Called without ``n_trials`` or ``trial_sharpes``, the function returns
    what earlier versions returned, fixed multiples of the Sharpe ratio
    (0.50, 0.65, 0.80) that ignore how many strategies were tried, and
    warns. That behaviour will be removed.
    """
    valid = {"bonferroni", "holm", "bhy"}
    if method not in valid:
        raise ValueError(f"method must be one of {sorted(valid)}, got '{method}'.")

    if n_trials is None and trial_sharpes is None:
        warnings.warn(
            "haircut_sharpe_ratio without n_trials or trial_sharpes applies fixed factors "
            "(0.50, 0.65, 0.80) that are not Harvey and Liu's method and ignore how many "
            "strategies were tried. Pass n_trials, or trial_sharpes for exact Holm and BHY; "
            "the fixed factors will be removed.",
            FutureWarning,
            stacklevel=2,
        )
        haircut_map = {"bonferroni": 0.50, "holm": 0.65, "bhy": 0.80}
        excess_kurt = kurtosis - 3.0
        normality_penalty = 1.0 + abs(skewness) * 0.1 + max(excess_kurt, 0.0) * 0.02
        return observed_sharpe * haircut_map[method] / normality_penalty

    if n_obs < 2:
        raise ValueError(f"need at least 2 observations, got {n_obs}.")
    sr = _to_per_period(observed_sharpe, periods_per_year)
    _warn_if_annualised(sr, n_obs, periods_per_year)

    if trial_sharpes is not None:
        trials = np.asarray(trial_sharpes, dtype=float).ravel()
        if trials.size == 0 or not np.isfinite(trials).all():
            raise ValueError("trial_sharpes must be a non-empty set of finite Sharpe ratios.")
        if periods_per_year is not None:
            trials = trials / math.sqrt(periods_per_year)
        matches = np.flatnonzero(np.isclose(trials, sr, rtol=1e-9, atol=1e-12))
        if matches.size:
            index = int(matches[0])
        else:
            warnings.warn(
                f"observed_sharpe is not among trial_sharpes; it was added, making {trials.size + 1} trials.",
                UserWarning,
                stacklevel=2,
            )
            trials = np.append(trials, sr)
            index = trials.size - 1
        if n_trials is not None and int(n_trials) != trials.size:
            raise ValueError(f"n_trials is {n_trials} but trial_sharpes has {trials.size} strategies.")
        p_values = np.array([_two_sided_p(s, n_obs, skewness, kurtosis) for s in trials])
        p_adj = _adjusted_p(p_values, index, method)
    else:
        m = int(n_trials)  # type: ignore[arg-type]
        if m < 1 or m != n_trials:
            raise ValueError(f"n_trials must be a positive whole number, got {n_trials!r}.")
        p = _two_sided_p(sr, n_obs, skewness, kurtosis)
        c_m = float(np.sum(1.0 / np.arange(1, m + 1))) if method == "bhy" else 1.0
        p_adj = min(1.0, m * c_m * p)

    haircut = math.copysign(_sharpe_for_p(p_adj, n_obs, skewness, kurtosis, abs(sr)), sr)
    return haircut * math.sqrt(periods_per_year) if periods_per_year is not None else haircut


def min_track_record_length(
    observed_sharpe: float,
    benchmark_sharpe: float = 0.0,
    confidence: float = 0.95,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    *,
    periods_per_year: float | None = None,
) -> float:
    """Minimum Track Record Length (MinTRL).

    The number of observations needed before the observed Sharpe ratio
    beats the benchmark at the given confidence, from Bailey and Lopez de
    Prado (2012), eq. 13. Lower-frequency data needs more years for the
    same annualised Sharpe: for an annualised Sharpe of 2 against 1 at 95%,
    2.73 years of daily data, 2.83 of weekly, 3.24 of monthly.

    Sharpe ratios are per period unless ``periods_per_year`` is given, in
    which case they are annualised and converted. The result is always a
    number of observations; divide by the periods per year for years.

    Parameters
    ----------
    observed_sharpe : float
        Observed Sharpe ratio.
    benchmark_sharpe : float
        Benchmark Sharpe ratio (default 0).
    confidence : float
        Confidence level (default 0.95).
    skewness : float
        Skewness of returns (default 0).
    kurtosis : float
        Kurtosis of returns (default 3, i.e. normal).

    Returns
    -------
    float
        Minimum number of observations (not necessarily integer).

    Raises
    ------
    ValueError
        If observed_sharpe equals benchmark_sharpe (division by zero).
    """
    observed_sharpe = _to_per_period(observed_sharpe, periods_per_year)
    benchmark_sharpe = _to_per_period(benchmark_sharpe, periods_per_year)
    diff = observed_sharpe - benchmark_sharpe
    if abs(diff) < 1e-15:
        raise ValueError(
            "observed_sharpe must differ from benchmark_sharpe."
        )

    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must lie strictly between 0 and 1, got {confidence!r}")
    z_c = sp_stats.norm.ppf(confidence)
    # Bailey and Lopez de Prado (2012), eq. 13:
    # MinTRL = 1 + (1 - skew*SR + (kurt - 1)/4 * SR^2) * (Z / (SR - SR*))^2
    term = 1.0 - skewness * observed_sharpe + ((kurtosis - 1.0) / 4.0) * observed_sharpe**2
    return float(1.0 + max(term, 0.0) * (z_c / diff) ** 2)


class SignalDecayResult(ResultDict):
    """The result of :func:`signal_decay`, which explains itself."""

    def summary(self) -> str:
        curve = list(self["decay_curve"])
        if not curve:
            return "Too few observations to measure the signal at any lag."
        lag0, c0 = curve[0]
        n = int(self.get("n_obs", 0))
        se = 1.0 / math.sqrt(max(n - lag0, 2))
        text = (
            f"At lag {lag0}, the signal's correlation with forward returns is {c0:+.3f} "
            f"(R-squared {c0 * c0:.2%}), about {abs(c0) / se:.1f} standard errors from zero."
        )
        if c0 <= 0 or abs(c0) < 2 * se:
            return text + " That is too weak to call predictive, so there is no edge to decay."
        last_lag, last_c = curve[-1]
        text += f" By lag {last_lag} it is {last_c:+.3f}."
        hl = self["half_life"]
        if hl is None:
            text += " It had not halved by the last lag tested."
        else:
            text += f" It is at most half its lag-{lag0} value by about lag {hl:g}."
        return text


def signal_decay(
    returns: np.ndarray | Sequence[float],
    signal: np.ndarray | Sequence[float],
    lags: Sequence[int] | None = None,
) -> SignalDecayResult:
    """Analyse how alpha decays over time.

    Computes the correlation between a trading signal and forward returns
    at increasing lags to measure how quickly the signal's predictive
    power decays.

    Parameters
    ----------
    returns : array-like
        Array of asset returns.
    signal : array-like
        Array of signal values, same length as returns.
    lags : sequence of int, optional
        Lag values to test. Defaults to [1, 2, 3, 5, 10, 20].

    Returns
    -------
    SignalDecayResult
        A dict, which also explains itself, with keys:

        - ``half_life``: the first tested lag at which the correlation is
          at most half its value at the first lag, or, if none is, from a
          log-linear fit; None if it cannot be estimated.
        - ``decay_curve``: list of (lag, correlation) tuples.
        - ``r_squared_curve``: list of (lag, r_squared) tuples.
        - ``n_obs``: number of observations.
    """
    returns_arr = np.asarray(returns, dtype=float)
    signal_arr = np.asarray(signal, dtype=float)

    if len(returns_arr) != len(signal_arr):
        raise ValueError("returns and signal must have the same length.")

    if lags is None:
        lags = [1, 2, 3, 5, 10, 20]

    decay_curve: list[tuple] = []
    r_squared_curve: list[tuple] = []
    n = len(returns_arr)

    for lag in lags:
        if lag >= n:
            break
        # Forward returns at this lag.
        fwd = returns_arr[lag:]
        sig = signal_arr[: n - lag]

        if len(fwd) < 3:
            break

        corr = float(np.corrcoef(sig, fwd)[0, 1])
        if np.isnan(corr):
            corr = 0.0
        r_sq = corr ** 2
        decay_curve.append((lag, corr))
        r_squared_curve.append((lag, r_sq))

    # Estimate half-life via exponential decay fit.
    half_life: float | None = None
    if len(decay_curve) >= 2 and decay_curve[0][1] > 0:
        initial_corr = decay_curve[0][1]
        for lag_val, corr_val in decay_curve[1:]:
            if corr_val <= initial_corr / 2.0:
                half_life = float(lag_val)
                break
        if half_life is None and len(decay_curve) >= 2:
            # Fit log-linear decay: corr ~ c0 * exp(-lambda * lag)
            pos_pairs = [(lg, c) for lg, c in decay_curve if c > 0]
            if len(pos_pairs) >= 2:
                log_corrs = np.array([math.log(c) for _, c in pos_pairs])
                lag_vals = np.array([float(lg) for lg, _ in pos_pairs])
                if len(lag_vals) >= 2:
                    slope, _, _, _, _ = sp_stats.linregress(lag_vals, log_corrs)  # noqa: E501
                    if slope < 0:
                        half_life = float(math.log(2) / abs(slope))

    return SignalDecayResult(
        half_life=half_life,
        decay_curve=decay_curve,
        r_squared_curve=r_squared_curve,
        n_obs=n,
    )
