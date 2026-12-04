"""Head-to-head comparison framework.

Compares QuantLite's fat-tail-aware methods against naive Gaussian
baselines (standard MVO, inverse volatility, risk parity) on identical
simulated datasets. Every method is estimated on the same training window
and scored on the same later window. For the single-series datasets the
whole experiment is repeated over many independent simulations and breaches
are counted at 95%, 99% and 99.9%, where the methods differ.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..metrics import max_drawdown, sharpe_ratio
from ..portfolio.optimisation import risk_parity_weights
from ..risk.metrics import cvar, value_at_risk

# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def _student_t_returns(n: int, seed: int, df: int, daily_sd: float, drift: float) -> np.ndarray:
    """Student-t returns scaled to a stated daily standard deviation, plus a drift.

    Args:
        n: Number of observations.
        seed: Random seed.
        df: Degrees of freedom (above 2).
        daily_sd: Daily standard deviation of the series.
        drift: Mean daily return.

    Returns:
        Array of daily returns.
    """
    rng = np.random.RandomState(seed)
    return np.asarray(rng.standard_t(df=df, size=n) / np.sqrt(df / (df - 2)) * daily_sd + drift)


def _simulate_sp500(n: int = 2520, seed: int = 42) -> np.ndarray:
    """Simulate S&P 500-like daily returns: stationary and fat-tailed.

    Student-t with 5 degrees of freedom scaled to a daily standard deviation
    of 1% (about 16% a year), plus a drift of 0.03% a day.

    Args:
        n: Number of observations.
        seed: Random seed.

    Returns:
        Array of daily returns.

    Notes:
        Before QuantLite 1.13 the first 60% of the series was a stressed
        regime and the last 40% a calm one at 0.9% a day. With every method
        trained on the first 60% and scored on the last 40%, each showed
        about 1% breaches at the 5% level (0.9% Gaussian, 1.3% historical,
        1.1% EVT at seed 42), so the comparison could not tell them apart.
    """
    return _student_t_returns(n, seed, df=5, daily_sd=0.010, drift=0.0003)


def _simulate_multi_asset(n: int = 2520, seed: int = 43) -> pd.DataFrame:
    """Simulate a multi-asset portfolio (equity, bond, gold, crypto).

    Args:
        n: Number of observations.
        seed: Random seed.

    Returns:
        DataFrame with columns for each asset class.
    """
    rng = np.random.RandomState(seed)
    # Correlation structure
    corr = np.array([
        [1.0, -0.2, 0.05, 0.3],
        [-0.2, 1.0, 0.1, -0.1],
        [0.05, 0.1, 1.0, 0.05],
        [0.3, -0.1, 0.05, 1.0],
    ])
    vols = np.array([0.01, 0.003, 0.008, 0.03])
    mus = np.array([0.0003, 0.0001, 0.0002, 0.0005])
    cov = np.outer(vols, vols) * corr
    L = np.linalg.cholesky(cov)

    # Mixture: mostly normal with occasional stress events
    stress_prob = 0.08
    is_stress = rng.random(n) < stress_prob
    normal_z = rng.normal(size=(n, 4))
    stress_z = rng.standard_t(df=3, size=(n, 4)) * 2.5
    z = np.where(is_stress[:, None], stress_z, normal_z)
    returns = z @ L.T + mus
    return pd.DataFrame(returns, columns=["equity", "bond", "gold", "crypto"])


def _simulate_emerging_market(n: int = 2520, seed: int = 44) -> np.ndarray:
    """Simulate emerging market returns with heavier tails.

    Student-t with 3 degrees of freedom scaled to a daily standard deviation
    of 1.5% plus a drift of 0.03% a day.

    Args:
        n: Number of observations.
        seed: Random seed.

    Returns:
        Array of daily returns.

    Notes:
        Before QuantLite 1.13 this was a stressed regime followed by a calm
        one, like the S&P 500 series, and every method showed 0.5% breaches
        at the 5% level at seed 42. It is now stationary.
    """
    return _student_t_returns(n, seed, df=3, daily_sd=0.015, drift=0.0003)


# ---------------------------------------------------------------------------
# Baseline methods (naive Gaussian approaches)
# ---------------------------------------------------------------------------

def _gaussian_var(
    returns: np.ndarray,
    alpha: float = 0.05,
    lookback: int | None = None,
) -> float:
    """Parametric Gaussian VaR: the sample mean plus the sample standard deviation times z.

    Args:
        returns: Return series.
        alpha: Significance level.
        lookback: Number of most recent observations to use. ``None`` (the
            default) uses the whole series.

    Returns:
        VaR estimate (negative float = loss).

    Notes:
        Before QuantLite 1.13 the default was ``lookback=250``. Pass
        ``lookback=250`` for the old behaviour.
    """
    recent = returns if lookback is None else returns[-lookback:]
    mu = np.mean(recent)
    sigma = np.std(recent, ddof=1)
    return float(mu + sigma * stats.norm.ppf(alpha))


def _gaussian_cvar(
    returns: np.ndarray,
    alpha: float = 0.05,
    lookback: int | None = None,
) -> float:
    """Parametric Gaussian CVaR (Expected Shortfall).

    Args:
        returns: Return series.
        alpha: Significance level.
        lookback: Number of most recent observations to use. ``None`` (the
            default) uses the whole series.

    Returns:
        CVaR estimate (negative float).

    Notes:
        Before QuantLite 1.13 the default was ``lookback=250``.
    """
    recent = returns if lookback is None else returns[-lookback:]
    mu = np.mean(recent)
    sigma = np.std(recent, ddof=1)
    return float(mu - sigma * stats.norm.pdf(stats.norm.ppf(alpha)) / alpha)


def _mvo_weights(returns: pd.DataFrame) -> np.ndarray:
    """Mean-variance optimisation (Markowitz, labelled as PyPortfolioOpt-style).

    Args:
        returns: Multi-asset returns DataFrame.

    Returns:
        Optimal weight array.
    """
    mu = returns.mean().to_numpy(dtype=float)
    cov = returns.cov().to_numpy(dtype=float)
    n = len(mu)

    # Minimise variance for target return (max Sharpe via closed-form)
    ones = np.ones(n)
    cov_inv = np.linalg.inv(cov + 1e-8 * np.eye(n))
    w = cov_inv @ mu
    w = w / np.sum(np.abs(w))
    # Ensure non-negative (long only)
    w = np.maximum(w, 0)
    s = w.sum()
    w = w / s if s > 0 else ones / n
    return w


def _hrp_weights(returns: pd.DataFrame) -> np.ndarray:
    """Inverse-volatility weights (no clustering, so not Hierarchical Risk Parity).

    Args:
        returns: Multi-asset returns DataFrame.

    Returns:
        Weight array.
    """
    vols = returns.std().to_numpy(dtype=float)
    inv_vol = 1.0 / (vols + 1e-10)
    return inv_vol / inv_vol.sum()


def _risk_parity_weights(returns: pd.DataFrame) -> np.ndarray:
    """Equal-risk-contribution weights from ``portfolio.optimisation.risk_parity_weights``.

    Args:
        returns: Multi-asset returns DataFrame.

    Returns:
        Long-only weight array summing to one, in column order.
    """
    pw = risk_parity_weights(returns)
    return np.array([pw.weights[c] for c in returns.columns], dtype=float)


# ---------------------------------------------------------------------------
# QuantLite methods (using the library's own functions)
# ---------------------------------------------------------------------------

def _quantlite_var(returns: np.ndarray, alpha: float = 0.05) -> float:
    """QuantLite EVT VaR using Generalised Pareto Distribution.

    Fits a GPD to tail exceedances via Peaks Over Threshold,
    producing wider (more conservative) VaR for fat-tailed data.

    Args:
        returns: Return series.
        alpha: Significance level.

    Returns:
        VaR estimate.
    """
    return value_at_risk(returns, alpha=alpha, method="evt")


def _quantlite_cvar(returns: np.ndarray, alpha: float = 0.05) -> float:
    """QuantLite CVaR using historical method (tail-aware).

    Args:
        returns: Return series.
        alpha: Significance level.

    Returns:
        CVaR estimate.
    """
    return cvar(returns, alpha=alpha)


def _quantlite_tail_parity_weights(returns: pd.DataFrame) -> np.ndarray:
    """Inverse-CVaR weights: each asset is weighted by 1 / its own historical CVaR.

    This does not equalise each asset's contribution to portfolio CVaR (it
    ignores correlation); it is a CVaR analogue of inverse volatility.

    Args:
        returns: Multi-asset returns DataFrame.

    Returns:
        Weight array.
    """
    n = returns.shape[1]
    cvars = np.array([
        abs(cvar(returns.iloc[:, i].to_numpy(dtype=float), alpha=0.05))
        for i in range(n)
    ])
    inv_cvar = 1.0 / (cvars + 1e-10)
    return inv_cvar / inv_cvar.sum()


# ---------------------------------------------------------------------------
# Comparison engine
# ---------------------------------------------------------------------------

@dataclass
class ComparisonResult:
    """Result of a head-to-head comparison.

    Attributes:
        dataset: Name of the dataset used.
        methods: Dictionary mapping method name to its metrics.
        var_violations: VaR violation rates per method.
        sharpe_ratios: Sharpe ratios per method (portfolio-level).
        computation_times: Timing per method in seconds. For the single-series
            datasets this is the mean time of one estimate.
        coverage: One row per method and level for the single-series datasets,
            with keys ``method``, ``alpha``, ``confidence`` (1 - alpha),
            ``breaches``, ``n_test`` (test days pooled over the trials),
            ``violation_rate`` (breaches over ``n_test``) and ``breach_ratio``
            (violation rate over alpha). Empty for the multi-asset dataset.
        n_trials: Independent simulations pooled in the coverage rows (1 for
            the multi-asset dataset, which is a single split).
    """
    dataset: str
    methods: dict[str, dict[str, Any]] = field(default_factory=dict)
    var_violations: dict[str, float] = field(default_factory=dict)
    sharpe_ratios: dict[str, float] = field(default_factory=dict)
    computation_times: dict[str, float] = field(default_factory=dict)
    coverage: list[dict[str, Any]] = field(default_factory=list)
    n_trials: int = 1


def _var_violation_rate(
    returns: np.ndarray,
    var_estimate: float,
) -> float:
    """Compute the fraction of returns that violated (fell below) the VaR.

    Args:
        returns: Return series.
        var_estimate: The VaR threshold (negative number).

    Returns:
        Violation rate as a float between 0 and 1.
    """
    violations = np.sum(returns < var_estimate)
    return float(violations / len(returns))


def _portfolio_returns(
    returns: pd.DataFrame,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute portfolio returns from asset returns and weights.

    Args:
        returns: Multi-asset returns.
        weights: Portfolio weights.

    Returns:
        Array of portfolio returns.
    """
    return np.asarray((returns.values @ weights).astype(float))


def _comparison_trial_seed(seed: int, offset: int, trial: int) -> int:
    """Seed of one coverage trial, derived from the base seed, dataset offset and trial.

    Args:
        seed: Base random seed (not negative).
        offset: Dataset offset (0 for ``sp500``, 2 for ``emerging_market``).
        trial: Trial number.

    Returns:
        A seed below ``2**32``.
    """
    if seed < 0:
        raise ValueError(f"seed={seed}; use a seed of 0 or more.")
    return int(np.random.SeedSequence([seed, offset, trial]).generate_state(1)[0])


def run_comparison(
    datasets: Sequence[str] | None = None,
    alpha: float = 0.05,
    seed: int = 42,
    *,
    alphas: Sequence[float] = (0.05, 0.01, 0.001),
    n_trials: int = 200,
) -> list[ComparisonResult]:
    """Run head-to-head comparison of QuantLite vs baseline methods.

    For the single-series datasets (``sp500``, ``emerging_market``) each of
    ``n_trials`` trials simulates 5,040 days from its own seed, estimates
    every method on the first 2,520 and counts breaches in the last 2,520,
    at every level in ``alphas`` and at ``alpha``. The multi-asset dataset
    is a single split (the first half trains, the second half scores) at
    ``alpha``.

    Args:
        datasets: Which datasets to use. Options: ``"sp500"``,
            ``"multi_asset"``, ``"emerging_market"``. Defaults to all.
        alpha: VaR significance level of ``methods`` and ``var_violations``.
        seed: Random seed for reproducibility.
        alphas: Levels reported in ``ComparisonResult.coverage`` (0.05, 0.01
            and 0.001 are the 95%, 99% and 99.9% levels).
        n_trials: Independent simulations for the single-series datasets.

    Returns:
        List of ``ComparisonResult`` objects, one per dataset.

    Raises:
        ValueError: If a dataset name is not one of the options, if ``alpha``
            or a level in ``alphas`` is not between 0 and 1, or if
            ``n_trials`` is below 1.

    Notes:
        Before QuantLite 1.13 the Gaussian VaR used the last 250
        observations while the other methods used the whole series, and all
        were scored on the first 60% of that same series, so the
        differences in violation rate reflected the estimation sample as
        much as the method (Gaussian 12.7% against historical 6.8%). The
        risk parity baseline also returned weights such as -0.29 that did
        not equalise risk. The portfolio labels "Basic HRP" and "Tail-Risk
        Parity" are now "Inverse Volatility" and "QuantLite Inverse CVaR",
        which is what they compute.

        Before QuantLite 1.13 the single-series datasets were a stressed
        regime for the first 60% and a calm one for the last 40%, trained on
        the first 60% and scored on the last 40%, from one simulation. Every
        method then showed about 1% breaches at the 5% level (0.9%
        Gaussian, 1.3% historical, 1.1% EVT on ``sp500`` at seed 42). The
        datasets are now stationary and the result is pooled over
        ``n_trials`` simulations, so ``methods[name]["var"]`` and
        ``["cvar"]`` are means across trials and ``violation_rate`` is
        pooled breaches over pooled test days.
    """
    valid = ("sp500", "multi_asset", "emerging_market")
    if datasets is None:
        datasets = list(valid)
    unknown = [d for d in datasets if d not in valid]
    if unknown:
        raise ValueError(
            f"Unknown dataset(s) {unknown}. Choose from {list(valid)}."
        )
    # Each level once, in the order given: a repeated level would be counted twice.
    levels = list(dict.fromkeys([*(float(a) for a in alphas), float(alpha)]))
    for a in levels:
        if not 0 < a < 1:
            raise ValueError(f"alpha={a}; give a tail probability between 0 and 1, e.g. 0.01.")
    if n_trials < 1:
        raise ValueError(f"n_trials={n_trials}; use at least 1 trial.")

    results = []

    for ds_name in datasets:
        result = ComparisonResult(dataset=ds_name)

        if ds_name == "sp500":
            _run_univariate_comparison(
                _simulate_sp500, 0, seed, alpha, levels, n_trials, result)

        elif ds_name == "multi_asset":
            df = _simulate_multi_asset(seed=seed + 1)
            _run_portfolio_comparison(df, alpha, result)

        elif ds_name == "emerging_market":
            _run_univariate_comparison(
                _simulate_emerging_market, 2, seed, alpha, levels, n_trials, result)

        results.append(result)

    return results


_N_TRAIN = 2520
_N_TEST = 2520


def _run_univariate_comparison(
    simulate: Callable[..., np.ndarray],
    offset: int,
    seed: int,
    alpha: float,
    levels: Sequence[float],
    n_trials: int,
    result: ComparisonResult,
) -> None:
    """Run the VaR/CVaR coverage study on one single-series dataset.

    Each trial simulates 5,040 days from its own seed, estimates every method
    on the first 2,520 and counts the breaches in the last 2,520, which none
    of the methods has seen.

    Args:
        simulate: Simulator ``simulate(n, seed)`` for the dataset.
        offset: Dataset offset mixed into the trial seeds.
        seed: Base random seed.
        alpha: Level of ``methods`` and ``var_violations``.
        levels: Levels counted in ``coverage``; includes ``alpha``.
        n_trials: Number of independent simulations.
        result: ComparisonResult to populate (mutated in place).
    """
    names = (
        "Gaussian VaR (parametric)",
        "Historical VaR (scipy baseline)",
        "QuantLite EVT VaR (GPD)",
    )

    def estimate(name: str, train: np.ndarray, a: float) -> float:
        if name == names[0]:
            return _gaussian_var(train, a)
        if name == names[1]:
            return float(value_at_risk(train, a, "historical"))
        return _quantlite_var(train, a)

    breaches = {n: {a: 0 for a in levels} for n in names}
    var_sum = dict.fromkeys(names, 0.0)
    cvar_sum = dict.fromkeys(names, 0.0)
    time_sum = dict.fromkeys(names, 0.0)
    for t in range(n_trials):
        series = simulate(_N_TRAIN + _N_TEST, _comparison_trial_seed(seed, offset, t))
        train, test = series[:_N_TRAIN], series[_N_TRAIN:]
        for name in names:
            for a in levels:
                t0 = time.perf_counter()
                var_est = estimate(name, train, a)
                elapsed = time.perf_counter() - t0
                breaches[name][a] += int(np.sum(test < var_est))
                if a == alpha:
                    time_sum[name] += elapsed
                    var_sum[name] += var_est
                    cvar_sum[name] += (
                        _gaussian_cvar(train, a) if name == names[0]
                        else _quantlite_cvar(train, a)
                    )

    n_test = n_trials * _N_TEST
    for name in names:
        rate = breaches[name][alpha] / n_test
        result.methods[name] = {
            "var": var_sum[name] / n_trials,
            "cvar": cvar_sum[name] / n_trials,
            "violation_rate": rate,
            "expected_rate": alpha,
        }
        result.var_violations[name] = rate
        result.computation_times[name] = time_sum[name] / n_trials
        for a in levels:
            level_rate = breaches[name][a] / n_test
            result.coverage.append({
                "method": name,
                "alpha": a,
                "confidence": 1.0 - a,
                "breaches": breaches[name][a],
                "n_test": n_test,
                "violation_rate": level_rate,
                "breach_ratio": level_rate / a,
            })
    result.n_trials = n_trials


def _run_portfolio_comparison(
    returns: pd.DataFrame,
    alpha: float,
    result: ComparisonResult,
) -> None:
    """Run portfolio-level comparison across methods.

    Args:
        returns: Multi-asset returns.
        alpha: Significance level.
        result: ComparisonResult to populate (mutated in place).
    """
    split = len(returns) // 2
    train, test = returns.iloc[:split], returns.iloc[split:]

    weight_methods = {
        "Gaussian MVO (PyPortfolioOpt-style)": _mvo_weights,
        "Inverse Volatility": _hrp_weights,
        "Simple Risk Parity (Riskfolio-style)": _risk_parity_weights,
        "QuantLite Inverse CVaR": _quantlite_tail_parity_weights,
    }

    for name, weight_fn in weight_methods.items():
        t0 = time.perf_counter()
        weights = weight_fn(train)
        port_ret_train = _portfolio_returns(train, weights)
        port_ret_test = _portfolio_returns(test, weights)
        elapsed = time.perf_counter() - t0

        sr = sharpe_ratio(port_ret_test)
        md = max_drawdown(port_ret_test)

        if not name.startswith("QuantLite"):
            var_est = _gaussian_var(port_ret_train, alpha)
        else:
            var_est = _quantlite_var(port_ret_train, alpha)

        violation_rate = _var_violation_rate(port_ret_test, var_est)

        result.methods[name] = {
            "sharpe": sr,
            "max_drawdown": md,
            "var": var_est,
            "violation_rate": violation_rate,
            "weights": weights.tolist(),
        }
        result.var_violations[name] = violation_rate
        result.sharpe_ratios[name] = sr
        result.computation_times[name] = elapsed
