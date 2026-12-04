"""Overfitting detection: tools to identify and quantify backtest overfitting.

Provides the Combinatorially Symmetric Cross-Validation (CSCV) method for
estimating the Probability of Backtest Overfitting (PBO), multiple testing
corrections, minimum backtest length estimation, walk-forward validation,
and a TrialTracker context manager for logging backtest trials.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from ..core.types import ResultDict
from ..forensics import min_track_record_length

__all__ = [
    "TrialTracker",
    "probability_of_backtest_overfitting",
    "multiple_testing_correction",
    "min_backtest_length",
    "walk_forward_validate",
]


def multiple_testing_correction(
    p_values: np.ndarray | Sequence[float],
    method: str = "bhy",
) -> np.ndarray:
    """Adjust p-values for multiple testing.

    Parameters
    ----------
    p_values : array-like
        Raw p-values to adjust.
    method : str
        Correction method: "bonferroni", "holm", or "bhy"
        (Benjamini-Hochberg-Yekutieli).

    Returns
    -------
    numpy.ndarray
        Adjusted p-values, clipped to [0, 1].

    Raises
    ------
    ValueError
        If method is not one of the supported options.
    """
    valid = {"bonferroni", "holm", "bhy"}
    if method not in valid:
        raise ValueError(f"method must be one of {valid}, got '{method}'.")

    pv = np.asarray(p_values, dtype=float)
    m = len(pv)
    if m == 0:
        return pv.copy()

    if method == "bonferroni":
        adjusted = pv * m

    elif method == "holm":
        order = np.argsort(pv)
        adjusted = np.empty(m, dtype=float)
        cummax = 0.0
        for rank, idx in enumerate(order):
            val = pv[idx] * (m - rank)
            cummax = max(cummax, val)
            adjusted[idx] = cummax

    elif method == "bhy":
        order = np.argsort(pv)
        # Harmonic number for BHY correction.
        c_m = sum(1.0 / i for i in range(1, m + 1))
        adjusted = np.empty(m, dtype=float)
        cummin = 1.0
        for i in range(m - 1, -1, -1):
            idx = order[i]
            rank = i + 1
            val = pv[idx] * m * c_m / rank
            cummin = min(cummin, val)
            adjusted[idx] = cummin

    return np.asarray(np.clip(adjusted, 0.0, 1.0))


class PBOResult(ResultDict):
    """Probability of backtest overfitting, with the evidence behind it.

    A dict with keys ``pbo``, ``n_combinations``, ``n_trials``,
    ``logits`` (one per train/test split: the logit of the in-sample
    winner's out-of-sample relative rank) and ``rank_correlations`` (the
    Spearman correlation between in-sample and out-of-sample Sharpe
    ratios across all trials, per split).
    """

    def summary(self) -> str:
        pbo = float(self["pbo"])
        n = int(self["n_combinations"])
        trials = int(self["n_trials"])
        logits = np.asarray(self["logits"], dtype=float)
        percentile = float(np.median(1.0 / (1.0 + np.exp(-logits)))) if logits.size else float("nan")
        text = (
            f"In {pbo:.0%} of {n} train/test splits, the strategy that looked best in sample "
            f"ranked in the bottom half of {trials} out of sample (probability of backtest "
            f"overfitting, by combinatorially symmetric cross-validation). Its median "
            f"out-of-sample percentile was {percentile:.0%}."
        )
        if pbo >= 0.5:
            text += (
                " Picking the in-sample winner did no better than picking at random, so its "
                "backtest says little about its future."
            )
        elif pbo >= 0.2:
            text += " The in-sample winner often disappoints out of sample; discount its backtest."
        else:
            text += " The in-sample winner usually holds up out of sample."
        return text


def probability_of_backtest_overfitting(
    trial_returns: np.ndarray | list[np.ndarray],
    n_splits: int = 10,
) -> PBOResult:
    """Probability of Backtest Overfitting, by CSCV.

    The combinatorially symmetric cross-validation of Bailey, Borwein,
    Lopez de Prado and Zhu (2017). The observations are cut into
    ``n_splits`` consecutive blocks, and every way of choosing half of
    them as the training set is tried. In each, the strategy with the
    best in-sample Sharpe ratio is found, and its Sharpe ratio on the
    other half is ranked among all the strategies'. PBO is the share of
    splits in which that out-of-sample rank is at or below the median:
    how often picking the in-sample winner was no better than a coin.

    Parameters
    ----------
    trial_returns : array-like or list of array-like
        Shape (n_trials, n_obs): one row of periodic returns per strategy
        tried, all on the same dates.
    n_splits : int
        Number of blocks, even (default 10, so 252 splits).

    Returns
    -------
    PBOResult
        A dict with ``pbo`` in [0, 1], ``n_combinations``, ``n_trials``,
        ``logits`` and ``rank_correlations``, which also explains itself.

    Raises
    ------
    ValueError
        On an odd ``n_splits``, fewer than two trials, trials of unequal
        length, non-finite returns, or too few observations for the
        blocks.

    Notes
    -----
    Before QuantLite 1.12, ``pbo`` was the share of splits in which the
    rank correlation across all trials was negative. That is a different
    statistic, and it overstated overfitting when a few genuinely good
    strategies sat among many poor ones. ``rank_correlations`` is still
    returned as a diagnostic.
    """
    if n_splits < 2 or n_splits % 2 != 0:
        raise ValueError("n_splits must be even.")
    try:
        matrix = np.array(trial_returns, dtype=float)
    except ValueError:
        raise ValueError("all trials must share one observation grid; their lengths differ.") from None
    if matrix.ndim != 2:
        raise ValueError("trial_returns must be 2D (n_trials x n_obs).")
    n_trials, n_obs = matrix.shape
    if n_trials < 2:
        raise ValueError("Need at least 2 trials.")
    if not np.isfinite(matrix).all():
        raise ValueError("trial_returns contain NaN or infinite values.")
    split_size = n_obs // n_splits
    if split_size < 1 or split_size * (n_splits // 2) < 2:
        raise ValueError("Not enough observations for the requested n_splits.")

    # Per-block sums make any union of blocks cheap: count, sum, sum of squares.
    bounds = [(s * split_size, (s + 1) * split_size if s < n_splits - 1 else n_obs) for s in range(n_splits)]
    counts = np.array([b - a for a, b in bounds], dtype=float)
    s1 = np.column_stack([matrix[:, a:b].sum(axis=1) for a, b in bounds])
    s2 = np.column_stack([(matrix[:, a:b] ** 2).sum(axis=1) for a, b in bounds])

    def sharpe(blocks: list[int]) -> np.ndarray:
        n = counts[blocks].sum()
        mean = s1[:, blocks].sum(axis=1) / n
        var = np.maximum(s2[:, blocks].sum(axis=1) - n * mean**2, 0.0) / (n - 1)
        sd = np.sqrt(var)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(sd > 0, mean / np.where(sd > 0, sd, 1.0), np.sign(mean) * np.inf)
        return np.asarray(np.nan_to_num(out, nan=0.0), dtype=float)

    all_blocks = list(range(n_splits))
    logits: list[float] = []
    rank_correlations: list[float] = []
    for train in itertools.combinations(all_blocks, n_splits // 2):
        test = [b for b in all_blocks if b not in train]
        sr_in, sr_out = sharpe(list(train)), sharpe(test)
        best = int(np.argmax(sr_in))
        omega = float(sp_stats.rankdata(sr_out)[best]) / (n_trials + 1)
        logits.append(math.log(omega / (1.0 - omega)))
        if n_trials == 2:
            rc = 1.0 if (sr_in[0] - sr_in[1]) * (sr_out[0] - sr_out[1]) > 0 else -1.0
        else:
            rc = float(sp_stats.spearmanr(sr_in, sr_out)[0])
            if math.isnan(rc):
                rc = 0.0
        rank_correlations.append(rc)

    pbo = float(np.mean(np.asarray(logits) <= 0.0))
    return PBOResult(
        pbo=pbo,
        rank_correlations=rank_correlations,
        n_combinations=len(logits),
        n_trials=n_trials,
        logits=logits,
    )


def min_backtest_length(
    sharpe: float,
    confidence: float = 0.95,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    *,
    periods_per_year: float | None = None,
) -> float:
    """Minimum backtest length to trust a given Sharpe ratio.

    The number of observations before the Sharpe ratio is above zero at the
    given confidence: :func:`quantlite.forensics.min_track_record_length`
    against a benchmark of zero (Bailey and Lopez de Prado, 2012, eq. 13).

    Parameters
    ----------
    sharpe : float
        Observed Sharpe ratio, per period unless ``periods_per_year`` is
        given.
    confidence : float
        Desired confidence level (default 0.95).
    skewness : float
        Skewness of returns (default 0).
    kurtosis : float
        Kurtosis of returns (default 3, i.e. normal).
    periods_per_year : float, optional
        If given, ``sharpe`` is annualised and is converted to per period
        (252 for daily, 52 weekly, 12 monthly).

    Returns
    -------
    float
        Minimum number of observations needed. Divide by the periods per
        year for years. ``inf`` for a negative Sharpe, which no length of
        record shows to be above zero.

    Raises
    ------
    ValueError
        If sharpe is zero (cannot determine minimum length).

    Notes
    -----
    Before QuantLite 1.13 this used excess kurtosis over 4 where the
    formula has (kurtosis - 1) / 4, and omitted the leading 1, so it
    disagreed with ``min_track_record_length``: at a per-period Sharpe of
    1.0 on normal returns it returned 2.71 where 5.06 is right. Its
    docstring also called the Sharpe annualised, though the formula is in
    per-period units.
    """
    if abs(sharpe) < 1e-15:
        raise ValueError("sharpe must be non-zero.")
    if sharpe < 0:
        # A negative Sharpe is never shown to be above zero, however long.
        return float("inf")
    return min_track_record_length(
        sharpe, 0.0, confidence, skewness, kurtosis, periods_per_year=periods_per_year
    )


class WalkForwardResult(ResultDict):
    """The result of :func:`walk_forward_validate`, which explains itself."""

    def summary(self) -> str:
        n = int(self["n_folds"])
        if n == 0:
            return "No folds: the series is shorter than one training window plus one test window."
        return (
            f"{n} walk-forward folds. {self['positive_folds']} of {n} test windows made money; the "
            f"mean fold return was {self['mean_fold_return']:+.2%}, and compounding every test "
            f"period gives {self['compounded_return']:+.2%} in total."
        )


def walk_forward_validate(
    returns: np.ndarray | Sequence[float],
    strategy_fn: Callable[[np.ndarray], np.ndarray],
    window: int,
    step: int,
    expanding: bool = False,
) -> WalkForwardResult:
    """Walk-forward validation of a trading strategy.

    Iterates through the return series, calling ``strategy_fn`` on the
    training window to obtain weights, then evaluating performance on
    the subsequent test window.

    Parameters
    ----------
    returns : array-like
        1D array of asset returns.
    strategy_fn : callable
        Function that takes a training returns array and returns a float
        or array of weights/signals for the test period. A scalar is
        applied to every period of the test window; an array must have one
        entry per test period (``step`` entries) and is applied period by
        period. Any other length raises ``ValueError``.
    window : int
        Training window size (number of observations).
    step : int
        Test window size (step forward per fold).
    expanding : bool
        If True, use an expanding window instead of rolling (default False).

    Returns
    -------
    WalkForwardResult
        A dict, which also explains itself, with keys:

        - ``folds``: list of per-fold dicts with train_start, train_end,
          test_start, test_end, test_return (the sum of the fold's
          weighted returns), weight (the mean weight) and weights (the
          weight applied in each test period).
        - ``aggregate_return``: the sum of the folds' test returns.
        - ``compounded_return``: every test period's weighted return,
          compounded: the total return of following the strategy.
        - ``positive_folds``: folds with a positive test return.
        - ``n_folds``: number of folds evaluated.
        - ``mean_fold_return``: mean return per fold.

    Raises
    ------
    ValueError
        If ``strategy_fn`` returns an array whose length is not the test
        window's.

    Notes
    -----
    Before QuantLite 1.13 an array of weights was replaced by its mean: a
    signal [1, 0, 0, 1] over test returns [0.1, 0.2, 0.3, 0.5] earned 0.55
    where 0.6 is right.
    """
    ret = np.asarray(returns, dtype=float)
    n = len(ret)
    folds: list[dict[str, Any]] = []

    pos = window
    while pos + step <= n:
        train_start = 0 if expanding else pos - window
        train_end = pos
        test_start = pos
        test_end = pos + step

        train_ret = ret[train_start:train_end]
        test_ret = ret[test_start:test_end]

        weight = np.asarray(strategy_fn(train_ret), dtype=float)
        if weight.ndim == 0:
            weights = np.full(len(test_ret), float(weight))
        elif weight.ndim == 1 and len(weight) == len(test_ret):
            weights = weight
        else:
            raise ValueError(
                f"strategy_fn returned weights of shape {weight.shape} for a test window of "
                f"{len(test_ret)} periods; return a scalar or one weight per test period."
            )

        fold_return = float(np.sum(test_ret * weights))

        folds.append({
            "train_start": train_start,
            "train_end": train_end,
            "test_start": test_start,
            "test_end": test_end,
            "test_return": fold_return,
            "weight": float(np.mean(weights)),
            "weights": weights,
        })

        pos += step

    agg = sum(f["test_return"] for f in folds) if folds else 0.0
    mean_ret = agg / len(folds) if folds else 0.0
    growth = 1.0
    for f in folds:
        growth *= float(np.prod(1.0 + ret[f["test_start"]:f["test_end"]] * f["weights"]))

    return WalkForwardResult(
        folds=folds,
        aggregate_return=agg,
        n_folds=len(folds),
        mean_fold_return=mean_ret,
        compounded_return=growth - 1.0,
        positive_folds=sum(1 for f in folds if f["test_return"] > 0),
    )


class TrialTracker:
    """Context manager for logging and analysing backtest trials.

    Tracks multiple strategy trials and provides overfitting diagnostics.

    Parameters
    ----------
    name : str
        Name of the strategy family being tested.

    Examples
    --------
    >>> with TrialTracker("momentum") as tracker:
    ...     tracker.log(params={"lookback": 20}, sharpe=1.2, returns=[0.01, 0.02])
    ...     tracker.log(params={"lookback": 40}, sharpe=0.8, returns=[0.005, 0.01])
    ...     prob = tracker.overfitting_probability()
    """

    def __init__(self, name: str = "unnamed") -> None:
        self.name = name
        self.trials: list[dict[str, Any]] = []

    def __enter__(self) -> TrialTracker:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        pass

    def log(
        self,
        params: dict[str, Any] | None = None,
        sharpe: float = 0.0,
        returns: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        """Log a single backtest trial.

        Parameters
        ----------
        params : dict, optional
            Strategy parameters used in this trial.
        sharpe : float
            Sharpe ratio achieved.
        returns : array-like, optional
            Return series for this trial.
        """
        ret_arr = np.asarray(returns, dtype=float) if returns is not None else None
        self.trials.append({
            "params": params or {},
            "sharpe": sharpe,
            "returns": ret_arr,
        })

    def overfitting_probability(self, n_splits: int = 10) -> float:
        """Estimate the probability of backtest overfitting.

        Uses CSCV if return series are available for at least 2 trials;
        otherwise returns a heuristic based on the number of trials.

        Parameters
        ----------
        n_splits : int
            Number of splits for CSCV (default 10).

        Returns
        -------
        float
            Estimated probability of overfitting in [0, 1].
        """
        trials_with_returns = [
            t for t in self.trials if t["returns"] is not None
        ]

        if len(trials_with_returns) >= 2:
            # Align lengths.
            min_len = min(len(t["returns"]) for t in trials_with_returns)
            trial_mat = np.array([
                t["returns"][:min_len] for t in trials_with_returns
            ])
            # Ensure enough observations for splits.
            effective_splits = min(n_splits, min_len)
            if effective_splits % 2 != 0:
                effective_splits = max(effective_splits - 1, 2)
            result = probability_of_backtest_overfitting(
                trial_mat, n_splits=effective_splits,
            )
            return float(result["pbo"])

        # Without return series there is no probability to compute. The
        # old heuristic is kept for compatibility, and flagged.
        n = len(self.trials)
        if n <= 1:
            return 0.0
        warnings.warn(
            "No return series were logged, so the probability of backtest overfitting cannot "
            f"be computed. The value returned, 1 - 1/n = {1.0 - 1.0 / n:.2f}, is a heuristic "
            "about the number of trials, not a probability, and will be removed. Log each "
            "trial's returns to get the real statistic.",
            FutureWarning,
            stacklevel=2,
        )
        return min(1.0 - 1.0 / n, 0.99)

    @property
    def best_trial(self) -> dict[str, Any] | None:
        """Return the trial with the highest Sharpe ratio.

        Returns
        -------
        dict or None
            Best trial dict, or None if no trials logged.
        """
        if not self.trials:
            return None
        return max(self.trials, key=lambda t: t["sharpe"])
