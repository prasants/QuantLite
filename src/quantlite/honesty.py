"""One call, one verdict: is this track record what it claims to be?

Most backtesting tools help you fool yourself. This function does the
opposite, in one call. It takes a return series (or a backtest result)
and answers the questions an honest allocator would ask before believing
a Sharpe ratio:

- Given how few observations there are, how likely is it that the true
  Sharpe beats zero at all? (Probabilistic Sharpe ratio.)
- Given how many strategies were tried before this one was chosen, how
  much of that Sharpe is the luck of the best draw? (Expected maximum
  Sharpe under the null, and the deflated Sharpe ratio.)
- How long a track record would it take for this Sharpe to be
  statistically significant, and how much of that do you have?
  (Minimum track record length.)
- If the individual trials are supplied, how likely is it that the
  in-sample winner is an out-of-sample loser? (Probability of backtest
  overfitting, by combinatorially symmetric cross-validation.)
- What is the error bar on the Sharpe itself? (Block bootstrap.)

The answer is a :class:`HonestyReport` with a one-line verdict and an
``explain()`` that reads like the paragraph a careful reviewer would
write. Nothing here is new; the pieces live in ``quantlite.forensics``,
``quantlite.overfit``, and ``quantlite.resample``. What is new is that
they arrive together, in the right units, in one sentence each.

Sharpe ratios are reported annualised, because that is how people think
about them. The statistics underneath are computed per period, because
that is how the formulas are defined; the conversion happens once, at
the boundary, using ``freq``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from .core.types import Explainable
from .forensics import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    min_track_record_length,
    probabilistic_sharpe_ratio,
)

__all__ = ["HonestyReport", "honesty_check"]

MIN_OBS = 30


@dataclass(frozen=True)
class HonestyReport(Explainable):
    """The verdict on a track record, with every number that produced it.

    All Sharpe ratios are annualised. ``kurtosis`` is raw (normal = 3),
    matching the forensics formulas. Fields that were not requested or
    could not be resolved are NaN, and the notes say why.
    """

    n_obs: int
    freq: int
    years: float
    sharpe: float
    skewness: float
    kurtosis: float
    benchmark_sharpe: float
    psr: float
    n_trials: int
    luck_sharpe: float
    dsr: float
    min_track_record_years: float
    years_more_needed: float
    confidence: float
    sharpe_ci_lower: float
    sharpe_ci_upper: float
    pbo: float
    pbo_combinations: int
    verdict: str
    notes: tuple[str, ...]
    luck_basis: str = "theory"
    hurdle_sharpe: float = math.nan

    def __repr__(self) -> str:
        return (
            f"HonestyReport(sharpe={self.sharpe:.2f}, psr={self.psr:.2f}, "
            f"n_trials={self.n_trials}, dsr={self.dsr:.2f}, "
            f"years_more_needed={self.years_more_needed:.1f}, verdict={self.verdict!r})"
        )

    def summary(self) -> str:
        """The verdict, then the evidence, one sentence each."""
        parts = [
            self.verdict,
            (
                f"Sharpe {self.sharpe:.2f} annualised over {self.years:.1f} years "
                f"({self.n_obs:,} observations)."
            ),
            (
                f"Probability the true Sharpe beats {self.benchmark_sharpe:.2f}: "
                f"{self.psr:.0%}."
            ),
        ]
        if self.n_trials > 1:
            basis = (
                "given how widely your trials' Sharpe ratios spread"
                if self.luck_basis == "trials"
                else "if none of them had any skill"
            )
            parts.append(
                f"Across {self.n_trials} trials, luck alone would put the best Sharpe "
                f"near {self.luck_sharpe:.2f} {basis}; the probability yours is genuine "
                f"after that deflation is {self.dsr:.0%}."
            )
        against_luck = self.n_trials > 1 and self.hurdle_sharpe > self.benchmark_sharpe
        bar = f", against the luck benchmark of {self.hurdle_sharpe:.2f}" if against_luck else ""
        if math.isinf(self.min_track_record_years):
            parts.append(
                "No track record length makes a Sharpe at or below the luck benchmark significant."
                if against_luck
                else "No track record length makes a Sharpe equal to the benchmark significant."
            )
        elif self.years_more_needed > 0:
            parts.append(
                f"Minimum track record for significance at {self.confidence:.0%}{bar}: "
                f"{self.min_track_record_years:.1f} years, {self.years_more_needed:.1f} "
                "more than you have."
            )
        else:
            parts.append(
                f"Minimum track record for significance at {self.confidence:.0%}{bar}: "
                f"{self.min_track_record_years:.1f} years; you have {self.years:.1f}."
            )
        if not math.isnan(self.pbo):
            parts.append(
                f"Probability of backtest overfitting (CSCV over {self.n_trials} trials, "
                f"{self.pbo_combinations} train/test splits): {self.pbo:.0%}."
            )
        if not math.isnan(self.sharpe_ci_lower):
            parts.append(
                f"{self.confidence:.0%} bootstrap interval on the Sharpe: "
                f"[{self.sharpe_ci_lower:.2f}, {self.sharpe_ci_upper:.2f}]."
            )
        return " ".join(parts)


def _extract_returns(obj: Any) -> np.ndarray:
    """Returns from a series, an array, a backtest result, or a pipeline dict."""
    if hasattr(obj, "portfolio_value"):
        pv = np.asarray(obj.portfolio_value, dtype=float).ravel()
        if len(pv) < 2:
            raise ValueError("portfolio_value has fewer than two observations.")
        return np.asarray(pv[1:] / pv[:-1] - 1.0, dtype=float)
    if isinstance(obj, dict):
        if "returns" not in obj:
            raise ValueError("A dict input must carry a 'returns' entry.")
        return np.asarray(np.asarray(obj["returns"], dtype=float).ravel(), dtype=float)
    if hasattr(obj, "returns") and not hasattr(obj, "__array__"):
        return np.asarray(obj.returns, dtype=float).ravel()
    return np.asarray(obj, dtype=float).ravel()


def _annualised_sharpe(arr: np.ndarray, freq: int) -> float:
    std = float(np.std(arr, ddof=1))
    if std <= 0.0 or len(arr) < 2:
        return 0.0
    return float(np.mean(arr) / std * math.sqrt(freq))


def _trial_matrix(trial_returns: Any) -> np.ndarray:
    """Coerce trial returns to a 2D (n_trials, n_obs) array, strictly."""
    if isinstance(trial_returns, np.ndarray) and trial_returns.ndim == 2:
        matrix = trial_returns.astype(float)
    else:
        rows = [np.asarray(r, dtype=float).ravel() for r in trial_returns]
        lengths = {len(r) for r in rows}
        if len(lengths) != 1:
            raise ValueError(
                f"trial returns have unequal lengths {sorted(lengths)}; CSCV needs one "
                "observation grid shared by every trial."
            )
        matrix = np.vstack(rows) if rows else np.empty((0, 0))
    if matrix.ndim != 2 or matrix.shape[0] < 2:
        raise ValueError(
            "Probability of backtest overfitting needs at least two trials; CSCV "
            "compares a population of strategies, not one."
        )
    if not np.isfinite(matrix).all():
        raise ValueError("trial returns contain NaN or non-finite values.")
    return np.asarray(matrix, dtype=float)


def honesty_check(
    returns: Any,
    n_trials: int = 1,
    trial_returns: Any | None = None,
    *,
    freq: int = 252,
    benchmark_sharpe: float = 0.0,
    confidence: float = 0.95,
    with_ci: bool = True,
    n_bootstrap: int = 1000,
    n_splits: int = 10,
    seed: int | None = None,
    dropna: bool = False,
) -> HonestyReport:
    """Is this track record what it claims to be? One call, one verdict.

    Parameters
    ----------
    returns : array-like, pd.Series, BacktestResult, or pipeline dict
        Periodic simple returns. A backtest result is read through its
        ``portfolio_value``; a pipeline dict through its ``"returns"``.
    n_trials : int
        How many strategies were tried before this one was chosen.
        Ignored (and overridden) when ``trial_returns`` is given.
    trial_returns : 2D array or list of 1D arrays, optional
        The return series of every trial, one row each, on a shared
        observation grid. Enables the probability of backtest
        overfitting and sets ``n_trials`` to the number of rows.
    freq : int
        Periods per year (252 daily, 52 weekly, 12 monthly).
    benchmark_sharpe : float
        Annualised Sharpe to test against (default 0).
    confidence : float
        Confidence level for the minimum track record and the bootstrap.
    with_ci : bool
        Attach a block-bootstrap interval to the Sharpe (default True).
    n_bootstrap, seed
        Bootstrap settings.
    n_splits : int
        Even number of subsets for CSCV (default 10).
    dropna : bool
        Drop NaN explicitly. Default False: NaN raises.

    Returns
    -------
    HonestyReport
        Every number, a one-line verdict, and ``explain()``.

    Raises
    ------
    ValueError
        On fewer than 30 observations, NaN without ``dropna``, non-finite
        values, constant returns, ``n_trials`` below one, or trial
        returns that are unequal in length or fewer than two.

    Notes
    -----
    When more than one strategy was tried, the track record is judged
    against the luck benchmark (the Sharpe the best of that many no-skill
    strategies would be expected to show), not against the plain
    benchmark: the minimum track record, the years still needed and the
    verdict "supports" all use that bar, reported as ``hurdle_sharpe``.
    Before QuantLite 1.13 only the "more likely luck" verdict used it, and
    the track-record test ran against the plain benchmark. The best of 20
    strategies of pure noise was then told its track record "supports the
    Sharpe at 95% confidence" 40% of the time; it is now told so about as
    often as a single series of noise is.
    """
    if int(n_trials) != n_trials or n_trials < 1:
        raise ValueError(f"n_trials must be a positive integer, got {n_trials!r}")
    n_trials = int(n_trials)
    if freq < 1:
        raise ValueError(f"freq must be at least 1 period per year, got {freq!r}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must lie strictly between 0 and 1, got {confidence!r}")

    arr = _extract_returns(returns)
    nan_mask = np.isnan(arr)
    if nan_mask.any():
        if not dropna:
            raise ValueError(
                f"returns contain {int(nan_mask.sum())} NaN value(s), first at position "
                f"{int(np.argmax(nan_mask))}. Pass dropna=True to drop them explicitly."
            )
        arr = arr[~nan_mask]
    if not np.isfinite(arr).all():
        raise ValueError("returns contain non-finite values.")
    n = len(arr)
    if n < MIN_OBS:
        raise ValueError(
            f"{n} observations is too few to judge a track record; at least {MIN_OBS} "
            "are needed, and the verdict only becomes meaningful well beyond that."
        )
    if float(np.ptp(arr)) == 0.0 or float(np.std(arr, ddof=1)) <= 0.0:
        raise ValueError("returns are constant; there is no Sharpe ratio to examine.")

    notes: list[str] = []
    years = n / freq
    sharpe_pp = float(np.mean(arr) / np.std(arr, ddof=1))
    sharpe = sharpe_pp * math.sqrt(freq)
    skewness = float(stats.skew(arr))
    kurtosis = float(stats.kurtosis(arr, fisher=False))
    bench_pp = benchmark_sharpe / math.sqrt(freq)

    psr = probabilistic_sharpe_ratio(sharpe_pp, bench_pp, n, skewness, kurtosis)

    matrix = None
    if trial_returns is not None:
        matrix = _trial_matrix(trial_returns)
        if n_trials != 1 and n_trials != matrix.shape[0]:
            notes.append(
                f"n_trials={n_trials} was passed but {matrix.shape[0]} trial series were "
                "supplied; the supplied series decide."
            )
        n_trials = int(matrix.shape[0])

    # With the trials in hand, the luck benchmark uses how widely their
    # Sharpe ratios actually spread, as Bailey and Lopez de Prado (2014)
    # prescribe; without them, the spread expected of no-skill trials.
    sharpe_variance: float | None = None
    luck_basis = "theory"
    if matrix is not None:
        stds = matrix.std(axis=1, ddof=1)
        # Range is exact where a floating-point std of identical values is
        # rounding residue, not zero.
        flat = np.flatnonzero(np.ptp(matrix, axis=1) == 0.0)
        if flat.size:
            raise ValueError(
                f"trial {int(flat[0])} has constant returns, so its Sharpe ratio is undefined; "
                "remove it or give it its real return series."
            )
        trial_sharpes = matrix.mean(axis=1) / stds
        sharpe_variance = float(np.var(trial_sharpes, ddof=1))
        luck_basis = "trials"
        if sharpe_variance == 0.0:
            notes.append(
                "The trials' Sharpe ratios are identical, so choosing among them added no "
                "luck and the deflated probability equals the undeflated one."
            )

    # The bar a track record has to clear: the benchmark, or, when several
    # strategies were tried, what the best of them would show by luck alone,
    # whichever is higher.
    hurdle_pp = bench_pp
    if n_trials > 1:
        luck_pp = expected_max_sharpe(n_trials, n, skewness, kurtosis, sharpe_variance)
        luck = luck_pp * math.sqrt(freq)
        dsr = deflated_sharpe_ratio(sharpe_pp, n_trials, n, skewness, kurtosis, sharpe_variance)
        hurdle_pp = max(bench_pp, luck_pp)
    else:
        luck = math.nan
        dsr = psr

    if abs(sharpe_pp - bench_pp) < 1e-12:
        mtrl_years = math.inf
        years_more = math.inf
        notes.append(
            "The Sharpe equals the benchmark exactly, so the minimum track record "
            "length is undefined."
        )
    elif sharpe_pp <= hurdle_pp:
        # At or below the bar: no length of this performance clears it.
        mtrl_years = math.inf
        years_more = math.inf
    else:
        mtrl_obs = min_track_record_length(sharpe_pp, hurdle_pp, confidence, skewness, kurtosis)
        mtrl_years = mtrl_obs / freq
        years_more = max(0.0, (mtrl_obs - n) / freq)

    ci_lower = ci_upper = math.nan
    if with_ci:
        from .resample import bootstrap_confidence_interval

        ci = bootstrap_confidence_interval(
            arr,
            lambda sample: _annualised_sharpe(sample, freq),
            n_samples=n_bootstrap,
            confidence=confidence,
            seed=seed,
        )
        ci_lower, ci_upper = float(ci["ci_lower"]), float(ci["ci_upper"])

    pbo = math.nan
    pbo_combinations = 0
    if matrix is not None:
        from .overfit import probability_of_backtest_overfitting

        result = probability_of_backtest_overfitting(matrix, n_splits=n_splits)
        pbo = float(result["pbo"])
        pbo_combinations = int(result["n_combinations"])

    if sharpe <= benchmark_sharpe:
        verdict = (
            "Verdict: nothing to defend; the Sharpe does not beat the benchmark."
        )
    elif not math.isnan(pbo) and pbo >= 0.5:
        verdict = (
            "Verdict: likely overfit; the in-sample winner is more often than not an "
            "out-of-sample loser."
        )
    elif n_trials > 1 and (dsr < 0.5 or math.isinf(years_more)):
        verdict = (
            "Verdict: more likely luck than skill, given how many strategies were tried."
        )
    elif years_more > 0 and n_trials > 1:
        verdict = (
            f"Verdict: not yet significant once the {n_trials} strategies tried are allowed "
            f"for; {years_more:.1f} more years of this performance are needed."
        )
    elif years_more > 0:
        verdict = (
            f"Verdict: not yet significant; {years_more:.1f} more years of this "
            "performance are needed."
        )
    else:
        verdict = (
            f"Verdict: the track record supports the Sharpe at {confidence:.0%} confidence."
        )

    if kurtosis > 6.0:
        notes.append(
            f"Kurtosis is {kurtosis:.1f} (normal is 3). The Sharpe's standard error "
            "already accounts for it, which is why the track record requirement is "
            "longer than a normal-returns rule of thumb would say."
        )

    return HonestyReport(
        n_obs=n,
        freq=freq,
        years=years,
        sharpe=sharpe,
        skewness=skewness,
        kurtosis=kurtosis,
        benchmark_sharpe=benchmark_sharpe,
        psr=float(psr),
        n_trials=n_trials,
        luck_sharpe=luck,
        dsr=float(dsr),
        min_track_record_years=mtrl_years,
        years_more_needed=years_more,
        confidence=confidence,
        sharpe_ci_lower=ci_lower,
        sharpe_ci_upper=ci_upper,
        pbo=pbo,
        pbo_combinations=pbo_combinations,
        verdict=verdict,
        notes=tuple(notes),
        luck_basis=luck_basis,
        hurdle_sharpe=hurdle_pp * math.sqrt(freq),
    )
