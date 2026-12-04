"""The QuantLite Score engine.

Combines the library's strategy forensics, bootstrap resampling, and tail
risk metrics into a single deterministic 0-100 score with a letter grade.
The methodology is open, versioned (``QLS-1.1`` is current; ``QLS-1.0``
stays computable), and documented in ``docs/score.md``. Same inputs,
same parameters, same methodology version: same score, grade,
components and flags, in every library version that computes it.

Components and weights (QLS-1.0 and QLS-1.1):

- **skill (35%):** Deflated Sharpe Ratio. The probability the observed
  Sharpe is genuine after accounting for how many strategies were tried.
- **robustness (20%):** 5th percentile of the bootstrapped annualised
  Sharpe distribution, mapped through a logistic squash. Rewards edges
  that survive resampling, not point estimates.
- **tail (20%):** Maximum drawdown and CVaR(95%), blended. Punishes
  strategies that win small and lose catastrophically.
- **consistency (15%):** Fraction of rolling windows with positive mean
  return. Rewards edges that show up throughout the record.
- **sufficiency (10%):** Track record length relative to the Minimum
  Track Record Length for the observed Sharpe.

Integrity flags cap the composite: any critical flag caps the score at
40, any warning at 70. The flags travel with the artifact, so a capped
score is always explainable.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from .. import __version__ as _library_version
from ..metrics import annualised_return, annualised_volatility, sharpe_ratio
from ..resample import stationary_bootstrap
from ..risk.metrics import cvar
from ._methodology import (
    CURRENT_METHODOLOGY,
    QLS_1_0,
    SUPPORTED_METHODOLOGIES,
    check_methodology,
)
from ._qls1 import qls1_deflated_sharpe_ratio, qls1_min_track_record_length
from .artifact import ScoreArtifact, input_digest
from .integrity import (
    CRITICAL,
    MIN_OBSERVATIONS,
    WARNING,
    ZERO_VARIANCE_EPS,
    IntegrityFlag,
    validate_track_record,
)

__all__ = [
    "METHODOLOGY_VERSION",
    "SUPPORTED_METHODOLOGIES",
    "DEFAULT_SEED",
    "COMPONENT_WEIGHTS",
    "ScoreResult",
    "compute_score",
    "verify_artifact",
]

METHODOLOGY_VERSION = CURRENT_METHODOLOGY
DEFAULT_SEED = 1729
DEFAULT_BOOTSTRAP_SAMPLES = 1000

COMPONENT_WEIGHTS: dict[str, float] = {
    "skill": 0.35,
    "robustness": 0.20,
    "tail": 0.20,
    "consistency": 0.15,
    "sufficiency": 0.10,
}

# Score caps applied when integrity flags are present.
CRITICAL_FLAG_CAP = 40.0
WARNING_FLAG_CAP = 70.0

# Component calibration constants (frozen; the same in QLS-1.0 and QLS-1.1).
ROBUSTNESS_LOGISTIC_SLOPE = 1.2
TAIL_DRAWDOWN_FLOOR = 0.50      # drawdowns at or beyond -50% score zero
TAIL_CVAR_FLOOR = 0.80          # annualised-unit CVaR at or beyond 80% scores zero
TAIL_DRAWDOWN_WEIGHT = 0.6
TAIL_CVAR_WEIGHT = 0.4
CONSISTENCY_MIN_WINDOW = 20
SUFFICIENCY_FLOOR_YEARS = 1.0

GRADE_BANDS: tuple[tuple[float, str], ...] = (
    (90.0, "A+"),
    (80.0, "A"),
    (65.0, "B"),
    (50.0, "C"),
    (35.0, "D"),
    (0.0, "F"),
)


@dataclass(frozen=True)
class ScoreResult:
    """Result of a QuantLite Score computation.

    Attributes
    ----------
    score : float
        Composite score in [0, 100], after integrity caps.
    grade : str
        Letter grade: A+, A, B, C, D, or F.
    components : dict
        Component scores in [0, 100] before weighting.
    metrics : dict
        Supporting raw metrics (annualised Sharpe, max drawdown, etc.).
        A metric that is not defined for the record (the Sharpe ratio
        of a constant series) is ``None``.
    flags : tuple of IntegrityFlag
        Integrity findings on the track record.
    artifact : ScoreArtifact
        Portable, hashable record of this computation.
    """

    score: float
    grade: str
    components: dict[str, float]
    metrics: dict[str, float | None]
    flags: tuple[IntegrityFlag, ...]
    artifact: ScoreArtifact


def _sharpe_ratio_before_1_13(arr: np.ndarray, freq: int) -> float:
    """The ``sharpe_ratio`` metric as QuantLite wrote it before 1.13.

    Before 1.13 the library's Sharpe ratio was the compound annual return
    over the annualised volatility. It is kept here, and only here, so
    that the metrics of an artifact issued by an earlier release can be
    checked against the definition they were written with.
    """
    volatility = float(np.std(arr, ddof=1) * np.sqrt(freq))
    if volatility == 0:
        return float("nan")
    growth = float(np.prod(1.0 + arr))
    return float((growth ** (freq / len(arr)) - 1.0) / volatility)


def _issued_before_1_13(library_version: str) -> bool:
    """Whether a library version string names a release before 1.13."""
    parts = library_version.split(".")
    try:
        return (int(parts[0]), int(parts[1])) < (1, 13)
    except (IndexError, ValueError):
        return False


def _defined(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def _metrics_agree(artifact: ScoreArtifact, recomputed: ScoreResult, arr: np.ndarray) -> bool:
    """Whether an artifact's supporting metrics equal the recomputed ones.

    Every metric that has a value on both sides must match exactly. The
    Sharpe ratio of an artifact issued before 1.13 is compared with the
    definition of that time. A metric that is undefined on either side
    (``None``, or the ``NaN`` earlier releases wrote) is not compared: an
    absent number cannot mislead.
    """
    for name, issued in artifact.metrics.items():
        if name not in recomputed.metrics:
            return False
        expected = recomputed.metrics[name]
        if name == "sharpe_ratio" and _issued_before_1_13(artifact.library_version):
            expected = round(_sharpe_ratio_before_1_13(arr, artifact.freq), 6)
        if _defined(issued) and _defined(expected) and issued != expected:
            return False
    return True


def _grade(score: float) -> str:
    """Map a composite score to a letter grade.

    Parameters
    ----------
    score : float
        Composite score in [0, 100].

    Returns
    -------
    str
        Letter grade.
    """
    for threshold, grade in GRADE_BANDS:
        if score >= threshold:
            return grade
    return "F"


def _max_drawdown(arr: np.ndarray, methodology: str = CURRENT_METHODOLOGY) -> float:
    """Maximum drawdown as a negative fraction.

    Parameters
    ----------
    arr : numpy.ndarray
        Return series.
    methodology : str
        Methodology version. From QLS-1.1 the running peak starts at the
        record's starting value of 1, so a loss in the first period
        counts. QLS-1.0 started it at the value after the first period.

    Returns
    -------
    float
        Maximum drawdown (e.g. -0.25 for a 25% drawdown).
    """
    cum = np.cumprod(1.0 + arr)
    if methodology != QLS_1_0:
        cum = np.concatenate(([1.0], cum))
    roll_max = np.maximum.accumulate(cum)
    dd = (cum - roll_max) / roll_max
    return float(dd.min()) if len(dd) else 0.0


def _annualised_sharpe(arr: np.ndarray, freq: int) -> float:
    """Annualised Sharpe ratio of a returns array.

    Parameters
    ----------
    arr : numpy.ndarray
        Return series.
    freq : int
        Periods per year.

    Returns
    -------
    float
        Annualised Sharpe, or 0.0 if volatility is zero.
    """
    if len(arr) < 2:
        return 0.0
    std = float(np.std(arr, ddof=1))
    if std < ZERO_VARIANCE_EPS:
        return 0.0
    return float(np.mean(arr) / std * math.sqrt(freq))


def _skill_component(arr: np.ndarray, n_trials: int) -> tuple[float, float]:
    """Skill component: Deflated Sharpe Ratio scaled to [0, 100].

    Parameters
    ----------
    arr : numpy.ndarray
        Return series.
    n_trials : int
        Number of strategy trials conducted.

    Returns
    -------
    tuple of float
        ``(component_score, dsr)``.
    """
    n = len(arr)
    std = float(np.std(arr, ddof=1))
    per_period_sharpe = float(np.mean(arr)) / std if std > ZERO_VARIANCE_EPS else 0.0
    centred = arr - np.mean(arr)
    skewness = float(np.mean(centred**3) / std**3) if std > ZERO_VARIANCE_EPS else 0.0
    kurt = float(np.mean(centred**4) / std**4) if std > ZERO_VARIANCE_EPS else 3.0
    dsr = qls1_deflated_sharpe_ratio(
        per_period_sharpe, n_trials=n_trials, n_obs=n,
        skewness=skewness, kurtosis=kurt,
    )
    return dsr * 100.0, dsr


def _robustness_component(
    arr: np.ndarray, freq: int, n_bootstrap: int, seed: int,
) -> tuple[float, float]:
    """Robustness component: bootstrapped 5th percentile Sharpe, squashed.

    Parameters
    ----------
    arr : numpy.ndarray
        Return series.
    freq : int
        Periods per year.
    n_bootstrap : int
        Number of stationary bootstrap samples.
    seed : int
        Random seed.

    Returns
    -------
    tuple of float
        ``(component_score, sharpe_p5)``.
    """
    block = max(1, int(math.sqrt(len(arr))))
    samples = stationary_bootstrap(arr, block, n_samples=n_bootstrap, seed=seed)
    sharpes = np.array([_annualised_sharpe(samples[i], freq) for i in range(n_bootstrap)])
    sharpe_p5 = float(np.percentile(sharpes, 5))
    component = 100.0 / (1.0 + math.exp(-ROBUSTNESS_LOGISTIC_SLOPE * sharpe_p5))
    return component, sharpe_p5


def _tail_component(
    arr: np.ndarray, freq: int, methodology: str = CURRENT_METHODOLOGY,
) -> tuple[float, float, float]:
    """Tail component: blended drawdown and CVaR(95%) penalty.

    Parameters
    ----------
    arr : numpy.ndarray
        Return series.
    freq : int
        Periods per year.
    methodology : str
        Methodology version; decides where the drawdown starts.

    Returns
    -------
    tuple of float
        ``(component_score, max_drawdown, cvar_95)``.
    """
    max_dd = _max_drawdown(arr, methodology)
    cvar_95 = float(cvar(arr, alpha=0.05))
    dd_score = max(0.0, 1.0 - abs(max_dd) / TAIL_DRAWDOWN_FLOOR)
    cvar_annual_unit = abs(cvar_95) * math.sqrt(freq)
    cvar_score = max(0.0, 1.0 - cvar_annual_unit / TAIL_CVAR_FLOOR)
    component = (TAIL_DRAWDOWN_WEIGHT * dd_score + TAIL_CVAR_WEIGHT * cvar_score) * 100.0
    return component, max_dd, cvar_95


def _consistency_component(arr: np.ndarray, freq: int) -> tuple[float, float]:
    """Consistency component: share of rolling windows with positive mean.

    Window length is one quarter (freq // 4, floored at 20), stepped by a
    third of the window, so windows overlap but the count stays small and
    deterministic.

    Parameters
    ----------
    arr : numpy.ndarray
        Return series.
    freq : int
        Periods per year.

    Returns
    -------
    tuple of float
        ``(component_score, positive_window_fraction)``.
    """
    window = max(CONSISTENCY_MIN_WINDOW, freq // 4)
    n = len(arr)
    if n < window:
        fraction = float(np.mean(arr) > 0)
        return fraction * 100.0, fraction
    step = max(1, window // 3)
    means = [float(np.mean(arr[s: s + window])) for s in range(0, n - window + 1, step)]
    fraction = float(np.mean([m > 0 for m in means]))
    return fraction * 100.0, fraction


def _sufficiency_component(arr: np.ndarray, freq: int) -> tuple[float, float]:
    """Sufficiency component: record length versus the Minimum Track Record Length.

    A non-positive Sharpe scores zero: no amount of history makes a
    non-positive edge sufficient. Otherwise the score is the ratio of
    observations to MinTRL (floored at one year), capped at 100.

    Parameters
    ----------
    arr : numpy.ndarray
        Return series.
    freq : int
        Periods per year.

    Returns
    -------
    tuple of float
        ``(component_score, min_trl)``. ``min_trl`` is ``inf`` when the
        Sharpe is non-positive.
    """
    n = len(arr)
    std = float(np.std(arr, ddof=1))
    per_period_sharpe = float(np.mean(arr)) / std if std > ZERO_VARIANCE_EPS else 0.0
    if per_period_sharpe <= 0:
        return 0.0, float("inf")
    centred = arr - np.mean(arr)
    skewness = float(np.mean(centred**3) / std**3)
    kurt = float(np.mean(centred**4) / std**4)
    min_trl = qls1_min_track_record_length(
        per_period_sharpe, benchmark_sharpe=0.0,
        skewness=skewness, kurtosis=kurt,
    )
    floor = freq * SUFFICIENCY_FLOOR_YEARS
    ratio = n / max(min_trl, floor)
    return min(1.0, ratio) * 100.0, float(min_trl)


def compute_score(
    returns: np.ndarray | Sequence[float],
    n_trials: int = 1,
    freq: int = 252,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_SEED,
    *,
    methodology: str = METHODOLOGY_VERSION,
) -> ScoreResult:
    """Compute the QuantLite Score for a track record.

    The computation is deterministic: the same returns, parameters and
    methodology version always produce the same score, grade, components
    and flags, in every library version that computes that methodology.

    Parameters
    ----------
    returns : array-like
        Simple periodic returns of the strategy or trader.
    n_trials : int
        Number of strategy variants tried before this track record was
        selected (default 1). Understating this inflates the skill
        component; verification services should require it to be logged.
    freq : int
        Periods per year (default 252 for daily returns).
    n_bootstrap : int
        Number of stationary bootstrap samples for the robustness
        component (default 1000).
    seed : int
        Random seed for all stochastic steps (default 1729).
    methodology : str
        Methodology version to score under (default the current one,
        ``"QLS-1.1"``). ``"QLS-1.0"`` scores as first published; it is
        what :func:`verify_artifact` uses for an artifact issued under
        QLS-1.0.

    Returns
    -------
    ScoreResult
        Composite score, grade, components, metrics, integrity flags,
        and a verifiable artifact.

    Raises
    ------
    ValueError
        If the series is shorter than 30 observations or contains
        non-finite values, if ``n_trials``, ``freq`` or ``n_bootstrap``
        is below 1, or if ``methodology`` is not a version this library
        computes.

    Notes
    -----
    Before QuantLite 1.13 there was one methodology, QLS-1.0, and the
    default is now QLS-1.1, which corrects two things. The drawdown is
    measured from the record's starting value: under QLS-1.0 a record
    that opened with a 20% loss reported a maximum drawdown of 0.9%, and
    under QLS-1.1 it reports 20.4%. And the ``start_date_sensitivity``
    flag needs the opening stretch to have beaten the rest by more than
    chance (see :func:`~quantlite.score.integrity.validate_track_record`).
    The score is the same under both unless the record's deepest
    drawdown begins at its very start (2.5% of three-year records of
    noise) or it carried that flag. Pass ``methodology="QLS-1.0"`` for
    the old numbers.

    Also before 1.13, a metric that was not defined (the Sharpe ratio of
    a constant series) was written into the artifact as ``NaN``, which
    is not valid JSON; it is now ``None`` (``null`` in the JSON).
    """
    check_methodology(methodology)
    arr = np.asarray(returns, dtype=float)
    if len(arr) < MIN_OBSERVATIONS:
        raise ValueError(
            f"Need at least {MIN_OBSERVATIONS} observations to score, got {len(arr)}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Returns contain NaN or infinite values.")
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1.")
    if freq < 1:
        raise ValueError(f"freq must be at least 1 period a year, got {freq}.")
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be at least 1, got {n_bootstrap}.")

    flags = validate_track_record(arr, freq=freq, methodology=methodology)

    skill, dsr = _skill_component(arr, n_trials)
    robustness, sharpe_p5 = _robustness_component(arr, freq, n_bootstrap, seed)
    tail, max_dd, cvar_95 = _tail_component(arr, freq, methodology)
    consistency, positive_fraction = _consistency_component(arr, freq)
    sufficiency, min_trl = _sufficiency_component(arr, freq)

    components = {
        "skill": round(skill, 6),
        "robustness": round(robustness, 6),
        "tail": round(tail, 6),
        "consistency": round(consistency, 6),
        "sufficiency": round(sufficiency, 6),
    }

    composite = sum(COMPONENT_WEIGHTS[name] * value for name, value in components.items())

    severities = {f.severity for f in flags}
    if CRITICAL in severities:
        composite = min(composite, CRITICAL_FLAG_CAP)
    elif WARNING in severities:
        composite = min(composite, WARNING_FLAG_CAP)

    composite = round(float(np.clip(composite, 0.0, 100.0)), 6)
    grade = _grade(composite)

    raw_metrics = {
        "annualised_return": round(annualised_return(arr, freq=freq), 6),
        "annualised_volatility": round(annualised_volatility(arr, freq=freq), 6),
        "sharpe_ratio": round(sharpe_ratio(arr, freq=freq), 6),
        "deflated_sharpe_ratio": round(dsr, 6),
        "bootstrap_sharpe_p5": round(sharpe_p5, 6),
        "max_drawdown": round(max_dd, 6),
        "cvar_95": round(cvar_95, 6),
        "positive_window_fraction": round(positive_fraction, 6),
        "min_track_record_length": round(min_trl, 6) if math.isfinite(min_trl) else -1.0,
    }
    # A metric with no defined value is recorded as None, never as NaN or
    # infinity, so the artifact is valid JSON for any parser.
    metrics: dict[str, float | None] = {
        name: (float(value) if math.isfinite(value) else None)
        for name, value in raw_metrics.items()
    }
    # A record with no variation has no Sharpe ratio. The integrity check
    # and the components use ZERO_VARIANCE_EPS, so the metric does too:
    # rounding in a constant series must not turn into a ratio of 1e16.
    if float(np.std(arr, ddof=1)) < ZERO_VARIANCE_EPS:
        metrics["sharpe_ratio"] = None

    artifact = ScoreArtifact(
        methodology_version=methodology,
        library_version=_library_version,
        input_digest=input_digest(arr),
        n_obs=len(arr),
        freq=freq,
        n_trials=n_trials,
        n_bootstrap=n_bootstrap,
        seed=seed,
        score=composite,
        grade=grade,
        components=components,
        metrics=metrics,
        flags=flags,
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    return ScoreResult(
        score=composite,
        grade=grade,
        components=components,
        metrics=metrics,
        flags=flags,
        artifact=artifact,
    )


def verify_artifact(
    artifact: ScoreArtifact | str,
    returns: np.ndarray | Sequence[float],
) -> bool:
    """Independently verify a score artifact against the original returns.

    Recomputes the score under the methodology version and with the
    parameters recorded in the artifact, and confirms (a) the artifact's
    content hash matches its fields, (b) the input digest matches the
    supplied returns, (c) the recomputed score, grade, components and
    integrity flags equal the artifact's exactly, and (d) so does every
    supporting metric that has a value.

    The library version that issued the artifact does not have to be the
    one verifying it: an artifact issued under QLS-1.0 by QuantLite
    1.12.0 verifies under this version, because the methodology's
    formulas are frozen. One supporting metric has changed its
    definition since: the Sharpe ratio, in 1.13. For an artifact issued
    by an earlier release it is checked against the definition of that
    time, so a false number fails whichever release wrote it.

    The artifact states its methodology version, and a score is only as
    current as that version: read ``artifact.methodology_version``
    beside the verdict. QLS-1.0 stays verifiable so that issued scores
    stand; new scores are issued under the current version.

    Parameters
    ----------
    artifact : ScoreArtifact or str
        The artifact, or its JSON representation.
    returns : array-like
        The original return series the artifact claims to score.

    Returns
    -------
    bool
        True if the artifact is authentic and reproducible. False also
        when its recorded parameters are ones no score can be computed
        with (a bootstrap count of zero, say).

    Raises
    ------
    ValueError
        If the artifact was issued under a methodology version this
        library does not compute, so it cannot be checked either way.

    Notes
    -----
    Before QuantLite 1.13 the verdict also required the recomputed
    artifact's content hash to match, and that hash covers the library
    version, so every artifact failed verification after any release
    even when its score reproduced to the last digit.
    """
    if isinstance(artifact, str):
        artifact = ScoreArtifact.from_json(artifact)

    if not artifact.is_internally_consistent():
        return False
    if artifact.input_digest != input_digest(returns):
        return False

    methodology = check_methodology(artifact.methodology_version)
    try:
        recomputed = compute_score(
            returns,
            n_trials=artifact.n_trials,
            freq=artifact.freq,
            n_bootstrap=artifact.n_bootstrap,
            seed=artifact.seed,
            methodology=methodology,
        )
    except ValueError:
        # Parameters no score can be computed with: not an artifact this
        # library issued.
        return False
    return (
        recomputed.score == artifact.score
        and recomputed.grade == artifact.grade
        and recomputed.components == artifact.components
        and recomputed.flags == artifact.flags
        and recomputed.artifact.n_obs == artifact.n_obs
        and _metrics_agree(artifact, recomputed, np.asarray(returns, dtype=float))
    )
