"""Change-point detection in financial return series.

Provides CUSUM-based and Bayesian online change-point detection
(Adams and MacKay, 2007) for identifying structural breaks in the
mean or variance of returns.

The CUSUM method is two-sided and covers both the mean (``"increase_mean"``,
``"decrease_mean"``) and the variance (``"increase_variance"``,
``"decrease_variance"``). Its alarm at index ``t`` uses only observations up to
``t``. The Bayesian method sets its prior from the whole sample, so its alarms
are retrospective.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "ChangePoint",
    "detect_changepoints",
]


@dataclass(frozen=True)
class ChangePoint:
    """A detected structural break in the return series.

    Attributes:
        index: Integer position in the series.
        date: Datetime if the input had a DatetimeIndex, else ``None``.
        confidence: A score between 0 and 1 for how far the detector was
            past its alarm level. It is not a probability. For ``"cusum"``
            it is the alarm statistic divided by twice the threshold,
            capped at 1, so it is at least 0.5 at every alarm. For
            ``"bayesian"`` it is the posterior probability mass on run
            lengths below 5 at the detection step, with a floor of 0.3.
        direction: The statistic that crossed its threshold: one of
            ``"increase_mean"``, ``"decrease_mean"``, ``"increase_variance"``
            or ``"decrease_variance"`` (CUSUM), or ``"increase_mean"`` or
            ``"decrease_mean"`` (Bayesian).
    """

    index: int
    date: object | None
    confidence: float
    direction: str

    def __repr__(self) -> str:
        loc = self.date if self.date is not None else self.index
        return (
            f"ChangePoint(loc={loc}, confidence={self.confidence:.3f}, "
            f"direction={self.direction!r})"
        )


_CUSUM_REFERENCE = 100  # most points used to estimate location and scale
_CUSUM_MIN_REFERENCE = 20  # fewest points a reference window may hold
_CUSUM_MIN_OBS = 60  # shortest series CUSUM accepts
_CUSUM_DEFAULT_PENALTY = 11.0
_BAYESIAN_DEFAULT_PENALTY = 250.0
_MAD_TO_SIGMA = 1.4826  # MAD to standard deviation for normal data
_Z_CLIP = 3.0  # standardised values are clipped here before either sum
_VARIANCE_CAP = 2.0  # largest one-step contribution to the variance CUSUM


def _cusum_reference(n: int) -> int:
    """Reference window for a series of ``n`` points: a third of it, 20 to 100."""
    return max(_CUSUM_MIN_REFERENCE, min(_CUSUM_REFERENCE, n // 3))


def _robust_location_scale(window: np.ndarray) -> tuple[float, float]:
    """Median and MAD x 1.4826 of a window."""
    loc = float(np.median(window))
    scale = float(np.median(np.abs(window - loc))) * _MAD_TO_SIGMA
    return loc, scale


def _cusum_detection(
    returns: np.ndarray,
    penalty: float,
    allowance: float = 0.5,
) -> list[tuple[int, float, str]]:
    """Two-sided tabular CUSUM for the mean and the spread (Page, 1954).

    The reference window is the first third of the series, at least 20
    and at most 100 points. Each observation is centred on the window's
    median, divided by its MAD x 1.4826 (its standard deviation when more
    than half the window is one value, which makes the MAD zero) and
    clipped to plus or minus 3, which gives ``c``. Two series are then built, each standardised by
    its own mean and standard deviation over the reference window, so
    both have mean 0 and standard deviation 1 before a break whatever the
    shape of the return distribution:

    - ``z`` from ``c``, for the mean;
    - ``w`` from ``abs(c)``, for the spread, capped at 2 so that a jump in
      the mean trips the mean statistic first.

    The mean statistics are ``C+ = max(0, C+ + z - k)`` and
    ``C- = max(0, C- - z - k)``; the spread statistics are the same
    recursions on ``w``. An alarm uses only data up to its own index, and
    none can occur inside a reference window.

    At an alarm one change point is recorded, the sums are reset, and the
    reference is re-estimated from the points after the alarm once a full
    window of them is available (nothing accumulates in between).

    Args:
        returns: Return array.
        penalty: Decision interval ``h``, in standard deviations.
        allowance: Reference value ``k``, in standard deviations.

    Returns:
        List of (index, confidence, direction) tuples.
    """
    n = len(returns)
    h, k = penalty, allowance
    reference = _cusum_reference(n)
    changepoints: list[tuple[int, float, str]] = []

    ref_start = 0
    active = False
    loc = scale = 0.0
    z_mean = w_mean = 0.0
    z_sd = w_sd = 1.0
    c_pos = c_neg = v_pos = v_neg = 0.0

    for i in range(n):
        if not active:
            if i + 1 - ref_start < reference:
                continue
            # The latest ``reference`` points, so a window that could not be
            # used (a constant stretch) slides forward and never grows.
            window = returns[i + 1 - reference:i + 1]
            loc, scale = _robust_location_scale(window)
            if scale == 0:
                # More than half the window is one value (an illiquid asset,
                # or holidays filled with zero): the MAD is 0, so use the
                # standard deviation.
                scale = float(window.std(ddof=1))
            if scale > 0:
                clipped = np.clip((window - loc) / scale, -_Z_CLIP, _Z_CLIP)
                z_mean, z_sd = float(clipped.mean()), float(clipped.std(ddof=1))
                spread = np.abs(clipped)
                w_mean, w_sd = float(spread.mean()), float(spread.std(ddof=1))
                if z_sd > 0 and w_sd > 0:
                    active = True
                    c_pos = c_neg = v_pos = v_neg = 0.0
            continue

        c = min(max((returns[i] - loc) / scale, -_Z_CLIP), _Z_CLIP)
        z = (c - z_mean) / z_sd
        w = min((abs(c) - w_mean) / w_sd, _VARIANCE_CAP)
        c_pos = max(0.0, c_pos + z - k)
        c_neg = max(0.0, c_neg - z - k)
        v_pos = max(0.0, v_pos + w - k)
        v_neg = max(0.0, v_neg - w - k)

        alarm: tuple[float, str] | None = None
        if c_pos > h:
            alarm = (c_pos, "increase_mean")
        elif c_neg > h:
            alarm = (c_neg, "decrease_mean")
        elif v_pos > h:
            alarm = (v_pos, "increase_variance")
        elif v_neg > h:
            alarm = (v_neg, "decrease_variance")

        if alarm is not None:
            stat, direction = alarm
            changepoints.append((i, min(1.0, stat / (2 * h)), direction))
            active = False
            ref_start = i + 1

    return changepoints


def _bayesian_online_detection(
    returns: np.ndarray,
    penalty: float,
) -> list[tuple[int, float, str]]:
    """Bayesian online change-point detection (Adams and MacKay, 2007).

    Implements the recursive message-passing algorithm with a
    normal-inverse-gamma conjugate prior and Student-t predictive
    distribution.

    Args:
        returns: Return array.
        penalty: Expected run length in periods (1/penalty = prior
            probability of a change at each step).

    Returns:
        List of (index, confidence, direction) tuples.
    """
    from scipy.stats import t as student_t

    n = len(returns)
    hazard = 1.0 / penalty

    # Weakly informative prior: use data scale for beta0
    data_var = max(np.var(returns), 1e-15)
    mu0 = float(np.mean(returns))
    kappa0 = 0.01  # weak prior on mean
    alpha0 = 0.01  # weak prior on variance
    beta0 = data_var * alpha0  # centres prior variance near data variance

    max_rl = n + 1
    run_probs = np.zeros(max_rl)
    run_probs[0] = 1.0

    muN = np.zeros(max_rl) + mu0
    kappaN = np.zeros(max_rl) + kappa0
    alphaN = np.zeros(max_rl) + alpha0
    betaN = np.zeros(max_rl) + beta0

    map_run_lengths = np.zeros(n, dtype=int)
    changepoints: list[tuple[int, float, str]] = []

    # Track segment means for direction detection
    segment_start = 0

    for t in range(n):
        x = returns[t]

        # Student-t predictive distribution
        df = 2 * alphaN[:t + 1]
        pred_scale = np.sqrt(betaN[:t + 1] * (kappaN[:t + 1] + 1) / (
            alphaN[:t + 1] * kappaN[:t + 1]
        ))
        pred_scale = np.maximum(pred_scale, 1e-15)
        df = np.maximum(df, 0.01)

        pred_probs = student_t.pdf(x, df=df, loc=muN[:t + 1], scale=pred_scale)
        pred_probs = np.maximum(pred_probs, 1e-300)

        growth = run_probs[:t + 1] * pred_probs * (1 - hazard)
        cp = np.sum(run_probs[:t + 1] * pred_probs * hazard)

        new_probs = np.zeros(max_rl)
        new_probs[0] = cp
        new_probs[1:t + 2] = growth
        evidence = new_probs[:t + 2].sum()
        if evidence > 0:
            new_probs[:t + 2] /= evidence
        run_probs = new_probs

        # Update sufficient statistics
        old_mu = muN[:t + 1].copy()
        old_kappa = kappaN[:t + 1].copy()
        old_alpha = alphaN[:t + 1].copy()
        old_beta = betaN[:t + 1].copy()

        new_kappaN_vals = old_kappa + 1
        new_muN_vals = (old_kappa * old_mu + x) / new_kappaN_vals
        new_alphaN_vals = old_alpha + 0.5
        new_betaN_vals = (
            old_beta
            + 0.5 * old_kappa * (x - old_mu) ** 2 / new_kappaN_vals
        )

        # Shift: index r+1 gets the updated stats from run length r
        new_muN = np.zeros(max_rl) + mu0
        new_kappaN = np.zeros(max_rl) + kappa0
        new_alphaN = np.zeros(max_rl) + alpha0
        new_betaN = np.zeros(max_rl) + beta0

        new_muN[1:t + 2] = new_muN_vals
        new_kappaN[1:t + 2] = new_kappaN_vals
        new_alphaN[1:t + 2] = new_alphaN_vals
        new_betaN[1:t + 2] = new_betaN_vals

        muN = new_muN
        kappaN = new_kappaN
        alphaN = new_alphaN
        betaN = new_betaN

        map_rl = int(np.argmax(run_probs[:t + 2]))
        map_run_lengths[t] = map_rl

        # Detect: MAP run length drops significantly
        if t > 10 and map_run_lengths[t] < 5 and map_run_lengths[t - 1] > 10:
            prev_mean = float(np.mean(returns[segment_start:t]))
            # Estimate new segment mean from recent observations
            confidence = min(1.0, float(
                np.sum(run_probs[:5]) / max(np.sum(run_probs[:t + 2]), 1e-15)
            ))
            direction = (
                "increase_mean" if x > prev_mean
                else "decrease_mean"
            )
            changepoints.append((t, max(confidence, 0.3), direction))
            segment_start = t

    return changepoints


def detect_changepoints(
    returns: np.ndarray | pd.Series,
    method: str = "cusum",
    penalty: float | None = None,
    *,
    allowance: float = 0.5,
) -> list[ChangePoint]:
    """Detect structural breaks in a return series.

    ``"cusum"`` is the two-sided tabular CUSUM (Page, 1954; Montgomery's
    formulation), run on the mean and on the spread. The reference window
    is the first third of the series, at least 20 and at most 100 points.
    Returns are centred on its median, divided by its MAD x 1.4826 and
    clipped to plus or minus 3. That series, and its absolute value, are
    each standardised by their own mean and standard deviation over the
    reference window, giving ``z`` for the mean and ``w`` for the spread
    (``w`` is capped at 2). Both have mean 0 and standard deviation 1
    before a break whether returns are normal or fat-tailed. The sums
    ``C+ = max(0, C+ + z - k)`` and ``C- = max(0, C- - z - k)``, and the
    same pair on ``w``, raise an alarm when any passes ``h``. At an alarm
    one change point is recorded and the sums are reset; the reference is
    re-estimated from the points that follow, during which nothing
    accumulates. An alarm uses only data up to its own index (and, below
    300 points, the length of the series, which sets the window), and none
    can occur inside a reference window. A large change in spread can trip a
    mean statistic first, so ``direction`` reports the statistic that
    crossed.

    ``"bayesian"`` is Bayesian online change-point detection (Adams and
    MacKay, 2007). Its prior is set from the whole series, so its alarms
    are retrospective.

    Args:
        returns: Simple periodic returns.
        method: Detection algorithm: ``"cusum"`` or ``"bayesian"``.
        penalty: Sensitivity parameter; larger means fewer detections.
            If ``None``, a default is chosen per method. For ``"cusum"``
            the default is 11.0 and the number is the decision interval
            ``h`` in standard deviations. For ``"bayesian"`` the default is
            250.0 and the number is the expected run length in periods
            (the hazard rate is ``1 / penalty``). An explicit value keeps
            that meaning.
        allowance: CUSUM only. The reference value ``k`` in standard
            deviations; shifts smaller than this are not accumulated.
            Defaults to 0.5, which is tuned for a shift of one standard
            deviation.

    Returns:
        List of ``ChangePoint`` dataclasses sorted by index. The
        ``confidence`` of each is a score, not a probability; see
        :class:`ChangePoint`.

    Raises:
        ValueError: On unknown method, a non-positive ``penalty``, a
            negative ``allowance``, returns containing NaN or infinite
            values, or fewer than 60 observations with ``"cusum"``.

    Notes:
        Before QuantLite 1.13 both methods defaulted to ``penalty=5``. For
        CUSUM, which then had no allowance and used the whole-sample mean
        and standard deviation, that gave about 25 change points on every
        500-point series with no break and 82 for one 5-sigma mean shift.
        For the Bayesian method it meant a break expected every 5 periods,
        and 83% of series with no break raised an alarm. The textbook
        threshold of 5 does not suit a 500-point series even when the mean
        and standard deviation are known: its in-control average run length
        is about 470 periods, so about two series in three would alarm.
        With the default of 11, measured on series with no break: about 3%
        of 500-point series raise an alarm, whether normal or Student-t
        with 3 or 4 degrees of freedom, and about 15% of 2,500-point
        series. A break at the midpoint of a 500-point series is found in
        every case for a mean shift of one standard deviation or a
        doubling of volatility, and in about 80% of cases for a rise of
        half in volatility.
        A series in which most returns are exactly zero (an illiquid asset,
        or holidays filled with zero) is harder: with 60% zeros a tripling of
        volatility is found in about three cases in four.
    """
    dates = (
        returns.index
        if isinstance(returns, pd.Series) and isinstance(returns.index, pd.DatetimeIndex)
        else None
    )
    arr = np.asarray(returns, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            "returns contain NaN or infinite values; drop or fill them first."
        )

    if method not in ("cusum", "bayesian"):
        raise ValueError(
            f"Unknown method: {method}. Use 'cusum' or 'bayesian'."
        )
    if penalty is None:
        penalty = _CUSUM_DEFAULT_PENALTY if method == "cusum" else _BAYESIAN_DEFAULT_PENALTY
    if penalty <= 0:
        raise ValueError(f"penalty must be positive, got {penalty}.")
    if method == "bayesian" and penalty <= 1:
        raise ValueError(
            f"penalty is the expected run length for 'bayesian' and must exceed 1, got {penalty}."
        )
    if allowance < 0:
        raise ValueError(f"allowance must not be negative, got {allowance}.")

    if method == "cusum":
        if len(arr) < _CUSUM_MIN_OBS:
            raise ValueError(
                f"'cusum' needs at least {_CUSUM_MIN_OBS} observations, got {len(arr)}: "
                f"{_CUSUM_MIN_REFERENCE} to set the reference level and the rest to watch."
            )
        raw = _cusum_detection(arr, penalty, allowance)
    else:
        raw = _bayesian_online_detection(arr, penalty)

    result: list[ChangePoint] = []
    for idx, conf, direction in raw:
        date = dates[idx] if dates is not None else None
        result.append(ChangePoint(
            index=idx, date=date, confidence=conf, direction=direction,
        ))

    return sorted(result, key=lambda cp: cp.index)
