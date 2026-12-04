"""Hidden Markov Model regime detection.

Provides Gaussian HMM-based regime identification for financial
returns. Detects distinct market regimes (e.g. calm, volatile, crisis)
by fitting a Hidden Markov Model to the return series.

Requires ``hmmlearn`` as an optional dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "RegimeModel",
    "fit_regime_model",
    "predict_regimes",
    "regime_probabilities",
    "select_n_regimes",
]


def _check_hmmlearn() -> None:
    """Raise a helpful ImportError if hmmlearn is not installed."""
    try:
        import hmmlearn  # noqa: F401
    except ImportError:
        raise ImportError(
            "hmmlearn is required for HMM regime detection. "
            "Install it with: pip install hmmlearn"
        ) from None


@dataclass(frozen=True)
class RegimeModel:
    """Fitted Hidden Markov Model for regime detection.

    Attributes:
        means: Mean return per regime, shape ``(n_regimes,)``.
        variances: Variance per regime, shape ``(n_regimes,)``.
        transition_matrix: Row-stochastic transition matrix,
            shape ``(n_regimes, n_regimes)``.
        stationary_distribution: Long-run regime probabilities.
        regime_labels: Viterbi-decoded regime sequence. Each label is
            decoded with the whole sample, so the label for period ``t``
            uses observations after ``t``.
        log_likelihood: Model log-likelihood.
        aic: Akaike Information Criterion.
        bic: Bayesian Information Criterion.
        n_regimes: Number of regimes.
        hmm: The underlying fitted hmmlearn model.
    """

    means: np.ndarray
    variances: np.ndarray
    transition_matrix: np.ndarray
    stationary_distribution: np.ndarray
    regime_labels: np.ndarray
    log_likelihood: float
    aic: float
    bic: float
    n_regimes: int = field(default=2)
    hmm: Any = field(default=None, repr=False)

    def __repr__(self) -> str:
        return (
            f"RegimeModel(n_regimes={self.n_regimes}, "
            f"AIC={self.aic:.2f}, BIC={self.bic:.2f})"
        )


def _compute_stationary(trans_mat: np.ndarray) -> np.ndarray:
    """Compute the stationary distribution of a transition matrix.

    Solves pi @ T = pi with sum(pi) = 1 via eigendecomposition.

    Args:
        trans_mat: Row-stochastic transition matrix.

    Returns:
        Stationary distribution vector.
    """
    evals, evecs = np.linalg.eig(trans_mat.T)
    # Find eigenvector for eigenvalue closest to 1
    idx = np.argmin(np.abs(evals - 1.0))
    pi = np.real(evecs[:, idx])
    pi = pi / pi.sum()
    return np.asarray(np.abs(pi))


def fit_regime_model(
    returns: np.ndarray | pd.Series,
    n_regimes: int = 2,
    rng_seed: int | None = None,
) -> RegimeModel:
    """Fit a Gaussian HMM to a return series.

    State 0 is the state with the lowest mean. The underlying hmmlearn
    object is re-ordered to match, so ``predict_regimes`` and
    ``regime_probabilities`` use the same order as the attributes of the
    returned model.

    The fit uses the whole sample, so ``regime_labels`` (the Viterbi path)
    for period ``t`` depends on observations after ``t``. It describes the
    past; it is not a signal that was available at the time. For a live
    signal use :class:`quantlite.regimes.online.OnlineRegimeDetector`,
    whose probabilities use only data up to the latest observation.

    Args:
        returns: Simple periodic returns.
        n_regimes: Number of hidden states.
        rng_seed: Seed for reproducibility.

    Returns:
        A ``RegimeModel`` dataclass with fitted parameters.

    Raises:
        ValueError: If the returns contain NaN or infinite values, or are
            constant.

    Notes:
        Before QuantLite 1.13 the returned model kept hmmlearn's own state
        order, so ``predict_regimes`` disagreed with ``regime_labels`` on
        every observation for most seeds. hmmlearn's default variance prior
        (0.01) and floor (0.001) were also absolute numbers: on daily
        returns with a calm-state volatility of 0.6% the fitted variance
        was 4.32e-5 against 3.52e-5 from the same data in percent units, 23%
        too high. The prior and floor are now 1e-2 and 1e-3 times the
        sample variance, so the fit does not depend on the units of the data.
    """
    _check_hmmlearn()
    from hmmlearn.hmm import GaussianHMM

    arr = np.asarray(returns, dtype=float).reshape(-1, 1)
    n_obs = arr.shape[0]
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            "returns contain NaN or infinite values; drop or fill them before fitting."
        )
    if n_obs > 0 and np.ptp(arr) == 0:
        raise ValueError("returns are constant, so no regimes can be fitted.")

    sample_var = float(np.var(arr, ddof=1)) if n_obs > 1 else 0.0
    model = GaussianHMM(
        n_components=n_regimes,
        covariance_type="diag",
        covars_prior=1e-2 * sample_var,
        min_covar=1e-3 * sample_var,
        n_iter=200,
        random_state=rng_seed,
        tol=1e-6,
    )
    model.fit(arr)

    # Sort regimes by mean (lowest mean = regime 0, typically "crisis") and
    # put the hmmlearn object into the same order, so everything built on it
    # (predict, predict_proba, score) agrees with this model.
    order = np.argsort(model.means_.flatten())
    model.startprob_ = np.asarray(model.startprob_)[order]
    model.transmat_ = np.asarray(model.transmat_)[np.ix_(order, order)]
    model.means_ = np.asarray(model.means_)[order]
    model.covars_ = np.asarray(model._covars_)[order]

    means = model.means_.flatten()
    variances = model.covars_.flatten()
    trans_mat = model.transmat_
    stationary = _compute_stationary(trans_mat)
    labels = model.predict(arr)
    ll = float(model.score(arr))

    # AIC / BIC
    n_params = n_regimes**2 + 2 * n_regimes - 1
    aic = 2 * n_params - 2 * ll
    bic = n_params * np.log(n_obs) - 2 * ll

    return RegimeModel(
        means=means,
        variances=variances,
        transition_matrix=trans_mat,
        stationary_distribution=stationary,
        regime_labels=labels,
        log_likelihood=ll,
        aic=aic,
        bic=bic,
        n_regimes=n_regimes,
        hmm=model,
    )


def predict_regimes(
    model: RegimeModel,
    returns: np.ndarray | pd.Series,
) -> np.ndarray:
    """Predict the most likely regime sequence via Viterbi decoding.

    The path is the most likely one given the whole sample, so the label
    for period ``t`` uses observations after ``t``. It is not a live signal.
    For one, use the filtered probabilities of
    :class:`quantlite.regimes.online.OnlineRegimeDetector`, which use only
    past data.

    Args:
        model: A fitted ``RegimeModel``.
        returns: Return series to decode.

    Returns:
        Array of regime labels.
    """
    _check_hmmlearn()
    arr = np.asarray(returns, dtype=float).reshape(-1, 1)
    return np.asarray(model.hmm.predict(arr))


def regime_probabilities(
    model: RegimeModel,
    returns: np.ndarray | pd.Series,
) -> np.ndarray:
    """Compute per-observation regime probabilities via forward-backward.

    These are smoothed probabilities: the row for period ``t`` uses the
    whole sample, including observations after ``t``. They are not a live
    signal. For one, use the filtered probabilities of
    :class:`quantlite.regimes.online.OnlineRegimeDetector`, which use only
    past data.

    Args:
        model: A fitted ``RegimeModel``.
        returns: Return series.

    Returns:
        Array of shape ``(n_obs, n_regimes)`` with posterior
        regime probabilities.
    """
    _check_hmmlearn()
    arr = np.asarray(returns, dtype=float).reshape(-1, 1)
    return np.asarray(model.hmm.predict_proba(arr))


def select_n_regimes(
    returns: np.ndarray | pd.Series,
    max_regimes: int = 4,
    rng_seed: int | None = None,
) -> RegimeModel:
    """Select the optimal number of regimes by BIC.

    Fits models with 2 through ``max_regimes`` states and returns
    the one with the lowest BIC.

    Args:
        returns: Simple periodic returns.
        max_regimes: Maximum number of regimes to test. At least 2.
        rng_seed: Seed for reproducibility.

    Returns:
        The best ``RegimeModel`` by BIC.

    Raises:
        ValueError: If ``max_regimes`` is below 2.
        RuntimeError: If every fit fails. The message lists the reason
            for each number of regimes.
    """
    if max_regimes < 2:
        raise ValueError(
            f"max_regimes must be at least 2, got {max_regimes}; "
            "the search starts at two regimes."
        )

    best: RegimeModel | None = None
    failures: list[str] = []

    for n in range(2, max_regimes + 1):
        try:
            model = fit_regime_model(returns, n_regimes=n, rng_seed=rng_seed)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            failures.append(f"{n} regimes: {type(exc).__name__}: {exc}")
            continue
        if best is None or model.bic < best.bic:
            best = model

    if best is None:
        raise RuntimeError("Could not fit any HMM model. " + "; ".join(failures))
    return best
