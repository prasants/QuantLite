"""Definition checks for regime detection and regime-aware analysis.

Every expected value comes from a closed form, a hand computation, numpy or scipy
directly, an independent implementation written in this file (forward-backward,
Viterbi, first-passage survival), or a simulation whose truth is known by
construction.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import quantlite.regime_integration.portfolio as rport
import quantlite.regime_integration.reporting as rrep
import quantlite.regime_integration.risk as rrisk
import quantlite.regimes.changepoint as cpm
import quantlite.regimes.conditional as cond
import quantlite.regimes.hmm as hmm
import quantlite.regimes.online as onl

pytest.importorskip("hmmlearn")
logging.getLogger("hmmlearn").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Independent helpers
# ---------------------------------------------------------------------------

MUS = np.array([-0.002, 0.001])
SIGS = np.array([0.02, 0.006])
TRUE_P = np.array([[0.95, 0.05], [0.03, 0.97]])


def simulate_msg(n, seed, mus=MUS, sigs=SIGS, trans=TRUE_P):
    """Two-state Markov-switching Gaussian series. State 0 has the lower mean."""
    rng = np.random.default_rng(seed)
    cum = np.cumsum(trans, axis=1)
    u = rng.random(n)
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        s[t] = int(u[t] > cum[s[t - 1], 0])
    x = np.asarray(mus)[s] + np.asarray(sigs)[s] * rng.standard_normal(n)
    return x, s


def log_gauss(x, m, v):
    return -0.5 * np.log(2 * np.pi * v) - (x[:, None] - m[None, :]) ** 2 / (2 * v[None, :])


def forward_backward(x, start, trans, m, v):
    """Scaled forward-backward. Returns loglik, filtered probs, smoothed probs."""
    n, k = len(x), len(m)
    b = np.exp(log_gauss(np.asarray(x, float), m, v))
    alpha = np.zeros((n, k))
    c = np.zeros(n)
    a = start * b[0]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, n):
        a = (alpha[t - 1] @ trans) * b[t]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    beta = np.ones((n, k))
    for t in range(n - 2, -1, -1):
        beta[t] = trans @ (b[t + 1] * beta[t + 1]) / c[t + 1]
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    return float(np.log(c).sum()), alpha, gamma


def viterbi(x, start, trans, m, v):
    n, k = len(x), len(m)
    lb = log_gauss(np.asarray(x, float), m, v)
    lt = np.log(trans)
    delta = np.zeros((n, k))
    psi = np.zeros((n, k), dtype=int)
    delta[0] = np.log(start) + lb[0]
    for t in range(1, n):
        sc = delta[t - 1][:, None] + lt
        psi[t] = sc.argmax(axis=0)
        delta[t] = sc.max(axis=0) + lb[t]
    path = np.zeros(n, dtype=int)
    path[-1] = delta[-1].argmax()
    for t in range(n - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path


def hmm_params(model):
    """Parameters of the underlying hmmlearn model, in hmmlearn's own state order."""
    h = model.hmm
    return (
        np.asarray(h.startprob_, float),
        np.asarray(h.transmat_, float),
        np.asarray(h.means_, float).ravel(),
        np.asarray(h.covars_, float).ravel(),
    )


def first_passage(trans, start, worse, k):
    """P(hit a state in `worse` within k steps), by survival over the other states."""
    keep = [i for i in range(len(trans)) if i not in worse]
    q = trans[np.ix_(keep, keep)]
    vec = np.zeros(len(keep))
    vec[keep.index(start)] = 1.0
    for _ in range(k):
        vec = vec @ q
    return 1.0 - vec.sum()


def exact_cov_frame(cov, n=4000, seed=0, cols=None):
    """Sample whose mean is zero and sample covariance (ddof=1) is exactly `cov`."""
    cov = np.asarray(cov, float)
    z = np.random.default_rng(seed).standard_normal((n, len(cov)))
    z = z - z.mean(axis=0)
    z = z @ np.linalg.inv(np.linalg.cholesky(np.cov(z.T))).T
    x = z @ np.linalg.cholesky(cov).T
    return pd.DataFrame(x, columns=cols or [f"A{i}" for i in range(len(cov))])


@pytest.fixture(scope="module")
def series():
    return simulate_msg(2400, seed=1)


@pytest.fixture(scope="module")
def models(series):
    x, _ = series
    return {seed: hmm.fit_regime_model(x, n_regimes=2, rng_seed=seed) for seed in (0, 2)}


# ---------------------------------------------------------------------------
# regimes.hmm
# ---------------------------------------------------------------------------


@pytest.mark.checks("quantlite.regimes.hmm.fit_regime_model")
def test_fit_recovers_means_transitions_and_orders_states(series, models):
    """Gaussian HMM (Hamilton 1989): EM recovers known means and transition matrix.

    State 0 must be the lowest-mean state; transition rows must sum to one.
    Tolerances are about four standard errors: mean SE = sigma/sqrt(n_k), about
    6e-4 for state 0 and 1.3e-4 for state 1; transition SE about 0.007.
    """
    x, s = series
    m = models[2]
    assert np.all(np.diff(m.means) > 0)
    assert abs(m.means[0] - MUS[0]) < 4 * SIGS[0] / np.sqrt((s == 0).sum())
    assert abs(m.means[1] - MUS[1]) < 4 * SIGS[1] / np.sqrt((s == 1).sum())
    np.testing.assert_allclose(m.transition_matrix.sum(axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(m.transition_matrix, TRUE_P, atol=0.03)
    # high-volatility state: variance SE ratio sqrt(2/n_k), about 6%, four SE = 25%
    assert abs(m.variances[0] / SIGS[0] ** 2 - 1) < 0.25
    # labels agree with the lower-mean ordering
    assert x[m.regime_labels == 0].mean() < x[m.regime_labels == 1].mean()


@pytest.mark.checks("quantlite.regimes.hmm.fit_regime_model")
def test_fit_variance_is_scale_equivariant(series):
    """MLE variances scale as c^2 when the data is multiplied by c (EM, Dempster 1977)."""
    x, _ = series
    a = hmm.fit_regime_model(x, 2, rng_seed=2)
    b = hmm.fit_regime_model(x * 100.0, 2, rng_seed=2)
    np.testing.assert_allclose(a.variances, b.variances / 1e4, rtol=0.02)


@pytest.mark.checks("quantlite.regimes.hmm.fit_regime_model")
def test_fit_label_accuracy_matches_the_oracle_decoder(series, models):
    """Viterbi labels from the fit should be about as accurate as Viterbi with the TRUE
    parameters, which is the best decoder available on separated states."""
    x, s = series
    oracle = viterbi(x, np.array([1.0, 0.0]) * 0.5 + 0.25, TRUE_P, MUS, SIGS**2)
    acc_oracle = (oracle == s).mean()
    acc_fit = (models[2].regime_labels == s).mean()
    assert acc_oracle > 0.9
    assert acc_fit > acc_oracle - 0.02


@pytest.mark.checks("quantlite.regimes.hmm.fit_regime_model")
def test_fit_loglik_aic_bic_stationary_against_independent_forward_algorithm(models):
    """Log-likelihood by the forward algorithm; AIC = 2k - 2 LL, BIC = k ln n - 2 LL with
    k = free parameters (n(n-1) transitions + (n-1) initial + n means + n variances);
    stationary distribution solves pi P = pi (Markov chain theory)."""
    m = models[2]
    x = np.asarray(simulate_msg(2400, seed=1)[0])
    start, trans, mu, var = hmm_params(m)
    ll, _, _ = forward_backward(x, start, trans, mu, var)
    assert m.log_likelihood == pytest.approx(ll, rel=1e-9)
    n = 2
    k = n * (n - 1) + (n - 1) + n + n
    assert m.aic == pytest.approx(2 * k - 2 * ll, rel=1e-9)
    assert m.bic == pytest.approx(k * np.log(len(x)) - 2 * ll, rel=1e-9)
    pi = np.linalg.solve(
        np.vstack([(m.transition_matrix.T - np.eye(2))[:1], np.ones((1, 2))]),
        np.array([0.0, 1.0]),
    )
    np.testing.assert_allclose(m.stationary_distribution, pi, atol=1e-9)
    assert m.stationary_distribution.sum() == pytest.approx(1.0)


@pytest.mark.checks("quantlite.regimes.hmm.RegimeModel")
def test_regime_model_dataclass_is_frozen_and_repr_shows_criteria():
    """RegimeModel is a frozen dataclass whose repr states regimes, AIC and BIC."""
    m = hmm.RegimeModel(
        means=np.array([0.0]), variances=np.array([1.0]), transition_matrix=np.eye(1),
        stationary_distribution=np.array([1.0]), regime_labels=np.array([0]),
        log_likelihood=1.0, aic=2.5, bic=3.5,
    )
    assert m.n_regimes == 2
    assert "AIC=2.50" in repr(m) and "BIC=3.50" in repr(m) and "n_regimes=2" in repr(m)
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.aic = 0.0  # type: ignore[misc]


@pytest.mark.checks("quantlite.regimes.hmm.predict_regimes")
def test_predict_regimes_is_viterbi_in_hmmlearn_state_order(series, models):
    """Viterbi decoding (Viterbi 1967): most likely joint path. The decoded path equals an
    independent Viterbi run using the underlying model's own parameters."""
    x, _ = series
    m = models[2]
    start, trans, mu, var = hmm_params(m)
    expected = viterbi(x, start, trans, mu, var)
    np.testing.assert_array_equal(hmm.predict_regimes(m, x), expected)


@pytest.mark.checks("quantlite.regimes.hmm.predict_regimes")
@pytest.mark.checks("quantlite.regimes.hmm.regime_probabilities")
def test_predict_and_probabilities_use_the_sorted_regime_order(series):
    """Docstring-level contract: state 0 is the lowest-mean state everywhere."""
    x, s = series
    for seed in (0, 1, 2, 3):
        m = hmm.fit_regime_model(x, 2, rng_seed=seed)
        assert (hmm.predict_regimes(m, x) == m.regime_labels).mean() > 0.99
        p = hmm.regime_probabilities(m, x)
        assert p[s == 0, 0].mean() > 0.8


@pytest.mark.checks("quantlite.regimes.hmm.regime_probabilities")
def test_regime_probabilities_are_forward_backward_posteriors(series, models):
    """Smoothed posterior P(state_t | x_1..T) by forward-backward (Rabiner 1989), computed
    here independently from the model's parameters. Rows sum to one."""
    x, _ = series
    m = models[2]
    start, trans, mu, var = hmm_params(m)
    _, _, gamma = forward_backward(x, start, trans, mu, var)
    p = hmm.regime_probabilities(m, x)
    assert p.shape == (len(x), 2)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(p, gamma, atol=1e-6)


@pytest.mark.checks("quantlite.regimes.hmm.regime_probabilities")
@pytest.mark.checks("quantlite.regimes.hmm.predict_regimes")
def test_probabilities_and_labels_for_period_t_use_data_after_t(series, models):
    """Behaviour: the posterior at t is smoothed, so appending later data changes it.
    The filtered probability (data up to t only) differs materially from the returned one."""
    x, _ = series
    m = models[2]
    p_short = hmm.regime_probabilities(m, x[:1500])
    p_long = hmm.regime_probabilities(m, x)[:1500]
    assert np.abs(p_short - p_long).max() > 0.05
    start, trans, mu, var = hmm_params(m)
    _, filt, smooth = forward_backward(x, start, trans, mu, var)
    assert np.abs(filt - smooth).max() > 0.2
    full = hmm.predict_regimes(m, x)
    differs = [c for c in range(50, 2400, 25)
               if not np.array_equal(hmm.predict_regimes(m, x[:c]), full[:c])]
    assert differs  # the Viterbi path for early periods changes as more data arrives


@pytest.mark.checks("quantlite.regimes.hmm.regime_probabilities")
@pytest.mark.checks("quantlite.regimes.hmm.predict_regimes")
def test_docstrings_state_that_outputs_are_smoothed():
    """Documentation check: a reader must be told these use the whole sample."""
    for fn in (hmm.predict_regimes, hmm.regime_probabilities, hmm.fit_regime_model):
        doc = (fn.__doc__ or "").lower()
        assert any(w in doc for w in ("future", "look-ahead", "lookahead", "smoothed", "whole"))


@pytest.mark.checks("quantlite.regimes.hmm.select_n_regimes")
def test_select_n_regimes_picks_true_count_by_bic(series):
    """BIC (Schwarz 1978) selects the number of states. Two true states, so 2 is chosen,
    and the returned BIC equals k ln n - 2 LL with LL from the forward algorithm."""
    x, _ = series
    best = hmm.select_n_regimes(x[:1500], max_regimes=3, rng_seed=2)
    assert best.n_regimes == 2
    start, trans, mu, var = hmm_params(best)
    ll, _, _ = forward_backward(x[:1500], start, trans, mu, var)
    k = 2 * 1 + 1 + 2 + 2
    assert best.bic == pytest.approx(k * np.log(1500) - 2 * ll, rel=1e-9)


@pytest.mark.checks("quantlite.regimes.hmm.select_n_regimes")
def test_select_n_regimes_edge_cases():
    """With max_regimes=1 no model can be fitted (the search starts at 2): a ValueError that
    says so. If every fit fails the error lists the reasons instead of hiding them."""
    x = np.random.default_rng(0).standard_normal(200) * 0.01
    with pytest.raises(ValueError, match="at least 2"):
        hmm.select_n_regimes(x, max_regimes=1)
    with pytest.raises(RuntimeError, match="2 regimes: ValueError"):
        hmm.select_n_regimes(x[:1], max_regimes=2)


@pytest.mark.checks("quantlite.regimes.hmm.fit_regime_model")
def test_fit_rejects_nan_and_constant_returns():
    """A NaN or a constant series cannot be fitted: both raise ValueError with the fix."""
    x = np.random.default_rng(0).standard_normal(200) * 0.01
    x[5] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        hmm.fit_regime_model(x)
    with pytest.raises(ValueError, match="constant"):
        hmm.fit_regime_model(np.full(200, 0.01))


@pytest.mark.checks("quantlite.regimes.hmm.fit_regime_model")
def test_sorted_order_holds_for_six_seeds(series):
    """predict_regimes equals regime_labels and the posterior argmax agrees with them on
    nearly every point, for rng_seed 0 to 5."""
    x, _ = series
    for seed in range(6):
        m = hmm.fit_regime_model(x, 2, rng_seed=seed)
        np.testing.assert_array_equal(hmm.predict_regimes(m, x), m.regime_labels)
        assert (hmm.regime_probabilities(m, x).argmax(axis=1) == m.regime_labels).mean() > 0.95
        assert np.all(np.diff(np.asarray(m.hmm.means_).ravel()) > 0)


# ---------------------------------------------------------------------------
# regimes.online
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def online_series():
    return simulate_msg(1500, seed=1)


@pytest.mark.checks("quantlite.regimes.online.RegimeUpdate")
def test_regime_update_dataclass_fields():
    """RegimeUpdate carries regime, confidence, probabilities, regime_changed, count."""
    u = onl.RegimeUpdate(1, 0.7, np.array([0.3, 0.7]), True, 5)
    assert (u.regime, u.confidence, u.regime_changed, u.observation_count) == (1, 0.7, True, 5)
    np.testing.assert_allclose(u.probabilities, [0.3, 0.7])


@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.update")
@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.fit")
def test_online_probabilities_equal_filtered_posterior_on_the_window(online_series):
    """The online posterior for the newest point is the forward-filtered probability of the
    sliding window (Rabiner 1989), using only data up to that point. Independent forward
    algorithm on the window with the fitted model's parameters."""
    x, _ = online_series
    d = onl.OnlineRegimeDetector(n_regimes=2, window_size=100, refit_interval=0, rng_seed=0)
    d.fit(x[:600])
    u = d.update(float(x[600]))
    start, trans, mu, var = hmm_params(d._model)
    _, filt, _ = forward_backward(x[501:601], start, trans, mu, var)
    np.testing.assert_allclose(u.probabilities, filt[-1], atol=1e-6)
    assert u.regime == int(np.argmax(filt[-1]))
    assert u.confidence == pytest.approx(filt[-1].max())
    assert u.observation_count == 601


@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.update")
@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.batch_update")
def test_online_output_at_t_does_not_change_when_later_data_arrives(online_series):
    """No look-ahead: streaming the first 300 points and the first 420 points gives identical
    regime and confidence for the first 300, including through automatic refits."""
    x, _ = online_series

    def run(xs):
        d = onl.OnlineRegimeDetector(
            n_regimes=2, window_size=100, min_observations=50, refit_interval=40, rng_seed=0
        )
        return [(u.regime, u.confidence, u.regime_changed) for u in d.batch_update(xs)]

    short, long_ = run(x[:300]), run(x[:420])
    assert short == long_[:300]


@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.update")
@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.current_regime")
def test_online_regime_index_follows_lowest_mean_first_order(online_series):
    """Regime 0 must be the lowest-mean (here high-volatility) state, as in the fitted model."""
    x, s = online_series
    d = onl.OnlineRegimeDetector(n_regimes=2, window_size=252, rng_seed=0)
    d.fit(x[:1000])
    ups = d.batch_update(x[1000:1300])
    acc = np.mean([u.regime == t for u, t in zip(ups, s[1000:1300])])
    assert acc > 0.8


@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.n_regimes")
@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.observation_count")
@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.is_fitted")
@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.history")
@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.reset")
@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.batch_update")
def test_online_properties_history_reset_and_warmup():
    """Before min_observations: uniform probabilities, regime 0, nothing fitted. Counts and
    history grow by one per update; history returns a copy; reset restores the initial state."""
    d = onl.OnlineRegimeDetector(n_regimes=3, window_size=60, min_observations=30)
    assert d.n_regimes == 3 and not d.is_fitted and d.current_regime is None
    x = np.random.default_rng(0).standard_normal(20) * 0.01
    ups = d.batch_update(x)
    assert len(ups) == 20 and d.observation_count == 20 and len(d.history) == 20
    np.testing.assert_allclose(ups[-1].probabilities, np.ones(3) / 3)
    assert ups[-1].confidence == pytest.approx(1 / 3) and ups[-1].regime == 0
    assert not any(u.regime_changed for u in ups)
    d.history.append("x")
    assert len(d.history) == 20
    d.reset()
    assert d.observation_count == 0 and d.history == [] and not d.is_fitted
    assert d.current_regime is None
    assert d.batch_update([]) == []


@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.update")
@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.fit")
@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.current_regime")
def test_online_fit_sets_count_current_regime_and_auto_fits(online_series):
    """fit() counts all training points and sets the current regime; update() on an
    unfitted detector fits automatically once min_observations are in the buffer."""
    x, _ = online_series
    d = onl.OnlineRegimeDetector(n_regimes=2, window_size=100, rng_seed=0)
    d.fit(x[:400])
    assert d.is_fitted and d.observation_count == 400 and d.current_regime in (0, 1)
    e = onl.OnlineRegimeDetector(n_regimes=2, window_size=100, min_observations=60, rng_seed=0)
    ups = e.batch_update(x[:80])
    assert e.is_fitted
    assert ups[58].confidence == pytest.approx(0.5)
    assert ups[70].probabilities.sum() == pytest.approx(1)


@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.update")
def test_online_bad_input_fails_loudly():
    """A NaN observation must not yield a plausible-looking regime estimate."""
    d = onl.OnlineRegimeDetector(n_regimes=2, window_size=100, min_observations=30)
    x = np.random.default_rng(0).standard_normal(40) * 0.01
    x[10] = np.nan
    raised = False
    try:
        ups = d.batch_update(x)
    except Exception:
        raised = True
    assert raised, (
        f"no error; fitted={d.is_fitted}, last estimate regime={ups[-1].regime} "
        f"confidence={ups[-1].confidence}"
    )


@pytest.mark.checks("quantlite.regimes.online.OnlineRegimeDetector.update")
def test_online_update_rejects_non_finite_observation_and_notes_failed_refit(online_series):
    """A NaN or infinite observation raises ValueError and is not stored. A refit that fails
    keeps the earlier fit and records a note; the estimate stays the fitted model's."""
    x, _ = online_series
    d = onl.OnlineRegimeDetector(n_regimes=2, window_size=100, refit_interval=5, rng_seed=0)
    d.fit(x[:300])
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            d.update(bad)
    assert d.observation_count == 300
    d.update(float(x[300]))
    # A constant window cannot be fitted: the previous fit is kept and a note is recorded.
    for _ in range(110):
        d.update(0.0)
    assert d.notes and "previous fit was kept" in d.notes[0]
    assert d._model is not None and d.is_fitted
    with pytest.raises(ValueError, match="NaN"):
        onl.OnlineRegimeDetector(n_regimes=2).fit(np.array([0.01, np.nan, 0.02]))


# ---------------------------------------------------------------------------
# regimes.changepoint
# ---------------------------------------------------------------------------


def _null_series(seed, n=500):
    return np.random.default_rng(seed).standard_normal(n) * 0.01


def _mean_break(seed):
    x = _null_series(seed)
    x[250:] += 0.05  # 5 sigma shift at index 250
    return x


def _var_break(seed):
    x = _null_series(seed)
    x[250:] *= 4.0
    return x


@pytest.mark.checks("quantlite.regimes.changepoint.ChangePoint")
@pytest.mark.checks("quantlite.regimes.changepoint.detect_changepoints")
def test_changepoint_dataclass_dates_sorting_and_errors():
    """ChangePoint is frozen and carries index, date, confidence, direction. A Series with a
    DatetimeIndex yields dates; an unknown method raises ValueError; output is sorted."""
    idx = pd.date_range("2020-01-01", periods=500, freq="B")
    s = pd.Series(_mean_break(0), index=idx)
    cps = cpm.detect_changepoints(s, method="bayesian", penalty=100)
    assert cps and all(c.date == idx[c.index] for c in cps)
    assert [c.index for c in cps] == sorted(c.index for c in cps)
    assert cpm.detect_changepoints(_mean_break(0), method="bayesian", penalty=100)[0].date is None
    with pytest.raises(ValueError):
        cpm.detect_changepoints(s, method="nope")
    with pytest.raises(dataclasses.FrozenInstanceError):
        cps[0].index = 3  # type: ignore[misc]
    assert "ChangePoint(loc=" in repr(cps[0])
    assert cpm.detect_changepoints(np.full(100, 0.01), method="cusum") == []


@pytest.mark.checks("quantlite.regimes.changepoint.detect_changepoints")
def test_bayesian_finds_known_mean_and_variance_breaks_at_the_right_index():
    """Adams and MacKay (2007) online change-point detection, with a penalty of 100 (a prior
    break every 100 steps). A 5-sigma mean shift and a 4x variance jump, both at index 250,
    are each detected within 10 observations, with direction 'increase_mean' for the mean."""
    for seed in (0, 2):
        cps = cpm.detect_changepoints(_mean_break(seed), method="bayesian", penalty=100)
        assert len(cps) == 1 and 250 <= cps[0].index <= 260
        assert cps[0].direction == "increase_mean"
        cps = cpm.detect_changepoints(_var_break(seed), method="bayesian", penalty=100)
        assert cps and all(250 <= c.index <= 260 for c in cps)


@pytest.mark.checks("quantlite.regimes.changepoint.detect_changepoints")
def test_bayesian_false_alarm_rate_at_a_prior_break_every_100_steps():
    """No break in 500 iid normal observations: the share of series with any detection should
    be small. Over 30 series the rate is 1 in 30; the bound of 4 in 30 is 3 times the
    binomial standard error above a 5% level."""
    hits = sum(len(cpm.detect_changepoints(_null_series(100 + i), "bayesian", 100)) > 0
               for i in range(30))
    assert hits <= 4


@pytest.mark.checks("quantlite.regimes.changepoint.detect_changepoints")
def test_bayesian_default_penalty_false_alarm_rate():
    """Under the null the default setting should raise an alarm on well under 10% of series."""
    hits = sum(len(cpm.detect_changepoints(_null_series(i), method="bayesian")) > 0
               for i in range(12))
    assert hits / 12 < 0.1


@pytest.mark.checks("quantlite.regimes.changepoint.detect_changepoints")
def test_cusum_false_alarm_rate_on_series_without_a_break():
    """Under the null a CUSUM detector should alarm on only a small share of series."""
    hits = sum(len(cpm.detect_changepoints(_null_series(i), method="cusum")) > 0
               for i in range(40))
    assert hits / 40 < 0.1


@pytest.mark.checks("quantlite.regimes.changepoint.detect_changepoints")
def test_cusum_false_alarm_rate_holds_for_fat_tailed_series():
    """The statistics are standardised by their own reference-window moments, so a series with
    no break and Student-t tails (3 degrees of freedom) alarms no more often than a normal one.
    Measured 2.8% over 400 series; 60 series at a true 3% give 10% or more one time in 200."""
    hits = 0
    for seed in range(60):
        x = np.random.default_rng(seed).standard_t(3, 500) * 0.01
        hits += len(cpm.detect_changepoints(x, method="cusum")) > 0
    assert hits / 60 < 0.1


@pytest.mark.checks("quantlite.regimes.changepoint.detect_changepoints")
def test_cusum_short_series_use_a_shorter_reference_and_too_short_ones_raise():
    """Below 300 points the reference window is a third of the series (at least 20), so a
    5-sigma shift at the midpoint of 80 points is found; below 60 points the call raises."""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        x = np.r_[rng.standard_normal(40), 5 + rng.standard_normal(40)]
        cps = cpm.detect_changepoints(x, method="cusum")
        assert len(cps) == 1 and 40 <= cps[0].index <= 50
    with pytest.raises(ValueError, match="at least 60"):
        cpm.detect_changepoints(x[:59], method="cusum")


@pytest.mark.checks("quantlite.regimes.changepoint.detect_changepoints")
def test_cusum_locates_a_single_known_break():
    """One break at 250 should give one change point within 10 observations of it."""
    cps = cpm.detect_changepoints(_mean_break(0), method="cusum")
    assert len(cps) == 1 and 250 <= cps[0].index <= 260


@pytest.mark.checks("quantlite.regimes.changepoint.detect_changepoints")
def test_cusum_detects_a_known_mean_shift_eventually_and_with_correct_sign():
    """Behaviour only: after the break at 250 the first CUSUM alarm with direction
    'increase_mean' comes within 10 observations (hand computation: with standardised
    shifted values about 1.6 each, the sum passes 5 within 4 steps)."""
    cps = cpm.detect_changepoints(_mean_break(0), method="cusum")
    after = [c for c in cps if c.index >= 250]
    assert after and after[0].index - 250 <= 10 and after[0].direction == "increase_mean"
    assert all(0.5 <= c.confidence <= 1.0 for c in cps)


@pytest.mark.checks("quantlite.regimes.changepoint.detect_changepoints")
def test_cusum_alarms_use_only_data_up_to_their_own_index():
    """The CUSUM reference comes from the first 100 points and from the points after each
    alarm, never from later data, so cutting the series leaves the earlier alarms alone."""
    x = _mean_break(0)
    a = [(c.index, c.direction) for c in cpm.detect_changepoints(x[:400], method="cusum")]
    b = [(c.index, c.direction) for c in cpm.detect_changepoints(x, method="cusum")
         if c.index < 400]
    assert a == b


@pytest.mark.checks("quantlite.regimes.changepoint.detect_changepoints")
def test_cusum_locates_a_variance_break_and_reports_it_once():
    """A 4x jump in the standard deviation at index 250 gives one change point within 15
    observations of it, found by the second CUSUM, on the standardised absolute value."""
    for seed in (0, 2):
        cps = cpm.detect_changepoints(_var_break(seed), method="cusum")
        assert len(cps) == 1 and 250 <= cps[0].index <= 265


@pytest.mark.checks("quantlite.regimes.changepoint.detect_changepoints")
def test_cusum_detects_a_variance_decrease():
    """A fall of the standard deviation to a quarter is reported as decrease_variance."""
    x = _null_series(1)
    x[250:] *= 0.25
    cps = cpm.detect_changepoints(x, method="cusum")
    assert [c.direction for c in cps] == ["decrease_variance"]
    assert 250 <= cps[0].index <= 330


@pytest.mark.checks("quantlite.regimes.changepoint.detect_changepoints")
def test_cusum_allowance_and_penalty_matter_and_are_validated():
    """A larger allowance or threshold cannot add change points; bad values raise."""
    x = _mean_break(0)
    base = cpm.detect_changepoints(x, method="cusum")
    assert len(cpm.detect_changepoints(x, method="cusum", allowance=3.0)) <= len(base)
    assert cpm.detect_changepoints(x, method="cusum", penalty=1e5) == []
    with pytest.raises(ValueError, match="penalty"):
        cpm.detect_changepoints(x, method="cusum", penalty=0.0)
    with pytest.raises(ValueError, match="allowance"):
        cpm.detect_changepoints(x, method="cusum", allowance=-0.1)
    with pytest.raises(ValueError, match="expected run length"):
        cpm.detect_changepoints(x, method="bayesian", penalty=1.0)
    bad = x.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        cpm.detect_changepoints(bad)


@pytest.mark.checks("quantlite.regimes.changepoint.detect_changepoints")
def test_default_penalty_is_resolved_per_method():
    """penalty=None means 11 for CUSUM (h in standard deviations) and 250 for the Bayesian
    method (expected run length); an explicit value keeps its meaning."""
    x = _mean_break(0)
    assert cpm.detect_changepoints(x, "cusum") == cpm.detect_changepoints(x, "cusum", 11.0)
    assert cpm.detect_changepoints(x, "bayesian") == cpm.detect_changepoints(x, "bayesian", 250.0)


# ---------------------------------------------------------------------------
# regimes.conditional
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mixed():
    rng = np.random.default_rng(5)
    reg = rng.integers(0, 3, size=600)
    r = rng.standard_normal(600) * (0.005 + 0.01 * reg) + 0.001 * (reg - 1)
    return r, reg


@pytest.mark.checks("quantlite.regimes.conditional.conditional_metrics")
def test_conditional_metrics_match_numpy_on_each_subset(mixed):
    """Per-regime mean, sample std (ddof=1), 5% historical VaR as the linear-interpolated
    percentile, CVaR as the mean at or below it, and count, from numpy on the subset."""
    r, reg = mixed
    out = cond.conditional_metrics(r, reg)
    assert sorted(out) == [0, 1, 2]
    for k in (0, 1, 2):
        sub = r[reg == k]
        var = np.percentile(sub, 5)
        assert out[k]["n_observations"] == len(sub)
        assert out[k]["mean"] == pytest.approx(sub.mean())
        assert out[k]["volatility"] == pytest.approx(sub.std(ddof=1))
        assert out[k]["var_95"] == pytest.approx(var)
        assert out[k]["cvar_95"] == pytest.approx(sub[sub <= var].mean())
        assert "sortino" in out[k]


@pytest.mark.checks("quantlite.regimes.conditional.conditional_metrics")
def test_conditional_metrics_small_regimes_omit_risk_keys():
    """Behaviour: a regime with one observation has no VaR; fewer than 10 has no Sortino."""
    r = np.array([0.01, -0.02, 0.03, 0.0, 0.01, 0.02])
    out = cond.conditional_metrics(r, np.array([0, 1, 1, 1, 1, 1]))
    assert out[0]["volatility"] == 0.0 and "var_95" not in out[0]
    assert "var_95" in out[1] and "sortino" not in out[1]


@pytest.mark.checks("quantlite.regimes.conditional.conditional_metrics")
@pytest.mark.checks("quantlite.regime_integration.risk.regime_conditional_var")
@pytest.mark.checks("quantlite.regime_integration.risk.regime_risk_summary")
def test_regime_volatility_is_per_period_in_one_function_and_annualised_in_the_other(mixed):
    """conditional_metrics reports the per-period standard deviation and regime_risk_summary
    the annualised one (times sqrt(freq)), as each docstring states."""
    r, reg = mixed
    a = cond.conditional_metrics(r, reg)[0]["volatility"]
    b = rrisk.regime_risk_summary(r, reg)["0"]["volatility"]
    assert a == pytest.approx(r[reg == 0].std(ddof=1))
    assert b == pytest.approx(a * np.sqrt(252))
    assert rrisk.regime_risk_summary(r, reg, freq=12)["0"]["volatility"] == pytest.approx(
        a * np.sqrt(12))


@pytest.mark.checks("quantlite.regimes.conditional.conditional_metrics")
@pytest.mark.checks("quantlite.regime_integration.risk.regime_conditional_var")
@pytest.mark.checks("quantlite.regime_integration.risk.regime_conditional_cvar")
def test_var_and_cvar_agree_between_the_two_modules(mixed):
    """Regime VaR and CVaR from conditional_metrics and from regime_integration.risk both
    equal the percentile and tail mean computed by numpy on the subset."""
    r, reg = mixed
    cm = cond.conditional_metrics(r, reg)
    v = rrisk.regime_conditional_var(r, reg)
    c = rrisk.regime_conditional_cvar(r, reg)
    for k in (0, 1, 2):
        sub = r[reg == k]
        q = np.percentile(sub, 5)
        assert cm[k]["var_95"] == pytest.approx(q) == pytest.approx(v[str(k)])
        assert cm[k]["cvar_95"] == pytest.approx(sub[sub <= q].mean()) == pytest.approx(c[str(k)])


@pytest.mark.checks("quantlite.regimes.conditional.conditional_correlation")
def test_conditional_correlation_matches_numpy_corrcoef_per_regime():
    """Pearson correlation of each regime's rows, computed by numpy; a regime with fewer than
    three observations is left out (behaviour)."""
    rng = np.random.default_rng(3)
    n = 300
    reg = rng.integers(0, 2, size=n)
    a = rng.standard_normal(n)
    b = np.where(reg == 0, 0.8 * a, -0.5 * a) + 0.3 * rng.standard_normal(n)
    df = pd.DataFrame({"a": a, "b": b, "c": rng.standard_normal(n)})
    reg = np.where(np.arange(n) < 2, 7, reg)
    out = cond.conditional_correlation(df, reg)
    assert sorted(out) == [0, 1]
    for k in (0, 1):
        np.testing.assert_allclose(out[k].to_numpy(), np.corrcoef(df.to_numpy()[reg == k].T))
    assert list(out[0].columns) == ["a", "b", "c"]


def _stub_model(trans):
    trans = np.asarray(trans, float)
    return SimpleNamespace(transition_matrix=trans, n_regimes=len(trans))


@pytest.mark.checks("quantlite.regimes.conditional.regime_transition_risk")
@pytest.mark.checks("quantlite.regimes.conditional.RegimeRiskResult.summary")
def test_regimes_transition_risk_is_first_passage_from_calm_to_crisis():
    """Calm = highest-mean state (last), crisis = lowest-mean state (0). One-step probability
    is the matrix entry; 'within k' is first passage (survival of the non-crisis states);
    expected duration is 1 / (1 - p_ii) (mean of a geometric holding time)."""
    p = np.array([[0.90, 0.07, 0.03], [0.10, 0.80, 0.10], [0.04, 0.06, 0.90]])
    out = cond.regime_transition_risk(_stub_model(p))
    assert out["calm_regime"] == 2 and out["crisis_regime"] == 0
    assert out["calm_to_crisis_prob"] == pytest.approx(0.04)
    for k in (5, 21, 63):
        assert out["calm_to_crisis_within"][k] == pytest.approx(first_passage(p, 2, [0], k))
    assert out["expected_durations"][1] == pytest.approx(5.0)
    assert out["expected_durations"][2] == pytest.approx(10.0)
    # 2 states: within k = 1 - (1 - p)^k exactly
    p2 = np.array([[0.8, 0.2], [0.05, 0.95]])
    w = cond.regime_transition_risk(_stub_model(p2))["calm_to_crisis_within"]
    assert w[21] == pytest.approx(1 - 0.95**21)
    text = cond.regime_transition_risk(_stub_model(p)).summary()
    assert "4.0%" in text and "10.0 periods" in text and "5.0 in crisis" not in text
    assert f"{out['calm_to_crisis_within'][21]:.0%} within 21" in text
    inf = cond.regime_transition_risk(_stub_model(np.array([[1.0, 0.0], [0.1, 0.9]])))
    assert inf["expected_durations"][0] == float("inf")


@pytest.mark.checks("quantlite.regimes.conditional.regime_transition_risk")
def test_regimes_transition_risk_against_simulated_paths():
    """Monte Carlo: 20,000 paths from the calm state, share that reach state 0 within k steps.
    Tolerance is four binomial standard errors, sqrt(p(1-p)/N) <= 0.0035."""
    p = np.array([[0.90, 0.07, 0.03], [0.10, 0.80, 0.10], [0.04, 0.06, 0.90]])
    n, steps = 20000, 63
    rng = np.random.default_rng(11)
    cum = np.cumsum(p, axis=1)
    state = np.full(n, 2)
    hit = np.zeros((n, steps), dtype=bool)
    for t in range(steps):
        state = (rng.random(n)[:, None] > cum[state]).sum(axis=1)
        hit[:, t] = state == 0
    ever = np.maximum.accumulate(hit, axis=1)
    within = cond.regime_transition_risk(_stub_model(p))["calm_to_crisis_within"]
    for k in (5, 21, 63):
        se = np.sqrt(within[k] * (1 - within[k]) / n)
        assert abs(ever[:, k - 1].mean() - within[k]) < 4 * se


@pytest.mark.checks("quantlite.regimes.conditional.regime_aware_var")
def test_regime_aware_var_average_is_probability_weighted_average_of_regime_vars(mixed):
    """method='average': sum over regimes of weight_i x VaR_i, VaR_i the 5% percentile within
    regime i. Default weights are sample frequencies."""
    r, reg = mixed
    v = [np.percentile(r[reg == k], 5) for k in (0, 1, 2)]
    freq = np.array([(reg == k).mean() for k in (0, 1, 2)])
    assert cond.regime_aware_var(r, reg, method="average") == pytest.approx(freq @ np.array(v))
    probs = np.array([0.7, 0.2, 0.1])
    assert cond.regime_aware_var(
        r, reg, current_probs=probs, method="average"
    ) == pytest.approx(probs @ np.array(v))
    v10 = [np.percentile(r[reg == k], 10) for k in (0, 1, 2)]
    assert cond.regime_aware_var(r, reg, alpha=0.1, method="average") == pytest.approx(
        freq @ np.array(v10))


@pytest.mark.checks("quantlite.regimes.conditional.regime_aware_var")
def test_regime_aware_var_mixture_hand_worked_and_validated():
    """Two regimes of three observations with probability 0.5 each: every observation carries
    weight 1/6, so the sorted values -4, -3, -1, 1, 2, 5 have cumulative weights 1/6, 2/6, 3/6.
    The 10% quantile is -4 and the 40% quantile is -1. All weight on regime 1 (weights 1/3
    each on -3, 2, 5) gives -3 at 20%. Bad inputs raise ValueError."""
    r = np.array([-4.0, -1.0, 1.0, 2.0, -3.0, 5.0])
    reg = np.array([0, 0, 0, 1, 1, 1])
    assert cond.regime_aware_var(r, reg, alpha=0.1) == -4.0
    assert cond.regime_aware_var(r, reg, alpha=0.4) == -1.0
    only_one = cond.regime_aware_var(r, reg, alpha=0.2, current_probs=np.array([0.0, 1.0]))
    assert only_one == -3.0
    with pytest.raises(ValueError, match="Unknown method"):
        cond.regime_aware_var(r, reg, method="nope")
    with pytest.raises(ValueError, match="one entry per regime"):
        cond.regime_aware_var(r, reg, current_probs=np.array([1.0]))
    with pytest.raises(ValueError, match="sum to one"):
        cond.regime_aware_var(r, reg, current_probs=np.array([0.5, 0.6]))


@pytest.mark.checks("quantlite.regimes.conditional.regime_aware_var")
def test_regime_aware_var_equals_mixture_quantile():
    """The VaR of a regime mixture is the alpha-quantile of sum_i p_i F_i (probability theory)."""
    rng = np.random.default_rng(0)
    n = 400000
    reg = rng.integers(0, 2, size=n)
    r = np.where(reg == 0, 0.01, 0.05) * rng.standard_normal(n)
    got = cond.regime_aware_var(r, reg, alpha=0.05)
    assert got == pytest.approx(np.percentile(r, 5), rel=0.02)


# ---------------------------------------------------------------------------
# regime_integration.risk
# ---------------------------------------------------------------------------


@pytest.mark.checks("quantlite.regime_integration.risk.regime_conditional_var")
@pytest.mark.checks("quantlite.regime_integration.risk.regime_conditional_cvar")
def test_regime_var_cvar_hand_worked_and_edge_cases():
    """Ten observations in regime 'a' (-10..-1)/100: 5% VaR is the linear-interpolated
    percentile -0.0955 and CVaR the mean of values at or below it (-0.1). A regime with one
    observation gives NaN; unequal lengths raise ValueError."""
    r = np.concatenate([np.arange(-10, 0) / 100.0, [0.02]])
    reg = np.array(["a"] * 10 + ["b"])
    var = rrisk.regime_conditional_var(r, reg)
    cvar = rrisk.regime_conditional_cvar(r, reg)
    assert var["a"] == pytest.approx(-0.0955)
    assert cvar["a"] == pytest.approx(-0.10)
    assert np.isnan(var["b"]) and np.isnan(cvar["b"])
    with pytest.raises(ValueError):
        rrisk.regime_conditional_var(r, reg[:-1])
    with pytest.raises(ValueError):
        rrisk.regime_conditional_cvar(r, reg[:-1])
    assert rrisk.regime_conditional_var(r, reg, alpha=0.5)["a"] == pytest.approx(-0.055)


@pytest.mark.checks("quantlite.regime_integration.risk.regime_conditional_var")
@pytest.mark.checks("quantlite.regime_integration.risk.regime_conditional_cvar")
@pytest.mark.checks("quantlite.regime_integration.risk.regime_risk_summary")
def test_risk_functions_handle_nan_returns_by_aligned_dropping():
    """A NaN return should be dropped together with its regime label."""
    r = np.array([0.01, -0.02, np.nan, 0.03, -0.04, 0.02])
    reg = np.array([0, 0, 0, 1, 1, 1])
    v = rrisk.regime_conditional_var(r, reg)
    assert v["0"] == pytest.approx(np.percentile([0.01, -0.02], 5))


@pytest.mark.checks("quantlite.regime_integration.risk.regime_risk_summary")
def test_regime_risk_summary_values_against_numpy_and_scipy(mixed):
    """Per regime and overall: percentile VaR, tail-mean CVaR, std (ddof=1) x sqrt(252),
    scipy skew (biased) and excess kurtosis, and the count."""
    r, reg = mixed
    out = rrisk.regime_risk_summary(r, reg)
    assert set(out) == {"0", "1", "2", "overall"}
    for key, sub in [("0", r[reg == 0]), ("2", r[reg == 2]), ("overall", r)]:
        q = np.percentile(sub, 5)
        assert out[key]["var"] == pytest.approx(q)
        assert out[key]["cvar"] == pytest.approx(sub[sub <= q].mean())
        assert out[key]["volatility"] == pytest.approx(sub.std(ddof=1) * np.sqrt(252))
        assert out[key]["skewness"] == pytest.approx(stats.skew(sub))
        assert out[key]["kurtosis"] == pytest.approx(stats.kurtosis(sub))
        assert out[key]["count"] == len(sub)
    one = rrisk.regime_risk_summary([0.01, 0.02, 0.03], [0, 0, 1])
    assert np.isnan(one["1"]["var"]) and one["1"]["count"] == 1
    with pytest.raises(ValueError):
        rrisk.regime_risk_summary([0.01, 0.02], [0])


@pytest.mark.checks("quantlite.regime_integration.risk.regime_risk_summary")
@pytest.mark.checks("quantlite.regime_integration.reporting.regime_tearsheet")
def test_annualisation_can_follow_the_data_frequency():
    """Monthly data must be annualised with 12 periods a year."""
    r = np.random.default_rng(0).standard_normal(120) * 0.04
    reg = np.zeros(120, dtype=int)
    expected = r.std(ddof=1) * np.sqrt(12)
    got = rrisk.regime_risk_summary(r, reg, freq=12)["overall"]["volatility"]
    assert got == pytest.approx(expected)
    ts = rrep.regime_tearsheet(r, reg, benchmark=r, freq=12)
    assert ts["overall_metrics"]["annualised_volatility"] == pytest.approx(expected)
    assert ts["benchmark_metrics"]["annualised_volatility"] == pytest.approx(expected)
    assert ts["overall_metrics"]["sharpe_ratio"] == pytest.approx(
        r.mean() / r.std(ddof=1) * np.sqrt(12), rel=1e-9)
    with pytest.raises(ValueError, match="freq"):
        rrisk.regime_risk_summary(r, reg, freq=0)
    with pytest.raises(ValueError, match="freq"):
        rrep.regime_tearsheet(r, reg, freq=0)


def _mc_first_passage(p, start, worse, steps, n=20000, seed=3):
    rng = np.random.default_rng(seed)
    cum = np.cumsum(p, axis=1)
    state = np.full(n, start)
    ever = np.zeros(n, dtype=bool)
    out = {}
    for t in range(1, steps + 1):
        state = (rng.random(n)[:, None] > cum[state]).sum(axis=1)
        ever |= np.isin(state, worse)
        out[t] = ever.mean()
    return out


@pytest.mark.checks("quantlite.regime_integration.risk.regime_transition_risk")
def test_transition_risk_is_first_passage_not_state_at_step_k():
    """First passage: P(enter a worse regime at any step up to k), by survival over the
    non-worse states (exact), by 2-state closed form 1 - (1 - p)^k, and by simulated paths
    (20,000, tolerance four binomial standard errors). The old 'in a worse regime at step k'
    figure is smaller and must not be returned."""
    p = np.array([[0.90, 0.07, 0.03], [0.30, 0.50, 0.20], [0.05, 0.15, 0.80]])
    got = rrisk.regime_transition_risk(p, current_regime=2)
    for label, k in (("1_step", 1), ("5_step", 5), ("21_step", 21)):
        assert got[label] == pytest.approx(first_passage(p, 2, [0, 1], k), abs=1e-12)
    assert got["1_step"] == pytest.approx(0.20)
    at_k = np.linalg.matrix_power(p, 21)[2, :2].sum()
    assert got["21_step"] > at_k + 0.05
    mc = _mc_first_passage(p, 2, [0, 1], 21)
    for label, k in (("5_step", 5), ("21_step", 21)):
        se = np.sqrt(got[label] * (1 - got[label]) / 20000)
        assert abs(mc[k] - got[label]) < 4 * se
    p2 = np.array([[0.7, 0.3], [0.1, 0.9]])
    g2 = rrisk.regime_transition_risk(p2, 1)
    assert g2["5_step"] == pytest.approx(1 - 0.9**5) and g2["21_step"] == pytest.approx(1 - 0.9**21)


@pytest.mark.checks("quantlite.regime_integration.risk.regime_transition_risk")
@pytest.mark.checks("quantlite.regime_integration.risk.TransitionRiskResult.summary")
def test_transition_risk_custom_worse_set_edge_cases_and_summary():
    """worse_regimes=[2] from regime 0 on a 3-state chain; empty worse set gives zeros; a
    current regime inside the worse set gives 1.0 (already there); summary quotes the numbers."""
    p = np.array([[0.8, 0.15, 0.05], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]])
    got = rrisk.regime_transition_risk(p, 0, worse_regimes=[2])
    assert got["5_step"] == pytest.approx(first_passage(p, 0, [2], 5), abs=1e-12)
    assert got["21_step"] == pytest.approx(first_passage(p, 0, [2], 21), abs=1e-12)
    zero = rrisk.regime_transition_risk(p, 0)
    assert dict(zero) == {"1_step": 0.0, "5_step": 0.0, "21_step": 0.0}
    assert "nothing to enter" in zero.summary()
    inside = rrisk.regime_transition_risk(p, 2, worse_regimes=[2])
    assert inside["1_step"] == 1.0
    text = got.summary()
    assert f"{got['1_step']:.1%} within 1 step" in text
    assert f"{got['5_step']:.1%} within 5" in text and f"{got['21_step']:.1%} within 21" in text


# ---------------------------------------------------------------------------
# regime_integration.portfolio
# ---------------------------------------------------------------------------


@pytest.mark.checks("quantlite.regime_integration.portfolio.regime_aware_weights")
def test_aware_weights_equal_weight_tilt_and_errors():
    """Equal weight 0.25 each, crisis = regime with the lowest mean now current. Tilt 0.3 on
    two defensive of four: defensive 0.25 x 1.3 = 0.325, offensive 0.25 x (1 - 0.3) = 0.175,
    which already sums to one. Outside crisis the weights are untouched."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((100, 4)) * 0.01, columns=["GLD", "TLT", "SPY", "QQQ"])
    crisis = np.array([0] * 50 + [1] * 50)
    df.iloc[50:] -= 0.02  # regime 1 has the lowest mean
    w = rport.regime_aware_weights(df, crisis, "equal_weight", defensive_tilt=0.3)
    assert w == pytest.approx({"GLD": 0.325, "TLT": 0.325, "SPY": 0.175, "QQQ": 0.175})
    flipped = df.iloc[::-1].reset_index(drop=True)  # depressed rows first, labelled 0
    w2 = rport.regime_aware_weights(flipped, crisis, "equal_weight", defensive_tilt=0.3)
    assert w2 == pytest.approx({a: 0.25 for a in df.columns})
    w3 = rport.regime_aware_weights(
        df, crisis, "equal_weight", defensive_tilt=0.3, defensive_assets=["SPY"]
    )
    # one defensive, three offensive: ratio 1/3, offensive 0.25 x (1 - 0.3/3) = 0.225
    assert w3 == pytest.approx({"GLD": 0.225, "TLT": 0.225, "SPY": 0.325, "QQQ": 0.225})
    with pytest.raises(ValueError):
        rport.regime_aware_weights(df, crisis, "kelly")
    with pytest.raises(ValueError):
        rport.regime_aware_weights(df.iloc[0:0], crisis[:0])


@pytest.mark.checks("quantlite.regime_integration.portfolio.regime_aware_weights")
def test_aware_weights_min_variance_matches_closed_form_when_all_weights_positive():
    """Global minimum variance (Markowitz 1952): w = S^-1 1 / (1' S^-1 1). With vols 1% and
    2% and correlation 0.3 the weights are positive: w1 = (s2^2 - c)/(s1^2 + s2^2 - 2c)."""
    s1, s2, c = 1e-2, 2e-2, 0.3 * 2e-4
    df = exact_cov_frame([[s1**2, c], [c, s2**2]], cols=["A", "B"])
    w = rport.regime_aware_weights(df, np.zeros(len(df), dtype=int), "min_variance")
    w1 = (s2**2 - c) / (s1**2 + s2**2 - 2 * c)
    assert w["A"] == pytest.approx(w1, rel=1e-6) and w["B"] == pytest.approx(1 - w1, rel=1e-6)


@pytest.mark.checks("quantlite.regime_integration.portfolio.regime_aware_weights")
def test_aware_weights_min_variance_long_only_is_optimal():
    """With non-negative weights required, minimise w'Sw: checked by enumerating supports."""
    cov = np.array([[1.0, 0.9, 0.1], [0.9, 1.0, 0.5], [0.1, 0.5, 1.0]]) * 1e-4
    df = exact_cov_frame(cov, cols=["X", "Y", "Z"])
    s = df.cov().to_numpy()
    best = None
    for k in (1, 2, 3):
        for sup in itertools.combinations(range(3), k):
            sub = s[np.ix_(sup, sup)]
            v = np.linalg.solve(sub, np.ones(k))
            v /= v.sum()
            if (v >= -1e-12).all():
                full = np.zeros(3)
                full[list(sup)] = v
                if best is None or full @ s @ full < best[0]:
                    best = (full @ s @ full, full)
    w = rport.regime_aware_weights(df, np.zeros(len(df), dtype=int), "min_variance")
    got = np.array([w["X"], w["Y"], w["Z"]])
    assert got @ s @ got == pytest.approx(best[0], rel=1e-3)


@pytest.mark.checks("quantlite.regime_integration.portfolio.regime_aware_weights")
def test_aware_weights_hrp_option_is_hierarchical_risk_parity():
    """Two-asset HRP weights are s2^2/(s1^2+s2^2) and s1^2/(s1^2+s2^2) (Lopez de Prado 2016,
    recursive bisection with inverse-variance cluster weights)."""
    df = exact_cov_frame([[1e-4, 0.0], [0.0, 4e-4]], cols=["A", "B"])
    w = rport.regime_aware_weights(df, np.zeros(len(df), dtype=int), "hrp")
    assert w["A"] == pytest.approx(0.8, rel=1e-6)


@pytest.mark.checks("quantlite.regime_integration.portfolio.regime_aware_weights")
def test_aware_weights_tilt_never_goes_negative():
    """A tilt towards defensive assets should not turn an offensive asset into a short."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((60, 4)) * 0.01, columns=["GLD", "TLT", "bond", "SPY"])
    w = rport.regime_aware_weights(df, np.zeros(60, dtype=int), "equal_weight", defensive_tilt=0.5)
    assert min(w.values()) >= 0.0


@pytest.mark.checks("quantlite.regime_integration.portfolio.regime_rebalance_signals")
def test_rebalance_signals_hand_worked_confirmation_and_no_look_ahead():
    """A signal fires when `lookback` consecutive observations sit in a new regime. With
    [0,0,1,1,1,1,0,0] and lookback 3 the third 1 is at index 4: one signal, 0 to 1. A
    flip-flop never confirms; lookback 1 fires at the first change; signals computed on a
    prefix are a prefix of the signals on the full series (no look-ahead)."""
    reg = [0, 0, 1, 1, 1, 1, 0, 0]
    assert rport.regime_rebalance_signals(reg, lookback=3) == [
        {"index": 4, "from_regime": 0, "to_regime": 1}
    ]
    assert rport.regime_rebalance_signals([0, 1, 0, 1, 0, 1], lookback=2) == []
    assert rport.regime_rebalance_signals([0, 0, 1, 1], lookback=1)[0]["index"] == 2
    assert rport.regime_rebalance_signals([1], lookback=1) == []
    assert rport.regime_rebalance_signals([], lookback=1) == []
    long = [0, 0, 1, 1, 1, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0]
    full = rport.regime_rebalance_signals(long, lookback=3)
    assert [s["index"] for s in full] == [4, 7, 10, 14]
    for cut in range(2, len(long)):
        part = rport.regime_rebalance_signals(long[:cut], lookback=3)
        assert part == [s for s in full if s["index"] < cut]


def _two_asset_frame(n=300, seed=7, index=None):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"A": rng.standard_normal(n) * 0.01, "B": np.zeros(n)})
    if index is not None:
        df.index = index
    return df


@pytest.mark.checks("quantlite.regime_integration.portfolio.regime_filtered_backtest")
def test_filtered_backtest_one_period_lag_hand_worked():
    """With daily rebalancing and lag 1, the return in period t is earned on weights chosen
    from the regime at t-1: V_t = V_{t-1} (1 + w(reg_{t-1}) . r_t), with V_0 = capital since no
    weights exist before period 0. Computed here with a plain loop. Attribution sums each
    period's portfolio return under the label of that period."""
    df = pd.DataFrame({"A": [0.01, -0.02, 0.03, 0.01, -0.01, 0.02],
                       "B": [0.0, 0.01, 0.0, 0.02, 0.0, 0.01]})
    reg = np.array([0, 1, 1, 0, 0, 1])
    wts = {0: {"A": 1.0, "B": 0.0}, 1: {"A": 0.25, "B": 0.75}}
    out = rport.regime_filtered_backtest(df, wts, reg, rebalance="daily", initial_capital=100.0)
    v, expected, attr = 100.0, [100.0], {"0": 0.0, "1": 0.0}
    for t in range(1, 6):
        w = wts[int(reg[t - 1])]
        ret = w["A"] * df["A"][t] + w["B"] * df["B"][t]
        v *= 1 + ret
        expected.append(v)
        attr[str(reg[t])] += ret
    np.testing.assert_allclose(out["equity_curve"].to_numpy(), expected, rtol=1e-12)
    assert out["total_return"] == pytest.approx((v / 100 - 1) * 100)
    assert out["lag"] == 1
    assert out["regime_attribution"] == pytest.approx(attr)
    assert [h[0] for h in out["weights_history"]] == list(range(6))
    assert out["weights_history"][2][1] == 1
    text = out.summary()
    assert f"{out['total_return']:+.1f}%" in text and "6 periods" in text
    assert "6 weight changes" in text and "known at the end of the period before" in text


@pytest.mark.checks("quantlite.regime_integration.portfolio.regime_filtered_backtest")
def test_filtered_backtest_lag_removes_look_ahead_by_simulation():
    """Labels that mark down days (regime 1 = the asset fell that day) with weights 100% asset
    on 0 and 100% cash on 1. Same-period (lag 0) weights dodge every loss and make a huge gain
    from zero-mean returns; the lagged result must equal an independent numpy loop and be tiny
    in comparison: with 1% vol and 1,000 days the lagged log-return has std about 0.2."""
    rng = np.random.default_rng(42)
    n = 1000
    df = pd.DataFrame({"A": rng.standard_normal(n) * 0.01, "CASH": np.zeros(n)})
    reg = (df["A"].to_numpy() < 0).astype(int)
    wts = {0: {"A": 1.0, "CASH": 0.0}, 1: {"A": 0.0, "CASH": 1.0}}
    lagged = rport.regime_filtered_backtest(df, wts, reg, rebalance="daily")
    peek = rport.regime_filtered_backtest(df, wts, reg, rebalance="daily", lag=0)
    held = np.concatenate([[0.0], df["A"].to_numpy()[1:] * (reg[:-1] == 0)])
    np.testing.assert_allclose(lagged["equity_curve"].to_numpy(), 10000 * np.cumprod(1 + held),
                               rtol=1e-10)
    assert peek["total_return"] > 1e3  # the look-ahead result, in percent (about 4,100)
    assert abs(np.log(lagged["equity_curve"].iloc[-1] / 10000)) < 0.7  # about 3.5 sd of 0.2
    with pytest.raises(ValueError):
        rport.regime_filtered_backtest(df, wts, reg, lag=2)
    with pytest.raises(ValueError):
        rport.regime_filtered_backtest(df, wts, reg[:-1])


def _monthly_expected(df, reg, wts, idx):
    v, w, last_m, exp = 10000.0, None, None, []
    for i in range(len(df)):
        if w is not None and i > 0:
            v *= 1 + w["A"] * df["A"].iloc[i] + w["B"] * df["B"].iloc[i]
        if i == 0 or idx[i].month != last_m:
            w = wts[int(reg[i])]
            last_m = idx[i].month
        exp.append(v)
    return exp


def _monthly_inputs(first_two_equal):
    idx = pd.bdate_range("2021-01-04", periods=60)
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"A": rng.standard_normal(60) * 0.01, "B": rng.standard_normal(60) * 0.005},
                      index=idx)
    reg = rng.integers(0, 2, size=60)
    if first_two_equal:
        reg[1] = reg[0]
    else:
        reg[1] = 1 - reg[0]
    wts = {0: {"A": 0.9, "B": 0.1}, 1: {"A": 0.2, "B": 0.8}}
    return idx, df, reg, wts


@pytest.mark.checks("quantlite.regime_integration.portfolio.regime_filtered_backtest")
def test_filtered_backtest_monthly_rebalance_keeps_weights_within_the_month():
    """Monthly rebalance picks weights on the first observation of each month, from that
    day's regime, and holds them until the next month starts. Independent loop over dates.
    The first two labels are equal so the spurious second rebalance (see next test) is harmless."""
    idx, df, reg, wts = _monthly_inputs(first_two_equal=True)
    out = rport.regime_filtered_backtest(df, wts, reg, rebalance="monthly")
    np.testing.assert_allclose(out["equity_curve"].to_numpy(),
                               _monthly_expected(df, reg, wts, idx), rtol=1e-12)


@pytest.mark.checks("quantlite.regime_integration.portfolio.regime_filtered_backtest")
def test_filtered_backtest_monthly_rebalances_only_at_month_starts():
    """Rebalance dates are the first observation of each month."""
    idx, df, reg, wts = _monthly_inputs(first_two_equal=False)
    out = rport.regime_filtered_backtest(df, wts, reg, rebalance="monthly")
    assert [h[0] for h in out["weights_history"]] == [
        i for i in range(60) if i == 0 or idx[i].month != idx[i - 1].month
    ]


@pytest.mark.checks("quantlite.regime_integration.portfolio.regime_filtered_backtest")
def test_filtered_backtest_lag_zero_earns_the_first_period():
    """Lag 0 applies the weights to the same period, including period 0."""
    df = pd.DataFrame({"A": [0.1, 0.0]})
    out = rport.regime_filtered_backtest(df, {0: {"A": 1.0}}, np.array([0, 0]), lag=0)
    np.testing.assert_allclose(out["equity_curve"].to_numpy(), [11000.0, 11000.0])


@pytest.mark.checks("quantlite.regime_integration.portfolio.regime_filtered_backtest")
def test_filtered_backtest_unknown_rebalance_option_raises():
    """An unknown option must be an error, not a silent buy-and-hold."""
    df = _two_asset_frame(40)
    with pytest.raises(ValueError):
        rport.regime_filtered_backtest(df, {0: {"A": 1.0, "B": 0.0}}, np.zeros(40, dtype=int),
                                       rebalance="quarterly")


@pytest.mark.checks("quantlite.regime_integration.portfolio.regime_filtered_backtest")
def test_filtered_backtest_weekly_rebalances_at_iso_week_starts_and_years_do_not_collide():
    """Weekly rebalancing happens on the first observation of each ISO week, including after a
    gap of a whole year (the same month or week number a year later is a new period)."""
    idx = pd.bdate_range("2021-01-04", periods=15)
    df = pd.DataFrame({"A": np.full(15, 0.001)}, index=idx)
    out = rport.regime_filtered_backtest(
        df, {0: {"A": 1.0}}, np.zeros(15, dtype=int), rebalance="weekly")
    assert [h[0] for h in out["weights_history"]] == [0, 5, 10]
    gap = pd.DatetimeIndex(["2021-03-01", "2021-03-02", "2022-03-01", "2022-03-02"])
    df2 = pd.DataFrame({"A": np.full(4, 0.001)}, index=gap)
    m = rport.regime_filtered_backtest(
        df2, {0: {"A": 1.0}}, np.zeros(4, dtype=int), rebalance="monthly")
    assert [h[0] for h in m["weights_history"]] == [0, 2]
    w = rport.regime_filtered_backtest(
        df2, {0: {"A": 1.0}}, np.zeros(4, dtype=int), rebalance="weekly")
    assert [h[0] for h in w["weights_history"]] == [0, 2]


@pytest.mark.checks("quantlite.regime_integration.risk.regime_risk_summary")
def test_risk_summary_nan_alignment_in_all_three_functions():
    """A NaN is dropped with its label in the summary and CVaR as well as VaR; a length
    mismatch is still reported before anything is dropped."""
    r = np.array([0.01, -0.02, np.nan, 0.03, -0.04, 0.02])
    reg = np.array([0, 0, 0, 1, 1, 1])
    assert rrisk.regime_conditional_cvar(r, reg)["0"] == pytest.approx(-0.02)
    summ = rrisk.regime_risk_summary(r, reg)
    assert summ["0"]["count"] == 2 and summ["overall"]["count"] == 5
    with pytest.raises(ValueError, match="same length"):
        rrisk.regime_conditional_var(r, reg[:-1])


@pytest.mark.checks("quantlite.regime_integration.portfolio.regime_filtered_backtest")
def test_filtered_backtest_missing_regime_weights_fall_back_to_equal_weight():
    """Behaviour: a regime with no weight set is given equal weights across assets, silently.
    Two assets, returns 0.02 and 0.0: equity grows 1% a period."""
    df = pd.DataFrame({"A": [0.0, 0.02, 0.02], "B": [0.0, 0.0, 0.0]})
    out = rport.regime_filtered_backtest(df, {}, np.array([5, 5, 5]), rebalance="daily")
    np.testing.assert_allclose(out["equity_curve"].to_numpy(), [10000, 10100, 10201])


@pytest.mark.checks("quantlite.regime_integration.portfolio.RegimeBacktestResult.summary")
def test_backtest_result_summary_states_lag_and_numbers():
    """The summary names the timing assumption of the lag used and quotes total return, the
    number of periods and the summed return per regime."""
    df = pd.DataFrame({"A": [0.0, 0.02, 0.02], "B": [0.0, 0.0, 0.0]})
    wts = {0: {"A": 1.0, "B": 0.0}}
    r1 = rport.regime_filtered_backtest(df, wts, np.array([0, 0, 0]), rebalance="daily")
    r0 = rport.regime_filtered_backtest(df, wts, np.array([0, 0, 0]), rebalance="daily", lag=0)
    assert "known at the end of the period before" in r1.summary()
    assert "that same period's regime" in r0.summary()
    assert "regime 0 +4.0%" in r1.summary()
    assert f"{r1['total_return']:+.1f}%" in r1.summary()


# ---------------------------------------------------------------------------
# regime_integration.reporting
# ---------------------------------------------------------------------------


@pytest.mark.checks("quantlite.regime_integration.reporting.regime_tearsheet")
def test_tearsheet_equity_drawdown_and_overall_metrics_hand_worked():
    """Equity = capital x cumulative product of (1 + r); drawdown measured from the running
    peak including the starting capital; total return, geometric annualisation over 252,
    volatility std x sqrt(252). Returns [-0.1, 0.05, -0.2, 0.3] checked by hand."""
    r = np.array([-0.1, 0.05, -0.2, 0.3])
    reg = np.array([1, 0, 1, 0])
    ts = rrep.regime_tearsheet(r, reg, initial_capital=10000.0)
    eq = [9000.0, 9450.0, 7560.0, 9828.0]
    np.testing.assert_allclose(ts["equity_curve"].to_numpy(), eq)
    np.testing.assert_allclose(ts["drawdowns"].to_numpy(),
                               [-0.1, -0.055, -0.244, -0.0172], atol=1e-12)
    om = ts["overall_metrics"]
    assert om["total_return"] == pytest.approx(-0.0172)
    assert om["max_drawdown"] == pytest.approx(-0.244)
    assert om["annualised_return"] == pytest.approx((1 - 0.0172) ** (252 / 4) - 1)
    assert om["annualised_volatility"] == pytest.approx(r.std(ddof=1) * np.sqrt(252))
    assert om["n_observations"] == 4
    assert ts["time_in_regime"] == {"0": 0.5, "1": 0.5}
    assert ts["regime_metrics"]["1"]["count"] == 2
    assert "benchmark_metrics" not in ts


@pytest.mark.checks("quantlite.regime_integration.reporting.regime_tearsheet")
def test_tearsheet_sharpe_is_mean_over_std_annualised():
    """Sharpe 1994: (mean return - risk-free) / std, scaled by sqrt(252) for daily data."""
    r = np.random.default_rng(0).standard_normal(504) * 0.02 + 0.001
    ts = rrep.regime_tearsheet(r, np.zeros(504, dtype=int))
    assert ts["overall_metrics"]["sharpe_ratio"] == pytest.approx(
        r.mean() / r.std(ddof=1) * np.sqrt(252), rel=0.02)


@pytest.mark.checks("quantlite.regime_integration.reporting.regime_tearsheet")
def test_tearsheet_benchmark_series_index_and_edge_cases():
    """Benchmark metrics follow the same arithmetic on the benchmark returns; a Series input
    keeps its index; mismatched regimes raise ValueError; a single observation has zero
    volatility and zero Sharpe."""
    idx = pd.date_range("2022-01-03", periods=4, freq="B")
    r = pd.Series([0.01, -0.02, 0.03, 0.0], index=idx)
    b = np.array([0.02, 0.0, -0.01, 0.01])
    ts = rrep.regime_tearsheet(r, np.array([0, 0, 1, 1]), benchmark=b)
    assert list(ts["equity_curve"].index) == list(idx)
    bm = ts["benchmark_metrics"]
    beq = 10000 * np.cumprod(1 + b)
    assert bm["total_return"] == pytest.approx(beq[-1] / 10000 - 1)
    assert bm["annualised_volatility"] == pytest.approx(b.std(ddof=1) * np.sqrt(252))
    peak = np.maximum(np.maximum.accumulate(beq), 10000)
    assert bm["max_drawdown"] == pytest.approx(((beq - peak) / peak).min())
    with pytest.raises(ValueError):
        rrep.regime_tearsheet(r, np.array([0, 1]))
    one = rrep.regime_tearsheet([0.01], [0])
    assert one["overall_metrics"]["annualised_volatility"] == 0.0
    assert one["overall_metrics"]["sharpe_ratio"] == 0.0


@pytest.mark.checks("quantlite.regime_integration.reporting.regime_performance_attribution")
def test_performance_attribution_sums_simple_returns_by_regime():
    """Hand-worked: regime 'a' returns [0.10, 0.10, -0.05] sum 0.15, regime 'b' [0.02, -0.02]
    sum 0.0; total of summed returns 0.15, so 'a' contributes 100%, mean 0.05, count 3.
    Behaviour: cumulative_return is the plain SUM of period returns, not their compounding."""
    r = np.array([0.10, 0.02, 0.10, -0.02, -0.05])
    reg = np.array(["a", "b", "a", "b", "a"])
    out = rrep.regime_performance_attribution(r, reg)
    assert out["a"]["cumulative_return"] == pytest.approx(0.15)
    assert out["a"]["contribution_pct"] == pytest.approx(100.0)
    assert out["a"]["mean_return"] == pytest.approx(0.05) and out["a"]["count"] == 3
    assert out["b"]["cumulative_return"] == pytest.approx(0.0)
    zero = rrep.regime_performance_attribution([0.01, -0.01], [0, 1])
    assert zero["0"]["contribution_pct"] == 0.0
    with pytest.raises(ValueError):
        rrep.regime_performance_attribution([0.1], [0, 1])


@pytest.mark.checks("quantlite.regime_integration.reporting.regime_performance_attribution")
def test_performance_attribution_adds_up_to_the_sum_of_returns():
    """Arithmetic attribution, as the docstring states: each regime's 'cumulative_return' is
    the sum of its period returns, so the regimes add to the sum of all returns (0.33 here),
    which is not the compounded total (0.372)."""
    r = np.array([0.10, 0.10, 0.05, -0.02, 0.07, 0.03])
    reg = np.array([0, 0, 1, 1, 0, 1])
    out = rrep.regime_performance_attribution(r, reg)
    total = sum(v["cumulative_return"] for v in out.values())
    assert total == pytest.approx(r.sum()) == pytest.approx(0.33)
    assert total != pytest.approx(np.prod(1 + r) - 1)


@pytest.mark.checks("quantlite.regime_integration.reporting.regime_comparison_table")
def test_comparison_table_rows_match_numpy_figures():
    """Markdown table: header with the confidence level, one row per regime plus overall, each
    cell formatted from numpy: count, std x sqrt(252) as a percentage, VaR, CVaR, skew, kurtosis."""
    rng = np.random.default_rng(2)
    r = rng.standard_normal(60) * 0.01
    reg = np.array([0] * 30 + [1] * 30)
    table = rrep.regime_comparison_table(r, reg, alpha=0.1).splitlines()
    assert "VaR (90%)" in table[0] and "CVaR (90%)" in table[0]
    assert len(table) == 5 and table[2].startswith("| 0 |") and table[4].startswith("| overall |")
    sub = r[reg == 0]
    q = np.percentile(sub, 10)
    vol = sub.std(ddof=1) * np.sqrt(252)
    cvar = sub[sub <= q].mean()
    expected = (
        f"| 0 | 30 | {vol:.2%} | {q:.4f} | {cvar:.4f} | "
        f"{stats.skew(sub):.2f} | {stats.kurtosis(sub):.2f} |"
    )
    assert table[2] == expected
    nan_row = rrep.regime_comparison_table([0.01, 0.02, 0.03], [0, 0, 1]).splitlines()[3]
    assert "nan" in nan_row


@pytest.mark.checks("quantlite.regime_integration.reporting.regime_comparison_table")
def test_comparison_table_orders_numeric_regimes_numerically():
    """Regimes 2 and 10 should appear in numeric order."""
    r = np.array([0.01, -0.01, 0.02, 0.03, -0.02, 0.01])
    reg = np.array([2, 2, 2, 10, 10, 10])
    rows = rrep.regime_comparison_table(r, reg).splitlines()[2:]
    assert [row.split("|")[1].strip() for row in rows] == ["2", "10", "overall"]
