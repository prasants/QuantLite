"""Definition checks for QuantLite portfolio construction.

Each test names the public function it checks with the ``checks`` marker. Expected values
come from closed forms, hand computation or scipy/numpy written out here, never from
QuantLite itself.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog, minimize_scalar

import quantlite.data
from quantlite import diversification as dv
from quantlite import pipeline as pl
from quantlite.portfolio import dynamic_kelly as dk
from quantlite.portfolio import ensemble as en
from quantlite.portfolio import optimisation as op
from quantlite.portfolio import rebalancing as rb
from quantlite.portfolio import regime_bl as rbl
from quantlite.portfolio import tail_risk_parity as trp
from quantlite.portfolio import walkforward as wf

SQ252 = np.sqrt(252.0)


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------
def exact_cov_returns(cov, mean, T=400, seed=0, index=None):
    """Returns whose sample mean and sample covariance (ddof=1) equal the targets exactly."""
    cov = np.asarray(cov, dtype=float)
    n = len(mean)
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(T, n))
    z = z - z.mean(axis=0)
    s = z.T @ z / (T - 1)
    z = z @ np.linalg.inv(np.linalg.cholesky(s)).T
    x = z @ np.linalg.cholesky(cov).T + np.asarray(mean, dtype=float)
    return pd.DataFrame(x, columns=list("abcdef")[:n], index=index)


def corr_cov(sigmas, rho_pairs=None):
    """Covariance from volatilities and a dict {(i, j): rho} (others zero)."""
    sig = np.asarray(sigmas, dtype=float)
    c = np.eye(len(sig))
    for (i, j), r in (rho_pairs or {}).items():
        c[i, j] = c[j, i] = r
    return c * np.outer(sig, sig)


def wvec(d, cols=None):
    cols = cols or list(d.keys())
    return np.array([d[c] for c in cols], dtype=float)


def std_sharpe(df, w, rf=0.0, freq=252):
    """Sharpe ratio by the usual definition: mean excess periodic return over its std,
    scaled by sqrt(freq); the risk-free rate is converted to a periodic rate geometrically."""
    mu = df.mean().values
    s = df.cov().values
    rf_p = (1 + rf) ** (1 / freq) - 1
    return float((w @ mu - rf_p) / np.sqrt(w @ s @ w) * np.sqrt(freq))


def bl_reference(df, caps, views, conf, tau=0.05, lam=2.5, freq=252):
    """Black-Litterman (He and Litterman 1999) in the 'Theil' form, absolute views.

    mu = pi + tau S P' (P tau S P' + Omega)^-1 (Q - P pi);  M = tau S - tau S P' (...)^-1 P tau S
    Confidence c maps to Omega_ii = (1/c - 1) * p_i tau S p_i' (the docstring gives only
    'confidence 0 to 1, 1 = certain'; this is the convention the library states in code).
    Returns (posterior mean, S + M)."""
    names = list(df.columns)
    s = df.cov().values * freq
    w = np.array([caps[a] for a in names], dtype=float)
    w = w / w.sum()
    pi = lam * s @ w
    va = [a for a in names if a in views]
    if not va:
        return pi, s
    p = np.zeros((len(va), len(names)))
    q = np.zeros(len(va))
    om = np.zeros(len(va))
    for i, a in enumerate(va):
        p[i, names.index(a)] = 1.0
        q[i] = views[a]
        c = min(max(conf.get(a, 0.5), 0.001), 0.999)
        om[i] = (1 / c - 1) * tau * (p[i] @ s @ p[i])
    ts = tau * s
    k = p @ ts @ p.T + np.diag(om)
    mu = pi + ts @ p.T @ np.linalg.solve(k, q - p @ pi)
    m = ts - ts @ p.T @ np.linalg.solve(k, p @ ts)
    return mu, s + m


@pytest.fixture
def three_assets():
    """Three assets with distinct vols, mild correlation, positive drift. Sample moments exact."""
    cov = corr_cov([0.010, 0.020, 0.015], {(0, 1): 0.3, (1, 2): 0.2})
    mean = np.array([0.0005, 0.0008, 0.0003])
    return exact_cov_returns(cov, mean, T=400, seed=1), cov, mean


# ---------------------------------------------------------------------------------------
# quantlite.diversification
# ---------------------------------------------------------------------------------------
@pytest.mark.checks("quantlite.diversification.herfindahl_index")
def test_herfindahl_index():
    """Herfindahl-Hirschman index is the sum of squared weights: 1/n for equal weights, 1 for
    a single position."""
    assert dv.herfindahl_index([0.5, 0.3, 0.2]) == pytest.approx(0.25 + 0.09 + 0.04, abs=1e-15)
    assert dv.herfindahl_index(np.ones(8) / 8) == pytest.approx(1 / 8, abs=1e-15)
    assert dv.herfindahl_index([1.0]) == 1.0
    assert dv.herfindahl_index([]) == 0.0  # empty portfolio: empty sum


@pytest.mark.checks("quantlite.diversification.diversification_ratio")
def test_diversification_ratio():
    """Choueifaty and Coignard (2008): DR = (w . sigma) / sqrt(w' Sigma w). Equals 1 for
    perfectly correlated assets."""
    w = np.array([0.5, 0.5])
    vol = np.array([0.2, 0.1])
    cov = np.diag(vol ** 2)  # uncorrelated: numerator 0.15, denominator sqrt(0.0125)
    assert dv.diversification_ratio(w, vol, cov) == pytest.approx(0.15 / np.sqrt(0.0125), rel=1e-12)
    cov1 = np.outer(vol, vol)  # rho = 1
    assert dv.diversification_ratio(w, vol, cov1) == pytest.approx(1.0, abs=1e-12)
    # edge: zero-risk portfolio returns 1.0 by the library's convention
    assert dv.diversification_ratio([1.0], [0.0], [[0.0]]) == 1.0


@pytest.mark.checks("quantlite.diversification.entropy_diversification")
def test_entropy_diversification_hand():
    """Shannon entropy of the weights divided by ln(n): uniform -> 1, single position -> 0."""
    w = np.array([0.5, 0.25, 0.25])
    h = -(0.5 * np.log(0.5) + 2 * 0.25 * np.log(0.25))
    assert dv.entropy_diversification(w) == pytest.approx(h / np.log(3), rel=1e-12)
    assert dv.entropy_diversification(np.ones(5) / 5) == pytest.approx(1.0, abs=1e-12)
    assert dv.entropy_diversification([1.0, 0.0, 0.0]) == 0.0
    assert dv.entropy_diversification([]) == 0.0


@pytest.mark.checks("quantlite.diversification.entropy_diversification")
def test_entropy_diversification_counts_held_positions():
    """Normalised Shannon entropy H(w)/ln(n) with n the number of non-zero weights, as the
    docstring states: [0.5, 0.5, 0, 0] is two equal positions and gives 1.0."""
    assert dv.entropy_diversification([0.5, 0.5, 0.0, 0.0]) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.checks("quantlite.diversification.effective_number_of_bets")
def test_effective_number_of_bets_identity_covariance():
    """Docstring: exp(entropy of PCA-explained variance). Identity covariance of 4 assets has
    four equal eigenvalues, so ENB = 4; one dominant eigenvalue gives about 1."""
    assert dv.effective_number_of_bets(np.ones(4) / 4, np.eye(4)) == pytest.approx(4.0, rel=1e-12)
    cov = np.diag([1.0, 1e-9, 1e-9, 1e-9])
    assert dv.effective_number_of_bets(np.ones(4) / 4, cov) == pytest.approx(1.0, abs=1e-6)
    # edge: an all-zero covariance has no variance to spread
    assert dv.effective_number_of_bets([1.0], [[0.0]]) == 1.0


@pytest.mark.checks("quantlite.diversification.effective_number_of_bets")
def test_effective_number_of_bets_meucci_values_and_errors():
    """Meucci (2009): identity covariance with equal weights on n assets gives n; one asset
    gives 1; diag(0.04, 0.01) with weights (0.9, 0.1) gives 1.0211; a different portfolio on the
    same covariance gives a different number. Mismatched sizes raise."""
    assert dv.effective_number_of_bets(np.ones(5) / 5, np.eye(5)) == pytest.approx(5.0, rel=1e-12)
    assert dv.effective_number_of_bets([1.0], [[0.04]]) == pytest.approx(1.0, abs=1e-12)
    cov = np.diag([0.04, 0.01])
    assert dv.effective_number_of_bets([0.9, 0.1], cov) == pytest.approx(1.0211, abs=5e-5)
    assert dv.effective_number_of_bets([0.5, 0.5], cov) != pytest.approx(
        dv.effective_number_of_bets([0.9, 0.1], cov), abs=1e-3)
    with pytest.raises(ValueError, match="one weight per asset"):
        dv.effective_number_of_bets([0.5, 0.5, 0.0], cov)


@pytest.mark.checks("quantlite.diversification.effective_number_of_bets")
def test_effective_number_of_bets_uses_weights():
    """Meucci (2009), 'Managing Diversification': ENB = exp(-sum p_i ln p_i) with p_i the share
    of portfolio variance carried by principal component i."""
    cov = np.diag([0.04, 0.01])
    w = np.array([0.9, 0.1])
    contrib = w ** 2 * np.diag(cov)  # S diagonal, so principal portfolios are the assets
    p = contrib / contrib.sum()
    expected = float(np.exp(-np.sum(p * np.log(p))))
    assert dv.effective_number_of_bets(w, cov) == pytest.approx(expected, rel=1e-6)


def _tail_data(seed=0, T=400):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, [0.01, 0.02, 0.015], size=(T, 3)), columns=list("abc"))


@pytest.mark.checks("quantlite.diversification.tail_diversification")
def test_tail_diversification_is_the_diversification_ratio():
    """Choueifaty and Coignard (2008): diversification ratio = weighted-average vol / portfolio
    vol, here over the full sample, and the same ratio inside the worst-alpha tail."""
    rng = np.random.default_rng(3)
    x = rng.normal(0, 0.01, 500)
    df = pd.DataFrame({"a": x, "b": x})  # perfectly correlated twins
    out = dv.tail_diversification(df, [0.5, 0.5])
    assert out["normal_diversification"] == pytest.approx(1.0, abs=1e-9)
    assert out["tail_diversification"] == pytest.approx(1.0, abs=1e-9)
    assert out["tail_concentration_ratio"] == pytest.approx(1.0, abs=1e-9)


@pytest.mark.checks("quantlite.diversification.tail_diversification")
def test_tail_diversification_matches_diversification_ratio_and_tail_cvars():
    """normal = diversification_ratio on the sample; tail = sum(w CVaR_i) / CVaR_p with each
    CVaR on that series' own worst 5% (20 of 400 observations)."""
    df = _tail_data(seed=4)
    w = np.array([0.5, 0.3, 0.2])
    out = dv.tail_diversification(df, w, alpha=0.05)
    sig = df.values.std(axis=0)
    cov = np.cov(df.values.T, bias=True)
    assert out["normal_diversification"] == pytest.approx(
        dv.diversification_ratio(w, sig, cov), rel=1e-12)
    cv = np.array([-np.sort(df.values[:, j])[:20].mean() for j in range(3)])
    port = df.values @ w
    assert out["tail_diversification"] == pytest.approx(
        float(w @ cv) / -np.sort(port)[:20].mean(), rel=1e-12)
    assert out["tail_diversification"] > 1.0


@pytest.mark.checks("quantlite.diversification.tail_diversification")
def test_tail_diversification_behaviour():
    """Docstring: returns normal, tail and their ratio. The ratio key equals tail / normal."""
    df = _tail_data()
    w = np.array([0.4, 0.3, 0.3])
    out = dv.tail_diversification(df, w, alpha=0.05)
    assert set(out) == {"normal_diversification", "tail_diversification",
                        "tail_concentration_ratio"}
    assert out["tail_concentration_ratio"] == pytest.approx(
        out["tail_diversification"] / out["normal_diversification"], rel=1e-12)
    # edge: a constant portfolio has zero vol, so the library falls back to 1.0
    flat = pd.DataFrame({"a": np.zeros(50), "b": np.zeros(50)})
    assert dv.tail_diversification(flat, [0.5, 0.5])["normal_diversification"] == 1.0


@pytest.mark.checks("quantlite.diversification.marginal_tail_risk_contribution")
def test_marginal_tail_risk_contribution_sums_to_cvar():
    """Euler (component) decomposition of expected shortfall (Tasche 2000): contribution_i =
    w_i E[r_i | portfolio return in its worst alpha tail]; contributions add to the portfolio
    mean tail return. With T = 100 and alpha = 5% the tail is the 5 worst days."""
    rng = np.random.default_rng(5)
    df = pd.DataFrame(rng.normal(0, [0.01, 0.02, 0.015], size=(100, 3)), columns=list("abc"))
    w = np.array([0.5, 0.3, 0.2])
    out = dv.marginal_tail_risk_contribution(df, w, alpha=0.05)
    port = df.values @ w
    worst = np.argsort(port)[:5]
    expected = w * df.values[worst].mean(axis=0)
    assert wvec(out, list("abc")) == pytest.approx(expected, rel=1e-12)
    assert sum(out.values()) == pytest.approx(np.sort(port)[:5].mean(), rel=1e-12)
    assert all(v < 0 for v in out.values())  # losses carry a negative sign


# ---------------------------------------------------------------------------------------
# quantlite.pipeline
# ---------------------------------------------------------------------------------------
def _stub_frames():
    """An equity on weekdays (New York dates) and a crypto asset on every day (UTC)."""
    d_all = pd.date_range("2024-01-01", "2024-01-08", freq="D")
    d_eq = pd.DatetimeIndex([d for d in d_all if d.weekday() < 5])
    eq_close = pd.Series([100.0, 101, 102, 103, 104, 105], index=d_eq)
    cr_close = pd.Series([10.0, 11, 12, 13, 14, 15, 16, 17], index=d_all)
    eq = pd.DataFrame({"Close": eq_close.values}, index=d_eq.tz_localize("America/New_York"))
    cr = pd.DataFrame({"close": cr_close.values}, index=d_all.tz_localize("UTC"))
    return {"EQ": eq, "CR": cr}


@pytest.mark.checks("quantlite.pipeline.fetch")
def test_fetch_alignment_with_stubbed_data(monkeypatch):
    """pipeline.fetch (network stubbed): prices are aligned on dates common to every asset and
    only then differenced, so a return spans any gap in the shared calendar. Expected returns
    are computed by hand from the stub prices; the first row is dropped."""
    calls = {}

    def stub(tickers, source=None, period=None, **kw):
        calls.update(tickers=tickers, source=source, period=period, kw=kw)
        return _stub_frames()

    monkeypatch.setattr(quantlite.data, "fetch", stub)
    out = pl.fetch(["EQ", "CR"], period="1y", source="yahoo", interval="1d")
    assert calls["tickers"] == ["EQ", "CR"] and calls["period"] == "1y"
    assert calls["kw"] == {"interval": "1d"}
    # common dates: 1, 2, 3, 4, 5 and 8 January; five returns
    assert list(out.index.strftime("%Y-%m-%d")) == [
        "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
    assert out["EQ"].values == pytest.approx(
        [101 / 100 - 1, 102 / 101 - 1, 103 / 102 - 1, 104 / 103 - 1, 105 / 104 - 1], rel=1e-12)
    # crypto's Friday-to-Monday return spans the weekend: 17 / 14 - 1
    assert out["CR"].values == pytest.approx(
        [11 / 10 - 1, 12 / 11 - 1, 13 / 12 - 1, 14 / 13 - 1, 17 / 14 - 1], rel=1e-12)
    assert out.index.tz is None


@pytest.mark.checks("quantlite.pipeline.fetch")
def test_fetch_string_ticker_and_column_fallbacks(monkeypatch):
    """A single ticker string is wrapped in a list; when neither 'close' nor 'Close' exists the
    last column is used (docstring-free fallback, checked by hand); a non-dict result raises."""
    idx = pd.date_range("2024-02-01", periods=3, freq="D")
    frame = pd.DataFrame({"open": [1.0, 1.0, 1.0], "adj": [50.0, 55.0, 55.0]}, index=idx)
    seen = {}

    def stub(tickers, source=None, period=None, **kw):
        seen["t"] = tickers
        return {"X": frame}

    monkeypatch.setattr(quantlite.data, "fetch", stub)
    out = pl.fetch("X")
    assert seen["t"] == ["X"]
    assert out["X"].values == pytest.approx([0.1, 0.0], abs=1e-12)

    monkeypatch.setattr(quantlite.data, "fetch", lambda *a, **k: frame)
    with pytest.raises(TypeError):
        pl.fetch(["X"])


def _two_regime_returns(seed=0, n=300):
    rng = np.random.default_rng(seed)
    calm = rng.normal(0.0008, 0.004, n // 2)
    wild = rng.normal(-0.001, 0.03, n - n // 2)
    return pd.Series(np.r_[calm, wild])


@pytest.mark.checks("quantlite.pipeline.detect_regimes")
def test_detect_regimes_signal_reduction(monkeypatch):
    """detect_regimes reduces a multi-asset frame to one series before the HMM: 'mean' is the
    cross-sectional mean, 'min' the cross-sectional minimum, 'pca' the first principal
    component (its variance is the largest eigenvalue of the covariance)."""
    import quantlite.regimes.hmm as hmm

    rng = np.random.default_rng(2)
    df = pd.DataFrame(rng.normal(0, [0.01, 0.02, 0.03], size=(120, 3)), columns=list("abc"))
    captured = {}

    class Fake:
        regime_labels = np.zeros(120, dtype=int)

    def fake_fit(sig, n_regimes=3, rng_seed=None):
        captured["sig"] = np.asarray(sig, dtype=float)
        captured["n"] = n_regimes
        captured["seed"] = rng_seed
        return Fake()

    monkeypatch.setattr(hmm, "fit_regime_model", fake_fit)
    pl.detect_regimes(df, signal="mean", n_regimes=2, rng_seed=7)
    assert captured["sig"] == pytest.approx(df.values.mean(axis=1), rel=1e-12)
    assert captured["n"] == 2 and captured["seed"] == 7
    pl.detect_regimes(df, signal="min")
    assert captured["sig"] == pytest.approx(df.values.min(axis=1), rel=1e-12)
    pl.detect_regimes(df, signal="pca")
    top = np.linalg.eigvalsh(np.cov(df.values, rowvar=False))[-1]
    assert np.var(captured["sig"], ddof=1) == pytest.approx(top, rel=1e-9)


@pytest.mark.checks("quantlite.pipeline.detect_regimes")
def test_detect_regimes_hmm_and_errors():
    """A series whose first half is calm and second half volatile is split into at least two
    labels, with one label dominating each half; labels have the input's length. Unknown
    method or signal raise ValueError."""
    pytest.importorskip("hmmlearn")
    s = _two_regime_returns()
    labels = pl.detect_regimes(s.to_frame("x"), n_regimes=2, rng_seed=0)
    assert len(labels) == len(s)
    first = np.bincount(labels[:150]).argmax()
    second = np.bincount(labels[150:]).argmax()
    assert first != second
    assert (labels[:150] == first).mean() > 0.8 and (labels[150:] == second).mean() > 0.8
    with pytest.raises(ValueError):
        pl.detect_regimes(s.to_frame("x"), method="kmeans")
    with pytest.raises(ValueError):
        pl.detect_regimes(s.to_frame("x"), signal="median")


def _hrp_example():
    """A, B correlated (0.9), C independent; sigma = 10%, 20%, 15% daily; exact moments."""
    cov = corr_cov([0.10, 0.20, 0.15], {(0, 1): 0.9})
    return exact_cov_returns(cov, np.zeros(3), T=300, seed=4), cov


def _hrp_by_hand():
    """Lopez de Prado (2016): clusters {A,B} and {C}; C is the single leaf, the pair splits by
    inverse variance. Worked from the covariance numbers."""
    va, vb, vc = 0.10 ** 2, 0.20 ** 2, 0.15 ** 2
    ia = np.array([1 / va, 1 / vb])
    ia = ia / ia.sum()  # (0.8, 0.2)
    c_ab = 0.9 * 0.10 * 0.20
    v_ab = ia[0] ** 2 * va + ia[1] ** 2 * vb + 2 * ia[0] * ia[1] * c_ab
    w_c = v_ab / (vc + v_ab)
    rest = 1 - w_c
    w_a = rest * vb / (va + vb)
    return np.array([w_a, rest - w_a, w_c])


@pytest.mark.checks("quantlite.pipeline.construct_portfolio")
def test_construct_portfolio_equal_weight_and_errors(three_assets):
    """equal_weight gives 1/n each; weights sum to 1; unknown method and a missing regimes
    array raise ValueError."""
    df, _, _ = three_assets
    w = pl.construct_portfolio(df, method="equal_weight", regime_aware=False)
    assert wvec(w) == pytest.approx([1 / 3] * 3, abs=1e-15)
    with pytest.raises(ValueError):
        pl.construct_portfolio(df, method="magic", regime_aware=False)
    with pytest.raises(ValueError):
        pl.construct_portfolio(df, regime_aware=True, regimes=None)


@pytest.mark.checks("quantlite.pipeline.construct_portfolio")
def test_construct_portfolio_hrp_unaware_matches_hand(three_assets):
    """With regime_aware=False, method='hrp' is Lopez de Prado's hierarchical risk parity."""
    df, _ = _hrp_example()
    w = pl.construct_portfolio(df, method="hrp", regime_aware=False)
    assert wvec(w, list("abc")) == pytest.approx(_hrp_by_hand(), rel=1e-9)
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.checks("quantlite.pipeline.construct_portfolio")
def test_construct_portfolio_hrp_same_under_regime_awareness():
    """Same method name, same data, a regime vector with one regime (no tilt applies since no
    asset name is defensive): the weights should be the HRP weights either way."""
    df, _ = _hrp_example()
    regimes = np.zeros(len(df), dtype=int)
    w = pl.construct_portfolio(df, method="hrp", regime_aware=True, regimes=regimes)
    assert wvec(w, list("abc")) == pytest.approx(_hrp_by_hand(), rel=1e-6)


@pytest.mark.checks("quantlite.pipeline.construct_portfolio")
def test_construct_portfolio_min_variance_is_long_only_optimum():
    """Long-only minimum variance: minimise w'Sw with w >= 0, sum w = 1. The expected weights are
    found by scipy SLSQP on the exact covariance in the test."""
    from scipy.optimize import minimize

    rng = np.random.default_rng(0)
    a = rng.normal(size=(4, 4))
    cov = a @ a.T / 4 * 1e-4
    df = exact_cov_returns(cov, np.zeros(4), T=400, seed=0)
    res = minimize(lambda x: x @ cov @ x, np.ones(4) / 4, method="SLSQP",
                   bounds=[(0, 1)] * 4, constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}],
                   options={"ftol": 1e-14, "maxiter": 500})
    w = pl.construct_portfolio(df, method="min_variance", regime_aware=False)
    assert wvec(w, list("abcd")) == pytest.approx(res.x, abs=1e-4)


@pytest.mark.checks("quantlite.pipeline.construct_portfolio")
def test_construct_portfolio_regime_tilt_sums_to_one():
    """Docstring: weights sum to 1.0 with a defensive tilt in the crisis regime. The crisis
    regime is the one with the lowest mean return, and defensive names (GLD, TLT) gain."""
    rng = np.random.default_rng(8)
    n = 200
    df = pd.DataFrame(rng.normal(0.0005, 0.01, size=(n, 3)), columns=["SPY", "GLD", "QQQ"])
    regimes = np.zeros(n, dtype=int)
    regimes[-40:] = 1
    df.iloc[-40:] = df.iloc[-40:] - 0.02  # regime 1 clearly worst, and it is the current one
    crisis = pl.construct_portfolio(df, method="equal_weight", regime_aware=True, regimes=regimes)
    assert sum(crisis.values()) == pytest.approx(1.0, abs=1e-12)
    assert crisis["GLD"] > 1 / 3 and crisis["SPY"] < 1 / 3 and crisis["QQQ"] < 1 / 3
    # the crash comes first and the market has since recovered: no tilt now
    old_crash = df.copy()
    old_crash.iloc[-40:] = old_crash.iloc[-40:] + 0.02
    old_crash.iloc[:40] = old_crash.iloc[:40] - 0.02
    labels = np.zeros(n, dtype=int)
    labels[:40] = 1
    calm_now = pl.construct_portfolio(old_crash, method="equal_weight", regime_aware=True,
                                      regimes=labels)
    assert wvec(calm_now) == pytest.approx([1 / 3] * 3, abs=1e-12)


def _bt_frame():
    idx = pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"])
    r = pd.DataFrame({"a": [0.10, 0.10, 0.0, 0.0], "b": [0.0, 0.0, 0.10, 0.0]}, index=idx)
    return r


@pytest.mark.checks("quantlite.pipeline.backtest")
def test_backtest_monthly_rebalance_by_hand():
    """Holdings drift between rebalances and are reset to target on the first period of each
    month. Worked by hand for 50/50, capital 10 000: day 1 -> 10 500, day 2 -> 11 050, then on
    1 February reset to 5 525 each and asset b gains 10% -> 11 602.5. Daily rebalancing gives
    11 576.25 on the same data."""
    r = _bt_frame()
    m = pl.backtest(r, {"a": 0.5, "b": 0.5}, rebalance="monthly", initial_capital=10000.0)
    assert m["equity_curve"].values == pytest.approx([10500, 11050, 11602.5, 11602.5], rel=1e-12)
    d = pl.backtest(r, {"a": 0.5, "b": 0.5}, rebalance="daily", initial_capital=10000.0)
    assert d["equity_curve"].values == pytest.approx(
        [10500, 11025, 11576.25, 11576.25], rel=1e-12)
    assert m["total_return"] == pytest.approx(0.16025, abs=1e-12)


@pytest.mark.checks("quantlite.pipeline.backtest")
def test_backtest_statistics_and_drawdown_from_start():
    """total return = final/initial - 1; annualised return = (1 + total)^(252/n) - 1 for daily
    data; vol = std(ddof=1) sqrt(252); the drawdown is measured from the starting capital, so
    a first-day loss counts."""
    rng = np.random.default_rng(11)
    r = pd.DataFrame({"a": rng.normal(0.0004, 0.01, 252)})
    out = pl.backtest(r, {"a": 1.0})
    eq = 10000 * np.cumprod(1 + r["a"].values)
    assert out["total_return"] == pytest.approx(eq[-1] / 10000 - 1, rel=1e-12)
    assert out["annualised_return"] == pytest.approx(out["total_return"], rel=1e-12)  # n = 252
    assert out["annualised_volatility"] == pytest.approx(r["a"].std(ddof=1) * SQ252, rel=1e-12)
    peak = np.maximum.accumulate(np.r_[10000.0, eq])[1:]
    assert out["max_drawdown"] == pytest.approx(((eq - peak) / peak).min(), rel=1e-12)
    first_loss = pl.backtest(pd.DataFrame({"a": [-0.2, 0.1]}), {"a": 1.0})
    assert first_loss["max_drawdown"] == pytest.approx(-0.2, abs=1e-12)
    # weights below one leave cash earning nothing
    half = pl.backtest(pd.DataFrame({"a": [0.1, 0.1]}), {"a": 0.5})
    assert half["returns"].values == pytest.approx([0.05, 0.05], abs=1e-12)


@pytest.mark.checks("quantlite.pipeline.backtest")
def test_backtest_sharpe_definition():
    """Sharpe (1966, 1994): mean excess return over standard deviation, annualised."""
    rng = np.random.default_rng(11)
    r = pd.DataFrame({"a": rng.normal(0.0008, 0.01, 252)})
    out = pl.backtest(r, {"a": 1.0})
    x = r["a"].values
    assert out["sharpe_ratio"] == pytest.approx(x.mean() / x.std(ddof=1) * SQ252, rel=1e-9)


@pytest.mark.checks("quantlite.pipeline.backtest")
def test_backtest_argument_errors():
    """Unknown schedule, empty or non-finite returns raise ValueError; an unknown asset raises
    KeyError; without dates the weekly schedule resets every 5 rows."""
    r = pd.DataFrame({"a": [0.01, 0.02]})
    with pytest.raises(ValueError):
        pl.backtest(r, {"a": 1.0}, rebalance="yearly")
    with pytest.raises(ValueError):
        pl.backtest(r.iloc[:0], {"a": 1.0})
    with pytest.raises(ValueError):
        pl.backtest(pd.DataFrame({"a": [0.01, np.nan]}), {"a": 1.0})
    with pytest.raises(KeyError):
        pl.backtest(r, {"zzz": 1.0})
    r6 = pd.DataFrame({"a": [0.1] * 6, "b": [0.0] * 6})
    w = pl.backtest(r6, {"a": 0.5, "b": 0.5}, rebalance="weekly")
    # reset at rows 0 and 5: drift for four rows, then reset
    drift = 0.5 * 1.1 ** 4  # asset a value after 4 days
    v4 = drift + 0.5
    v5_start = v4  # reset on row 5 to half each
    ret5 = (0.5 * v5_start * 1.1 + 0.5 * v5_start) / v5_start - 1
    assert w["returns"].values[5] == pytest.approx(ret5, rel=1e-12)


@pytest.mark.checks("quantlite.pipeline.BacktestSummary.summary")
def test_backtest_summary_text():
    """summary() states the period count, schedule, total and annual return, volatility, worst
    fall and the Sharpe field, each formatted from the result's own numbers."""
    r = pd.DataFrame({"a": [0.01, -0.02, 0.03, 0.0]},
                     index=pd.date_range("2024-03-01", periods=4, freq="D"))
    out = pl.backtest(r, {"a": 1.0})
    text = out.summary()
    total = 1.01 * 0.98 * 1.03 - 1
    assert "Over 4 periods from 2024-03-01 to 2024-03-04" in text
    assert f"{total:+.1%} in total" in text
    assert f"{-out['max_drawdown']:.1%}" in text
    assert "rebalanced daily" in text
    assert f"{out['sharpe_ratio']:.2f}" in text


@pytest.mark.checks("quantlite.pipeline.tearsheet")
def test_tearsheet_without_regimes(tmp_path):
    """Without regimes the tearsheet's overall_metrics repeat the backtest's numbers, the
    Gaussian comparison and honesty texts are present, and save= writes a text file holding
    the metric lines."""
    rng = np.random.default_rng(12)
    r = pd.DataFrame({"a": rng.normal(0.0004, 0.01, 300)})
    bt = pl.backtest(r, {"a": 1.0})
    path = tmp_path / "ts.txt"
    ts = pl.tearsheet(bt, save=str(path))
    for k in ("total_return", "annualised_return", "annualised_volatility", "max_drawdown"):
        assert ts["overall_metrics"][k] == bt[k]
    assert isinstance(ts["versus_gaussian"], str) and ts["versus_gaussian"]
    assert isinstance(ts["honesty"], str) and ts["honesty"]
    text = path.read_text()
    assert f"total_return: {bt['total_return']:.4f}" in text
    assert "Versus Gaussian" in text and "Honesty Check" in text
    assert "Total return" in ts.summary()


@pytest.mark.checks("quantlite.pipeline.TearsheetSummary.summary")
def test_tearsheet_summary_text_and_empty():
    """summary() quotes the total return, annual return, volatility and worst fall, then any
    honesty and Gaussian text; an empty tearsheet says 'Tearsheet.'."""
    ts = pl.TearsheetSummary(overall_metrics={
        "total_return": 0.25, "annualised_return": 0.1, "annualised_volatility": 0.2,
        "max_drawdown": -0.3}, honesty="HONEST TEXT", versus_gaussian="GAUSS TEXT")
    s = ts.summary()
    assert "+25.0%" in s and "+10.0% a year" in s and "20.0% volatility" in s
    assert "worst fall 30.0%" in s
    assert s.endswith("HONEST TEXT\n\nGAUSS TEXT")
    assert pl.TearsheetSummary().summary() == "Tearsheet."


@pytest.mark.checks("quantlite.pipeline.tearsheet")
def test_tearsheet_with_regimes_keys_and_attribution():
    """With regimes the tearsheet adds a per-regime attribution and comparison table; the
    equity curve and total return equal the backtest's, and time in regime is 50/50."""
    rng = np.random.default_rng(13)
    idx = pd.date_range("2023-01-02", periods=200, freq="B")
    r = pd.DataFrame({"a": rng.normal(0.0004, 0.01, 200)}, index=idx)
    bt = pl.backtest(r, {"a": 1.0})
    regimes = np.r_[np.zeros(100, dtype=int), np.ones(100, dtype=int)]
    ts = pl.tearsheet(bt, regimes=regimes)
    assert {"attribution", "comparison_table", "regime_metrics", "time_in_regime"} <= set(ts)
    assert ts["time_in_regime"] == {"0": 0.5, "1": 0.5}
    assert ts["overall_metrics"]["total_return"] == pytest.approx(bt["total_return"], rel=1e-12)
    assert ts["equity_curve"].values == pytest.approx(bt["equity_curve"].values, rel=1e-12)
    contrib = ts["attribution"]
    assert set(contrib) == {"0", "1"} or set(contrib) == {0, 1}


@pytest.mark.checks("quantlite.pipeline.tearsheet")
def test_tearsheet_with_regimes_keeps_dates():
    """The equity curve in the tearsheet should carry the same index as the backtest's."""
    idx = pd.date_range("2023-01-02", periods=60, freq="B")
    r = pd.DataFrame({"a": np.linspace(-0.01, 0.01, 60)}, index=idx)
    bt = pl.backtest(r, {"a": 1.0})
    ts = pl.tearsheet(bt, regimes=np.zeros(60, dtype=int))
    assert ts["equity_curve"].index.equals(bt["equity_curve"].index)


# ---------------------------------------------------------------------------------------
# quantlite.portfolio.dynamic_kelly
# ---------------------------------------------------------------------------------------
COIN = np.array([0.5] * 6 + [-0.5] * 4)  # 60% win +50%, 40% lose -50%: Kelly f* = 0.4


@pytest.mark.checks("quantlite.portfolio.dynamic_kelly.optimal_kelly_fraction")
def test_optimal_kelly_fraction_coin_flip():
    """Kelly (1956) / Thorp: maximise E[log(1 + f r)]. For p = 0.6 of +a and 0.4 of -a,
    f* = (2p - 1) / a = 0.4 for a = 0.5 (set the derivative to zero by hand). Tolerance 1e-4
    covers minimize_scalar's default xatol of 1e-5."""
    assert dk.optimal_kelly_fraction(COIN) == pytest.approx(0.4, abs=1e-4)
    assert dk.optimal_kelly_fraction(np.r_[COIN, np.nan]) == pytest.approx(0.4, abs=1e-4)
    assert dk.optimal_kelly_fraction([0.01]) == 0.0  # fewer than two observations
    assert dk.optimal_kelly_fraction(-np.abs(COIN) * 0.1) == pytest.approx(0.0, abs=1e-4)
    capped = dk.optimal_kelly_fraction([0.01, 0.02, 0.03, 0.02], max_fraction=3.0)
    assert capped == pytest.approx(3.0, abs=1e-3)  # always winning: the bound binds


@pytest.mark.checks("quantlite.portfolio.dynamic_kelly.KellyResult")
def test_kelly_result_is_frozen_container():
    """KellyResult holds the fields its docstring lists and is immutable."""
    res = dk.KellyResult(0.2, np.ones(3), -0.1, 1.0, 0.0, "x")
    assert (res.fraction, res.max_drawdown, res.final_wealth, res.cagr, res.method) == (
        0.2, -0.1, 1.0, 0.0, "x")
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.fraction = 0.5  # type: ignore[misc]


@pytest.mark.checks("quantlite.portfolio.dynamic_kelly.fractional_kelly")
def test_fractional_kelly_equity_and_statistics():
    """Half Kelly of the coin flip is 0.2. The equity curve starts at 1 and compounds
    (1 + f r); drawdown and final wealth follow by hand. CAGR is final^(252/n) - 1 for daily
    data (n = 250 here)."""
    r = np.tile(COIN, 25)
    res = dk.fractional_kelly(r, fraction_of_kelly=0.5)
    assert res.fraction == pytest.approx(0.2, abs=1e-4)
    f = res.fraction
    eq = np.r_[1.0, np.cumprod(1 + f * r)]
    assert res.equity_curve == pytest.approx(eq, rel=1e-12)
    assert res.final_wealth == pytest.approx(eq[-1], rel=1e-12)
    peak = np.maximum.accumulate(eq)
    assert res.max_drawdown == pytest.approx(((eq - peak) / peak).min(), rel=1e-12)
    assert res.cagr == pytest.approx(eq[-1] ** (252 / 250) - 1.0, rel=1e-12)
    assert res.method == "50%_kelly"
    assert dk.fractional_kelly(r, fraction_of_kelly=1.0).method == "full_kelly"


@pytest.mark.checks("quantlite.portfolio.dynamic_kelly.fractional_kelly")
def test_fractional_kelly_cagr_for_weekly_data():
    """CAGR over a whole number of years equals final wealth^(1/years) - 1. 52 weekly returns
    span one year, so CAGR = final wealth - 1."""
    r = np.array([0.01, 0.02, 0.0, 0.015] * 13)  # 52 weekly returns, all non-negative
    res = dk.fractional_kelly(r, fraction_of_kelly=1.0, max_fraction=1.0, freq=52)
    assert res.cagr == pytest.approx(res.final_wealth - 1.0, rel=1e-9)


@pytest.mark.checks("quantlite.portfolio.dynamic_kelly.rolling_kelly")
def test_rolling_kelly_constant_windows():
    """Every window of 10 consecutive tiled coin-flip returns holds exactly 6 wins and 4
    losses, so each re-estimate gives full Kelly 0.4 and half Kelly 0.2. Lengths equal the
    input's; the equity curve compounds (1 + f r)."""
    r = np.tile(COIN, 8)
    fr, eq = dk.rolling_kelly(r, window=10, fraction_of_kelly=0.5)
    assert len(fr) == len(eq) == len(r)
    assert fr[:10] == pytest.approx(np.zeros(10), abs=1e-12)  # fewer than 10 past returns
    assert fr[10:] == pytest.approx(np.full(len(r) - 10, 0.2), abs=1e-4)
    assert eq == pytest.approx(np.cumprod(1 + fr * r), rel=1e-12)


@pytest.mark.checks("quantlite.portfolio.dynamic_kelly.rolling_kelly")
def test_rolling_kelly_after_warmup_uses_only_the_past():
    """From index `window` on, the fraction at i depends on returns before i only: changing
    the return at i or later leaves it unchanged."""
    rng = np.random.default_rng(1)
    r = rng.normal(0.001, 0.01, 120)
    f1, _ = dk.rolling_kelly(r, window=40)
    r2 = r.copy()
    r2[80:] = -0.03
    f2, _ = dk.rolling_kelly(r2, window=40)
    assert f1[:80] == pytest.approx(f2[:80], abs=1e-12)


@pytest.mark.checks("quantlite.portfolio.dynamic_kelly.rolling_kelly")
def test_rolling_kelly_is_causal_in_the_warmup():
    """A sizing rule applied at period t may use only returns before t."""
    rng = np.random.default_rng(1)
    r = rng.normal(0.001, 0.01, 300)
    f1, _ = dk.rolling_kelly(r, window=50)
    r2 = r.copy()
    r2[1:50] = -0.02
    f2, _ = dk.rolling_kelly(r2, window=50)
    assert f1[0] == pytest.approx(f2[0], abs=1e-9)


def _dd_control_by_hand(r, kelly_half, threshold, reduction, window=0):
    """The docstring's rule, written out: size f; if the drawdown at the start of the period
    is below the threshold, f is multiplied by `reduction`. The first `window` periods are
    not invested."""
    eq = [1.0]
    for t, x in enumerate(r):
        peak = max(eq)
        dd = (eq[-1] - peak) / peak
        f = 0.0 if t < window else kelly_half * (reduction if dd < threshold else 1.0)
        eq.append(eq[-1] * (1 + f * x))
    return np.array(eq)


@pytest.mark.checks("quantlite.portfolio.dynamic_kelly.kelly_with_drawdown_control")
def test_kelly_with_drawdown_control_circuit_breaker():
    """With constant Kelly estimates (tiled coin flip, window 10, half Kelly = 0.2) the equity
    curve follows the stated rule: halve the size while the drawdown at the start of the period
    is worse than the threshold. Expected path computed by hand in the test."""
    # a period-10 pattern: every window of 10 consecutive returns has 6 up and 4 down, and the
    # four losses come first, so the breaker engages early
    r = np.tile(np.array([-0.5] * 4 + [0.5] * 6), 4)
    res = dk.kelly_with_drawdown_control(
        r, fraction_of_kelly=0.5, max_drawdown_threshold=-0.05, drawdown_reduction=0.5, window=10)
    expected = _dd_control_by_hand(r, 0.2, -0.05, 0.5, window=10)
    assert res.equity_curve == pytest.approx(expected, rel=1e-3)
    assert res.final_wealth == pytest.approx(expected[-1], rel=1e-3)
    peak = np.maximum.accumulate(res.equity_curve)
    assert res.max_drawdown == pytest.approx(((res.equity_curve - peak) / peak).min(), rel=1e-12)
    # a threshold that never triggers gives the plain half-Kelly path
    free = dk.kelly_with_drawdown_control(r, 0.5, max_drawdown_threshold=-0.99, window=10)
    sizes = np.r_[np.zeros(10), np.full(len(r) - 10, 0.2)]
    assert free.equity_curve == pytest.approx(np.r_[1.0, np.cumprod(1 + sizes * r)], rel=1e-3)


@pytest.mark.checks("quantlite.portfolio.dynamic_kelly.kelly_with_drawdown_control")
def test_kelly_with_drawdown_control_is_causal():
    """The size on day 0 may not depend on later returns."""
    rng = np.random.default_rng(2)
    r = rng.normal(0.001, 0.01, 250)
    a = dk.kelly_with_drawdown_control(r, window=60)
    r2 = r.copy()
    r2[1:60] = -0.02
    b = dk.kelly_with_drawdown_control(r2, window=60)
    assert a.equity_curve[1] == pytest.approx(b.equity_curve[1], abs=1e-12)


# ---------------------------------------------------------------------------------------
# quantlite.portfolio.ensemble
# ---------------------------------------------------------------------------------------
def _strategies():
    return {"s1": {"a": 0.6, "b": 0.3, "c": 0.1}, "s2": {"a": 0.2, "b": 0.3, "c": 0.5}}


@pytest.fixture
def ens_frame():
    return pd.DataFrame(np.random.default_rng(0).normal(0, 0.01, (50, 3)), columns=list("abc"))


@pytest.mark.checks("quantlite.portfolio.ensemble.ensemble_allocate")
@pytest.mark.checks("quantlite.portfolio.ensemble.EnsembleResult")
def test_ensemble_allocate_blends(ens_frame):
    """Blend = sum over strategies of (strategy weight) x (strategy allocation). Equal weighting
    gives half each; inverse-error weights 1/e normalised; regime confidences normalised.
    Agreement is the correlation between strategy weight vectors."""
    s = _strategies()
    eq = en.ensemble_allocate(ens_frame, strategies=s)
    assert wvec(eq.blended_weights, list("abc")) == pytest.approx([0.4, 0.3, 0.3], abs=1e-12)
    assert eq.strategy_weights == {"s1": 0.5, "s2": 0.5}
    corr = np.corrcoef([[0.6, 0.3, 0.1], [0.2, 0.3, 0.5]])
    assert eq.agreement_matrix.values == pytest.approx(corr, abs=1e-12)
    assert list(eq.agreement_matrix.index) == ["s1", "s2"]
    ie = en.ensemble_allocate(ens_frame, strategies=s, weighting="inverse_error",
                              strategy_errors={"s1": 0.01, "s2": 0.03})
    assert ie.strategy_weights == pytest.approx({"s1": 0.75, "s2": 0.25}, abs=1e-12)
    assert wvec(ie.blended_weights, list("abc")) == pytest.approx(
        [0.75 * 0.6 + 0.25 * 0.2, 0.3, 0.75 * 0.1 + 0.25 * 0.5], abs=1e-12)
    rc = en.ensemble_allocate(ens_frame, strategies=s, weighting="regime_confidence",
                              regime_confidences={"s1": 1.0, "s2": 3.0})
    assert wvec(rc.blended_weights, list("abc")) == pytest.approx(
        [0.25 * 0.6 + 0.75 * 0.2, 0.3, 0.25 * 0.1 + 0.75 * 0.5], abs=1e-12)


@pytest.mark.checks("quantlite.portfolio.ensemble.ensemble_allocate")
def test_ensemble_allocate_default_strategies_sum_to_one(ens_frame):
    """Without strategies, HRP and risk parity are computed and blended equally; the blended
    weights are positive and sum to 1."""
    res = en.ensemble_allocate(ens_frame)
    assert set(res.strategy_allocations) == {"HRP", "Risk Parity"}
    assert sum(res.blended_weights.values()) == pytest.approx(1.0, abs=1e-9)
    mid = 0.5 * (wvec(res.strategy_allocations["HRP"], list("abc"))
                 + wvec(res.strategy_allocations["Risk Parity"], list("abc")))
    assert wvec(res.blended_weights, list("abc")) == pytest.approx(mid / mid.sum(), abs=1e-9)


@pytest.mark.checks("quantlite.portfolio.ensemble.ensemble_allocate")
def test_ensemble_allocate_rejects_unknown_weighting(ens_frame):
    """An unknown option, or a required argument left out, should raise rather than be treated
    as equal weighting."""
    with pytest.raises(ValueError, match="Unknown weighting"):
        en.ensemble_allocate(ens_frame, strategies=_strategies(), weighting="bogus")
    with pytest.raises(ValueError, match="strategy_errors"):
        en.ensemble_allocate(ens_frame, strategies=_strategies(), weighting="inverse_error")
    with pytest.raises(ValueError, match="regime_confidences"):
        en.ensemble_allocate(ens_frame, strategies=_strategies(), weighting="regime_confidence")


@pytest.mark.checks("quantlite.portfolio.ensemble.ensemble_allocate")
def test_ensemble_allocate_unused_arguments_warn(ens_frame):
    """market_caps, views, view_confidences and kelly_returns have no effect: passing any of
    them emits a FutureWarning and leaves the blend as it was."""
    plain = en.ensemble_allocate(ens_frame)
    with pytest.warns(FutureWarning, match="market_caps, views"):
        rich = en.ensemble_allocate(
            ens_frame, market_caps={"a": 5.0, "b": 3.0, "c": 2.0}, views={"a": 0.2})
    assert rich.blended_weights == plain.blended_weights
    with pytest.warns(FutureWarning, match="kelly_returns"):
        en.ensemble_allocate(ens_frame, kelly_returns=np.array([0.01, -0.005]))


@pytest.mark.checks("quantlite.portfolio.ensemble.consensus_portfolio")
def test_consensus_portfolio_minimum_weight():
    """Per asset, the minimum weight across strategies, kept if at least `threshold`, then
    renormalised to sum to 1. Hand: mins are a 0.2, b 0.3, c 0.1 -> c dropped at 0.15; a, b
    renormalise to 0.4, 0.6."""
    out = en.consensus_portfolio(_strategies(), threshold=0.15)
    assert out == pytest.approx({"a": 0.4, "b": 0.6}, abs=1e-12)
    assert sum(en.consensus_portfolio(_strategies(), threshold=0.05).values()) == pytest.approx(1.0)
    assert en.consensus_portfolio(_strategies(), threshold=0.9) == {}  # nothing agreed
    # an asset missing from one strategy counts as weight 0
    s = {"s1": {"a": 0.5, "b": 0.5}, "s2": {"a": 1.0}}
    assert en.consensus_portfolio(s, threshold=0.05) == {"a": 1.0}


@pytest.mark.checks("quantlite.portfolio.ensemble.inverse_error_weights")
def test_inverse_error_weights():
    """Weights proportional to 1/|error|, normalised: errors (0.01, 0.02, 0.04) give 4/7, 2/7,
    1/7. A zero error is floored at 1e-12 so that strategy takes essentially all the weight."""
    out = en.inverse_error_weights({"a": 0.01, "b": 0.02, "c": 0.04})
    assert wvec(out) == pytest.approx([4 / 7, 2 / 7, 1 / 7], abs=1e-12)
    out0 = en.inverse_error_weights({"a": 0.0, "b": 0.1})
    assert out0["a"] == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------------------
# quantlite.portfolio.optimisation
# ---------------------------------------------------------------------------------------
@pytest.mark.checks("quantlite.portfolio.optimisation.PortfolioWeights")
def test_portfolio_weights_container():
    """The result holds weights, method, return, risk and Sharpe, is immutable and its repr
    names the method and asset count."""
    pw = op.PortfolioWeights({"a": 0.5, "b": 0.5}, "m", 0.1, 0.2, 0.5)
    assert "method='m'" in repr(pw) and "assets=2" in repr(pw)
    with pytest.raises(dataclasses.FrozenInstanceError):
        pw.method = "x"  # type: ignore[misc]


@pytest.mark.checks("quantlite.portfolio.optimisation.min_variance_weights")
@pytest.mark.checks("quantlite.portfolio.optimisation.mean_variance_weights")
def test_min_variance_closed_form(three_assets):
    """Markowitz (1952): the global minimum-variance portfolio is w = S^-1 1 / (1' S^-1 1).
    Moments of the test returns are exact. SLSQP tolerance: 1e-6 on weights."""
    df, cov, _ = three_assets
    inv = np.linalg.inv(cov)
    one = np.ones(3)
    expected = inv @ one / (one @ inv @ one)
    for fn in (op.min_variance_weights, op.mean_variance_weights):
        res = fn(df, long_only=False)
        assert wvec(res.weights, list("abc")) == pytest.approx(expected, abs=1e-6)
        assert sum(res.weights.values()) == pytest.approx(1.0, abs=1e-9)
        assert res.expected_risk == pytest.approx(np.sqrt(expected @ cov @ expected) * SQ252,
                                                  rel=1e-6)
    assert res.method == "mean_variance"


@pytest.mark.checks("quantlite.portfolio.optimisation.min_variance_weights")
def test_min_variance_long_only_binds():
    """Two assets with sigma 10% and 20% and correlation 0.9: the unconstrained solution is
    short asset 2 (w1 = 0.022 / 0.014 = 1.571), so long-only gives (1, 0)."""
    cov = corr_cov([0.10, 0.20], {(0, 1): 0.9})
    df = exact_cov_returns(cov, np.zeros(2), T=300, seed=2)
    free = op.min_variance_weights(df, long_only=False)
    assert free.weights["a"] == pytest.approx(0.022 / 0.014, abs=1e-5)
    lo = op.min_variance_weights(df, long_only=True)
    assert lo.weights["a"] == pytest.approx(1.0, abs=1e-6)
    assert min(lo.weights.values()) >= -1e-9


@pytest.mark.checks("quantlite.portfolio.optimisation.mean_variance_weights")
def test_mean_variance_target_return_closed_form(three_assets):
    """Merton (1972): minimum variance subject to w'mu = m and sum w = 1 is
    w = S^-1 (lam 1 + gam mu), lam = (c - b m)/D, gam = (a m - b)/D with a = 1'S^-1 1,
    b = 1'S^-1 mu, c = mu'S^-1 mu, D = ac - b^2. The annualised target is converted to
    periodic geometrically, (1 + R)^(1/252) - 1, as the docstring's 'annualised target' implies."""
    df, cov, mu = three_assets
    target = 0.15
    m = (1 + target) ** (1 / 252) - 1
    inv = np.linalg.inv(cov)
    one = np.ones(3)
    a, b, c = one @ inv @ one, one @ inv @ mu, mu @ inv @ mu
    d = a * c - b * b
    expected = inv @ ((c - b * m) / d * one + (a * m - b) / d * mu)
    res = op.mean_variance_weights(df, target_return=target, long_only=False)
    assert wvec(res.weights, list("abc")) == pytest.approx(expected, abs=1e-6)
    assert res.expected_return == pytest.approx(target, abs=1e-8)


@pytest.mark.checks("quantlite.portfolio.optimisation.mean_variance_weights")
def test_mean_variance_infeasible_target_raises(three_assets):
    """A long-only portfolio cannot beat the best asset: an unreachable target raises and the
    message states the reachable range."""
    df, _, mu = three_assets
    with pytest.raises(ValueError, match="reach") as err:
        op.mean_variance_weights(df, target_return=5.0, long_only=True)
    assert f"{(1 + mu.max()) ** 252 - 1:.4f}" in str(err.value)
    with pytest.raises(ValueError, match="cannot be reached"):
        op.mean_variance_weights(df, target_return=-0.9, long_only=True)


@pytest.mark.checks("quantlite.portfolio.optimisation.mean_variance_weights")
@pytest.mark.checks("quantlite.portfolio.optimisation.min_variance_weights")
def test_mean_variance_sharpe_definition(three_assets):
    """Sharpe ratio: mean excess periodic return over its standard deviation, times sqrt(252)."""
    df, _, _ = three_assets
    res = op.mean_variance_weights(df, long_only=False)
    w = wvec(res.weights, list("abc"))
    assert res.sharpe == pytest.approx(std_sharpe(df, w), rel=1e-6)


@pytest.mark.checks("quantlite.portfolio.optimisation.mean_cvar_weights")
def test_mean_cvar_matches_rockafellar_uryasev_lp():
    """Rockafellar and Uryasev (2000): CVaR_a(w) = min_z z + 1/(aT) sum (loss_t - z)+. With
    T = 100, a = 5% the sample CVaR is the mean of the 5 worst losses, and minimising it over
    long-only fully invested weights is a linear programme, solved here with scipy linprog.
    The library minimises a non-smooth function with SLSQP, so the tolerance is 2% of the
    optimum in CVaR."""
    rng = np.random.default_rng(21)
    t, n, a = 100, 3, 0.05
    x = rng.standard_t(4, size=(t, n)) * np.array([0.01, 0.015, 0.02]) + 0.0003
    df = pd.DataFrame(x, columns=list("abc"))
    c = np.r_[np.zeros(n), 1.0, np.ones(t) / (a * t)]
    a_ub = np.c_[-x, -np.ones(t), -np.eye(t)]
    lp = linprog(c, A_ub=a_ub, b_ub=np.zeros(t),
                 A_eq=np.r_[np.ones(n), 0, np.zeros(t)][None], b_eq=[1.0],
                 bounds=[(0, 1)] * n + [(None, None)] + [(0, None)] * t)
    assert lp.status == 0
    res = op.mean_cvar_weights(df, alpha=a)
    w = wvec(res.weights, list("abc"))
    assert w.sum() == pytest.approx(1.0, abs=1e-9) and w.min() >= -1e-9
    cvar_lib = -np.sort(x @ w)[:5].mean()
    assert cvar_lib >= lp.fun - 1e-9  # nothing beats the LP optimum
    assert cvar_lib <= lp.fun * 1.02
    assert res.method == "mean_cvar"
    assert res.expected_risk == pytest.approx(-cvar_lib, rel=1e-6)  # stored negative, per period


@pytest.mark.checks("quantlite.portfolio.optimisation.mean_cvar_weights")
def test_mean_cvar_target_return_is_met(three_assets):
    """With a target return constraint the portfolio's annualised expected return equals the
    target (tolerance 1e-6: SLSQP equality constraint)."""
    df, _, _ = three_assets
    res = op.mean_cvar_weights(df, target_return=0.12)
    assert res.expected_return == pytest.approx(0.12, abs=1e-6)
    assert sum(res.weights.values()) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.checks("quantlite.portfolio.optimisation.mean_cvar_weights")
def test_mean_cvar_expected_risk_is_documented_as_per_period_cvar():
    """For mean_cvar_weights expected_risk is the per-period CVaR at alpha as a negative
    number; the docstrings say so, and the number is the portfolio's CVaR."""
    rng = np.random.default_rng(21)
    df = pd.DataFrame(rng.normal(0.0004, 0.01, (200, 2)), columns=list("ab"))
    res = op.mean_cvar_weights(df)
    w = wvec(res.weights, list("ab"))
    k = int(np.ceil(0.05 * 200))
    assert res.expected_risk == pytest.approx(np.sort(df.values @ w)[:k].mean(), rel=1e-6)
    assert res.expected_risk < 0
    assert "per period" in (op.mean_cvar_weights.__doc__ or "")
    assert "per-period CVaR" in (op.PortfolioWeights.__doc__ or "")


@pytest.mark.checks("quantlite.portfolio.optimisation.risk_parity_weights")
def test_risk_parity_equal_contributions_and_closed_form():
    """Maillard, Roncalli and Teiletche (2010): equal risk contributions w_i (S w)_i / sigma_p.
    With a constant correlation the solution is proportional to 1/sigma_i. Tolerance 1e-4
    (SLSQP on a squared-contribution objective)."""
    sig = np.array([0.01, 0.02, 0.04])
    cov = corr_cov(sig, {(0, 1): 0.4, (0, 2): 0.4, (1, 2): 0.4})
    df = exact_cov_returns(cov, np.array([0.0003, 0.0004, 0.0005]), T=400, seed=6)
    res = op.risk_parity_weights(df)
    w = wvec(res.weights, list("abc"))
    assert w == pytest.approx((1 / sig) / (1 / sig).sum(), abs=1e-4)
    rc = w * (cov @ w) / np.sqrt(w @ cov @ w)
    assert rc / rc.sum() == pytest.approx([1 / 3] * 3, abs=1e-4)
    assert w.sum() == pytest.approx(1.0, abs=1e-9)
    assert res.method == "risk_parity"


@pytest.mark.checks("quantlite.portfolio.optimisation.risk_parity_weights")
@pytest.mark.checks("quantlite.portfolio.optimisation.max_sharpe_weights")
@pytest.mark.checks("quantlite.portfolio.optimisation.hrp_weights")
@pytest.mark.checks("quantlite.portfolio.optimisation.mean_cvar_weights")
def test_other_optimisers_sharpe_definition(three_assets):
    """Same definition as test_mean_variance_sharpe_definition, applied to the other results."""
    df, _, _ = three_assets
    for fn in (op.risk_parity_weights, op.hrp_weights, op.max_sharpe_weights,
               op.mean_cvar_weights):
        res = fn(df)
        w = wvec(res.weights, list("abc"))
        assert res.sharpe == pytest.approx(std_sharpe(df, w), rel=1e-6), fn.__name__


@pytest.mark.checks("quantlite.portfolio.optimisation.hrp_weights")
def test_hrp_two_assets_inverse_variance():
    """Lopez de Prado (2016): on two assets recursive bisection allocates inversely to
    variance, w_i = (1/s_i^2) / sum(1/s_j^2), whatever the correlation."""
    cov = corr_cov([0.01, 0.03], {(0, 1): 0.5})
    df = exact_cov_returns(cov, np.zeros(2), T=300, seed=3)
    res = op.hrp_weights(df)
    inv_var = np.array([1 / 0.01 ** 2, 1 / 0.03 ** 2])
    assert wvec(res.weights, list("ab")) == pytest.approx(inv_var / inv_var.sum(), rel=1e-9)
    assert res.method == "hrp"
    assert res.expected_risk == pytest.approx(
        np.sqrt(inv_var @ cov @ inv_var) / inv_var.sum() * SQ252, rel=1e-6)


@pytest.mark.checks("quantlite.portfolio.optimisation.hrp_weights")
def test_hrp_three_assets_by_hand():
    """Three assets with a correlated pair: the tree splits {C} from {A, B}; the worked
    allocation is computed from the covariance numbers (see _hrp_by_hand)."""
    df, _ = _hrp_example()
    res = op.hrp_weights(df)
    assert wvec(res.weights, list("abc")) == pytest.approx(_hrp_by_hand(), rel=1e-9)
    assert sum(res.weights.values()) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.checks("quantlite.portfolio.optimisation.black_litterman")
def test_black_litterman_no_views_returns_equilibrium(three_assets):
    """He and Litterman (1999): with no views the posterior is the equilibrium,
    pi = lambda S w_mkt, with the (annualised) sample covariance unchanged."""
    df, cov, _ = three_assets
    caps = {"a": 5.0, "b": 3.0, "c": 2.0}
    mu, sig = op.black_litterman(df, caps, views={}, view_confidences={})
    w = np.array([0.5, 0.3, 0.2])
    assert mu.values == pytest.approx(2.5 * cov * 252 @ w, rel=1e-9)
    assert sig.values == pytest.approx(cov * 252, rel=1e-9)
    assert list(mu.index) == list("abc")


@pytest.mark.checks("quantlite.portfolio.optimisation.black_litterman")
def test_black_litterman_with_views_matches_reference(three_assets):
    """Posterior mean and covariance S + M against the Theil-form reference written in the test.
    Confidence c maps to omega = (1/c - 1) p tau S p'. With confidence 0.999 the posterior
    for the viewed asset moves 99.9% of the way to the view."""
    df, _, _ = three_assets
    caps = {"a": 5.0, "b": 3.0, "c": 2.0}
    views = {"a": 0.12, "c": -0.02}
    conf = {"a": 0.8, "c": 0.3}
    mu, sig = op.black_litterman(df, caps, views, conf, tau=0.05, risk_aversion=2.5)
    mu_ref, sig_ref = bl_reference(df, caps, views, conf)
    assert mu.values == pytest.approx(mu_ref, rel=1e-8)
    assert sig.values == pytest.approx(sig_ref, rel=1e-8)
    pi, _ = bl_reference(df, caps, {}, {})
    mu1, _ = op.black_litterman(df, caps, {"a": 0.5}, {"a": 0.999})
    s = df.cov().values * 252
    own = 0.05 * s[0, 0]
    assert mu1.values[0] == pytest.approx(pi[0] + (own / (own + 0.001001 * own)) * (0.5 - pi[0]),
                                          rel=1e-6)


@pytest.mark.checks("quantlite.portfolio.optimisation.black_litterman")
def test_black_litterman_unknown_view_asset_raises(three_assets):
    """A view for an asset the model does not have should raise."""
    df, _, _ = three_assets
    caps = {"a": 5.0, "b": 3.0, "c": 2.0}
    with pytest.raises(KeyError, match="zzz"):
        op.black_litterman(df, caps, {"zzz": 0.1}, {"zzz": 0.9})
    with pytest.raises(KeyError, match="zzz"):
        rbl.black_litterman_posterior(df, caps, {"zzz": 0.1}, {"zzz": 0.9})
    with pytest.raises(ValueError, match="without a confidence"):
        op.black_litterman(df, caps, {"a": 0.1}, {})
    with pytest.raises(ValueError, match="without a view"):
        rbl.black_litterman_posterior(df, caps, {"a": 0.1}, {"a": 0.5, "b": 0.5})


@pytest.mark.checks("quantlite.portfolio.optimisation.kelly_criterion")
def test_kelly_criterion_win_probability_form():
    """Kelly (1956): f* = p - q/b with p win probability and b win/loss ratio. p = 0.6, b = 1
    gives 0.2; p = 0.6, b = 2 gives 0.4. A series that never loses sets no limit on the bet,
    so the fraction is infinite, as ergodicity.kelly_fraction also returns."""
    assert op.kelly_criterion([], win_prob=0.6, win_loss_ratio=1.0) == pytest.approx(0.2, abs=1e-12)
    assert op.kelly_criterion([], win_prob=0.6, win_loss_ratio=2.0) == pytest.approx(0.4, abs=1e-12)
    assert op.kelly_criterion([0.01, 0.01, 0.01]) == float("inf")
    assert op.kelly_criterion([0.0, 0.0, 0.0]) == 0.0


@pytest.mark.checks("quantlite.portfolio.optimisation.kelly_criterion")
def test_kelly_criterion_series_is_growth_optimal():
    """The Kelly fraction maximises expected log growth. Expected value found by scipy on
    the sample itself."""
    res = minimize_scalar(lambda f: -np.mean(np.log1p(f * COIN)), bounds=(0, 1.9),
                          method="bounded", options={"xatol": 1e-10})
    assert op.kelly_criterion(COIN) == pytest.approx(res.x, abs=1e-4)


@pytest.mark.checks("quantlite.portfolio.optimisation.half_kelly")
def test_half_kelly_win_probability_form():
    """Half Kelly is half of f* = p - q/b."""
    assert op.half_kelly([], win_prob=0.6, win_loss_ratio=2.0) == pytest.approx(0.2, abs=1e-12)


@pytest.mark.checks("quantlite.portfolio.optimisation.half_kelly")
def test_half_kelly_series_is_half_growth_optimal():
    """Half of the growth-optimal fraction (0.4 for the coin-flip sample)."""
    assert op.half_kelly(COIN) == pytest.approx(0.2, abs=1e-4)


@pytest.mark.checks("quantlite.portfolio.optimisation.max_sharpe_weights")
def test_max_sharpe_closed_form_and_long_only(three_assets):
    """Tangency portfolio (Sharpe 1966; Merton 1972): w proportional to S^-1 (mu - rf), scaled
    to sum 1, where rf is the periodic rate (1 + rf)^(1/252) - 1. For a diagonal covariance
    and long-only weights, w_i is proportional to max(mu_i - rf, 0) / s_i^2."""
    df, cov, mu = three_assets
    rf = 0.02
    rf_p = (1 + rf) ** (1 / 252) - 1
    z = np.linalg.solve(cov, mu - rf_p)
    res = op.max_sharpe_weights(df, risk_free_rate=rf, long_only=False)
    assert wvec(res.weights, list("abc")) == pytest.approx(z / z.sum(), abs=1e-5)
    # long-only with a negative-mean asset: diagonal covariance
    sig = np.array([0.01, 0.02, 0.015])
    mean = np.array([0.0006, 0.0010, -0.0002])
    dfd = exact_cov_returns(np.diag(sig ** 2), mean, T=400, seed=9)
    lo = op.max_sharpe_weights(dfd)
    raw = np.maximum(mean, 0) / sig ** 2
    assert wvec(lo.weights, list("abc")) == pytest.approx(raw / raw.sum(), abs=1e-4)


# ---------------------------------------------------------------------------------------
# quantlite.portfolio.rebalancing
# ---------------------------------------------------------------------------------------
def _rb_frame(dates, a, b):
    return pd.DataFrame({"a": a, "b": b}, index=pd.to_datetime(dates))


def _fifty_fifty(_df):
    return {"a": 0.5, "b": 0.5}


@pytest.mark.checks("quantlite.portfolio.rebalancing.rebalance_calendar")
@pytest.mark.checks("quantlite.portfolio.rebalancing.RebalanceResult")
def test_rebalance_calendar_monthly_by_hand():
    """Rebalance on the first period of each calendar month. Hand: 50/50, a gains 10% on 30 Jan;
    weights drift to (0.5238, 0.4762) on 31 Jan and are reset on 1 Feb. Portfolio return each
    day is w . r with the day's weights. Turnover is the sum of |new target - drifted weights|
    with the opening purchase counted as 1.0. The first day's returns are zero so that the
    extra rebalance on day 2 (see the next test) does not alter these numbers."""
    r = _rb_frame(["2024-01-29", "2024-01-30", "2024-01-31", "2024-02-01"],
                  [0.0, 0.10, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
    res = rb.rebalance_calendar(r, _fifty_fifty, "monthly", lag=0)
    assert res.portfolio_returns.values == pytest.approx([0.0, 0.05, 0.0, 0.0], abs=1e-12)
    drift_a = 0.55 / 1.05
    assert res.weights_over_time["a"].values == pytest.approx([0.5, 0.5, drift_a, 0.5],
                                                             abs=1e-12)
    assert res.turnover == pytest.approx(1.0 + (drift_a - 0.5) * 2, abs=1e-12)
    assert "turnover=" in repr(res)


@pytest.mark.checks("quantlite.portfolio.rebalancing.rebalance_calendar")
def test_rebalance_calendar_dates_are_first_of_period():
    """One rebalance at the first observation and one at the first observation of each later
    calendar month."""
    r = _rb_frame(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"],
                  [0.0, 0.10, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
    res = rb.rebalance_calendar(r, _fifty_fifty, "monthly", lag=0)
    assert [d.strftime("%Y-%m-%d") for d in res.rebalance_dates] == ["2024-01-30", "2024-02-01"]
    assert res.n_rebalances == 2


@pytest.mark.checks("quantlite.portfolio.rebalancing.rebalance_calendar")
def test_rebalance_calendar_quarterly_and_daily():
    """Quarterly rebalancing fires in the first period of each calendar quarter (after the
    opening one); daily fires every period."""
    idx = ["2024-01-15", "2024-02-15", "2024-03-15", "2024-04-02", "2024-05-02", "2024-07-01"]
    r = _rb_frame(idx, [0.01] * 6, [0.0] * 6)
    q = rb.rebalance_calendar(r, _fifty_fifty, "quarterly", lag=0)
    got = [d.strftime("%Y-%m-%d") for d in q.rebalance_dates]
    assert "2024-04-02" in got and "2024-07-01" in got
    assert "2024-03-15" not in got and "2024-05-02" not in got
    assert rb.rebalance_calendar(r, _fifty_fifty, "daily", lag=0).n_rebalances == 6


@pytest.mark.checks("quantlite.portfolio.rebalancing.rebalance_calendar")
def test_rebalance_calendar_weekly_across_year_end():
    """One rebalance per ISO week, including the week that spans the new year."""
    idx = ["2024-12-27", "2024-12-30", "2024-12-31", "2025-01-01", "2025-01-02", "2025-01-03",
           "2025-01-06"]
    r = _rb_frame(idx, [0.001] * 7, [0.001] * 7)
    res = rb.rebalance_calendar(r, _fifty_fifty, "weekly", lag=0)
    assert [d.strftime("%Y-%m-%d") for d in res.rebalance_dates] == [
        "2024-12-27", "2024-12-30", "2025-01-06"]


@pytest.mark.checks("quantlite.portfolio.rebalancing.rebalance_calendar")
def test_rebalance_calendar_unknown_freq_raises():
    """An unknown frequency should raise."""
    r = _rb_frame(["2024-01-02", "2024-01-03"], [0.0, 0.0], [0.0, 0.0])
    with pytest.raises(ValueError):
        rb.rebalance_calendar(r, _fifty_fifty, "fortnightly")


def _oracle_weights(seen):
    """Puts 70% in the asset with the best latest return and 30% in the other, and records
    the last date the function was allowed to see."""
    def f(df):
        seen.append(df.index[-1])
        best = int(np.argmax(df.iloc[-1].values))
        return {df.columns[best]: 0.7, df.columns[1 - best]: 0.3}
    return f


@pytest.mark.checks("quantlite.portfolio.rebalancing.rebalance_calendar")
def test_rebalance_calendar_is_causal():
    """Weights applied to period t may be estimated only from data before t."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2023-01-02", periods=60)
    r = pd.DataFrame(rng.normal(0, 0.01, (60, 2)), index=idx, columns=["a", "b"])
    seen: list = []
    res = rb.rebalance_calendar(r, _oracle_weights(seen), "daily")
    assert len(res.rebalance_dates) > 5  # the check must have something to examine
    assert all(s < d for s, d in zip(seen[1:], res.rebalance_dates[1:]))


@pytest.mark.checks("quantlite.portfolio.rebalancing.rebalance_threshold")
def test_rebalance_threshold_by_hand():
    """Rebalance when a weight drifts from target by more than the threshold, checked before
    each period's return. Hand: 50/50, a gains 25% on the second day -> weights (0.5556,
    0.4444), drift 0.0556. With threshold 0.05 the portfolio resets on the third day; with
    0.06 it does not and the drifted weights persist."""
    r = _rb_frame(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
                  [0.0, 0.25, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
    hit = rb.rebalance_threshold(r, _fifty_fifty, threshold=0.05, lag=0)
    assert [d.strftime("%Y-%m-%d") for d in hit.rebalance_dates] == ["2024-01-02", "2024-01-04"]
    assert hit.weights_over_time["a"].values == pytest.approx([0.5, 0.5, 0.5, 0.5], abs=1e-12)
    assert hit.turnover == pytest.approx(1.0 + 2 * (0.625 / 1.125 - 0.5), abs=1e-12)
    miss = rb.rebalance_threshold(r, _fifty_fifty, threshold=0.06, lag=0)
    assert miss.n_rebalances == 1
    assert miss.weights_over_time["a"].values == pytest.approx(
        [0.5, 0.5, 0.625 / 1.125, 0.625 / 1.125], abs=1e-12)


@pytest.mark.checks("quantlite.portfolio.rebalancing.rebalance_threshold")
def test_rebalance_threshold_is_causal():
    """Weights for period t may use only data before t."""
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2023-01-02", periods=40)
    r = pd.DataFrame(rng.normal(0, 0.03, (40, 2)), index=idx, columns=["a", "b"])
    seen: list = []
    res = rb.rebalance_threshold(r, _oracle_weights(seen), threshold=0.01)
    assert len(res.rebalance_dates) > 5  # the check must have something to examine
    assert all(s < d for s, d in zip(seen[1:], res.rebalance_dates[1:]))


@pytest.mark.checks("quantlite.portfolio.rebalancing.rebalance_tactical")
def test_rebalance_tactical_on_regime_change():
    """Rebalance whenever the regime label differs from the previous period's, and at the
    start. Labels 0,0,1,1,0 give rebalances at indices 0, 2, 4. A label vector of the wrong
    length raises ValueError."""
    r = _rb_frame(pd.bdate_range("2024-01-02", periods=5), [0.01] * 5, [0.0] * 5)
    res = rb.rebalance_tactical(r, _fifty_fifty, np.array([0, 0, 1, 1, 0]), lag=0)
    assert list(res.rebalance_dates) == [r.index[0], r.index[2], r.index[4]]
    assert res.n_rebalances == 3
    with pytest.raises(ValueError):
        rb.rebalance_tactical(r, _fifty_fifty, np.array([0, 1]))


@pytest.mark.checks("quantlite.portfolio.rebalancing.rebalance_tactical")
def test_rebalance_tactical_is_causal():
    """Weights for period t may use only data before t."""
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2023-01-02", periods=30)
    r = pd.DataFrame(rng.normal(0, 0.02, (30, 2)), index=idx, columns=["a", "b"])
    labels = np.tile([0, 0, 1], 10)
    seen: list = []
    res = rb.rebalance_tactical(r, _oracle_weights(seen), labels)
    assert len(res.rebalance_dates) > 5  # the check must have something to examine
    assert all(s < d for s, d in zip(seen[1:], res.rebalance_dates[1:]))


@pytest.mark.checks("quantlite.portfolio.rebalancing.rebalance_calendar")
def test_rebalance_lag_by_hand():
    """With lag 1 weights chosen at the close of period i earn from period i + 1; period 0 is
    in cash. Hand: a returns (0.10, 0.20, 0.0), b zero, all in a: cash on day 0, then 0.20."""
    r = _rb_frame(["2024-01-02", "2024-01-03", "2024-01-04"], [0.10, 0.20, 0.0], [0.0] * 3)
    res = rb.rebalance_calendar(r, lambda df: {"a": 1.0}, "monthly")
    assert res.portfolio_returns.values == pytest.approx([0.0, 0.20, 0.0], abs=1e-12)
    assert [d.strftime("%Y-%m-%d") for d in res.rebalance_dates] == ["2024-01-03"]
    daily = rb.rebalance_calendar(r, lambda df: {"a": 1.0}, "daily")
    assert daily.portfolio_returns.values == pytest.approx([0.0, 0.20, 0.0], abs=1e-12)
    assert daily.n_rebalances == 2  # the decision at the last close has no period to earn
    held = rb.rebalance_calendar(r, lambda df: {"a": 1.0}, "monthly",
                                 initial_weights={"a": 1.0})
    assert held.portfolio_returns.values == pytest.approx([0.10, 0.20, 0.0], abs=1e-12)
    assert held.n_rebalances == 1  # the opening weights stand in for the first rebalance
    same = rb.rebalance_calendar(r, lambda df: {"a": 1.0}, "monthly", lag=0)
    assert same.portfolio_returns.values == pytest.approx([0.10, 0.20, 0.0], abs=1e-12)


@pytest.mark.checks("quantlite.portfolio.rebalancing.rebalance_calendar")
def test_rebalance_input_errors():
    """Bad lag, initial weights with lag 0, and an index without dates all raise."""
    r = _rb_frame(["2024-01-02", "2024-01-03"], [0.0, 0.0], [0.0, 0.0])
    with pytest.raises(ValueError, match="lag"):
        rb.rebalance_calendar(r, _fifty_fifty, "daily", lag=-1)
    with pytest.raises(ValueError, match="initial_weights"):
        rb.rebalance_threshold(r, _fifty_fifty, lag=0, initial_weights={"a": 1.0})
    plain = pd.DataFrame({"a": [0.0, 0.0], "b": [0.0, 0.0]})
    with pytest.raises(ValueError, match="dates"):
        rb.rebalance_calendar(plain, _fifty_fifty, "monthly")


# ---------------------------------------------------------------------------------------
# quantlite.portfolio.regime_bl
# ---------------------------------------------------------------------------------------
@pytest.mark.checks("quantlite.portfolio.regime_bl.black_litterman_posterior")
def test_regime_bl_posterior_matches_reference_and_equals_black_litterman(three_assets):
    """He and Litterman (1999) posterior against the independent reference. The module repeats
    optimisation.black_litterman's code; the two give the same numbers."""
    df, _, _ = three_assets
    caps = {"a": 5.0, "b": 3.0, "c": 2.0}
    views, conf = {"b": 0.10}, {"b": 0.6}
    mu, sig = rbl.black_litterman_posterior(df, caps, views, conf)
    mu_ref, sig_ref = bl_reference(df, caps, views, conf)
    assert mu.values == pytest.approx(mu_ref, rel=1e-8)
    assert sig.values == pytest.approx(sig_ref, rel=1e-8)
    mu2, sig2 = op.black_litterman(df, caps, views, conf)
    assert mu.values == pytest.approx(mu2.values, rel=1e-12)
    none_mu, none_sig = rbl.black_litterman_posterior(df, caps, {}, {})
    pi, s = bl_reference(df, caps, {}, {})
    assert none_mu.values == pytest.approx(pi, rel=1e-9)
    assert none_sig.values == pytest.approx(s, rel=1e-9)


def _two_regime_frame():
    rng = np.random.default_rng(14)
    n = 120
    df = pd.DataFrame(rng.normal(0.0005, 0.01, (n, 3)) * np.array([1.0, 1.5, 2.0]),
                      columns=list("abc"))
    labels = np.r_[np.zeros(80, dtype=int), np.ones(40, dtype=int)]
    return df, labels


@pytest.mark.checks("quantlite.portfolio.regime_bl.regime_conditional_bl")
@pytest.mark.checks("quantlite.portfolio.regime_bl.RegimeBLResult")
def test_regime_conditional_bl_against_reference():
    """Per regime: filter the returns to that regime, multiply the view by the regime's
    multiplier, scale the confidence, and compute the BL posterior. Weights are
    (1/lambda) (S + M)^-1 mu, negatives clipped, renormalised. Blend = probability-weighted
    average of the regime weights, renormalised. Everything is recomputed here from numpy."""
    df, labels = _two_regime_frame()
    caps = {"a": 4.0, "b": 3.0, "c": 3.0}
    res = rbl.regime_conditional_bl(
        df, labels, caps, {"a": 0.10, "b": 0.05}, {"a": 0.5, "b": 0.5},
        regime_view_adjustments={0: {"a": 1.5}, 1: {"a": 0.5}},
        regime_confidence_scaling={0: 1.2, 1: 0.5})
    assert res.regime_probabilities == pytest.approx({0: 80 / 120, 1: 40 / 120})
    mult = {0: 1.5, 1: 0.5}
    scale = {0: 1.2, 1: 0.5}
    blended = np.zeros(3)
    for g in (0, 1):
        sub = df[labels == g]
        views = {"a": 0.10 * mult[g], "b": 0.05}
        conf = {k: min(max(v * scale[g], 0.001), 0.999) for k, v in {"a": 0.5, "b": 0.5}.items()}
        mu, sig = bl_reference(sub, caps, views, conf)
        assert res.regime_returns[g].values == pytest.approx(mu, rel=1e-8)
        assert res.regime_covariances[g].values == pytest.approx(sig, rel=1e-8)
        w = np.maximum(np.linalg.solve(sig, mu) / 2.5, 0)
        w = w / w.sum()
        assert wvec(res.regime_weights[g], list("abc")) == pytest.approx(w, rel=1e-8)
        blended += (len(sub) / 120) * w
    blended = blended / blended.sum()
    assert wvec(res.blended_weights, list("abc")) == pytest.approx(blended, rel=1e-8)


@pytest.mark.checks("quantlite.portfolio.regime_bl.regime_conditional_bl")
def test_regime_conditional_bl_sparse_regime_falls_back_to_equal_weights():
    """A regime with fewer than 5 observations gets equal weights and a zero posterior mean
    (behaviour of the code; the docstring does not mention it). Its probability still counts in
    the blend."""
    df, _ = _two_regime_frame()
    labels = np.zeros(len(df), dtype=int)
    labels[-3:] = 7
    res = rbl.regime_conditional_bl(df, labels, {"a": 1.0, "b": 1.0, "c": 1.0}, {"a": 0.1},
                                    {"a": 0.5})
    assert wvec(res.regime_weights[7], list("abc")) == pytest.approx([1 / 3] * 3, abs=1e-15)
    assert res.regime_returns[7].values == pytest.approx([0.0, 0.0, 0.0])
    assert res.regime_probabilities[7] == pytest.approx(3 / len(df))


@pytest.mark.checks("quantlite.portfolio.regime_bl.blend_regime_weights")
def test_blend_regime_weights_by_hand():
    """Probability-weighted average of regime allocations, renormalised: 0.7 x (0.6, 0.4) +
    0.3 x (0.2, 0.8) = (0.48, 0.52). Unnormalised probabilities (0.5, 0.25) give weights
    scaled by their sum: (0.6*0.5 + 0.2*0.25, ...) / 0.75."""
    w = {0: {"a": 0.6, "b": 0.4}, 1: {"a": 0.2, "b": 0.8}}
    out = rbl.blend_regime_weights(w, {0: 0.7, 1: 0.3})
    assert out == pytest.approx({"a": 0.48, "b": 0.52}, abs=1e-12)
    out2 = rbl.blend_regime_weights(w, {0: 0.5, 1: 0.25})
    assert out2 == pytest.approx({"a": (0.3 + 0.05) / 0.75, "b": (0.2 + 0.2) / 0.75}, abs=1e-12)
    assert rbl.blend_regime_weights({}, {}) == {}


# ---------------------------------------------------------------------------------------
# quantlite.portfolio.tail_risk_parity
# ---------------------------------------------------------------------------------------
def _collinear_regimes(k, n=200, seed=0):
    """Two assets where b = k * a exactly, so tail contributions are w_a m and w_b k m."""
    a = np.random.default_rng(seed).normal(0, 0.01, n)
    return pd.DataFrame({"a": a, "b": k * a})


@pytest.mark.checks("quantlite.portfolio.tail_risk_parity.TailRiskParityResult")
@pytest.mark.checks("quantlite.portfolio.tail_risk_parity.cvar_parity_weights")
def test_cvar_parity_collinear_exact():
    """CVaR parity (Boudt, Carl and Peterson 2013 style): equal component contributions
    w_i E[r_i | tail]. With b = 2a the contributions are w_a m and 2 w_b m, equal when
    w = (2/3, 1/3); with budget (0.75, 0.25) the weights are (6/7, 1/7). Component
    contributions add to the portfolio CVaR (mean of the worst 5% of 200 days = 10 days)."""
    df = _collinear_regimes(2.0)
    res = trp.cvar_parity_weights(df, alpha=0.05)
    assert wvec(res.weights, ["a", "b"]) == pytest.approx([2 / 3, 1 / 3], abs=1e-4)
    w = wvec(res.weights, ["a", "b"])
    port = df.values @ w
    assert res.total_risk == pytest.approx(np.sort(port)[:10].mean(), rel=1e-9)
    assert sum(res.risk_contributions.values()) == pytest.approx(res.total_risk, rel=1e-9)
    assert res.risk_measure == "CVaR" and res.method == "cvar_parity"
    bud = trp.cvar_parity_weights(df, alpha=0.05, risk_budget={"a": 0.75, "b": 0.25})
    assert wvec(bud.weights, ["a", "b"]) == pytest.approx([6 / 7, 1 / 7], abs=1e-4)
    assert sum(bud.weights.values()) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.checks("quantlite.portfolio.tail_risk_parity.cvar_parity_weights")
def test_cvar_parity_gaussian_matches_inverse_volatility():
    """For independent Gaussian assets expected shortfall contributions are proportional to
    the variance contributions, so CVaR parity tends to inverse-volatility weights
    (1, 1/2, 1/3 normalised for sigma = 1%, 2%, 3%). Tolerance 0.03 on each weight: with 20 000
    draws the 5% tail holds 1 000 points, whose estimation error is of that order."""
    rng = np.random.default_rng(31)
    df = pd.DataFrame(rng.normal(0, [0.01, 0.02, 0.03], size=(20000, 3)), columns=list("abc"))
    res = trp.cvar_parity_weights(df, alpha=0.05)
    iv = 1 / np.array([1.0, 2.0, 3.0])
    assert wvec(res.weights, list("abc")) == pytest.approx(iv / iv.sum(), abs=0.03)


@pytest.mark.checks("quantlite.portfolio.tail_risk_parity.es_parity_weights")
def test_es_parity_uses_two_and_a_half_percent_tail():
    """Expected-shortfall parity with default alpha = 2.5%: on 200 days the tail is the 5
    worst days, total_risk is their mean; weights are the same collinear solution."""
    df = _collinear_regimes(2.0)
    res = trp.es_parity_weights(df)
    w = wvec(res.weights, ["a", "b"])
    assert w == pytest.approx([2 / 3, 1 / 3], abs=1e-4)
    assert res.total_risk == pytest.approx(np.sort(df.values @ w)[:5].mean(), rel=1e-9)
    assert res.method == "es_parity" and res.risk_measure == "Expected Shortfall"


@pytest.mark.checks("quantlite.portfolio.tail_risk_parity.vol_parity_weights")
def test_vol_parity_closed_form():
    """Equal volatility contributions; with constant correlation the weights are proportional
    to 1/sigma. total_risk is sqrt(w'Sw) per period; contributions add to it. A budget of
    (0.5, 0.25, 0.25) shifts contributions to that ratio. Tolerance 1e-4 (SLSQP)."""
    sig = np.array([0.01, 0.02, 0.04])
    cov = corr_cov(sig, {(0, 1): 0.3, (0, 2): 0.3, (1, 2): 0.3})
    df = exact_cov_returns(cov, np.zeros(3), T=400, seed=7)
    res = trp.vol_parity_weights(df)
    w = wvec(res.weights, list("abc"))
    assert w == pytest.approx((1 / sig) / (1 / sig).sum(), abs=1e-4)
    assert res.total_risk == pytest.approx(np.sqrt(w @ cov @ w), rel=1e-9)
    assert sum(res.risk_contributions.values()) == pytest.approx(res.total_risk, rel=1e-9)
    bud = trp.vol_parity_weights(df, risk_budget={"a": 0.5, "b": 0.25, "c": 0.25})
    wb = wvec(bud.weights, list("abc"))
    rc = wb * (cov @ wb) / np.sqrt(wb @ cov @ wb)
    assert rc / rc.sum() == pytest.approx([0.5, 0.25, 0.25], abs=1e-4)
    assert res.risk_measure == "Volatility"


@pytest.mark.checks("quantlite.portfolio.tail_risk_parity.compare_parity_methods")
def test_compare_parity_methods_keys_and_tails():
    """Returns vol, CVaR and ES parity results. On 200 days with alpha = 5% the CVaR tail is
    10 days and the ES tail (alpha / 2) is 5 days; each total_risk is the mean of that many
    worst days of its own portfolio."""
    df = _collinear_regimes(2.0)
    out = trp.compare_parity_methods(df, alpha=0.05)
    assert set(out) == {"vol_parity", "cvar_parity", "es_parity"}
    wc = wvec(out["cvar_parity"].weights, ["a", "b"])
    assert out["cvar_parity"].total_risk == pytest.approx(np.sort(df.values @ wc)[:10].mean(),
                                                          rel=1e-9)
    we = wvec(out["es_parity"].weights, ["a", "b"])
    assert out["es_parity"].total_risk == pytest.approx(np.sort(df.values @ we)[:5].mean(),
                                                        rel=1e-9)
    wv = wvec(out["vol_parity"].weights, ["a", "b"])
    assert wv == pytest.approx([2 / 3, 1 / 3], abs=1e-4)  # b is exactly twice as volatile


@pytest.mark.checks("quantlite.portfolio.tail_risk_parity.regime_conditional_tail_parity")
def test_regime_conditional_tail_parity():
    """A separate CVaR-parity allocation per regime. Regime 0 has b = 2a (weights 2/3, 1/3),
    regime 1 has b = 4a (weights 4/5, 1/5; contributions w_a m = 4 w_b m). A regime with fewer
    than 10 observations gets equal weights and zero contributions."""
    rng = np.random.default_rng(15)
    a = rng.normal(0, 0.01, 260)
    k = np.r_[np.full(120, 2.0), np.full(120, 4.0), np.full(20, 1.0)]
    df = pd.DataFrame({"a": a, "b": k * a})
    labels = np.r_[np.zeros(120, dtype=int), np.ones(120, dtype=int), np.full(5, 2),
                   np.full(15, 0)]
    # the last 15 rows are labelled regime 0 with k = 1; rebuild so that regime 0 stays b = 2a
    df.iloc[-15:, 1] = 2.0 * df.iloc[-15:, 0]
    res = trp.regime_conditional_tail_parity(df, labels, alpha=0.05)
    assert set(res) == {0, 1, 2}
    assert wvec(res[0].weights, ["a", "b"]) == pytest.approx([2 / 3, 1 / 3], abs=1e-4)
    assert wvec(res[1].weights, ["a", "b"]) == pytest.approx([4 / 5, 1 / 5], abs=1e-4)
    assert res[2].weights == {"a": 0.5, "b": 0.5}
    assert res[2].total_risk == 0.0 and res[2].method == "cvar_parity_regime_2"
    assert res[1].method == "cvar_parity_regime_1"


# ---------------------------------------------------------------------------------------
# quantlite.portfolio.walkforward
# ---------------------------------------------------------------------------------------
@pytest.mark.checks("quantlite.portfolio.walkforward.sharpe_score")
def test_sharpe_score_definition():
    """Annualised Sharpe = (mean - rf_periodic) / std(ddof=1) * sqrt(252), rf converted
    geometrically from an annual rate. Fewer than two observations or zero variance give 0.0."""
    x = np.array([0.01, -0.02, 0.015, 0.0, 0.005, 0.012])
    assert wf.sharpe_score(x) == pytest.approx(x.mean() / x.std(ddof=1) * SQ252, rel=1e-12)
    rf = 0.03
    rfp = 1.03 ** (1 / 252) - 1
    assert wf.sharpe_score(x, risk_free=rf) == pytest.approx(
        (x.mean() - rfp) / x.std(ddof=1) * SQ252, rel=1e-12)
    assert wf.sharpe_score(np.array([0.01])) == 0.0
    assert wf.sharpe_score(np.full(10, 0.01)) == 0.0


@pytest.mark.checks("quantlite.portfolio.walkforward.sortino_score")
def test_sortino_score_definition():
    """Sortino and Price (1994): (mean - MAR) / sqrt(mean_t(min(r_t - MAR, 0)^2)) * sqrt(252)."""
    x = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    dd = np.sqrt(np.mean(np.minimum(x, 0.0) ** 2))
    assert wf.sortino_score(x) == pytest.approx(x.mean() / dd * SQ252, rel=1e-9)


@pytest.mark.checks("quantlite.portfolio.walkforward.sortino_score")
def test_sortino_score_edges():
    """No below-target return, or fewer than two observations, give 0.0 (the library's
    convention for an undefined ratio)."""
    assert wf.sortino_score(np.array([0.01, 0.02, 0.03])) == 0.0
    assert wf.sortino_score(np.array([-0.01])) == 0.0


@pytest.mark.checks("quantlite.portfolio.walkforward.calmar_score")
def test_calmar_score_by_hand():
    """Calmar = annualised return / |maximum drawdown|. Returns +20%, -10% then 250 zeros over
    252 days: equity 1.2 -> 1.08, drawdown from the 1.2 peak = -0.10, annualised return =
    1.08 - 1 = 0.08, ratio 0.8. No drawdown gives 0.0 by the library's convention."""
    x = np.r_[0.2, -0.1, np.zeros(250)]
    assert wf.calmar_score(x) == pytest.approx(0.8, abs=1e-12)
    assert wf.calmar_score(np.full(10, 0.01)) == 0.0
    assert wf.calmar_score(np.array([0.1])) == 0.0


@pytest.mark.checks("quantlite.portfolio.walkforward.max_drawdown_score")
def test_max_drawdown_score_by_hand():
    """Maximum peak-to-trough fall of the compounded equity curve, from the starting value of
    1. [0.2, -0.1] gives -0.1; a loss on the first day counts: [-0.1, 0.05] gives -0.1."""
    assert wf.max_drawdown_score(np.array([0.2, -0.1, 0.05])) == pytest.approx(-0.1, abs=1e-12)
    assert wf.max_drawdown_score(np.array([-0.1, 0.05])) == pytest.approx(-0.1, abs=1e-12)
    assert wf.max_drawdown_score(np.array([0.01, 0.02])) == 0.0
    assert wf.max_drawdown_score(np.array([-0.5])) == 0.0  # fewer than two observations


@pytest.mark.checks("quantlite.portfolio.walkforward.sharpe_score")
@pytest.mark.checks("quantlite.portfolio.walkforward.sortino_score")
@pytest.mark.checks("quantlite.portfolio.walkforward.calmar_score")
def test_walkforward_scores_take_freq():
    """Annualisation uses freq periods a year: weekly data, freq 52. Sharpe = mean / sd *
    sqrt(52); Calmar's annual return is final wealth ** (52 / n) - 1."""
    x = np.array([0.01, -0.02, 0.015, 0.0, 0.01, -0.005, 0.02, 0.0] * 6)  # 48 weekly returns
    assert wf.sharpe_score(x, freq=52) == pytest.approx(
        x.mean() / x.std(ddof=1) * np.sqrt(52), rel=1e-12)
    shortfall = np.minimum(x, 0.0)
    assert wf.sortino_score(x, freq=52) == pytest.approx(
        x.mean() / np.sqrt(np.mean(shortfall ** 2)) * np.sqrt(52), rel=1e-12)
    eq = np.cumprod(1 + x)
    dd = ((eq - np.maximum(np.maximum.accumulate(eq), 1.0)) / np.maximum(
        np.maximum.accumulate(eq), 1.0)).min()
    assert wf.calmar_score(x, freq=52) == pytest.approx((eq[-1] ** (52 / 48) - 1) / -dd, rel=1e-12)
    df = _wf_frame()
    a = wf.walk_forward(df, lambda d: {"a": 0.5, "b": 0.5}, is_window=200, oos_window=100,
                        freq=52)
    b = wf.walk_forward(df, lambda d: {"a": 0.5, "b": 0.5}, is_window=200, oos_window=100)
    assert a.folds[0].oos_score == pytest.approx(
        b.folds[0].oos_score * np.sqrt(52 / 252), rel=1e-9)


def _wf_frame(n=500, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.0005, 0.01, (n, 2)), columns=["a", "b"])


@pytest.mark.checks("quantlite.portfolio.walkforward.walk_forward")
@pytest.mark.checks("quantlite.portfolio.walkforward.WalkForwardFold")
@pytest.mark.checks("quantlite.portfolio.walkforward.WalkForwardResult")
def test_walk_forward_folds_expanding_and_sliding():
    """n = 500, in-sample 200, out-of-sample 100. Expanding: folds at oos [200,300), [300,400),
    [400,500) with in-sample [0,200), [0,300), [0,400). Sliding keeps the in-sample length 200:
    [0,200), [100,300), [200,400). The equity curve starts at 1 and compounds the concatenated
    out-of-sample returns; aggregates are the mean and sample std of the fold scores."""
    df = _wf_frame()
    w = {"a": 0.5, "b": 0.5}
    ex = wf.walk_forward(df, lambda d: w, is_window=200, oos_window=100)
    assert [(f.is_start, f.is_end, f.oos_start, f.oos_end) for f in ex.folds] == [
        (0, 200, 200, 300), (0, 300, 300, 400), (0, 400, 400, 500)]
    sl = wf.walk_forward(df, lambda d: w, is_window=200, oos_window=100, window_type="sliding")
    assert [(f.is_start, f.is_end) for f in sl.folds] == [(0, 200), (100, 300), (200, 400)]
    port = df.values @ np.array([0.5, 0.5])
    oos = port[200:500]
    assert ex.equity_curve == pytest.approx(np.r_[1.0, np.cumprod(1 + oos)], rel=1e-12)
    scores = [port[a:a + 100].mean() / port[a:a + 100].std(ddof=1) * SQ252
              for a in (200, 300, 400)]
    assert [f.oos_score for f in ex.folds] == pytest.approx(scores, rel=1e-12)
    assert ex.aggregate_score == pytest.approx(np.mean(scores), rel=1e-12)
    assert ex.aggregate_std == pytest.approx(np.std(scores, ddof=1), rel=1e-12)
    assert ex.scoring_function == "sharpe" and ex.window_type == "expanding"
    assert ex.folds[0].is_score == pytest.approx(
        port[:200].mean() / port[:200].std(ddof=1) * SQ252, rel=1e-12)
    assert ex.folds[1].oos_returns == pytest.approx(port[300:400], rel=1e-12)


@pytest.mark.checks("quantlite.portfolio.walkforward.walk_forward")
def test_walk_forward_optimiser_sees_only_the_past():
    """The optimiser is called with in-sample rows only: the last row it sees ends before the
    out-of-sample window starts."""
    df = _wf_frame()
    seen = []

    def opt(d):
        seen.append((d.index[0], d.index[-1]))
        return {"a": 1.0, "b": 0.0}

    res = wf.walk_forward(df, opt, is_window=200, oos_window=100, window_type="sliding")
    for (first, last), fold in zip(seen, res.folds):
        assert last == fold.oos_start - 1 and first == fold.is_start


@pytest.mark.checks("quantlite.portfolio.walkforward.walk_forward")
def test_walk_forward_scoring_options_errors_and_min_observations():
    """Scoring names map to sharpe, sortino, calmar and max_dd; a callable is used with its
    __name__. Unknown window type or scoring, or data shorter than is + oos, raise
    ValueError. Folds with fewer than min_is_observations in-sample rows are skipped."""
    df = _wf_frame(300)
    w = {"a": 0.5, "b": 0.5}
    names = {"sharpe": "sharpe", "sortino": "sortino", "calmar": "calmar",
             "max_dd": "max_drawdown"}
    port = df.values @ np.array([0.5, 0.5])
    for key, label in names.items():
        assert wf.walk_forward(df, lambda d: w, 100, 100, scoring=key).scoring_function == label
    dd = wf.walk_forward(df, lambda d: w, 100, 100, scoring="max_dd")
    eq = np.cumprod(1 + port[100:200])
    peak = np.maximum(np.maximum.accumulate(eq), 1.0)
    assert dd.folds[0].oos_score == pytest.approx(((eq - peak) / peak).min(), rel=1e-12)

    def mean_score(r):
        return float(np.mean(r))

    custom = wf.walk_forward(df, lambda d: w, 100, 100, scoring=mean_score)
    assert custom.scoring_function == "mean_score"
    assert custom.folds[0].oos_score == pytest.approx(port[100:200].mean(), rel=1e-12)
    with pytest.raises(ValueError):
        wf.walk_forward(df, lambda d: w, 100, 100, window_type="rolling")
    with pytest.raises(ValueError):
        wf.walk_forward(df, lambda d: w, 100, 100, scoring="treynor")
    with pytest.raises(ValueError):
        wf.walk_forward(df, lambda d: w, 250, 100)
    short = wf.walk_forward(df, lambda d: w, is_window=50, oos_window=50, min_is_observations=60)
    assert short.folds[0].oos_start == 100  # the first window (50 rows) was below the minimum
