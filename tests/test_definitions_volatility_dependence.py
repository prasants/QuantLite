"""Definition checks: volatility, dependence, contagion and network risk.

Every expected value below comes from a closed form, an identity, a hand
computation written out in the test, numpy or scipy used directly, or a
simulation whose true answer is known by construction. No expected value
is produced by a QuantLite function.

Run from the working copy:
    PYTHONPATH=src python -m pytest <this file> -q -p no:cacheprovider -p no:randomly
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize, stats

from quantlite.contagion import (
    causal_network,
    covar,
    delta_covar,
    granger_causality,
    marginal_expected_shortfall,
    systemic_risk_contributions,
)
from quantlite.dependency.clustering import (
    correlation_distance,
    hierarchical_cluster,
    hrp_weights,
    quasi_diagonalise,
)
from quantlite.dependency.copulas import (
    BaseCopula,
    ClaytonCopula,
    CopulaFitResult,
    FrankCopula,
    GaussianCopula,
    GumbelCopula,
    StudentTCopula,
    select_best_copula,
)
from quantlite.dependency.correlation import (
    CorrelationBreakdownResult,
    correlation_breakdown_test,
    exponential_weighted_correlation,
    rank_correlation,
    rolling_correlation,
    stress_correlation,
)
from quantlite.network import (
    cascade_simulation,
    community_detection,
    correlation_network,
    eigenvector_centrality,
    network_summary,
)
from quantlite.volatility import (
    arch_lm_test,
    close_to_close,
    fit_dcc,
    fit_garch,
    garman_klass,
    ljung_box_test,
    parkinson,
    realised_volatility,
    rogers_satchell,
    yang_zhang,
)

pytestmark = []


# ---------------------------------------------------------------------------
# Shared helpers, all written from the published definitions
# ---------------------------------------------------------------------------

def _sim_bars(n, m, sigma, mu, sigma_gap, seed):
    """OHLC bars from a Brownian motion with known per-bar volatility.

    Each bar is ``m`` Gaussian steps with per-bar volatility ``sigma`` and
    per-bar drift ``mu``. The discrete maximum and minimum are shifted by
    0.5826 * sigma / sqrt(m), the Broadie-Glasserman-Kou continuity
    correction, so the bar range matches the continuous process. An
    overnight gap of volatility ``sigma_gap`` separates one close from the
    next open. True per-bar variance is sigma**2 + sigma_gap**2.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / m
    steps = mu * dt + sigma * math.sqrt(dt) * rng.standard_normal((n, m))
    path = np.concatenate([np.zeros((n, 1)), np.cumsum(steps, axis=1)], axis=1)
    shift = 0.5826 * sigma * math.sqrt(dt)
    hi = path.max(axis=1) + shift
    lo = path.min(axis=1) - shift
    rel_close = path[:, -1]
    gaps = sigma_gap * rng.standard_normal(n)
    prev_close = np.concatenate([[0.0], np.cumsum(gaps + rel_close)[:-1]])
    open_log = prev_close + gaps
    base = 100.0
    return (
        base * np.exp(open_log),
        base * np.exp(open_log + hi),
        base * np.exp(open_log + lo),
        base * np.exp(open_log + rel_close),
    )


def _np_parkinson(h, low, freq=252):
    return math.sqrt(freq * np.mean(np.log(h / low) ** 2) / (4.0 * math.log(2.0)))


def _np_gk(o, h, low, c, freq=252):
    v = np.mean(0.5 * np.log(h / low) ** 2 - (2.0 * math.log(2.0) - 1.0) * np.log(c / o) ** 2)
    return math.sqrt(freq * v)


def _np_rs(o, h, low, c, freq=252):
    v = np.mean(np.log(h / c) * np.log(h / o) + np.log(low / c) * np.log(low / o))
    return math.sqrt(freq * v)


def _np_yz(o, h, low, c, freq=252):
    """Yang and Zhang (2000), equations for sigma_o, sigma_c, sigma_RS and k."""
    ov = np.log(o[1:] / c[:-1])
    oc = np.log(c[1:] / o[1:])
    n = len(ov)
    s_o = np.sum((ov - ov.mean()) ** 2) / (n - 1)
    s_c = np.sum((oc - oc.mean()) ** 2) / (n - 1)
    s_rs = np.mean(
        np.log(h[1:] / c[1:]) * np.log(h[1:] / o[1:])
        + np.log(low[1:] / c[1:]) * np.log(low[1:] / o[1:])
    )
    k = 0.34 / (1.34 + (n + 1.0) / (n - 1.0))
    return math.sqrt(freq * (s_o + k * s_c + (1.0 - k) * s_rs))


def _sim_garch(n, omega, alpha, beta, gamma, nu, seed, burn=500):
    """GARCH or GJR path in percentage units; innovations unit-variance t (or normal)."""
    rng = np.random.default_rng(seed)
    total = n + burn
    if nu is None:
        z = rng.standard_normal(total)
    else:
        z = rng.standard_t(nu, total) * math.sqrt((nu - 2.0) / nu)
    s2 = omega / (1.0 - alpha - beta - gamma / 2.0)
    out = np.empty(total)
    for t in range(total):
        e = math.sqrt(s2) * z[t]
        out[t] = e
        s2 = omega + (alpha + (gamma if e < 0 else 0.0)) * e * e + beta * s2
    return out[burn:]


def _sim_egarch(n, omega, alpha, gamma, beta, seed, burn=500):
    """EGARCH(1,1) path, Gaussian innovations, percentage units (Nelson, 1991)."""
    rng = np.random.default_rng(seed)
    total = n + burn
    z = rng.standard_normal(total)
    e_abs = math.sqrt(2.0 / math.pi)
    log_s2 = omega / (1.0 - beta)
    out = np.empty(total)
    for t in range(total):
        out[t] = math.exp(0.5 * log_s2) * z[t]
        log_s2 = omega + alpha * (abs(z[t]) - e_abs) + gamma * z[t] + beta * log_s2
    return out[burn:]


def _partition(labels):
    """Community labels as a sorted list of index lists, so label names do not matter."""
    groups = {}
    for i, lab in enumerate(labels):
        groups.setdefault(int(lab), []).append(i)
    return sorted(groups.values())


def _block_graph(sizes, weight=1.0):
    n = sum(sizes)
    a = np.zeros((n, n))
    start = 0
    for size in sizes:
        idx = range(start, start + size)
        for i in idx:
            for j in idx:
                if i != j:
                    a[i, j] = weight
        start += size
    return a


# ---------------------------------------------------------------------------
# quantlite.volatility.realised
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bars_plain():
    return _sim_bars(3000, 400, 0.01, 0.0, 0.0, seed=1)


@pytest.fixture(scope="module")
def bars_drift():
    # drift of 2 sigma per bar: large enough that range estimators that ignore it are biased
    return _sim_bars(3000, 400, 0.01, 0.02, 0.0, seed=1)


@pytest.fixture(scope="module")
def bars_gap():
    return _sim_bars(3000, 400, 0.01, 0.0, 0.006, seed=2)


TRUE_VOL = 0.01 * math.sqrt(252)
TRUE_VOL_GAP = math.sqrt(0.01**2 + 0.006**2) * math.sqrt(252)


@pytest.mark.checks("quantlite.volatility.realised.close_to_close")
def test_close_to_close_hand_and_simulated(bars_plain):
    """Close-to-close vol is the sample std (n-1) of log returns times sqrt(freq).

    Hand case: closes 100, 110, 99 give log returns ln 1.1 and ln 0.9, whose
    sample standard deviation is |ln1.1 - ln0.9| / sqrt(2).
    """
    expected = abs(math.log(1.1) - math.log(0.9)) / math.sqrt(2.0) * math.sqrt(252)
    assert close_to_close([100.0, 110.0, 99.0]) == pytest.approx(expected, rel=1e-12)
    # freq enters as sqrt(freq)
    assert close_to_close([100.0, 110.0, 99.0], freq=52) == pytest.approx(
        expected * math.sqrt(52 / 252), rel=1e-12
    )
    # Simulated: relative standard error of a vol estimate is 1/sqrt(2(n-1)) = 1.3%; 3 SE = 4%.
    o, h, low, c = bars_plain
    assert close_to_close(c) / TRUE_VOL == pytest.approx(1.0, abs=0.04)
    for bad in ([100.0, 101.0], [100.0, -1.0, 2.0], [100.0, np.nan, 101.0]):
        with pytest.raises(ValueError):
            close_to_close(bad)
    with pytest.raises(ValueError):
        close_to_close([1.0, 2.0, 3.0], freq=0)


@pytest.mark.checks("quantlite.volatility.realised.parkinson")
def test_parkinson_hand_and_unbiased(bars_plain):
    """Parkinson (1980): sigma^2 = mean(ln(H/L)^2) / (4 ln 2) per bar.

    Hand case: ranges ln(102/100) and ln(101/99).
    """
    h, low = np.array([102.0, 101.0]), np.array([100.0, 99.0])
    r1, r2 = math.log(102 / 100), math.log(101 / 99)
    expected = math.sqrt(252 * (r1**2 + r2**2) / 2 / (4 * math.log(2)))
    assert parkinson(h, low) == pytest.approx(expected, rel=1e-12)
    # Simulated driftless Brownian bars: Parkinson is unbiased for the true volatility.
    # Parkinson is about 5 times as efficient as close-to-close, so its SE is near 0.6%;
    # tolerance 3% leaves room for the small residual discretisation error of the bars.
    o, hh, ll, c = bars_plain
    assert parkinson(hh, ll) / TRUE_VOL == pytest.approx(1.0, abs=0.03)
    with pytest.raises(ValueError):
        parkinson([100.0, 100.0], [101.0, 99.0])  # high below low
    with pytest.raises(ValueError):
        parkinson([100.0], [99.0])  # too short


@pytest.mark.checks("quantlite.volatility.realised.garman_klass")
def test_garman_klass_hand_and_unbiased(bars_plain):
    """Garman and Klass (1980): sigma^2 = mean(0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2)."""
    o = np.array([100.0, 101.0])
    h = np.array([103.0, 104.0])
    low = np.array([99.0, 100.0])
    c = np.array([102.0, 100.5])
    terms = [
        0.5 * math.log(h[i] / low[i]) ** 2 - (2 * math.log(2) - 1) * math.log(c[i] / o[i]) ** 2
        for i in range(2)
    ]
    assert garman_klass(o, h, low, c) == pytest.approx(math.sqrt(252 * sum(terms) / 2), rel=1e-12)
    ob, hb, lb, cb = bars_plain
    assert garman_klass(ob, hb, lb, cb) / TRUE_VOL == pytest.approx(1.0, abs=0.03)
    with pytest.raises(ValueError):
        garman_klass([100.0, 100.0], [99.0, 101.0], [98.0, 99.0], [100.0, 100.0])  # high < open


@pytest.mark.checks("quantlite.volatility.realised.rogers_satchell")
def test_rogers_satchell_hand_unbiased_with_drift(bars_plain, bars_drift):
    """Rogers and Satchell (1991): mean of ln(H/C)ln(H/O) + ln(L/C)ln(L/O); drift-proof."""
    o = np.array([100.0, 101.0])
    h = np.array([103.0, 104.0])
    low = np.array([99.0, 100.0])
    c = np.array([102.0, 100.5])
    terms = [
        math.log(h[i] / c[i]) * math.log(h[i] / o[i])
        + math.log(low[i] / c[i]) * math.log(low[i] / o[i])
        for i in range(2)
    ]
    expected = math.sqrt(252 * sum(terms) / 2)
    assert rogers_satchell(o, h, low, c) == pytest.approx(expected, rel=1e-12)
    # unbiased without drift and with a drift of two volatilities per bar
    assert rogers_satchell(*bars_plain) / TRUE_VOL == pytest.approx(1.0, abs=0.03)
    assert rogers_satchell(*bars_drift) / TRUE_VOL == pytest.approx(1.0, abs=0.03)


@pytest.mark.checks("quantlite.volatility.realised.yang_zhang")
def test_yang_zhang_hand_and_unbiased_with_gaps(bars_plain, bars_drift, bars_gap):
    """Yang and Zhang (2000): sigma_o^2 + k sigma_c^2 + (1 - k) sigma_RS^2, k as published."""
    o = np.array([100.0, 101.0, 100.0, 102.0, 103.0])
    h = np.array([102.0, 103.0, 102.5, 104.0, 105.0])
    low = np.array([99.0, 100.0, 99.0, 101.0, 102.0])
    c = np.array([101.0, 100.5, 102.0, 103.5, 102.5])
    assert yang_zhang(o, h, low, c) == pytest.approx(_np_yz(o, h, low, c), rel=1e-12)
    # Simulated bars with an overnight gap: YZ recovers sqrt(sigma_day^2 + sigma_gap^2).
    # YZ standard error is about 1%; tolerance 3%.
    assert yang_zhang(*bars_gap) / TRUE_VOL_GAP == pytest.approx(1.0, abs=0.03)
    assert yang_zhang(*bars_plain) / TRUE_VOL == pytest.approx(1.0, abs=0.03)
    assert yang_zhang(*bars_drift) / TRUE_VOL == pytest.approx(1.0, abs=0.03)
    with pytest.raises(ValueError):
        yang_zhang(o[:2], h[:2], low[:2], c[:2])  # needs 3 bars


@pytest.mark.checks("quantlite.volatility.realised.realised_volatility")
def test_realised_volatility_dispatch_rolling_and_errors(bars_plain):
    """The front end must equal the named estimator, whole-sample and per rolling window."""
    o, h, low, c = bars_plain
    df = pd.DataFrame({"Open": o[:60], "HIGH": h[:60], "low": low[:60], "Close": c[:60]})
    expected = {
        "close_to_close": lambda s: float(
            np.std(np.diff(np.log(s["Close"].values)), ddof=1) * math.sqrt(252)
        ),
        "parkinson": lambda s: _np_parkinson(s["HIGH"].values, s["low"].values),
        "garman_klass": lambda s: _np_gk(*[s[k].values for k in ("Open", "HIGH", "low", "Close")]),
        "rogers_satchell": lambda s: _np_rs(
            *[s[k].values for k in ("Open", "HIGH", "low", "Close")]
        ),
        "yang_zhang": lambda s: _np_yz(*[s[k].values for k in ("Open", "HIGH", "low", "Close")]),
    }
    for method, fn in expected.items():
        assert realised_volatility(df, method=method) == pytest.approx(fn(df), rel=1e-12)
        roll = realised_volatility(df, method=method, window=20)
        assert isinstance(roll, pd.Series) and len(roll) == 60
        assert roll.iloc[:19].isna().all()
        for end in (20, 37, 60):  # value at the right edge of each window
            assert roll.iloc[end - 1] == pytest.approx(fn(df.iloc[end - 20:end]), rel=1e-12)
    # freq enters as sqrt
    assert realised_volatility(df, method="parkinson", freq=12) == pytest.approx(
        _np_parkinson(df["HIGH"].values, df["low"].values, freq=12), rel=1e-12
    )
    # default method is yang_zhang
    assert realised_volatility(df) == pytest.approx(expected["yang_zhang"](df), rel=1e-12)
    # errors: unknown option, NaN, missing column, window too long or too short
    with pytest.raises(ValueError):
        realised_volatility(df, method="nonsense")
    bad = df.copy()
    bad.iloc[5, 0] = np.nan
    with pytest.raises(ValueError):
        realised_volatility(bad)
    assert realised_volatility(bad, dropna=True, method="parkinson") == pytest.approx(
        _np_parkinson(bad.dropna()["HIGH"].values, bad.dropna()["low"].values), rel=1e-12
    )
    with pytest.raises(ValueError):
        realised_volatility(df.drop(columns=["Open"]))
    with pytest.raises(ValueError):
        realised_volatility(df, window=100)
    with pytest.raises(ValueError):
        realised_volatility(df, method="yang_zhang", window=2)


# ---------------------------------------------------------------------------
# quantlite.volatility.garch
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def garch_data():
    return _sim_garch(20000, 0.05, 0.08, 0.90, 0.0, 6, seed=3) / 100.0


@pytest.fixture(scope="module")
def garch_fit(garch_data):
    return fit_garch(garch_data, model="garch", dist="t")


@pytest.fixture(scope="module")
def gjr_data():
    return _sim_garch(20000, 0.05, 0.03, 0.90, 0.08, 6, seed=4) / 100.0


@pytest.fixture(scope="module")
def gjr_fit(gjr_data):
    return fit_garch(gjr_data, model="gjr", dist="t")


@pytest.fixture(scope="module")
def egarch_data():
    return _sim_egarch(6000, -0.1, 0.15, -0.06, 0.97, seed=2) / 100.0


@pytest.fixture(scope="module")
def egarch_fit(egarch_data):
    return fit_garch(egarch_data, model="egarch", dist="normal", variance_targeting=False)


@pytest.mark.checks("quantlite.volatility.garch.fit_garch")
def test_fit_garch_recovers_garch_parameters(garch_fit):
    """GARCH(1,1) (Bollerslev, 1986) fitted to a long simulated series recovers its parameters.

    Truth: alpha 0.08, beta 0.90, nu 6, persistence 0.98. Tolerances are about two standard
    errors of a t-GARCH estimate at n = 20000 (alpha +-0.006, beta +-0.01, nu +-0.5).
    """
    p = garch_fit.params
    assert garch_fit.converged
    assert p["alpha"] == pytest.approx(0.08, abs=0.012)
    assert p["beta"] == pytest.approx(0.90, abs=0.015)
    assert p["nu"] == pytest.approx(6.0, abs=1.0)
    assert garch_fit.persistence == pytest.approx(0.98, abs=0.012)
    assert garch_fit.mean == pytest.approx(0.0, abs=2e-4)


@pytest.mark.checks("quantlite.volatility.garch.fit_garch")
def test_fit_garch_free_omega_recovers_omega(garch_data):
    """With variance targeting off, omega (in percentage-squared units) is estimated freely.

    Truth omega = 0.05. Omega is weakly identified when persistence is 0.98, so the tolerance
    is wide (0.02).
    """
    fit = fit_garch(garch_data, model="garch", dist="t", variance_targeting=False)
    assert fit.params["omega"] == pytest.approx(0.05, abs=0.02)
    assert fit.persistence == pytest.approx(0.98, abs=0.012)


@pytest.mark.checks("quantlite.volatility.garch.fit_garch")
def test_fit_garch_recovers_gjr_parameters(gjr_fit):
    """GJR-GARCH (Glosten, Jagannathan and Runkle, 1993) recovers alpha, gamma, beta.

    Truth: alpha 0.03, gamma 0.08, beta 0.90; persistence alpha + beta + gamma/2 = 0.97.
    Tolerances are two to three standard errors at n = 20000.
    """
    p = gjr_fit.params
    assert gjr_fit.converged
    assert p["gamma"] == pytest.approx(0.08, abs=0.02)
    assert p["alpha"] == pytest.approx(0.03, abs=0.015)
    assert p["beta"] == pytest.approx(0.90, abs=0.015)
    assert gjr_fit.persistence == pytest.approx(0.97, abs=0.012)


@pytest.mark.checks("quantlite.volatility.garch.fit_garch")
def test_fit_garch_recovers_egarch_parameters(egarch_fit):
    """EGARCH (Nelson, 1991) recovers beta, alpha, gamma on a simulated Gaussian series.

    Truth: beta 0.97, alpha 0.15, gamma -0.06, omega -0.1. With n = 6000 the standard
    errors are roughly 0.01 (beta), 0.025 (alpha) and 0.02 (gamma); tolerances are 2 to 3 SE.
    """
    p = egarch_fit.params
    assert egarch_fit.converged
    assert p["beta"] == pytest.approx(0.97, abs=0.02)
    assert p["alpha"] == pytest.approx(0.15, abs=0.05)
    assert p["gamma"] == pytest.approx(-0.06, abs=0.05)
    assert egarch_fit.persistence == p["beta"]


@pytest.mark.checks("quantlite.volatility.garch.fit_garch")
def test_fit_garch_loglik_conditional_vol_and_information_criteria(garch_data, garch_fit):
    """Log-likelihood, conditional variance and AIC/BIC follow their definitions.

    The variance recursion is rerun here in a plain loop from the fitted parameters; the
    Student-t log-likelihood uses scipy.stats.t with unit-variance scaling; AIC = 2k - 2LL
    and BIC = k ln(n) - 2LL with k = alpha, beta, nu and the mean.
    """
    r = (garch_data - garch_data.mean()) * 100.0
    p = garch_fit.params
    s2 = np.empty(len(r))
    s2[0] = np.mean(r**2)  # the library's backcast convention: sample second moment
    for t in range(1, len(r)):
        s2[t] = p["omega"] + p["alpha"] * r[t - 1] ** 2 + p["beta"] * s2[t - 1]
    assert garch_fit.conditional_volatility == pytest.approx(
        np.sqrt(s2) / 100.0 * math.sqrt(252), rel=1e-9
    )
    nu = p["nu"]
    scale = np.sqrt(s2 * (nu - 2.0) / nu)
    ll = float(np.sum(stats.t.logpdf(r / scale, nu) - np.log(scale)))
    assert garch_fit.loglik == pytest.approx(ll, rel=1e-9)
    k = 4
    assert garch_fit.aic == pytest.approx(2 * k - 2 * ll, rel=1e-9)
    assert garch_fit.bic == pytest.approx(k * math.log(len(r)) - 2 * ll, rel=1e-9)
    assert garch_fit.n_obs == len(r)
    # standardised residuals are demeaned returns over conditional sigma
    assert garch_fit.standardised_residuals == pytest.approx(r / np.sqrt(s2), rel=1e-9)
    # maximum: the fitted likelihood is at least that at nearby parameter values
    def loglik_at(alpha, beta):
        omega = np.var(r, ddof=1) * (1 - alpha - beta)
        s = np.empty(len(r))
        s[0] = np.mean(r**2)
        for t in range(1, len(r)):
            s[t] = omega + alpha * r[t - 1] ** 2 + beta * s[t - 1]
        sc = np.sqrt(s * (nu - 2.0) / nu)
        return float(np.sum(stats.t.logpdf(r / sc, nu) - np.log(sc)))
    for da, db in ((0.01, 0.0), (-0.01, 0.0), (0.0, 0.01), (0.0, -0.01)):
        assert ll >= loglik_at(p["alpha"] + da, p["beta"] + db) - 1e-6


@pytest.mark.checks("quantlite.volatility.garch.fit_garch")
def test_fit_garch_unconditional_variance_and_half_life_closed_forms(
    garch_fit, gjr_fit, egarch_fit
):
    """Unconditional variance omega / (1 - persistence); half-life ln(0.5) / ln(persistence).

    GARCH persistence is alpha + beta, GJR alpha + beta + gamma / 2 (symmetric innovations).
    The simulated truths are 25.10% (GARCH) and 20.49% (GJR) annualised volatility.
    """
    for fit, truth_vol in ((garch_fit, 0.2510), (gjr_fit, 0.2049)):
        p = fit.params
        pers = p["alpha"] + p["beta"] + p.get("gamma", 0.0) / 2.0
        assert fit.persistence == pytest.approx(pers, rel=1e-12)
        vol = math.sqrt(p["omega"] / (1 - pers)) / 100.0 * math.sqrt(252)
        assert fit.unconditional_vol == pytest.approx(vol, rel=1e-9)
        assert fit.half_life == pytest.approx(math.log(0.5) / math.log(pers), rel=1e-9)
        # 5% band: persistence near one makes the long-run level imprecise
        assert fit.unconditional_vol == pytest.approx(truth_vol, rel=0.05)
    # EGARCH: log variance decays at rate beta
    b = egarch_fit.params["beta"]
    assert egarch_fit.half_life == pytest.approx(math.log(0.5) / math.log(b), rel=1e-9)


def _egarch_expected_vol(params):
    """Annualised sqrt(E[sigma^2]) for Gaussian EGARCH(1,1) (Nelson, 1991).

    E[sigma^2] = exp(w/(1-b)) * prod_k E exp(b^k (a(|z|-E|z|) + g z)), each factor evaluated by
    numerical integration over the standard normal density; parameters are in percentage units.
    """
    m = math.sqrt(2.0 / math.pi)
    log_e = params["omega"] / (1.0 - params["beta"])
    for k in range(250):  # beta^250 is below 1e-3, the remaining factors are 1 to 1e-6
        c = params["beta"] ** k
        val, _ = integrate.quad(
            lambda z, c=c: stats.norm.pdf(z)
            * math.exp(c * (params["alpha"] * (abs(z) - m) + params["gamma"] * z)),
            -12, 12,
        )
        log_e += math.log(val)
    return math.sqrt(math.exp(log_e)) / 100.0 * math.sqrt(252)


@pytest.mark.checks("quantlite.volatility.garch.fit_garch")
def test_fit_garch_egarch_unconditional_variance_is_expected_variance(egarch_fit):
    """E[sigma^2] of EGARCH = exp(w/(1-b)) prod_k E exp(b^k (a(|z|-E|z|) + g z)) (Nelson, 1991)."""
    assert egarch_fit.unconditional_vol == pytest.approx(
        _egarch_expected_vol(egarch_fit.params), rel=0.01
    )


@pytest.mark.checks("quantlite.volatility.garch.fit_garch")
def test_fit_garch_egarch_default_targeting_unconditional_vol(egarch_data):
    """The default EGARCH fit's long-run volatility should be sqrt(E[sigma^2]) of its parameters."""
    fit = fit_garch(egarch_data, model="egarch", dist="normal")
    assert fit.unconditional_vol == pytest.approx(_egarch_expected_vol(fit.params), rel=0.01)


@pytest.mark.checks("quantlite.volatility.garch.GARCHFit.forecast")
def test_egarch_far_forecast_converges_to_expected_variance(egarch_fit):
    """The simulated EGARCH forecast tends to sqrt(E[sigma^2]) at long horizons (Nelson, 1991).

    2000 paths at horizon 800; tolerance 3% (simulation error of the mean variance is near 1%).
    """
    far = egarch_fit.forecast(800, n_paths=2000, seed=1)[-1]
    assert far == pytest.approx(_egarch_expected_vol(egarch_fit.params), rel=0.03)


def _next_sigma2(fit, last_return):
    """One-step-ahead conditional variance (scaled units) from the last residual, by hand."""
    eps = (last_return - fit.mean) * 100.0
    s2_last = (fit.conditional_volatility[-1] / math.sqrt(fit.freq) * 100.0) ** 2
    p = fit.params
    shock = p["alpha"] + (p.get("gamma", 0.0) if eps < 0 else 0.0)
    return p["omega"] + shock * eps**2 + p["beta"] * s2_last


@pytest.mark.checks("quantlite.volatility.garch.GARCHFit.forecast")
def test_garch_forecast_follows_closed_form_recursion(garch_data, garch_fit, gjr_data, gjr_fit):
    """E[sigma^2_{t+1+h}] = L + p^h (sigma^2_{t+1} - L), L = omega / (1 - p) (Bollerslev, 1986).

    The one-step variance is computed by hand from the last return. Output is annualised vol.
    """
    for data, fit in ((garch_data, garch_fit), (gjr_data, gjr_fit)):
        p = fit.params
        pers = fit.persistence
        long_run = p["omega"] / (1 - pers)
        nxt = _next_sigma2(fit, data[-1])
        expected = [
            math.sqrt(long_run + pers**h * (nxt - long_run)) / 100.0 * math.sqrt(252)
            for h in range(30)
        ]
        got = fit.forecast(30)
        assert got.shape == (30,)
        assert got == pytest.approx(expected, rel=1e-9)
        # far horizon approaches the unconditional volatility
        assert fit.forecast(5000)[-1] == pytest.approx(fit.unconditional_vol, rel=1e-3)
    with pytest.raises(ValueError):
        garch_fit.forecast(0)


@pytest.mark.checks("quantlite.volatility.garch.GARCHFit.forecast")
def test_egarch_forecast_first_step_and_seed(egarch_data, egarch_fit):
    """EGARCH one-step variance is exp(omega + alpha(|z|-E|z|) + gamma z + beta ln s2) exactly.

    Later steps are simulated, so the same seed must repeat and the result be positive.
    """
    p = egarch_fit.params
    s2_last = (egarch_fit.conditional_volatility[-1] / math.sqrt(252) * 100.0) ** 2
    eps = (egarch_data[-1] - egarch_fit.mean) * 100.0
    z = eps / math.sqrt(s2_last)
    nxt = math.exp(
        p["omega"] + p["alpha"] * (abs(z) - math.sqrt(2 / math.pi)) + p["gamma"] * z
        + p["beta"] * math.log(s2_last)
    )
    f1 = egarch_fit.forecast(5, n_paths=2000, seed=11)
    f2 = egarch_fit.forecast(5, n_paths=2000, seed=11)
    assert f1[0] == pytest.approx(math.sqrt(nxt) / 100.0 * math.sqrt(252), rel=1e-9)
    assert np.array_equal(f1, f2) and (f1 > 0).all()


@pytest.mark.checks("quantlite.volatility.garch.GARCHFit.simulate")
def test_garch_simulate_matches_model_variance_and_mean(garch_data, garch_fit, gjr_data, gjr_fit):
    """Simulated paths start from the one-step variance and have E[sigma^2_h] = L + p^h (s - L).

    The pooled variance over a horizon H is the average of that sequence, and the mean is the
    fitted mean. Tolerance 4%: 20000 paths of 60 steps, so the seed-to-seed spread
    of the pooled variance is about 1% (four seeds gave 1.460 to 1.488, in percent squared);
    a 300-path by 1500-step design was tried first and varied by 12% between seeds.
    """
    for data, fit in ((garch_data, garch_fit), (gjr_data, gjr_fit)):
        horizon = 60
        sim = fit.simulate(horizon, n_paths=20000, seed=5)
        assert sim.shape == (20000, horizon)
        pers = fit.persistence
        long_run = fit.params["omega"] / (1 - pers)
        nxt = _next_sigma2(fit, data[-1])
        mean_path = long_run + (nxt - long_run) * (1 - pers**horizon) / (horizon * (1 - pers))
        assert np.var(sim - fit.mean) == pytest.approx(mean_path / 1e4, rel=0.04)
        assert sim.mean() == pytest.approx(fit.mean, abs=5e-5)
        assert np.array_equal(sim, fit.simulate(horizon, n_paths=20000, seed=5))
    with pytest.raises(ValueError):
        garch_fit.simulate(0)
    with pytest.raises(ValueError):
        garch_fit.simulate(10, n_paths=0)


@pytest.mark.checks("quantlite.volatility.garch.GARCHFit.forecast_var")
def test_garch_forecast_var_is_conditional_quantile(garch_data, garch_fit):
    """One-step VaR = mean + sigma_{t+1} * q, q the alpha-quantile of a unit-variance t.

    A Student-t with nu degrees of freedom has variance nu/(nu-2), so the unit-variance
    quantile is t.ppf(alpha, nu) * sqrt((nu - 2)/nu).
    """
    nxt = _next_sigma2(garch_fit, garch_data[-1])
    nu = garch_fit.params["nu"]
    for alpha in (0.01, 0.05):
        q = stats.t.ppf(alpha, nu) * math.sqrt((nu - 2.0) / nu)
        expected = garch_fit.mean + math.sqrt(nxt) / 100.0 * q
        assert garch_fit.forecast_var(alpha) == pytest.approx(expected, rel=1e-9)
        assert garch_fit.forecast_var(alpha) < 0
    with pytest.raises(ValueError):
        garch_fit.forecast_var(1.5)


@pytest.mark.checks("quantlite.volatility.garch.GARCHFit.forecast_var")
def test_garch_forecast_var_normal_quantile_and_in_sample_coverage():
    """With Gaussian innovations the quantile is norm.ppf; conditional VaR covers at alpha.

    Coverage: share of returns below mean + sigma_t * z_alpha, 20000 draws, SE 0.0015.
    """
    r = _sim_garch(20000, 0.05, 0.08, 0.90, 0.0, None, seed=8) / 100.0
    fit = fit_garch(r, dist="normal")
    nxt = _next_sigma2(fit, r[-1])
    expected = fit.mean + math.sqrt(nxt) / 100.0 * stats.norm.ppf(0.05)
    assert fit.forecast_var(0.05) == pytest.approx(expected, rel=1e-9)
    sigma_t = fit.conditional_volatility / math.sqrt(252)
    hits = np.mean(r < fit.mean + sigma_t * stats.norm.ppf(0.05))
    assert hits == pytest.approx(0.05, abs=0.006)


@pytest.mark.checks("quantlite.volatility.garch.GARCHFit.diagnostics")
def test_garch_diagnostics_are_ljung_box_on_squared_residuals(garch_data, garch_fit):
    """diagnostics(): Ljung-Box Q on squared standardised residuals, and max |z|.

    Q = n(n+2) sum rho_k^2 / (n-k) over the stated lags; p-value from chi-squared with `lags`
    degrees of freedom (no adjustment for fitted parameters). The residuals are rebuilt here
    from the returns and the fitted conditional volatility.
    """
    z = (garch_data - garch_fit.mean) / (garch_fit.conditional_volatility / math.sqrt(252))
    x = z**2 - np.mean(z**2)
    n = len(x)
    q = n * (n + 2) * sum(
        (np.sum(x[k:] * x[:-k]) / np.sum(x**2)) ** 2 / (n - k) for k in range(1, 13)
    )
    d = garch_fit.diagnostics(lags=12)
    assert d["ljung_box_stat"] == pytest.approx(q, rel=1e-8)
    assert d["ljung_box_pvalue"] == pytest.approx(stats.chi2.sf(q, 12), rel=1e-6)
    assert d["max_abs_residual"] == pytest.approx(np.max(np.abs(z)), rel=1e-9)
    # a correctly specified model leaves no clustering behind
    assert d["ljung_box_pvalue"] > 0.01


@pytest.mark.checks("quantlite.volatility.garch.GARCHFit.summary")
def test_garch_summary_reports_the_fitted_numbers(garch_fit):
    """summary() states model, innovations, n, persistence, half-life and long-run volatility."""
    text = garch_fit.summary()
    assert "GARCH(1,1)" in text and "Student-t" in text
    assert f"{garch_fit.n_obs:,}" in text
    assert f"{garch_fit.persistence:.3f}" in text
    assert f"{garch_fit.half_life:.1f}" in text
    assert f"{garch_fit.unconditional_vol:.2%}" in text
    assert f"nu = {garch_fit.params['nu']:.1f}" in text


@pytest.mark.checks("quantlite.volatility.garch.fit_garch")
def test_fit_garch_rejects_bad_input_and_flags_short_samples():
    """Unknown model or distribution, NaN, constant, short and 2-D input raise; n < 250 notes."""
    r = _sim_garch(300, 0.05, 0.08, 0.90, 0.0, None, seed=1) / 100.0
    with pytest.raises(ValueError):
        fit_garch(r, model="arch")
    with pytest.raises(ValueError):
        fit_garch(r, dist="cauchy")
    with pytest.raises(ValueError):
        fit_garch(r[:40])
    with pytest.raises(ValueError):
        fit_garch(np.where(np.arange(300) == 5, np.nan, r))
    with pytest.raises(ValueError):
        fit_garch(np.zeros(300) + 0.001)
    with pytest.raises(ValueError):
        fit_garch(np.column_stack([r, r]))
    with pytest.raises(ValueError):
        fit_garch(r, freq=0)
    short = fit_garch(r[:120], dist="normal")
    assert any("120" in note for note in short.notes)


@pytest.mark.checks("quantlite.volatility.garch.arch_lm_test")
def test_arch_lm_matches_numpy_regression_and_identity():
    """Engle (1982): LM = n R^2 from regressing e_t^2 on a constant and q lags, chi2(q) under H0.

    For q = 1, R^2 is the squared correlation between e_t^2 and e_{t-1}^2, so LM = (T-1) rho^2.
    For q = 4 the regression is solved here with numpy.linalg.lstsq.
    """
    r = _sim_garch(800, 0.05, 0.15, 0.80, 0.0, None, seed=2) / 100.0
    e2 = (r - r.mean()) ** 2
    rho = np.corrcoef(e2[1:], e2[:-1])[0, 1]
    stat1, p1 = arch_lm_test(r, lags=1)
    assert stat1 == pytest.approx((len(r) - 1) * rho**2, rel=1e-9)
    assert p1 == pytest.approx(stats.chi2.sf(stat1, 1), rel=1e-9)
    q = 4
    y = e2[q:]
    x = np.column_stack([np.ones(len(y))] + [e2[q - k:len(e2) - k] for k in range(1, q + 1)])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    r2 = 1 - np.sum((y - x @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
    stat4, p4 = arch_lm_test(r, lags=q)
    assert stat4 == pytest.approx(len(y) * r2, rel=1e-9)
    assert p4 == pytest.approx(stats.chi2.sf(len(y) * r2, q), rel=1e-9)
    assert p4 < 1e-3  # clustering is clear in this series
    for bad in (dict(lags=0), dict(lags=10_000)):
        with pytest.raises(ValueError):
            arch_lm_test(r, **bad)
    with pytest.raises(ValueError):
        arch_lm_test(np.array([1.0, np.nan] + [0.0] * 30))


@pytest.mark.checks("quantlite.volatility.garch.arch_lm_test")
def test_arch_lm_false_alarm_rate_on_white_noise():
    """Under white noise the 5% test rejects about 5% of the time.

    400 series of length 500, 5 lags. Binomial standard error 1.1 points; accepted band 1.5% to 9%.
    """
    rng = np.random.default_rng(5)
    hits = sum(arch_lm_test(rng.standard_normal(500), 5)[1] < 0.05 for _ in range(400))
    assert 0.015 <= hits / 400 <= 0.09


@pytest.mark.checks("quantlite.volatility.garch.ljung_box_test")
def test_ljung_box_matches_hand_formula():
    """Ljung and Box (1978): Q = n(n+2) sum_{k<=m} rho_k^2 / (n - k), chi2(m) under H0.

    Hand case: x = 1, 2, 1, 3, 2, 4, 3 with m = 2, autocorrelations written out term by term.
    """
    x = np.array([1.0, 2.0, 1.0, 3.0, 2.0, 4.0, 3.0])
    n = len(x)
    xc = x - x.mean()
    denom = float(np.sum(xc * xc))
    r1 = sum(xc[i] * xc[i - 1] for i in range(1, n)) / denom
    r2 = sum(xc[i] * xc[i - 2] for i in range(2, n)) / denom
    q = n * (n + 2) * (r1**2 / (n - 1) + r2**2 / (n - 2))
    stat, p = ljung_box_test(x, lags=2)
    assert stat == pytest.approx(q, rel=1e-12)
    assert p == pytest.approx(stats.chi2.sf(q, 2), rel=1e-12)
    # AR(1) with phi 0.5 is detected; constant, short and NaN input raise
    rng = np.random.default_rng(1)
    e = rng.standard_normal(500)
    ar = np.zeros(500)
    for t in range(1, 500):
        ar[t] = 0.5 * ar[t - 1] + e[t]
    assert ljung_box_test(ar, lags=5)[1] < 1e-10
    with pytest.raises(ValueError):
        ljung_box_test(np.ones(50))
    with pytest.raises(ValueError):
        ljung_box_test(x, lags=10)
    with pytest.raises(ValueError):
        ljung_box_test([1.0, np.nan, 2.0, 3.0, 4.0], lags=1)


@pytest.mark.checks("quantlite.volatility.garch.ljung_box_test")
def test_ljung_box_false_alarm_rate_on_white_noise():
    """Under white noise the 5% test rejects about 5% of the time (400 series, 10 lags).

    Binomial standard error 1.1 points; accepted band 1.5% to 9%.
    """
    rng = np.random.default_rng(6)
    hits = sum(ljung_box_test(rng.standard_normal(500), 10)[1] < 0.05 for _ in range(400))
    assert 0.015 <= hits / 400 <= 0.09


# ---------------------------------------------------------------------------
# quantlite.volatility.dcc
# ---------------------------------------------------------------------------

def _sim_dcc(n_obs, n_assets, a, b, rho, seed):
    """Returns from a DCC process (Engle, 2002) with GARCH(1,1) margins in percentage units."""
    rng = np.random.default_rng(seed)
    qbar = np.full((n_assets, n_assets), rho)
    np.fill_diagonal(qbar, 1.0)
    q = qbar.copy()
    burn = 500
    z = np.empty((n_obs + burn, n_assets))
    for t in range(n_obs + burn):
        d = 1.0 / np.sqrt(np.diag(q))
        r_t = q * np.outer(d, d)
        z[t] = np.linalg.cholesky(r_t) @ rng.standard_normal(n_assets)
        q = (1 - a - b) * qbar + a * np.outer(z[t], z[t]) + b * q
    z = z[burn:]
    out = np.empty_like(z)
    for i in range(n_assets):
        s2 = 1.0
        for t in range(n_obs):
            e = math.sqrt(s2) * z[t, i]
            out[t, i] = e
            s2 = 0.05 + 0.08 * e * e + 0.90 * s2
    return out / 100.0


def _dcc_path(z, a, b):
    """Q_t = (1-a-b) Qbar + a z_{t-1} z_{t-1}' + b Q_{t-1}, R_t = normalised Q_t (Engle, 2002).

    Q_0 = Qbar. Returns the R_t for t = 0..T-1, the next-period Q, and Qbar.
    """
    t_len, n = z.shape
    qbar = z.T @ z / t_len
    q = qbar.copy()
    r = np.empty((t_len, n, n))
    for t in range(t_len):
        d = 1.0 / np.sqrt(np.diag(q))
        r[t] = q * np.outer(d, d)
        q = (1 - a - b) * qbar + a * np.outer(z[t], z[t]) + b * q
    return r, q, qbar


def _dcc_objective(z, r_path):
    """Gaussian quasi-likelihood of the correlation step: -0.5 sum(ln|R_t| + z' R_t^-1 z)."""
    total = 0.0
    for t in range(len(z)):
        total += np.linalg.slogdet(r_path[t])[1] + z[t] @ np.linalg.solve(r_path[t], z[t])
    return -0.5 * total


def _std_resid(fit, returns):
    vol = fit.conditional_volatility / math.sqrt(fit.freq)
    return (returns - returns.mean(axis=0)) / vol


@pytest.fixture(scope="module")
def dcc_pair():
    r = _sim_dcc(8000, 2, 0.05, 0.90, 0.5, seed=1)
    return r, fit_dcc(r, dist="normal")


@pytest.fixture(scope="module")
def dcc_three():
    cols = ["equity", "credit", "crypto"]
    r = _sim_dcc(2500, 3, 0.06, 0.92, 0.4, seed=7)
    df = pd.DataFrame(r, columns=cols)
    return r, df, fit_dcc(df, dist="normal")


@pytest.mark.checks("quantlite.volatility.dcc.fit_dcc")
def test_fit_dcc_recovers_a_and_b(dcc_pair):
    """Engle (2002) DCC fitted to a simulated DCC process recovers a and b = 0.05, 0.90.

    Fitted at T = 8000. Across three other seeds at T = 10000 the estimates ranged 0.045 to
    0.052 for a and 0.89 to 0.91 for b; tolerances are 0.015 on a and 0.03 on persistence
    (a + b = 0.95).
    """
    _, fit = dcc_pair
    assert fit.converged
    assert fit.a == pytest.approx(0.05, abs=0.015)
    assert fit.persistence == pytest.approx(0.95, abs=0.03)
    assert fit.n_obs == 8000
    assert fit.long_run_correlation[0, 1] == pytest.approx(0.5, abs=0.04)
    assert fit.constant_correlation_pvalue < 1e-6


@pytest.mark.checks("quantlite.volatility.dcc.fit_dcc")
@pytest.mark.checks("quantlite.volatility.dcc.DCCFit.correlation_matrix")
def test_dcc_correlation_path_is_valid_and_follows_recursion(dcc_three):
    """Every R_t is a correlation matrix, and R_t follows the Q recursion of Engle (2002).

    The recursion is rerun in a plain loop from the fitted a, b and the standardised residuals.
    """
    r, df, fit = dcc_three
    paths = fit.conditional_correlation
    assert paths.shape == (2500, 3, 3)
    for t in (0, 1, 500, 2499):
        m = fit.correlation_matrix(t)
        assert m == pytest.approx(m.T, abs=1e-12)
        assert np.diag(m) == pytest.approx(np.ones(3), abs=1e-12)
        assert np.linalg.eigvalsh(m).min() > -1e-10
        assert np.abs(m).max() <= 1 + 1e-12
    assert np.array_equal(fit.correlation_matrix(), paths[-1])
    z = _std_resid(fit, r)
    expected, _, _ = _dcc_path(z, fit.a, fit.b)
    assert paths == pytest.approx(expected, abs=1e-8)
    assert fit.a >= 0 and fit.b >= 0 and fit.a + fit.b < 1


@pytest.mark.checks("quantlite.volatility.dcc.DCCFit.correlation")
def test_dcc_correlation_returns_pair_path_by_name_or_index(dcc_three):
    """correlation(i, j) is element [t, i, j] of the path, symmetric in its arguments."""
    _, _, fit = dcc_three
    path = fit.conditional_correlation
    assert fit.correlation("equity", "crypto") == pytest.approx(path[:, 0, 2], abs=1e-15)
    assert fit.correlation(2, 0) == pytest.approx(path[:, 2, 0], abs=1e-15)
    assert fit.correlation("credit", "equity") == pytest.approx(fit.correlation("equity", "credit"))
    with pytest.raises(ValueError):
        fit.correlation("equity", "equity")
    with pytest.raises(KeyError):
        fit.correlation("equity", "gold")
    with pytest.raises(IndexError):
        fit.correlation(0, 7)


@pytest.mark.checks("quantlite.volatility.dcc.fit_dcc")
def test_dcc_likelihood_ratio_and_optimum(dcc_three):
    """The reported LR statistic is twice the gain of the quasi-likelihood over constant R.

    Both likelihoods are rebuilt by hand from the standardised residuals. The fitted (a, b)
    must also beat nearby values of (a, b), which shows the optimiser reached a maximum.
    """
    r, _, fit = dcc_three
    z = _std_resid(fit, r)
    path, _, qbar = _dcc_path(z, fit.a, fit.b)
    ll_fit = _dcc_objective(z, path)
    d = 1.0 / np.sqrt(np.diag(qbar))
    rbar = qbar * np.outer(d, d)
    ll_const = _dcc_objective(z, np.broadcast_to(rbar, path.shape))
    lr = 2.0 * (ll_fit - ll_const)
    assert fit.lr_statistic == pytest.approx(lr, rel=1e-4)
    assert fit.constant_correlation_pvalue == pytest.approx(
        stats.chi2.sf(lr, 2), rel=1e-3, abs=1e-12
    )
    assert fit.long_run_correlation == pytest.approx(rbar, abs=1e-12)
    for da, db in ((0.01, 0.0), (-0.01, 0.0), (0.0, 0.01), (0.0, -0.01)):
        a, b = fit.a + da, fit.b + db
        if a >= 0 and b >= 0 and a + b < 1:
            other, _, _ = _dcc_path(z, a, b)
            assert ll_fit >= _dcc_objective(z, other) - 1e-6


@pytest.mark.checks("quantlite.volatility.dcc.fit_dcc")
def test_dcc_false_alarm_rate_with_constant_correlation():
    """With constant correlation the 5% likelihood-ratio test should rarely reject.

    The test is documented as approximate (b is unidentified when a = 0, so chi-squared(2) is
    not exact). 12 series of 400 observations (a longer run of 40 series of 600 gave 0
    rejections); the accepted band is up to 25%, five binomial standard errors above 5%, so it
    flags a badly inflated test without being tuned to pass.
    """
    rng = np.random.default_rng(31)
    cov = np.array([[1.0, 0.5], [0.5, 1.0]]) * 1e-4
    rejections = 0
    for _ in range(12):
        fit = fit_dcc(rng.multivariate_normal([0, 0], cov, size=400), dist="normal")
        rejections += fit.constant_correlation_pvalue < 0.05
    assert rejections / 12 <= 0.25


@pytest.mark.checks("quantlite.volatility.dcc.DCCFit.persistence")
@pytest.mark.checks("quantlite.volatility.dcc.DCCFit.half_life")
def test_dcc_persistence_and_half_life_closed_forms(dcc_pair, dcc_three):
    """Persistence = a + b; half-life = ln(0.5) / ln(a + b) (Engle, 2002)."""
    for fit in (dcc_pair[1], dcc_three[2]):
        assert fit.persistence == pytest.approx(fit.a + fit.b, abs=1e-15)
        assert fit.half_life == pytest.approx(math.log(0.5) / math.log(fit.a + fit.b), rel=1e-12)
    # independent data: a is estimated at about 4e-16, so the closed form still applies
    rng = np.random.default_rng(3)
    flat = fit_dcc(rng.multivariate_normal([0, 0], [[1e-4, 0], [0, 1e-4]], size=300), dist="normal")
    assert 0.0 < flat.a < 1e-6
    assert flat.half_life == pytest.approx(math.log(0.5) / math.log(flat.a + flat.b), rel=1e-12)


@pytest.mark.checks("quantlite.volatility.dcc.DCCFit.forecast")
def test_dcc_forecast_reverts_at_rate_a_plus_b(dcc_three):
    """R_{t+1+k} = (1 - (a+b)^k) Rbar + (a+b)^k R_{t+1} (Engle and Sheppard, 2001).

    R_{t+1} is the normalised Q recursion run one step past the sample, here by hand.
    """
    r, _, fit = dcc_three
    z = _std_resid(fit, r)
    _, q_next, qbar = _dcc_path(z, fit.a, fit.b)
    d = 1.0 / np.sqrt(np.diag(q_next))
    r_next = q_next * np.outer(d, d)
    dq = 1.0 / np.sqrt(np.diag(qbar))
    rbar = qbar * np.outer(dq, dq)
    out = fit.forecast(40)
    rho = fit.a + fit.b
    assert out["correlation"].shape == (40, 3, 3)
    for k in (0, 1, 5, 39):
        expected = (1 - rho**k) * rbar + rho**k * r_next
        assert out["correlation"][k] == pytest.approx(expected, abs=1e-8)
    assert out["correlation"][0] == pytest.approx(r_next, abs=1e-8)
    far = fit.forecast(3000)["correlation"][-1]
    assert far == pytest.approx(rbar, abs=1e-6)
    assert out["volatility"].shape == (40, 3) and (out["volatility"] > 0).all()
    with pytest.raises(ValueError):
        fit.forecast(0)
    with pytest.raises(ValueError):
        fit.forecast(2.5)


@pytest.mark.checks("quantlite.volatility.dcc.DCCFit.portfolio_volatility")
def test_dcc_portfolio_volatility_is_sqrt_wDRDw(dcc_three):
    """Portfolio variance = (w*vol)' R (w*vol) with vol annualised per asset, R the correlation."""
    r, _, fit = dcc_three
    w = np.array([0.5, 0.3, -0.2])  # a short leg: weights are used as given
    vol = fit.conditional_volatility
    expected_dyn = np.array([
        math.sqrt((w * vol[t]) @ fit.conditional_correlation[t] @ (w * vol[t]))
        for t in range(len(vol))
    ])
    assert fit.portfolio_volatility(w) == pytest.approx(expected_dyn, rel=1e-10)
    named = {"equity": 0.5, "credit": 0.3, "crypto": -0.2}
    assert fit.portfolio_volatility(named) == pytest.approx(expected_dyn, rel=1e-10)
    rbar = fit.long_run_correlation
    expected_const = np.array(
        [math.sqrt((w * vol[t]) @ rbar @ (w * vol[t])) for t in range(len(vol))]
    )
    got_const = fit.portfolio_volatility(w, correlation="constant")
    assert got_const == pytest.approx(expected_const, rel=1e-10)
    # a single-asset portfolio has that asset's volatility
    assert fit.portfolio_volatility([1.0, 0.0, 0.0]) == pytest.approx(vol[:, 0], rel=1e-10)
    with pytest.raises(ValueError):
        fit.portfolio_volatility([1.0, 0.0])
    with pytest.raises(ValueError):
        fit.portfolio_volatility(w, correlation="static")
    with pytest.raises(KeyError):
        fit.portfolio_volatility({"gold": 1.0})


@pytest.mark.checks("quantlite.volatility.dcc.DCCFit.stress_periods")
@pytest.mark.checks("quantlite.volatility.dcc.DCCFit.stress_correlation")
def test_dcc_stress_periods_and_correlation_by_hand(dcc_three):
    """Stress days are the worst `quantile` of the weighted demeaned portfolio return.

    stress_correlation returns the mean pairwise correlation overall and on those days.
    """
    r, _, fit = dcc_three
    for w in (None, np.array([0.2, 0.3, 0.5])):
        weights = np.full(3, 1 / 3) if w is None else w
        port = (r - r.mean(axis=0)) @ weights
        expected = port <= np.quantile(port, 0.05)
        mask = fit.stress_periods(0.05, w)
        assert mask.dtype == bool and np.array_equal(mask, expected)
        paths = fit.conditional_correlation
        avg = (paths[:, 0, 1] + paths[:, 0, 2] + paths[:, 1, 2]) / 3.0
        overall, stressed = fit.stress_correlation(0.05, w)
        assert overall == pytest.approx(avg.mean(), rel=1e-12)
        assert stressed == pytest.approx(avg[expected].mean(), rel=1e-12)
    for bad in (0.0, 0.5, 0.9):
        with pytest.raises(ValueError):
            fit.stress_periods(bad)


@pytest.mark.checks("quantlite.volatility.dcc.DCCFit.summary")
def test_dcc_summary_quotes_the_fit(dcc_pair):
    """summary() states asset count, observations, a, half-life and the stress figures."""
    _, fit = dcc_pair
    text = fit.summary()
    overall, stressed = fit.stress_correlation()
    assert "2 assets" in text and "8,000" in text
    assert f"{overall:.2f}" in text and f"{stressed:.2f}" in text
    assert f"{fit.a:.3f}" in text and f"{fit.half_life:.0f}" in text
    # with constant correlation the text must say so
    rng = np.random.default_rng(3)
    flat = fit_dcc(rng.multivariate_normal([0, 0], [[1e-4, 0.5e-4], [0.5e-4, 1e-4]], size=400),
                   dist="normal")
    assert flat.constant_correlation_pvalue > 0.05
    assert "little evidence" in flat.summary()


@pytest.mark.checks("quantlite.volatility.dcc.fit_dcc")
def test_fit_dcc_rejects_bad_input():
    """One asset, too few rows, NaN without dropna, constant columns and duplicates all raise."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 2)) * 0.01
    with pytest.raises(ValueError):
        fit_dcc(x[:, :1])
    with pytest.raises(ValueError):
        fit_dcc(x[:50])
    nan = x.copy()
    nan[3, 0] = np.nan
    with pytest.raises(ValueError):
        fit_dcc(nan)
    ok = fit_dcc(nan, dist="normal", dropna=True)
    assert ok.n_obs == 199
    const = x.copy()
    const[:, 1] = 0.001
    with pytest.raises(ValueError):
        fit_dcc(const)
    twin = np.column_stack([x[:, 0], x[:, 0] * 1.0001])
    with pytest.raises(ValueError):
        fit_dcc(twin)


# ---------------------------------------------------------------------------
# quantlite.dependency.copulas
# ---------------------------------------------------------------------------
# Reference copulas, written from the textbook formulas (Nelsen, "An Introduction to Copulas",
# 2nd ed., 2006; McNeil, Frey and Embrechts, "Quantitative Risk Management", 2005).

def _c_clayton(u, v, th):
    return (u**-th + v**-th - 1.0) ** (-1.0 / th)


def _c_gumbel(u, v, th):
    return np.exp(-((-np.log(u)) ** th + (-np.log(v)) ** th) ** (1.0 / th))


def _c_frank(u, v, th):
    return -np.log(1 + (np.exp(-th * u) - 1) * (np.exp(-th * v) - 1) / (np.exp(-th) - 1)) / th


def _c_gauss(u, v, rho):
    mvn = stats.multivariate_normal([0, 0], [[1, rho], [rho, 1]])
    return float(mvn.cdf([stats.norm.ppf(u), stats.norm.ppf(v)]))


def _c_t(u, v, rho, nu):
    mvt = stats.multivariate_t([0, 0], [[1, rho], [rho, 1]], df=nu)
    return float(mvt.cdf([stats.t.ppf(u, nu), stats.t.ppf(v, nu)], maxpts=400_000))


def _mixed_derivative(cdf, u, v, h=1e-4):
    """c(u, v) = d2 C / du dv by central differences."""
    diff = cdf(u + h, v + h) - cdf(u + h, v - h) - cdf(u - h, v + h) + cdf(u - h, v - h)
    return diff / (4 * h * h)


def _log_density_clayton(u, v, th):
    return (
        np.log1p(th) - (1 + th) * (np.log(u) + np.log(v))
        - (2 + 1 / th) * np.log(u**-th + v**-th - 1)
    )


def _log_density_frank(u, v, th):
    num = th * (1 - np.exp(-th)) * np.exp(-th * (u + v))
    den = ((1 - np.exp(-th)) - (1 - np.exp(-th * u)) * (1 - np.exp(-th * v))) ** 2
    return np.log(num / den)


def _log_density_gumbel(u, v, th):
    """c = C (uv)^-1 (ln u ln v)^(th-1) s^(1/th - 2) (s^(1/th) + th - 1).

    Here s = (-ln u)^th + (-ln v)^th.
    """
    lu, lv = -np.log(u), -np.log(v)
    s = lu**th + lv**th
    return (
        -(s ** (1 / th)) - np.log(u) - np.log(v) + (th - 1) * (np.log(lu) + np.log(lv))
        + (1 / th - 2) * np.log(s) + np.log(s ** (1 / th) + th - 1)
    )


def _lattice(n=99, seed=0):
    """Data whose ranks are known: u_i = i/(n+1), v_i = sigma(i)/(n+1) for a fixed permutation."""
    perm = np.random.default_rng(seed).permutation(n)
    data = np.column_stack([np.arange(n), perm]).astype(float)
    return data, (np.arange(n) + 1) / (n + 1), (perm + 1) / (n + 1)


def _tau_frank(th):
    debye1 = integrate.quad(lambda x: x / (math.exp(x) - 1.0), 0, th)[0] / th
    return 1.0 - 4.0 / th * (1.0 - debye1)


def _np_gauss_copula_sample(n, rho, seed):
    z = np.random.default_rng(seed).multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)
    return z


def _np_t_copula_sample(n, rho, nu, seed):
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)
    w = rng.chisquare(nu, size=n) / nu
    return z / np.sqrt(w)[:, None]


@pytest.mark.checks("quantlite.dependency.copulas.GumbelCopula.log_likelihood")
def test_reference_gumbel_density_agrees_with_numerical_derivative():
    """Validates this file's own reference, not the library: Gumbel density = d2C/dudv."""
    for th in (1.0, 1.5, 2.5):
        for u, v in ((0.3, 0.4), (0.7, 0.2), (0.5, 0.5)):
            numeric = _mixed_derivative(lambda a, b, th=th: _c_gumbel(a, b, th), u, v)
            assert math.exp(_log_density_gumbel(u, v, th)) == pytest.approx(numeric, rel=1e-4)


@pytest.mark.checks("quantlite.dependency.copulas.GaussianCopula.log_likelihood")
def test_gaussian_copula_log_likelihood_matches_density():
    """Gaussian copula density c = phi2(x, y; rho) / (phi(x) phi(y)) with x, y normal scores.

    Summed over the 99 rank points of a fixed permutation (u_i = i/100); with rho = 0 the
    density is 1 everywhere so the log-likelihood is 0.
    """
    data, u, v = _lattice()
    c = GaussianCopula()
    c.rho = 0.6
    x, y = stats.norm.ppf(u), stats.norm.ppf(v)
    ref = (
        stats.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]]).logpdf(np.column_stack([x, y]))
        - stats.norm.logpdf(x) - stats.norm.logpdf(y)
    ).sum()
    assert c.log_likelihood(data) == pytest.approx(ref, rel=1e-9)
    c.rho = 0.0
    assert c.log_likelihood(data) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.checks("quantlite.dependency.copulas.StudentTCopula.log_likelihood")
def test_t_copula_log_likelihood_matches_density():
    """t copula density = bivariate t pdf over the product of univariate t pdfs, at t scores."""
    data, u, v = _lattice()
    c = StudentTCopula()
    c.rho, c.nu = 0.6, 5.0
    x, y = stats.t.ppf(u, 5.0), stats.t.ppf(v, 5.0)
    ref = (
        stats.multivariate_t([0, 0], [[1, 0.6], [0.6, 1]], df=5.0).logpdf(np.column_stack([x, y]))
        - stats.t.logpdf(x, 5.0) - stats.t.logpdf(y, 5.0)
    ).sum()
    assert c.log_likelihood(data) == pytest.approx(ref, rel=1e-9)


@pytest.mark.checks("quantlite.dependency.copulas.ClaytonCopula.log_likelihood")
def test_clayton_copula_log_likelihood_matches_density():
    """Clayton density (1+th)(uv)^(-1-th)(u^-th + v^-th - 1)^(-2-1/th), checked against d2C/dudv."""
    data, u, v = _lattice()
    th = 1.8
    assert math.exp(_log_density_clayton(0.3, 0.4, th)) == pytest.approx(
        _mixed_derivative(lambda a, b: _c_clayton(a, b, th), 0.3, 0.4), rel=1e-4
    )
    c = ClaytonCopula()
    c.theta = th
    assert c.log_likelihood(data) == pytest.approx(_log_density_clayton(u, v, th).sum(), rel=1e-9)


@pytest.mark.checks("quantlite.dependency.copulas.FrankCopula.log_likelihood")
def test_frank_copula_log_likelihood_matches_density():
    """Frank density th(1-e^-th)e^(-th(u+v)) / [(1-e^-th) - (1-e^-thu)(1-e^-thv)]^2."""
    data, u, v = _lattice()
    for th in (3.0, -3.0):
        assert math.exp(_log_density_frank(0.3, 0.4, th)) == pytest.approx(
            _mixed_derivative(lambda a, b, th=th: _c_frank(a, b, th), 0.3, 0.4), rel=1e-4
        )
        c = FrankCopula()
        c.theta = th
        assert c.log_likelihood(data) == pytest.approx(_log_density_frank(u, v, th).sum(), rel=1e-9)


@pytest.mark.checks("quantlite.dependency.copulas.GumbelCopula.log_likelihood")
def test_gumbel_copula_log_likelihood_matches_density():
    """Gumbel density: C (uv)^-1 (ln u ln v)^(th-1) s^(1/th-2)(s^(1/th) + th - 1) (Nelsen, 2006).

    The reference is checked against d2C/dudv in test_reference_gumbel_density_*.
    """
    data, u, v = _lattice()
    c = GumbelCopula()
    c.theta = 1.8
    assert c.log_likelihood(data) == pytest.approx(_log_density_gumbel(u, v, 1.8).sum(), rel=1e-6)


@pytest.mark.checks("quantlite.dependency.copulas.GumbelCopula.log_likelihood")
def test_gumbel_independence_has_zero_log_likelihood():
    """At theta = 1 the Gumbel copula is the independence copula, with density 1 and ll = 0."""
    data, _, _ = _lattice()
    c = GumbelCopula()
    c.theta = 1.0
    assert c.log_likelihood(data) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.checks("quantlite.dependency.copulas.GaussianCopula.fit")
def test_gaussian_copula_fit_recovers_rho():
    """Gaussian copula: Pearson rho of the normal scores equals 2 sin(pi rho_S / 6).

    Truth 0.7, n = 20000 drawn with numpy; the standard error of the rank-based estimate is
    about 0.004, tolerance 0.015.
    """
    z = _np_gauss_copula_sample(20000, 0.7, 3)
    c = GaussianCopula()
    c.fit(z)
    assert c.rho == pytest.approx(0.7, abs=0.015)
    z = _np_gauss_copula_sample(20000, -0.4, 4)
    c.fit(z)
    assert c.rho == pytest.approx(-0.4, abs=0.015)
    # fit works on ranks: a monotone transform of the margins changes nothing
    z = _np_gauss_copula_sample(5000, 0.5, 5)
    a, b = GaussianCopula(), GaussianCopula()
    a.fit(z)
    b.fit(np.column_stack([np.exp(3 * z[:, 0]), z[:, 1] ** 3]))
    assert a.rho == pytest.approx(b.rho, abs=1e-12)


@pytest.mark.checks("quantlite.dependency.copulas.StudentTCopula.fit")
def test_t_copula_fit_recovers_degrees_of_freedom():
    """Student-t copula: nu estimated by maximum likelihood; truth nu = 4 (rho 0.7), n = 20000.

    Tolerance 0.6 on nu (about 2.5 standard errors).
    """
    z = _np_t_copula_sample(20000, 0.7, 4.0, 3)
    c = StudentTCopula()
    c.fit(z)
    assert c.nu == pytest.approx(4.0, abs=0.6)
    assert c.rho == pytest.approx(0.7, abs=0.03)


@pytest.mark.checks("quantlite.dependency.copulas.StudentTCopula.fit")
def test_t_copula_fit_rho_is_unbiased():
    """For a t copula rho = sin(pi tau / 2) (Kendall's tau inversion), so the fit should hit 0.7."""
    z = _np_t_copula_sample(20000, 0.7, 4.0, 3)
    c = StudentTCopula()
    c.fit(z)
    assert c.rho == pytest.approx(0.7, abs=0.008)


@pytest.mark.checks("quantlite.dependency.copulas.ClaytonCopula.fit")
def test_clayton_copula_fit_inverts_kendall_tau():
    """Clayton: tau = theta / (theta + 2), so theta = 2 tau / (1 - tau). Truth theta = 2.

    Standard error of theta is about 0.025 at n = 20000; tolerance 0.12. Negative dependence
    cannot be represented, and the fit returns 0.01 (near independence) silently.
    """
    u = ClaytonCopula()
    u.theta = 2.0
    sample = u.simulate(20000, rng_seed=5)
    c = ClaytonCopula()
    c.fit(sample)
    assert c.theta == pytest.approx(2.0, abs=0.12)
    tau = stats.kendalltau(sample[:, 0], sample[:, 1])[0]
    assert c.theta == pytest.approx(2 * tau / (1 - tau), rel=1e-6)
    rng = np.random.default_rng(1)
    x = rng.standard_normal(5000)
    with pytest.warns(UserWarning, match="not positive"):
        c.fit(np.column_stack([x, -x + 0.3 * rng.standard_normal(5000)]))
    assert c.theta == pytest.approx(0.01)


@pytest.mark.checks("quantlite.dependency.copulas.GumbelCopula.fit")
def test_gumbel_copula_fit_inverts_kendall_tau():
    """Gumbel: tau = 1 - 1/theta, so theta = 1 / (1 - tau). Truth theta = 2, tolerance 0.05."""
    g = GumbelCopula()
    g.theta = 2.0
    sample = g.simulate(20000, rng_seed=5)
    c = GumbelCopula()
    c.fit(sample)
    assert c.theta == pytest.approx(2.0, abs=0.05)
    tau = stats.kendalltau(sample[:, 0], sample[:, 1])[0]
    assert c.theta == pytest.approx(1 / (1 - tau), rel=1e-6)


@pytest.mark.checks("quantlite.dependency.copulas.FrankCopula.fit")
def test_frank_copula_fit_inverts_kendall_tau():
    """Frank: tau = 1 - 4/th (1 - D1(th)), D1 the first Debye function. Truth th = 5 and -5.

    Debye function evaluated here by quadrature; tolerance 0.25 on theta (about 3 SE).
    """
    for th in (5.0, -5.0):
        f = FrankCopula()
        f.theta = th
        sample = f.simulate(20000, rng_seed=6)
        c = FrankCopula()
        c.fit(sample)
        assert c.theta == pytest.approx(th, abs=0.25)
        tau = stats.kendalltau(sample[:, 0], sample[:, 1])[0]
        assert np.sign(tau) * _tau_frank(abs(c.theta)) == pytest.approx(tau, abs=2e-3)


@pytest.mark.checks("quantlite.dependency.copulas.FrankCopula.fit")
def test_frank_copula_fit_handles_very_strong_dependence():
    """Frank: tau = 1 - 4/th (1 - D1(th)); for tau = 0.94 the theta is far above the fit's bound."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(5000)
    d = np.column_stack([x, x + 0.1 * rng.standard_normal(5000)])
    tau = stats.kendalltau(d[:, 0], d[:, 1])[0]
    expected = optimize.brentq(lambda t: _tau_frank(t) - tau, 1.0, 500.0)
    c = FrankCopula()
    c.fit(d)
    assert c.theta == pytest.approx(expected, rel=0.1)


def _empirical_cdf(sample, pts):
    return [float(np.mean((sample[:, 0] <= u) & (sample[:, 1] <= v))) for u, v in pts]


_PTS = [(0.2, 0.3), (0.05, 0.05), (0.8, 0.7), (0.5, 0.9)]
# Standard error of an empirical joint CDF at n = 200000 is at most 0.0011; tolerance 0.005.
_SIM_N = 200_000


@pytest.mark.checks("quantlite.dependency.copulas.GaussianCopula.simulate")
def test_gaussian_copula_simulate_has_the_copula_cdf():
    """Simulated pairs are uniform, with joint CDF C(u,v) = Phi2(Phi^-1 u, Phi^-1 v; rho)."""
    c = GaussianCopula()
    c.rho = 0.6
    s = c.simulate(_SIM_N, rng_seed=1)
    assert np.array_equal(s, c.simulate(_SIM_N, rng_seed=1))
    assert stats.kstest(s[:, 0], "uniform").pvalue > 0.001
    assert stats.kstest(s[:, 1], "uniform").pvalue > 0.001
    for (u, v), emp in zip(_PTS, _empirical_cdf(s, _PTS)):
        assert emp == pytest.approx(_c_gauss(u, v, 0.6), abs=0.005)


@pytest.mark.checks("quantlite.dependency.copulas.StudentTCopula.simulate")
def test_t_copula_simulate_has_the_copula_cdf():
    """Simulated pairs are uniform, with joint CDF equal to the bivariate t CDF at t scores."""
    c = StudentTCopula()
    c.rho, c.nu = 0.6, 4.0
    s = c.simulate(_SIM_N, rng_seed=1)
    assert stats.kstest(s[:, 0], "uniform").pvalue > 0.001
    for (u, v), emp in zip(_PTS, _empirical_cdf(s, _PTS)):
        assert emp == pytest.approx(_c_t(u, v, 0.6, 4.0), abs=0.005)


@pytest.mark.checks("quantlite.dependency.copulas.ClaytonCopula.simulate")
def test_clayton_copula_simulate_has_the_copula_cdf():
    """Simulated pairs have joint CDF (u^-th + v^-th - 1)^(-1/th) and tau = th / (th + 2)."""
    c = ClaytonCopula()
    c.theta = 2.0
    s = c.simulate(_SIM_N, rng_seed=1)
    assert np.array_equal(s, c.simulate(_SIM_N, rng_seed=1))
    assert stats.kstest(s[:, 0], "uniform").pvalue > 0.001
    assert stats.kstest(s[:, 1], "uniform").pvalue > 0.001
    for (u, v), emp in zip(_PTS, _empirical_cdf(s, _PTS)):
        assert emp == pytest.approx(_c_clayton(u, v, 2.0), abs=0.005)
    assert stats.kendalltau(s[:20000, 0], s[:20000, 1])[0] == pytest.approx(0.5, abs=0.01)


@pytest.mark.checks("quantlite.dependency.copulas.GumbelCopula.simulate")
def test_gumbel_copula_simulate_has_the_copula_cdf():
    """Simulated pairs have joint CDF exp(-((-ln u)^th + (-ln v)^th)^(1/th)) and tau = 1 - 1/th."""
    c = GumbelCopula()
    c.theta = 2.0
    s = c.simulate(_SIM_N, rng_seed=1)
    assert np.array_equal(s, c.simulate(_SIM_N, rng_seed=1))
    assert stats.kstest(s[:, 0], "uniform").pvalue > 0.001
    assert stats.kstest(s[:, 1], "uniform").pvalue > 0.001
    for (u, v), emp in zip(_PTS, _empirical_cdf(s, _PTS)):
        assert emp == pytest.approx(_c_gumbel(u, v, 2.0), abs=0.005)
    assert stats.kendalltau(s[:20000, 0], s[:20000, 1])[0] == pytest.approx(0.5, abs=0.01)


@pytest.mark.checks("quantlite.dependency.copulas.FrankCopula.simulate")
def test_frank_copula_simulate_has_the_copula_cdf():
    """Simulated pairs have the Frank joint CDF -ln(1 + (e^-th u - 1)(e^-th v - 1)/(e^-th - 1))/th.
    """
    for th in (5.0, -5.0):
        c = FrankCopula()
        c.theta = th
        s = c.simulate(_SIM_N, rng_seed=1)
        assert stats.kstest(s[:, 0], "uniform").pvalue > 0.001
        assert stats.kstest(s[:, 1], "uniform").pvalue > 0.001
        for (u, v), emp in zip(_PTS, _empirical_cdf(s, _PTS)):
            assert emp == pytest.approx(_c_frank(u, v, th), abs=0.005)
    c.theta = 0.0
    assert c.simulate(1000, rng_seed=2).shape == (1000, 2)  # independence branch


@pytest.mark.checks("quantlite.dependency.copulas.GaussianCopula.n_params")
@pytest.mark.checks("quantlite.dependency.copulas.StudentTCopula.n_params")
@pytest.mark.checks("quantlite.dependency.copulas.ClaytonCopula.n_params")
@pytest.mark.checks("quantlite.dependency.copulas.GumbelCopula.n_params")
@pytest.mark.checks("quantlite.dependency.copulas.FrankCopula.n_params")
def test_n_params_counts_free_parameters():
    """Free parameters: Gaussian rho (1); t rho and nu (2); Clayton, Gumbel, Frank theta (1)."""
    assert [c().n_params() for c in (GaussianCopula, StudentTCopula, ClaytonCopula,
                                     GumbelCopula, FrankCopula)] == [1, 2, 1, 1, 1]


@pytest.mark.checks("quantlite.dependency.copulas.GaussianCopula.lower_tail_dependence")
@pytest.mark.checks("quantlite.dependency.copulas.GaussianCopula.upper_tail_dependence")
@pytest.mark.checks("quantlite.dependency.copulas.FrankCopula.lower_tail_dependence")
@pytest.mark.checks("quantlite.dependency.copulas.FrankCopula.upper_tail_dependence")
@pytest.mark.checks("quantlite.dependency.copulas.BaseCopula.tail_dependence")
def test_gaussian_and_frank_have_no_tail_dependence():
    """Gaussian (|rho| < 1) and Frank copulas have lambda_L = lambda_U = 0 (McNeil et al., 2005)."""
    g = GaussianCopula()
    g.rho = 0.9
    f = FrankCopula()
    f.theta = 8.0
    for cop in (g, f):
        assert cop.lower_tail_dependence() == 0.0
        assert cop.upper_tail_dependence() == 0.0
        assert cop.tail_dependence() == {"lower": 0.0, "upper": 0.0}
    # independent check for Frank: C(q,q)/q -> 0 as q -> 0
    assert _c_frank(1e-6, 1e-6, 8.0) / 1e-6 < 1e-4


@pytest.mark.checks("quantlite.dependency.copulas.StudentTCopula.lower_tail_dependence")
@pytest.mark.checks("quantlite.dependency.copulas.StudentTCopula.upper_tail_dependence")
def test_t_copula_tail_dependence_formula():
    """lambda = 2 t_{nu+1}(-sqrt((nu+1)(1-rho)/(1+rho))) (Embrechts, McNeil and Straumann, 2002).

    Published table value (McNeil, Frey and Embrechts, 2005): rho = 0.5, nu = 4 gives 0.25.
    """
    c = StudentTCopula()
    c.rho, c.nu = 0.5, 4.0
    expected = 2 * stats.t.cdf(-math.sqrt(5 * 0.5 / 1.5), 5)
    assert c.lower_tail_dependence() == pytest.approx(expected, rel=1e-12)
    assert c.upper_tail_dependence() == pytest.approx(expected, rel=1e-12)
    assert c.lower_tail_dependence() == pytest.approx(0.25, abs=0.01)
    c.rho, c.nu = -0.5, 30.0
    assert c.tail_dependence()["lower"] < 0.01


@pytest.mark.checks("quantlite.dependency.copulas.ClaytonCopula.lower_tail_dependence")
@pytest.mark.checks("quantlite.dependency.copulas.ClaytonCopula.upper_tail_dependence")
def test_clayton_tail_dependence_is_limit_of_joint_cdf():
    """lambda_L = lim C(q,q)/q = 2^(-1/theta); lambda_U = 0.

    The limit is evaluated from the closed-form CDF at q = 1e-30, so it is independent of the
    library's expression.
    """
    for th in (0.5, 2.0, 6.0):
        c = ClaytonCopula()
        c.theta = th
        q = 1e-30
        assert c.lower_tail_dependence() == pytest.approx(_c_clayton(q, q, th) / q, rel=1e-6)
        assert c.upper_tail_dependence() == 0.0
        assert c.tail_dependence()["lower"] == c.lower_tail_dependence()


@pytest.mark.checks("quantlite.dependency.copulas.GumbelCopula.lower_tail_dependence")
@pytest.mark.checks("quantlite.dependency.copulas.GumbelCopula.upper_tail_dependence")
def test_gumbel_tail_dependence_is_limit_of_survival_cdf():
    """lambda_U = lim (1 - 2q + C(q,q)) ... = 2 - 2^(1/theta), lambda_L = 0.

    Upper limit: P(V > 1-q | U > 1-q) = (1 - 2(1-q) + C(1-q, 1-q)) / q at q = 1e-7.
    """
    for th in (1.5, 3.0):
        c = GumbelCopula()
        c.theta = th
        q = 1e-7
        surv = (1 - 2 * (1 - q) + _c_gumbel(1 - q, 1 - q, th)) / q
        assert c.upper_tail_dependence() == pytest.approx(surv, rel=1e-3)
        assert c.lower_tail_dependence() == 0.0
        assert c.tail_dependence()["upper"] == c.upper_tail_dependence()


@pytest.mark.checks("quantlite.dependency.copulas.BaseCopula.aic")
@pytest.mark.checks("quantlite.dependency.copulas.BaseCopula.bic")
def test_aic_and_bic_follow_their_definitions():
    """AIC = 2k - 2 LL and BIC = k ln(n) - 2 LL, with LL from the closed-form Clayton density."""
    data, u, v = _lattice()
    c = ClaytonCopula()
    c.theta = 1.8
    ll = _log_density_clayton(u, v, 1.8).sum()
    assert c.aic(data) == pytest.approx(2 * 1 - 2 * ll, rel=1e-9)
    assert c.bic(data) == pytest.approx(1 * math.log(99) - 2 * ll, rel=1e-9)
    t = StudentTCopula()
    t.rho, t.nu = 0.4, 6.0
    x, y = stats.t.ppf(u, 6.0), stats.t.ppf(v, 6.0)
    llt = (
        stats.multivariate_t([0, 0], [[1, 0.4], [0.4, 1]], df=6.0).logpdf(np.column_stack([x, y]))
        - stats.t.logpdf(x, 6.0) - stats.t.logpdf(y, 6.0)
    ).sum()
    assert t.aic(data) == pytest.approx(4 - 2 * llt, rel=1e-9)
    assert t.bic(data) == pytest.approx(2 * math.log(99) - 2 * llt, rel=1e-9)


@pytest.mark.checks("quantlite.dependency.copulas.BaseCopula.fit")
@pytest.mark.checks("quantlite.dependency.copulas.BaseCopula.simulate")
@pytest.mark.checks("quantlite.dependency.copulas.BaseCopula.log_likelihood")
@pytest.mark.checks("quantlite.dependency.copulas.BaseCopula.n_params")
@pytest.mark.checks("quantlite.dependency.copulas.BaseCopula.lower_tail_dependence")
@pytest.mark.checks("quantlite.dependency.copulas.BaseCopula.upper_tail_dependence")
def test_base_copula_is_abstract():
    """BaseCopula declares fit, simulate, log_likelihood, n_params and tail methods abstractly."""
    with pytest.raises(TypeError):
        BaseCopula()
    assert BaseCopula.__abstractmethods__ >= {
        "fit", "simulate", "log_likelihood", "n_params",
        "lower_tail_dependence", "upper_tail_dependence",
    }


def _generate(name, n, seed):
    if name == "Gaussian":
        c = GaussianCopula()
        c.rho = 0.6
    elif name == "Student-t":
        c = StudentTCopula()
        c.rho, c.nu = 0.6, 3.0
    elif name == "Clayton":
        c = ClaytonCopula()
        c.theta = 2.0
    elif name == "Gumbel":
        c = GumbelCopula()
        c.theta = 2.0
    else:
        c = FrankCopula()
        c.theta = 5.0
    return c.simulate(n, rng_seed=seed)


@pytest.mark.parametrize(
    "family",
    [
        "Gaussian",
        "Student-t",
        "Clayton",
        "Gumbel",
        "Frank",
    ],
)
@pytest.mark.checks("quantlite.dependency.copulas.select_best_copula")
def test_select_best_copula_picks_generating_family(family):
    """On 5000 clean draws from a known family, the lowest-AIC copula is the generating family."""
    best = select_best_copula(_generate(family, 5000, 11))
    assert best.name == family


@pytest.mark.checks("quantlite.dependency.copulas.select_best_copula")
@pytest.mark.checks("quantlite.dependency.copulas.CopulaFitResult")
def test_select_best_copula_result_is_internally_consistent():
    """The result carries AIC = 2k - 2 LL, BIC = k ln n - 2 LL and a fitted copula.

    The Clayton log-likelihood of the returned copula is recomputed from the closed-form
    density when Clayton is chosen; here the data are Clayton and the choice is forced by
    comparing the stored numbers with their definitions.
    """
    data = _generate("Clayton", 3000, 4)
    res = select_best_copula(data)
    n = len(data)
    assert res.aic == pytest.approx(2 * res.n_params - 2 * res.log_likelihood, rel=1e-9)
    assert res.bic == pytest.approx(res.n_params * math.log(n) - 2 * res.log_likelihood, rel=1e-9)
    assert res.n_params == res.copula.n_params()
    assert res.log_likelihood == pytest.approx(res.copula.log_likelihood(data), rel=1e-9)
    assert res.name in {"Gaussian", "Student-t", "Clayton", "Gumbel", "Frank"}
    assert f"AIC={res.aic:.2f}" in repr(res) and f"BIC={res.bic:.2f}" in repr(res)
    with pytest.raises(AttributeError):
        res.name = "x"  # frozen dataclass
    # CopulaFitResult stores what it is given
    manual = CopulaFitResult(
        name="N", copula=None, log_likelihood=-3.0, aic=8.0, bic=9.0, n_params=2
    )
    assert (manual.name, manual.n_params, manual.aic) == ("N", 2, 8.0)


# ---------------------------------------------------------------------------
# quantlite.dependency.correlation
# ---------------------------------------------------------------------------

@pytest.mark.checks("quantlite.dependency.correlation.rolling_correlation")
def test_rolling_correlation_matches_numpy_windows():
    """Rolling Pearson correlation over the last `window` observations, NaN before the first.

    Every window is recomputed with numpy.corrcoef.
    """
    rng = np.random.default_rng(2)
    x = rng.standard_normal(40)
    y = 0.6 * x + rng.standard_normal(40)
    out = rolling_correlation(x, y, window=8)
    assert isinstance(out, pd.Series) and len(out) == 40
    assert out.iloc[:7].isna().all()
    for t in (7, 8, 20, 39):
        assert out.iloc[t] == pytest.approx(np.corrcoef(x[t - 7:t + 1], y[t - 7:t + 1])[0, 1],
                                            abs=1e-12)
    # pandas input is accepted; a perfectly linear pair has correlation 1 and a mirror -1
    s = pd.Series(x, index=pd.date_range("2020-01-01", periods=40))
    up = rolling_correlation(s, 3 * s + 1, window=5).dropna().values
    assert up == pytest.approx(1.0, abs=1e-12)
    assert rolling_correlation(s, -s, window=5).dropna().values == pytest.approx(-1.0, abs=1e-12)
    # window longer than the data gives only NaN; a constant window has no correlation
    assert rolling_correlation(x[:5], y[:5], window=10).isna().all()
    flat = rolling_correlation(np.ones(10), np.arange(10.0), window=4)
    assert flat.isna().all()


@pytest.mark.checks("quantlite.dependency.correlation.exponential_weighted_correlation")
def test_ewma_correlation_matches_explicit_weights():
    """EWMA correlation with weights (1 - a)^age, a = 1 - 0.5^(1/halflife), over all past points.

    The weight of an observation `halflife` periods old is half the weight of the newest.
    Recomputed here with explicit weight vectors at every date.
    """
    rng = np.random.default_rng(3)
    x = rng.standard_normal(60)
    y = 0.5 * x + rng.standard_normal(60)
    hl = 10
    out = exponential_weighted_correlation(x, y, halflife=hl)
    decay = 0.5 ** (1.0 / hl)
    assert np.isnan(out.iloc[0])
    for t in (1, 2, 15, 59):
        w = decay ** np.arange(t, -1, -1)
        w = w / w.sum()
        mx, my = (w * x[:t + 1]).sum(), (w * y[:t + 1]).sum()
        cxy = (w * (x[:t + 1] - mx) * (y[:t + 1] - my)).sum()
        cxx = (w * (x[:t + 1] - mx) ** 2).sum()
        cyy = (w * (y[:t + 1] - my) ** 2).sum()
        assert out.iloc[t] == pytest.approx(cxy / math.sqrt(cxx * cyy), abs=1e-10)
    # recent observations carry more weight: a late break moves EWMA more than the full-sample value
    a = np.concatenate([rng.standard_normal(200), rng.standard_normal(40)])
    b = np.concatenate([rng.standard_normal(200), a[200:]])  # perfectly correlated tail
    ew = exponential_weighted_correlation(a, b, halflife=5).iloc[-1]
    assert ew > 0.9 > np.corrcoef(a, b)[0, 1]
    lin = exponential_weighted_correlation(x, 2 * x, halflife=7).dropna().values
    assert lin == pytest.approx(1.0, abs=1e-9)
    assert exponential_weighted_correlation(np.ones(8), np.arange(8.0)).isna().all()


@pytest.mark.checks("quantlite.dependency.correlation.stress_correlation")
def test_stress_correlation_by_hand():
    """Correlation on days when any asset is at or below its own threshold percentile.

    The mask uses numpy's linear-interpolation quantile per column; the correlation of the
    selected rows is numpy.corrcoef. Fewer than 10 stress rows raises.
    """
    rng = np.random.default_rng(4)
    cov = np.array([[1, .5, .2], [.5, 1, .3], [.2, .3, 1]])
    df = pd.DataFrame(rng.multivariate_normal([0, 0, 0], cov, 400), columns=["a", "b", "c"])
    out = stress_correlation(df, threshold_percentile=10.0)
    thr = np.percentile(df.values, 10, axis=0)
    mask = (df.values <= thr).any(axis=1)
    assert mask.sum() > 50
    assert out.values == pytest.approx(np.corrcoef(df.values[mask].T), abs=1e-12)
    assert list(out.columns) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        stress_correlation(df.iloc[:30], threshold_percentile=5.0)


def _breakdown_hand(x, q):
    port = x.mean(axis=1)
    stress = port <= np.quantile(port, q)
    iu = np.triu_indices(x.shape[1], 1)
    return np.corrcoef(x[stress].T)[iu].mean(), np.corrcoef(x[~stress].T)[iu].mean()


@pytest.mark.checks("quantlite.dependency.correlation.correlation_breakdown_test")
def test_correlation_breakdown_statistics_by_hand_and_reproducible():
    """stress_corr and calm_corr are mean pairwise correlations on the worst q of equal-weight days.

    With constant correlation the selection by portfolio loss lowers stress correlation (Boyer,
    Gibson and Loretan, 1999; Forbes and Rigobon, 2002), so the expected gap is negative.
    """
    rng = np.random.default_rng(5)
    cov = 0.4 * np.ones((4, 4)) + 0.6 * np.eye(4)
    df = pd.DataFrame(rng.multivariate_normal(np.zeros(4), cov, 800))
    res = correlation_breakdown_test(df, threshold_percentile=25.0, n_simulations=300, seed=3)
    sc, cc = _breakdown_hand(df.values, 0.25)
    assert res["stress_corr"] == pytest.approx(sc, abs=1e-12)
    assert res["calm_corr"] == pytest.approx(cc, abs=1e-12)
    assert res["expected_gap"] < -0.05
    assert res["excess_gap"] == pytest.approx(sc - cc - res["expected_gap"], abs=1e-12)
    assert np.sign(res["test_statistic"]) == np.sign(res["excess_gap"])
    assert 0 < res["p_value"] <= 1
    assert res.n_simulations == 300 and res.threshold_percentile == 25.0
    again = correlation_breakdown_test(df, threshold_percentile=25.0, n_simulations=300, seed=3)
    assert again["p_value"] == res["p_value"] and again["excess_gap"] == res["excess_gap"]


@pytest.mark.checks("quantlite.dependency.correlation.correlation_breakdown_test")
def test_correlation_breakdown_false_alarm_rate_under_constant_normal_correlation():
    """With a constant-correlation normal sample the 5% test should reject about 5% of the time.

    50 samples of 4 assets, 500 days. Binomial standard error 3 points; accepted band up to 16%
    (the previous Fisher-z test rejected 82% to 100% here, per the function's own notes).
    """
    rng = np.random.default_rng(6)
    cov = 0.4 * np.ones((4, 4)) + 0.6 * np.eye(4)
    hits = 0
    for k in range(50):
        df = pd.DataFrame(rng.multivariate_normal(np.zeros(4), cov, 500))
        hits += correlation_breakdown_test(df, n_simulations=200, seed=k)["p_value"] < 0.05
    assert hits / 50 <= 0.16


@pytest.mark.checks("quantlite.dependency.correlation.correlation_breakdown_test")
def test_correlation_breakdown_detects_stress_only_dependence():
    """Assets independent in calm days and driven by one shock in the worst days: rejected.

    A common shock hits 8% of days (mean -3 standard deviations on every asset); otherwise the
    four assets are independent. Stress days are then far more correlated than a normal model
    with the same overall correlation implies, so the excess gap is positive and p small.
    """
    rng = np.random.default_rng(7)
    n = 1000
    shock = (rng.random(n) < 0.08) * (-3.0 + rng.standard_normal(n))
    x = rng.standard_normal((n, 4)) * 0.5 + shock[:, None]
    res = correlation_breakdown_test(pd.DataFrame(x), threshold_percentile=10.0,
                                     n_simulations=500, seed=1)
    assert res["excess_gap"] > 0.2
    assert res["p_value"] < 0.01
    assert res["test_statistic"] > 2.5


@pytest.mark.checks("quantlite.dependency.correlation.correlation_breakdown_test")
def test_correlation_breakdown_rejects_bad_input():
    """Threshold outside (0, 100), one asset and too few stress days raise ValueError."""
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.standard_normal((200, 3)))
    for q in (0.0, 100.0, -5.0):
        with pytest.raises(ValueError):
            correlation_breakdown_test(df, threshold_percentile=q)
    with pytest.raises(ValueError):
        correlation_breakdown_test(df.iloc[:, :1])
    with pytest.raises(ValueError):
        correlation_breakdown_test(df.iloc[:30], threshold_percentile=10.0)


@pytest.mark.checks("quantlite.dependency.correlation.CorrelationBreakdownResult.summary")
def test_correlation_breakdown_summary_reports_each_verdict():
    """summary() quotes both correlations, their gap and the expected gap, and words the verdict.

    The three verdicts: wider than a normal model (p < 0.05, excess > 0), narrower (p < 0.05,
    excess < 0) and within what the model produces.
    """
    base = dict(test_statistic=3.0, p_value=0.002, calm_corr=0.30, stress_corr=0.55,
                expected_gap=-0.10, excess_gap=0.35, threshold_percentile=25.0, n_simulations=1000)
    wider = CorrelationBreakdownResult(base).summary()
    assert "0.55" in wider and "0.30" in wider and "+0.25" in wider and "-0.10" in wider
    assert "0.35 wider" in wider and "p = 0.002" in wider
    narrow = CorrelationBreakdownResult({**base, "excess_gap": -0.2, "p_value": 0.03}).summary()
    assert "0.20 narrower" in narrow
    quiet = CorrelationBreakdownResult({**base, "excess_gap": 0.01, "p_value": 0.4}).summary()
    assert "within what that model produces" in quiet and "p = 0.40" in quiet
    floor = CorrelationBreakdownResult({**base, "p_value": 1 / 1001}).summary()
    assert "p < 0.001" in floor


@pytest.mark.checks("quantlite.dependency.correlation.rank_correlation")
def test_rank_correlation_hand_values():
    """Spearman = 1 - 6 sum d^2 / (n(n^2-1)); Kendall = (concordant - discordant) / (n(n-1)/2).

    x = 1..5, y = 2 1 4 3 5: rank differences -1 1 -1 1 0, so Spearman = 0.8; 8 concordant
    and 2 discordant pairs, so Kendall = 0.6.
    """
    x = [1, 2, 3, 4, 5]
    y = [2, 1, 4, 3, 5]
    rho, p = rank_correlation(x, y, "spearman")
    assert rho == pytest.approx(1 - 6 * 4 / (5 * 24), abs=1e-12) and rho == pytest.approx(0.8)
    assert 0 < p < 1
    tau, p2 = rank_correlation(x, y, "kendall")
    assert tau == pytest.approx(0.6, abs=1e-12)
    assert 0 < p2 < 1
    # rank-based, so a monotone transform of either series changes nothing
    assert rank_correlation(np.exp(x), np.array(y) ** 3)[0] == pytest.approx(0.8)
    # strong dependence gives a tiny p-value; independence does not
    rng = np.random.default_rng(1)
    a = rng.standard_normal(300)
    assert rank_correlation(a, a + 0.1 * rng.standard_normal(300))[1] < 1e-20
    with pytest.raises(ValueError):
        rank_correlation(x, y, "pearson")


# ---------------------------------------------------------------------------
# quantlite.dependency.clustering
# ---------------------------------------------------------------------------

@pytest.mark.checks("quantlite.dependency.clustering.correlation_distance")
def test_correlation_distance_formula():
    """d = sqrt(0.5 (1 - rho)) (Lopez de Prado, 2016): rho 1, 0.5, 0, -1 give 0, 0.5, 0.7071, 1."""
    corr = np.array([[1.0, 0.5, 0.0, -1.0],
                     [0.5, 1.0, 0.2, 0.0],
                     [0.0, 0.2, 1.0, 0.3],
                     [-1.0, 0.0, 0.3, 1.0]])
    d = correlation_distance(corr)
    assert d[0, 0] == 0.0 and d[0, 1] == pytest.approx(0.5)
    assert d[0, 2] == pytest.approx(math.sqrt(0.5))
    assert d[0, 3] == pytest.approx(1.0)
    assert d == pytest.approx(d.T)
    df = pd.DataFrame(corr, columns=list("abcd"), index=list("abcd"))
    assert correlation_distance(df) == pytest.approx(d)
    # a distance: the triangle inequality holds for a genuine correlation matrix
    rng = np.random.default_rng(0)
    c = np.corrcoef(rng.standard_normal((6, 50)))
    dd = correlation_distance(c)
    for i in range(6):
        for j in range(6):
            for k in range(6):
                assert dd[i, j] <= dd[i, k] + dd[k, j] + 1e-12


@pytest.mark.checks("quantlite.dependency.clustering.hierarchical_cluster")
def test_hierarchical_cluster_hand_linkage_and_method_is_honoured():
    """Single linkage merges at the smallest cross distance, complete at the largest.

    Three assets with rho(1,2) = rho(2,3) = 0.8 and rho(1,3) = 0.2: d(1,2) = d(2,3) = 0.3162
    and d(1,3) = 0.6325. Single linkage joins the third asset at 0.3162, complete at 0.6325.
    """
    corr = np.array([[1.0, 0.8, 0.2], [0.8, 1.0, 0.8], [0.2, 0.8, 1.0]])
    d12 = math.sqrt(0.5 * 0.2)
    d13 = math.sqrt(0.5 * 0.8)
    single = hierarchical_cluster(corr, method="single")
    complete = hierarchical_cluster(corr, method="complete")
    average = hierarchical_cluster(corr, method="average")
    assert single.shape == (2, 4)
    assert single[0, 2] == pytest.approx(d12) and single[1, 2] == pytest.approx(d12)
    assert complete[1, 2] == pytest.approx(d13)
    assert average[1, 2] == pytest.approx((d12 + d13) / 2) and single[1, 3] == 3
    four = np.array([[1, .9, .1, .1], [.9, 1, .1, .1], [.1, .1, 1, .8], [.1, .1, .8, 1.0]])
    link = hierarchical_cluster(four)
    assert sorted(link[0, :2]) == [0, 1] and link[0, 2] == pytest.approx(math.sqrt(0.05))
    assert sorted(link[1, :2]) == [2, 3] and link[1, 2] == pytest.approx(math.sqrt(0.1))
    assert link[2, 2] == pytest.approx(math.sqrt(0.5 * 0.9)) and link[2, 3] == 4
    assert hierarchical_cluster(pd.DataFrame(four)) == pytest.approx(link)
    with pytest.raises(ValueError):
        hierarchical_cluster(four, method="nonsense")


@pytest.mark.checks("quantlite.dependency.clustering.quasi_diagonalise")
def test_quasi_diagonalise_puts_similar_assets_next_to_each_other():
    """After reordering by dendrogram leaves, the high correlations sit beside the diagonal.

    Assets A, C, B, D with rho(A,B) = 0.9 and rho(C,D) = 0.8, all others 0.1. In the reordered
    matrix, A and B are adjacent and C and D are adjacent, and the matrix is a permutation of
    the original (same labels, same values).
    """
    names = ["A", "C", "B", "D"]
    corr = np.array([[1, .1, .9, .1], [.1, 1, .1, .8], [.9, .1, 1, .1], [.1, .8, .1, 1.0]])
    link = hierarchical_cluster(corr)
    out = quasi_diagonalise(link, corr)
    assert isinstance(out, np.ndarray) and out.shape == (4, 4)
    assert sorted(out[np.triu_indices(4, 1)]) == pytest.approx(sorted(corr[np.triu_indices(4, 1)]))
    off1 = sorted([out[0, 1], out[1, 2], out[2, 3]])
    assert off1[-1] == pytest.approx(0.9)
    assert sorted([out[0, 1], out[2, 3]]) == pytest.approx([0.8, 0.9])
    df = pd.DataFrame(corr, index=names, columns=names)
    od = quasi_diagonalise(link, df)
    assert isinstance(od, pd.DataFrame) and sorted(od.columns) == sorted(names)
    for r in names:
        for c in names:
            assert od.loc[r, c] == df.loc[r, c]
    pos = {n: i for i, n in enumerate(od.columns)}
    assert abs(pos["A"] - pos["B"]) == 1 and abs(pos["C"] - pos["D"]) == 1


def _hrp_reference(cov, corr, paper_distance):
    """HRP (Lopez de Prado, 2016) with recursive bisection written out from the paper.

    paper_distance=True clusters on the Euclidean distance between the columns of the
    correlation-distance matrix (the paper's d-bar, step 2), False on the correlation distance
    itself.
    """
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import pdist

    n = len(cov)
    dist = np.sqrt(0.5 * (1 - corr))
    link = linkage(pdist(dist) if paper_distance else dist[np.triu_indices(n, 1)], "single")
    order = [int(i) for i in leaves_list(link)]

    def cluster_var(items):
        c = cov[np.ix_(items, items)]
        ivp = 1.0 / np.diag(c)
        ivp /= ivp.sum()
        return float(ivp @ c @ ivp)

    w = np.ones(n)
    clusters = [order]
    while clusters:
        nxt = []
        for items in clusters:
            if len(items) < 2:
                continue
            half = len(items) // 2
            left, right = items[:half], items[half:]
            vl, vr = cluster_var(left), cluster_var(right)
            alpha = 1 - vl / (vl + vr)
            w[left] *= alpha
            w[right] *= 1 - alpha
            nxt += [left, right]
        clusters = nxt
    return w / w.sum()


def _returns_panel(seed, n_assets=8, n_obs=500):
    rng = np.random.default_rng(seed)
    loadings = rng.standard_normal((n_assets, 3))
    cov = loadings @ loadings.T + np.diag(rng.random(n_assets) * 2 + 0.5)
    x = rng.multivariate_normal(np.zeros(n_assets), cov * 1e-4, size=n_obs)
    return pd.DataFrame(x, columns=[f"a{i}" for i in range(n_assets)])


@pytest.mark.checks("quantlite.dependency.clustering.hrp_weights")
def test_hrp_weights_follow_the_recursive_bisection():
    """HRP weights: positive, sum to one, and equal to the bisection written out from the paper.

    Two assets reduce to inverse-variance weights w_i = v_j / (v_i + v_j) exactly. Eight-asset
    panels are compared with an independent bisection using the same single linkage on the
    correlation distance.
    """
    two = _returns_panel(0, n_assets=2)
    w2 = hrp_weights(two)
    v = two.var().values
    assert w2["a0"] == pytest.approx(v[1] / v.sum(), rel=1e-12)
    assert w2["a1"] == pytest.approx(v[0] / v.sum(), rel=1e-12)
    for seed in (0, 1, 2, 3):
        df = _returns_panel(seed)
        w = hrp_weights(df)
        assert list(w) == list(df.columns)
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-12) and min(w.values()) > 0
        ref = _hrp_reference(df.cov().values, df.corr().values, paper_distance=False)
        assert np.array(list(w.values())) == pytest.approx(ref, abs=1e-12)
    with pytest.raises(ValueError):
        hrp_weights(_returns_panel(0, n_assets=1))


@pytest.mark.checks("quantlite.dependency.clustering.hrp_weights")
def test_hrp_weights_use_the_papers_distance_of_distances():
    """HRP step 2: Euclidean distance between the columns of d, then single linkage."""
    df = _returns_panel(7)
    w = np.array(list(hrp_weights(df, distance="paper").values()))
    ref = _hrp_reference(df.cov().values, df.corr().values, paper_distance=True)
    assert w == pytest.approx(ref, abs=1e-9)
    # the default is unchanged, and differs from the paper's version on this panel
    default = np.array(list(hrp_weights(df).values()))
    assert default == pytest.approx(
        _hrp_reference(df.cov().values, df.corr().values, paper_distance=False), abs=1e-9
    )
    assert np.max(np.abs(default - w)) > 0.01
    with pytest.raises(ValueError, match="distance"):
        hrp_weights(df, distance="euclid")


# ---------------------------------------------------------------------------
# quantlite.network
# ---------------------------------------------------------------------------

def _perron(a):
    """Leading eigenvector of a symmetric non-negative matrix, absolute values, sum one."""
    w, v = np.linalg.eigh(np.abs(np.asarray(a, dtype=float)))
    lead = np.abs(v[:, -1])
    return lead / lead.sum()


@pytest.mark.checks("quantlite.network.correlation_network")
def test_correlation_network_edges_are_strictly_above_threshold():
    """An edge joins two assets when |correlation| exceeds the threshold; weight is the signed rho.

    x and y are almost the same series, w is the mirror of x, z is independent. The threshold
    equal to an exact |rho| excludes that pair, because the rule is a strict inequality.
    """
    rng = np.random.default_rng(1)
    x = rng.standard_normal(300)
    df = pd.DataFrame({
        "x": x,
        "y": x + 0.2 * rng.standard_normal(300),
        "w": -x + 0.3 * rng.standard_normal(300),
        "z": rng.standard_normal(300),
    })
    corr = np.corrcoef(df.values.T)
    net = correlation_network(df, threshold=0.5)
    assert net["nodes"] == ["x", "y", "w", "z"]
    expected = [("x", "y", corr[0, 1]), ("x", "w", corr[0, 2]), ("y", "w", corr[1, 2])]
    assert [(a, b) for a, b, _ in net["edges"]] == [(a, b) for a, b, _ in expected]
    for (_, _, got), (_, _, want) in zip(net["edges"], expected):
        assert got == pytest.approx(want, abs=1e-12)
    adj = net["adjacency_matrix"]
    assert adj == pytest.approx(adj.T) and np.diag(adj).tolist() == [0.0] * 4
    assert adj[0, 2] == pytest.approx(corr[0, 2]) and adj[0, 2] < 0 and adj[3].tolist() == [0.0] * 4
    strict = correlation_network(df, threshold=abs(corr[1, 2]))
    assert ("y", "w") not in [(a, b) for a, b, _ in strict["edges"]]
    assert correlation_network(df, threshold=0.999999)["edges"] == []


@pytest.mark.checks("quantlite.network.eigenvector_centrality")
def test_eigenvector_centrality_matches_numpy_leading_eigenvector():
    """Eigenvector centrality is the leading (Perron) eigenvector, scaled here to sum to one.

    Triangle (all equal), a weighted random graph, and a triangle with a pendant node, against
    numpy.linalg.eigh. Zeros give the uniform vector; the empty graph gives an empty array.
    """
    tri = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0.0]])
    assert eigenvector_centrality(tri) == pytest.approx(np.ones(3) / 3, abs=1e-9)
    rng = np.random.default_rng(0)
    m = rng.random((8, 8))
    m = (m + m.T) / 2
    np.fill_diagonal(m, 0)
    got = eigenvector_centrality(m)
    assert got.sum() == pytest.approx(1.0) and got == pytest.approx(_perron(m), abs=1e-5)
    pendant = np.array([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 0.0]])
    # power iteration stops at max_iter = 100 with a residual near 1e-6 here; tolerance 1e-4
    assert eigenvector_centrality(pendant) == pytest.approx(_perron(pendant), abs=1e-4)
    # negative weights are used in absolute value, as documented
    assert eigenvector_centrality(-tri) == pytest.approx(np.ones(3) / 3, abs=1e-9)
    assert eigenvector_centrality(np.zeros((3, 3))) == pytest.approx(np.ones(3) / 3)
    assert eigenvector_centrality(np.zeros((0, 0))).size == 0


@pytest.mark.checks("quantlite.network.eigenvector_centrality")
def test_eigenvector_centrality_on_a_star_graph():
    """Star with hub 0 and four leaves: Perron vector (2, 1, 1, 1, 1) / 6, hub 1/3."""
    star = np.zeros((5, 5))
    star[0, 1:] = 1
    star[1:, 0] = 1
    got = eigenvector_centrality(star)
    assert got == pytest.approx(_perron(star), abs=1e-6)
    assert got[0] == pytest.approx(1 / 3, abs=1e-6)


@pytest.mark.checks("quantlite.network.eigenvector_centrality")
def test_eigenvector_centrality_on_a_path_graph():
    """Path 0-1-2: leading eigenvalue sqrt(2), eigenvector (1, sqrt 2, 1)."""
    path = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0.0]])
    expected = np.array([1, math.sqrt(2), 1]) / (2 + math.sqrt(2))
    assert eigenvector_centrality(path) == pytest.approx(expected, abs=1e-6)


@pytest.mark.checks("quantlite.network.cascade_simulation")
def test_cascade_simulation_hand_worked_chain():
    """Each round, a node holding a shock passes shock * factor * weight to its neighbours.

    Chain 0 - 1 - 2 with weights 0.5 and 0.4, shock -1 on node 0, factor 0.8:
    round 1: node 1 gets -1 * 0.8 * 0.5 = -0.4; round 2: node 0 gets -0.4 * 0.8 * 0.5 = -0.16
    and node 2 gets -0.4 * 0.8 * 0.4 = -0.128; round 3: node 1 gets -0.16 * 0.8 * 0.5
    + -0.128 * 0.8 * 0.4 = -0.10496. The final state is the sum over rounds.
    """
    a = np.array([[0, 0.5, 0], [0.5, 0, 0.4], [0, 0.4, 0.0]])
    out = cascade_simulation(a, 0, shock_magnitude=-1.0, propagation_factor=0.8, max_rounds=4)
    rounds = out["per_round"]
    assert len(rounds) == 4
    assert rounds[0] == pytest.approx([-1, 0, 0])
    assert rounds[1] == pytest.approx([0, -0.4, 0])
    assert rounds[2] == pytest.approx([-0.16, 0, -0.128])
    assert rounds[3] == pytest.approx([0, -0.10496, 0])
    assert out["final_state"] == pytest.approx([-1.16, -0.50496, -0.128])
    # one round is only the initial shock
    one = cascade_simulation(a, 1, shock_magnitude=-0.5, max_rounds=1)
    assert len(one["per_round"]) == 1 and one["final_state"] == pytest.approx([0, -0.5, 0])
    # a directed edge 0 -> 1 only: node 1 gets the shock and has nowhere to send it
    d = np.array([[0, 0.5], [0, 0.0]])
    out = cascade_simulation(d, 0, shock_magnitude=-1.0, propagation_factor=0.7, max_rounds=10)
    assert len(out["per_round"]) == 2 and out["final_state"] == pytest.approx([-1, -0.35])
    # zero propagation, isolated node and bad node index
    z = cascade_simulation(a, 0, propagation_factor=0.0)
    assert len(z["per_round"]) == 1
    iso = cascade_simulation(np.zeros((3, 3)), 2, shock_magnitude=-0.2)
    assert iso["final_state"] == pytest.approx([0, 0, -0.2])
    with pytest.raises(ValueError, match="outside the network"):
        cascade_simulation(a, 5)


@pytest.mark.checks("quantlite.network.cascade_simulation")
def test_cascade_simulation_rejects_a_node_outside_the_network():
    """A shock node outside 0 .. n-1, negative values included, raises ValueError."""
    a = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0.0]])
    for bad in (-1, 3):
        with pytest.raises(ValueError, match="outside the network"):
            cascade_simulation(a, bad, shock_magnitude=-1.0, max_rounds=1)
    out = cascade_simulation(a, 2, shock_magnitude=-1.0, max_rounds=1)
    assert out["final_state"] == pytest.approx([0, 0, -1.0])


@pytest.mark.checks("quantlite.network.community_detection")
def test_community_detection_finds_planted_blocks():
    """Spectral partition on small graphs whose communities are known by construction.

    Disconnected blocks (4+2 and 3+3+3 nodes) are counted by the zero eigenvalues of the
    Laplacian; two blocks of four joined by one weak edge are separated when asked for two
    communities and by the eigengap rule. Single node and empty graph are handled.
    """
    assert _partition(community_detection(_block_graph([4, 2]))) == [[0, 1, 2, 3], [4, 5]]
    three_blocks = _partition(community_detection(_block_graph([3, 3, 3])))
    assert three_blocks == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    joined = _block_graph([4, 4])
    joined[3, 4] = joined[4, 3] = 0.05
    assert _partition(community_detection(joined)) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert _partition(community_detection(joined, n_communities=2)) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    three = _block_graph([4, 3, 3])
    three[3, 4] = three[4, 3] = 0.05
    three[0, 9] = three[9, 0] = 0.05
    assert _partition(community_detection(three, n_communities=3)) == [[0, 1, 2, 3], [4, 5, 6],
                                                                       [7, 8, 9]]
    assert community_detection(joined, n_communities=1).tolist() == [0] * 8
    assert community_detection(np.zeros((1, 1))).tolist() == [0]
    assert community_detection(np.zeros((0, 0))).size == 0


@pytest.mark.checks("quantlite.network.community_detection")
def test_community_detection_complete_graph_is_one_community():
    """A complete graph with equal weights has no internal structure: one community."""
    for n in (3, 5, 8):
        labels = community_detection(_block_graph([n]))
        assert len(set(labels.tolist())) == 1


@pytest.mark.checks("quantlite.network.network_summary")
def test_network_summary_combines_network_centrality_and_communities():
    """network_summary returns the network, its eigenvector centrality and its communities.

    Two factor blocks: assets 0 to 3 load on one factor and 4 to 6 on another, so correlation
    inside a block is about 0.8 and across blocks about 0. Edges, centrality and communities
    are compared with numpy and the planted blocks.
    """
    rng = np.random.default_rng(9)
    f1, f2 = rng.standard_normal((2, 600))
    cols = {}
    for i in range(4):
        cols[f"s{i}"] = 0.9 * f1 + 0.45 * rng.standard_normal(600)
    for i in range(3):
        cols[f"t{i}"] = 0.9 * f2 + 0.45 * rng.standard_normal(600)
    df = pd.DataFrame(cols)
    out = network_summary(df, threshold=0.5)
    corr = np.corrcoef(df.values.T)
    expected_edges = {(df.columns[i], df.columns[j]) for i in range(7) for j in range(i + 1, 7)
                      if abs(corr[i, j]) > 0.5}
    assert {(a, b) for a, b, _ in out["network"]["edges"]} == expected_edges
    assert out["nodes"] == list(df.columns)
    adj = out["network"]["adjacency_matrix"]
    assert out["centrality"] == pytest.approx(_perron(adj), abs=1e-5)
    assert _partition(out["communities"]) == [[0, 1, 2, 3], [4, 5, 6]]
    assert out["centrality"][:4].min() > out["centrality"][4:].max()  # the larger block leads


# ---------------------------------------------------------------------------
# quantlite.contagion
# ---------------------------------------------------------------------------

_RHO = 0.6
_ALPHA = 0.05
_ZA = stats.norm.ppf(_ALPHA)


@pytest.fixture(scope="module")
def bivariate_normal():
    rng = np.random.default_rng(11)
    z = rng.multivariate_normal([0, 0], [[1, _RHO], [_RHO, 1]], size=400_000)
    return z[:, 0], z[:, 1]


@pytest.mark.checks("quantlite.contagion.covar")
def test_covar_matches_conditional_quantile_given_a_below_its_var(bivariate_normal):
    """CoVaR with A conditioned to be at or below VaR_A (Girardi and Erguen, 2013 convention).

    For a standard bivariate normal, the alpha-quantile of B given A <= z_alpha solves
    P(B <= x, A <= z_alpha) = alpha^2; solved with scipy. Sampling error: about 20000
    conditioning days, standard error of the quantile near 0.015; tolerance 0.06.
    """
    a, b = bivariate_normal
    out = covar(a, b, alpha=_ALPHA)
    joint = stats.multivariate_normal([0, 0], [[1, _RHO], [_RHO, 1]])
    truth = optimize.brentq(lambda x: joint.cdf([_ZA, x]) - _ALPHA**2, -6, 0)
    assert out["covar"] == pytest.approx(truth, abs=0.06)
    assert out["var_a"] == pytest.approx(_ZA, abs=0.03)
    assert out["var_b"] == pytest.approx(_ZA, abs=0.03)
    assert set(out) == {"covar", "var_a", "var_b", "delta_covar"}


@pytest.mark.checks("quantlite.contagion.covar")
def test_covar_matches_adrian_brunnermeier_definition(bivariate_normal):
    """CoVaR_{B|A=VaR_A}: B | A = a ~ N(rho a, 1 - rho^2), so the alpha-quantile is
    rho * VaR_A + sqrt(1 - rho^2) * z_alpha = -2.303 (Adrian and Brunnermeier, 2016).
    """
    a, b = bivariate_normal
    truth = _RHO * _ZA + math.sqrt(1 - _RHO**2) * _ZA
    # method="regression" is the Adrian-Brunnermeier definition; the default "quantile" is
    # the tail-conditioned one of Girardi and Ergun (2013), checked in the test above.
    out = covar(a, b, alpha=_ALPHA, method="regression")
    assert out["covar"] == pytest.approx(truth, abs=0.06)
    # delta: b_q * (VaR_A - median_A) = rho * z_alpha = -0.99
    assert out["delta_covar"] == pytest.approx(_RHO * _ZA, abs=0.06)


@pytest.mark.checks("quantlite.contagion.covar")
def test_covar_regression_method_returns_a_quantile(bivariate_normal):
    """The regression CoVaR should be a conditional quantile of B, here near -2.3 or -2.6, not the
    conditional mean rho * VaR_A = -0.99 that OLS at VaR_A gives.
    """
    a, b = bivariate_normal
    out = covar(a, b, alpha=_ALPHA, method="regression")
    assert out["covar"] == pytest.approx(_RHO * _ZA + math.sqrt(1 - _RHO**2) * _ZA, abs=0.1)


@pytest.mark.checks("quantlite.contagion.covar")
def test_covar_hand_example_unknown_method_and_small_tail_fallback():
    """With 40 points the 5% tail of A is its two lowest days, and CoVaR is the 5th percentile of
    B on those days (numpy linear interpolation). With 20 points the tail holds one day, too few
    to take a quantile, and the call raises. An unknown method raises ValueError.
    """
    a = np.arange(1.0, 41.0)
    b = np.tile(np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4.0]), 2)
    out = covar(a, b, alpha=0.05)
    assert out["var_a"] == pytest.approx(2.95)
    assert out["var_b"] == pytest.approx(np.percentile(b, 5))
    # B on the two lowest A days is {3, 1}; its 5th percentile is 1 + 0.05 * (3 - 1) = 1.1
    assert out["covar"] == pytest.approx(1.1)
    with pytest.raises(ValueError, match="too few"):
        covar(a[:20], b[:20], alpha=0.05)
    with pytest.raises(ValueError):
        covar(a, b, method="copula")


@pytest.mark.checks("quantlite.contagion.delta_covar")
def test_delta_covar_is_negative_when_a_contributes_to_b(bivariate_normal):
    """Figures are returns, so losses are negative: when A's distress deepens B's tail, delta
    CoVaR is negative, as the docstring states."""
    a, b = bivariate_normal
    assert delta_covar(a, b, alpha=_ALPHA) < 0


@pytest.mark.checks("quantlite.contagion.delta_covar")
def test_delta_covar_equals_distress_minus_median_covar(bivariate_normal):
    """delta_covar is covar(A in distress) - covar(A near its median), by the quantile method.

    For rho = 0 the two conditional quantiles are equal, so the difference is near zero
    (standard error about 0.04; tolerance 0.1). For rho = 0.6 the value agrees with covar's
    own delta_covar field.
    """
    a, b = bivariate_normal
    assert delta_covar(a, b, alpha=_ALPHA) == pytest.approx(
        covar(a, b, alpha=_ALPHA, method="quantile")["delta_covar"], abs=1e-12
    )
    rng = np.random.default_rng(2)
    x, y = rng.standard_normal((2, 200_000))
    assert delta_covar(x, y) == pytest.approx(0.0, abs=0.1)
    assert delta_covar(a, b) < -0.5  # strong dependence moves the quantile well below median


@pytest.mark.checks("quantlite.contagion.marginal_expected_shortfall")
def test_marginal_expected_shortfall_hand_and_normal_closed_form(bivariate_normal):
    """MES = mean of the asset's return on days when the system return is at or below its alpha
    percentile (Acharya, Pedersen, Philippon and Richardson, 2017).

    Hand case: system -9..10, asset = 2 * system + 1, alpha 10%: threshold -7.1, tail days -9
    and -8, so MES = 2 * (-8.5) + 1 = -16. For a bivariate normal, MES = -rho * phi(z)/alpha.
    """
    sys_r = np.arange(-9.0, 11.0)
    assert marginal_expected_shortfall(sys_r, 2 * sys_r + 1, alpha=0.1) == pytest.approx(-16.0)
    a, b = bivariate_normal
    truth = -_RHO * stats.norm.pdf(_ZA) / _ALPHA
    # about 20000 tail days: standard error 0.007; tolerance 0.03
    assert marginal_expected_shortfall(a, b, alpha=_ALPHA) == pytest.approx(truth, abs=0.03)


@pytest.mark.checks("quantlite.contagion.systemic_risk_contributions")
def test_systemic_risk_contributions_by_hand_and_additivity():
    """Each asset's MES against the equal-weight system, sorted most negative first.

    Recomputed with numpy. The equal-weight mean of the MES values equals the system's own
    expected shortfall (the mean system return on tail days), an exact identity.
    """
    rng = np.random.default_rng(3)
    cov = 0.3 * np.ones((5, 5)) + 0.7 * np.diag([1.0, 1.5, 2.0, 0.8, 1.2])
    df = pd.DataFrame(rng.multivariate_normal(np.zeros(5), cov, 1000), columns=list("abcde"))
    out = systemic_risk_contributions(df, alpha=0.05)
    system = df.values.mean(axis=1)
    tail = system <= np.percentile(system, 5)
    expected = {c: float(df[c].values[tail].mean()) for c in df.columns}
    assert list(out.values()) == sorted(out.values())
    for c in df.columns:
        assert out[c] == pytest.approx(expected[c], abs=1e-12)
    assert np.mean(list(out.values())) == pytest.approx(system[tail].mean(), abs=1e-12)


def _f_test_hand(x, y, lag):
    """F test that `lag` lags of x add to a regression of y on `lag` lags of y (Granger, 1969)."""
    n = len(y) - lag
    rows_r = [[1.0] + [y[t - k] for k in range(1, lag + 1)] for t in range(lag, len(y))]
    rows_u = [r + [x[t - k] for k in range(1, lag + 1)] for r, t in zip(rows_r, range(lag, len(y)))]
    yy = y[lag:]
    ssr = []
    for rows in (rows_r, rows_u):
        m = np.array(rows)
        beta = np.linalg.lstsq(m, yy, rcond=None)[0]
        ssr.append(float(np.sum((yy - m @ beta) ** 2)))
    df2 = n - (1 + 2 * lag)
    f = ((ssr[0] - ssr[1]) / lag) / (ssr[1] / df2)
    return f, float(stats.f.sf(f, lag, df2))


def _var1_pair(n, seed, coupling=0.4):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.5 * y[t - 1] + coupling * x[t - 1] + rng.standard_normal()
    return x, y


@pytest.mark.checks("quantlite.contagion.granger_causality")
def test_granger_f_statistic_matches_hand_regression():
    """Granger (1969): F = ((SSR_r - SSR_u)/q) / (SSR_u/(n - k)), p from the F distribution.

    With max_lag = 1 there is no lag selection; the restricted and unrestricted regressions
    are solved by hand. x drives y with coefficient 0.4, y does not drive x.
    """
    x, y = _var1_pair(400, 1)
    out = granger_causality(x, y, max_lag=1)
    f, p = _f_test_hand(x, y, 1)
    assert out["a_to_b"]["f_statistic"] == pytest.approx(f, rel=1e-8)
    assert out["a_to_b"]["p_value"] == pytest.approx(p, rel=1e-6, abs=1e-14)
    assert out["a_to_b"]["optimal_lag"] == 1 and out["a_to_b"]["direction"] == "a_to_b"
    f2, p2 = _f_test_hand(y, x, 1)
    assert out["b_to_a"]["f_statistic"] == pytest.approx(f2, rel=1e-8)
    assert out["b_to_a"]["direction"] == "b_to_a"
    assert out["a_to_b"]["p_value"] < 1e-10 < out["b_to_a"]["p_value"]
    # two lags, fixed by the choice of data length: lag 2 is available and chosen or not
    out2 = granger_causality(x, y, max_lag=2)
    assert out2["a_to_b"]["optimal_lag"] in (1, 2)
    f_l, p_l = _f_test_hand(x, y, out2["a_to_b"]["optimal_lag"])
    assert out2["a_to_b"]["f_statistic"] == pytest.approx(f_l, rel=1e-8)


@pytest.mark.checks("quantlite.contagion.granger_causality")
def test_granger_false_alarm_rate_with_a_fixed_lag():
    """With the lag fixed at 1 the F test is exact for independent Gaussian noise: about 5%.

    800 pairs of 250 observations; binomial standard error 0.8 points; band 3% to 7.5%.
    """
    rng = np.random.default_rng(21)
    hits = 0
    for _ in range(800):
        a, b = rng.standard_normal((2, 250))
        hits += granger_causality(a, b, max_lag=1)["a_to_b"]["p_value"] < 0.05
    assert 0.03 <= hits / 800 <= 0.075


@pytest.mark.checks("quantlite.contagion.granger_causality")
def test_granger_false_alarm_rate_with_lag_selection():
    """With max_lag = 5 and independent noise the nominal 5% test should reject about 5%. The
    test is the joint F test at max_lag, with no choice of lag beforehand."""
    rng = np.random.default_rng(22)
    hits = 0
    for _ in range(1000):
        a, b = rng.standard_normal((2, 250))
        hits += granger_causality(a, b, max_lag=5)["a_to_b"]["p_value"] < 0.05
    assert hits / 1000 <= 0.065


@pytest.mark.checks("quantlite.contagion.causal_network")
def test_causal_network_finds_planted_edge_with_direction():
    """x drives y (coefficient 0.5 at lag 1); z is independent noise. The edge x -> y is found.

    Edges are (source, target, p, lag); adjacency[i, j] = 1 means i -> j.
    """
    x, y = _var1_pair(600, 5, coupling=0.5)
    z = np.random.default_rng(6).standard_normal(600)
    df = pd.DataFrame({"x": x, "y": y, "z": z})
    net = causal_network(df, max_lag=3, significance=0.01)
    assert net["nodes"] == ["x", "y", "z"]
    pairs = {(s, t): (p, lag) for s, t, p, lag in net["edges"]}
    assert ("x", "y") in pairs and pairs[("x", "y")][0] < 1e-10
    assert ("y", "x") not in pairs
    adj = net["adjacency_matrix"]
    assert adj.shape == (3, 3) and adj[0, 1] == 1.0 and adj[1, 0] == 0.0
    assert adj.sum() == len(net["edges"]) and np.diag(adj).sum() == 0
    # a level outside (0, 1) is refused
    with pytest.raises(ValueError):
        causal_network(df, max_lag=2, significance=0.0)


@pytest.mark.checks("quantlite.contagion.causal_network")
def test_causal_network_false_alarm_rate_on_independent_noise():
    """On independent noise a network-wide 5% error rate means an empty network 95% of the time.

    60 samples of 6 assets and 250 days, one lag (no lag selection). Accepted: a false edge in at
    most 15% of samples, which is the family-wise rate a corrected procedure delivers (5%)
    with room for sampling error.
    """
    rng = np.random.default_rng(1)
    any_edge = 0
    for _ in range(60):
        df = pd.DataFrame(rng.standard_normal((250, 6)))
        any_edge += len(causal_network(df, max_lag=1, significance=0.05)["edges"]) > 0
    assert any_edge / 60 <= 0.15


# ---------------------------------------------------------------------------
# Tests for behaviour added with the 1.13 corrections
# ---------------------------------------------------------------------------

@pytest.mark.checks("quantlite.volatility.garch.GARCHFit.forecast")
def test_gaussian_egarch_forecast_matches_simulation_and_tends_to_unconditional(egarch_fit):
    """The exact Gaussian EGARCH forecast equals the mean of simulated variance paths.

    200,000 paths from the fit's own simulator; tolerance 1.5% on volatility (the standard
    error of a mean variance over that many paths is near 0.5%).
    """
    for h in (1, 5, 50):
        sim = egarch_fit._simulate_scaled(h, 200_000, 3)
        mc = math.sqrt(sim["sigma2"][:, h - 1].mean()) / 100.0 * math.sqrt(252)
        assert egarch_fit.forecast(h)[-1] == pytest.approx(mc, rel=0.015)
    assert egarch_fit.forecast(1)[0] == pytest.approx(
        egarch_fit.forecast(3, n_paths=10, seed=5)[0], rel=1e-12
    )
    assert egarch_fit.forecast(20000)[-1] == pytest.approx(egarch_fit.unconditional_vol, rel=1e-6)


@pytest.mark.checks("quantlite.volatility.garch.GARCHFit.forecast")
def test_student_t_egarch_forecast_is_repeatable_by_default(egarch_data):
    """The simulated forecast uses seed 0 by default; seed=None draws fresh numbers."""
    fit = fit_garch(egarch_data[:1500], model="egarch", dist="t")
    assert np.array_equal(fit.forecast(5, n_paths=500), fit.forecast(5, n_paths=500))
    assert not np.array_equal(
        fit.forecast(5, n_paths=500, seed=None), fit.forecast(5, n_paths=500, seed=None)
    )
    assert any("no finite long-run variance" in note for note in fit.notes)


@pytest.mark.checks("quantlite.dependency.copulas.GumbelCopula.log_likelihood")
def test_gumbel_log_density_matches_numerical_second_derivative(monkeypatch):
    """c(u, v) = d2 C / du dv for C = exp(-((-ln u)^t + (-ln v)^t)^(1/t)), at theta 1 and 1.8."""
    from quantlite.dependency import copulas as cop

    monkeypatch.setattr(cop, "_to_uniform", lambda d: d)
    pts = np.random.default_rng(0).uniform(0.1, 0.9, (6, 2))
    h = 1e-4
    for theta in (1.0, 1.8, 3.0):
        def c_fn(u, v, t=theta):
            return np.exp(-((-np.log(u)) ** t + (-np.log(v)) ** t) ** (1 / t))

        expected = sum(
            math.log(
                (c_fn(u + h, v + h) - c_fn(u + h, v - h) - c_fn(u - h, v + h)
                 + c_fn(u - h, v - h)) / (4 * h * h)
            )
            for u, v in pts
        )
        g = GumbelCopula()
        g.theta = theta
        assert g.log_likelihood(pts) == pytest.approx(expected, abs=1e-5)


@pytest.mark.checks("quantlite.dependency.copulas.FrankCopula.fit")
def test_frank_fit_small_and_extreme_tau_and_large_theta_is_stable():
    """Small tau uses theta = 9 tau; tau above 0.99 warns and stops at 1000; no overflow."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal(4000)
    c = FrankCopula()
    d = np.column_stack([x, rng.standard_normal(4000)])
    tau = stats.kendalltau(d[:, 0], d[:, 1])[0]
    assert abs(tau) < 0.01
    c.fit(d)
    assert c.theta == pytest.approx(9 * tau, rel=1e-6)
    with pytest.warns(UserWarning, match="beyond what the fit resolves"):
        c.fit(np.column_stack([x, x]))
    assert c.theta == 1000.0
    with pytest.warns(UserWarning, match="beyond what the fit resolves"):
        c.fit(np.column_stack([x, -x]))
    assert c.theta == -1000.0
    for theta in (-800.0, 800.0):
        c.theta = theta
        sample = c.simulate(2000, rng_seed=1)
        assert np.isfinite(sample).all() and sample.min() >= 0 and sample.max() <= 1
        assert np.isfinite(c.log_likelihood(sample))


@pytest.mark.checks("quantlite.dependency.copulas.GumbelCopula.fit")
def test_gumbel_fit_warns_on_negative_dependence():
    """Gumbel cannot represent negative tau: it warns and stays at its independence limit."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal(2000)
    g = GumbelCopula()
    with pytest.warns(UserWarning, match="independence limit"):
        g.fit(np.column_stack([x, -x + rng.standard_normal(2000)]))
    assert g.theta == pytest.approx(1.01)


@pytest.mark.checks("quantlite.dependency.copulas.select_best_copula")
def test_select_best_copula_reports_failures(monkeypatch):
    """A family that cannot be fitted is recorded; if every family fails, RuntimeError lists them."""
    from quantlite.dependency import copulas as cop

    data = _generate("Clayton", 1500, 3)

    def boom(self, data):
        raise ValueError("no luck")

    monkeypatch.setattr(cop.FrankCopula, "fit", boom)
    best = select_best_copula(data)
    assert set(best.failures) == {"Frank"} and "no luck" in best.failures["Frank"]
    for klass in (cop.GaussianCopula, cop.StudentTCopula, cop.ClaytonCopula, cop.GumbelCopula):
        monkeypatch.setattr(klass, "fit", boom)
    with pytest.raises(RuntimeError, match="Gaussian: ValueError: no luck"):
        select_best_copula(data)


@pytest.mark.checks("quantlite.network.eigenvector_centrality")
def test_eigenvector_centrality_non_symmetric_and_repeated_eigenvalue():
    """A directed matrix uses power iteration on A + I; two equal components give uniform scores."""
    directed = np.array([[0, 1, 1], [0, 0, 1], [1, 0, 0.0]])
    got = eigenvector_centrality(directed, max_iter=5000)
    # the right eigenvector of A for the largest eigenvalue
    w, v = np.linalg.eig(directed)
    lead = np.abs(v[:, np.argmax(w.real)].real)
    assert got == pytest.approx(lead / lead.sum(), abs=1e-6)
    two_triangles = np.zeros((6, 6))
    for block in ((0, 1, 2), (3, 4, 5)):
        for i in block:
            for j in block:
                if i != j:
                    two_triangles[i, j] = 1.0
    assert eigenvector_centrality(two_triangles) == pytest.approx(np.full(6, 1 / 6), abs=1e-9)


@pytest.mark.checks("quantlite.dependency.clustering.hierarchical_cluster")
def test_hierarchical_cluster_distance_option():
    """Both conventions give a valid linkage; an unknown name raises ValueError."""
    from quantlite.dependency.clustering import hierarchical_cluster

    corr = _returns_panel(7).corr()
    assert hierarchical_cluster(corr).shape == (7, 4)
    assert hierarchical_cluster(corr, distance="paper").shape == (7, 4)
    with pytest.raises(ValueError, match="distance"):
        hierarchical_cluster(corr, distance="other")
