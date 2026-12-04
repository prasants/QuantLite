"""Definition checks: factor models, explanation and attribution, benchmarking and alerts.

Each test names the public function it checks with ``@pytest.mark.checks``. Expected values
come from numpy, scipy, closed forms, identities or simulations whose truth is known by
construction. Where the library disagrees with its definition the correct expectation is
kept and the test is marked ``xfail(strict=True)`` with a reason starting ``FINDING`` (or
``KNOWN`` for faults already being fixed elsewhere).
"""

import dataclasses
import json
import logging
import os
import re
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats as sps  # noqa: E402

import quantlite  # noqa: E402
from quantlite import alerts as AL  # noqa: E402
from quantlite.benchmark import compare as BC  # noqa: E402
from quantlite.benchmark import runner as BR  # noqa: E402
from quantlite.benchmark import speed as BS  # noqa: E402
from quantlite.benchmark import tail_events as BT  # noqa: E402
from quantlite.explain import attribution as EA  # noqa: E402
from quantlite.explain import audit as EU  # noqa: E402
from quantlite.explain import narratives as EN  # noqa: E402
from quantlite.explain import whatif as EW  # noqa: E402
from quantlite.factors import classical as FC  # noqa: E402
from quantlite.factors import custom as FU  # noqa: E402
from quantlite.factors import tail_risk as FT  # noqa: E402

checks = pytest.mark.checks


# ---------------------------------------------------------------------------
# Shared helpers (independent of the library)
# ---------------------------------------------------------------------------

def _sim(seed, n, betas, alpha=0.0003, noise=0.004):
    """Returns with known alpha and betas on independent N(0, 0.01^2) factors."""
    rng = np.random.RandomState(seed)
    factors = rng.normal(0, 0.01, (n, len(betas)))
    y = alpha + factors @ np.array(betas) + rng.normal(0, noise, n)
    return y, factors


def _ols(y, factors):
    """Textbook OLS with intercept: coefficients, s.e., t, p, R2, adjusted R2, residuals."""
    X = np.column_stack([np.ones(len(y)), factors])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ b
    n, k = X.shape
    s2 = res @ res / (n - k)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    t = b / se
    p = 2 * sps.t.sf(np.abs(t), n - k)
    r2 = 1 - res @ res / np.sum((y - y.mean()) ** 2)
    adj = 1 - (1 - r2) * (n - 1) / (n - k)
    return {"b": b, "se": se, "t": t, "p": p, "r2": r2, "adj": adj, "res": res}


def _check_regression(out, names, y, factors, true_alpha, true_betas):
    ref = _ols(y, factors)
    assert out["alpha"] == pytest.approx(ref["b"][0], abs=1e-12)
    for i, name in enumerate(names):
        assert out["betas"][name] == pytest.approx(ref["b"][i + 1], abs=1e-12)
        assert out["t_stats"][name] == pytest.approx(ref["t"][i + 1], rel=1e-8)
        assert out["p_values"][name] == pytest.approx(ref["p"][i + 1], abs=1e-9)
    assert out["t_stats"]["alpha"] == pytest.approx(ref["t"][0], rel=1e-8)
    assert out["p_values"]["alpha"] == pytest.approx(ref["p"][0], abs=1e-9)
    assert out["r_squared"] == pytest.approx(ref["r2"], abs=1e-12)
    assert out["adj_r_squared"] == pytest.approx(ref["adj"], abs=1e-12)
    np.testing.assert_allclose(out["residuals"], ref["res"], atol=1e-12)
    # Recovery: estimate within 4 standard errors of the truth that generated the data.
    # Alpha is per period (0.0003 per observation), not annualised.
    assert abs(out["alpha"] - true_alpha) < 4 * ref["se"][0]
    for i, name in enumerate(names):
        assert abs(out["betas"][name] - true_betas[i]) < 4 * ref["se"][i + 1]


def _tail_cvar_by_hand(x, alpha=0.05):
    thr = np.percentile(x, alpha * 100)
    return x[x <= thr].mean()


# ---------------------------------------------------------------------------
# factors.classical
# ---------------------------------------------------------------------------

@checks("quantlite.factors.classical.fama_french_three")
def test_fama_french_three_recovers_truth_and_matches_ols():
    """Fama and French (1993): y = a + b_m MKT + b_s SMB + b_h HML + e, estimated by OLS."""
    betas = [1.1, 0.4, -0.3]
    y, F = _sim(1, 3000, betas)
    out = FC.fama_french_three(y, F[:, 0], F[:, 1], F[:, 2])
    _check_regression(out, ["market", "smb", "hml"], y, F, 0.0003, betas)


@checks("quantlite.factors.classical.fama_french_five")
def test_fama_french_five_recovers_truth_and_matches_ols():
    """Fama and French (2015): adds RMW and CMA to the three-factor regression."""
    betas = [1.1, 0.4, -0.3, 0.2, 0.1]
    y, F = _sim(2, 3000, betas)
    out = FC.fama_french_five(y, *F.T)
    _check_regression(out, ["market", "smb", "hml", "rmw", "cma"], y, F, 0.0003, betas)


@checks("quantlite.factors.classical.carhart_four")
def test_carhart_four_recovers_truth_and_matches_ols():
    """Carhart (1997): three-factor model plus a momentum factor, estimated by OLS."""
    betas = [0.9, 0.2, 0.3, -0.5]
    y, F = _sim(3, 3000, betas)
    out = FC.carhart_four(y, *F.T)
    _check_regression(out, ["market", "smb", "hml", "mom"], y, F, 0.0003, betas)


@checks("quantlite.factors.classical.factor_summary")
def test_factor_summary_matches_ols_and_counts_observations():
    """Summary dict reports alpha, alpha t and p, betas, t, p, R2, adjusted R2 and n."""
    betas = [1.0, 0.5]
    y, F = _sim(4, 800, betas)
    out = FC.factor_summary(y, [F[:, 0], F[:, 1]], ["a", "b"])
    ref = _ols(y, F)
    assert out["n_obs"] == 800
    assert out["alpha"] == pytest.approx(ref["b"][0], abs=1e-12)
    assert out["alpha_t"] == pytest.approx(ref["t"][0], rel=1e-8)
    assert out["alpha_p"] == pytest.approx(ref["p"][0], abs=1e-9)
    assert out["betas"]["b"] == pytest.approx(ref["b"][2], abs=1e-12)
    assert out["t_stats"]["a"] == pytest.approx(ref["t"][1], rel=1e-8)
    assert out["p_values"]["b"] == pytest.approx(ref["p"][2], abs=1e-9)
    assert out["adj_r_squared"] == pytest.approx(ref["adj"], abs=1e-12)


@checks("quantlite.factors.classical.factor_attribution")
def test_classical_factor_attribution_contributions_add_up():
    """Contribution_i = beta_i * mean(factor_i); alpha plus contributions = mean return."""
    betas = [1.0, 0.5, -0.4]
    y, F = _sim(5, 1500, betas, alpha=0.0005)
    F = F + 0.002  # non-zero factor means so contributions are not trivially zero
    y = y + 0.002 * (np.array(betas).sum())
    out = FC.factor_attribution(y, list(F.T), ["a", "b", "c"])
    ref = _ols(y, F)
    for i, name in enumerate(["a", "b", "c"]):
        assert out["factor_contributions"][name] == pytest.approx(
            ref["b"][i + 1] * F[:, i].mean(), abs=1e-12)
    assert out["alpha"] + sum(out["factor_contributions"].values()) == pytest.approx(
        y.mean(), abs=1e-12)
    assert out["r_squared"] == pytest.approx(ref["r2"], abs=1e-12)


@checks("quantlite.factors.classical.factor_attribution")
def test_classical_factor_attribution_unexplained_is_mean_residual():
    """Documented: unexplained is the mean return less the factor contributions (the intercept)."""
    y, F = _sim(5, 1500, [1.0, 0.5], alpha=0.0005)
    out = FC.factor_attribution(y, list(F.T), ["a", "b"])
    assert out["unexplained"] == pytest.approx(out["alpha"], abs=1e-12)
    assert out["unexplained"] == pytest.approx(
        y.mean() - sum(out["factor_contributions"].values()), abs=1e-14)


@checks("quantlite.factors.classical.factor_attribution")
def test_classical_factor_attribution_total_return_is_annualised():
    """Documented: total_return is the per-period mean return, not annualised."""
    y, F = _sim(5, 1500, [1.0, 0.5], alpha=0.0005)
    out = FC.factor_attribution(y, list(F.T), ["a", "b"])
    assert out["total_return"] == pytest.approx(y.mean(), abs=1e-14)


# ---------------------------------------------------------------------------
# factors.custom
# ---------------------------------------------------------------------------

@checks("quantlite.factors.custom.CustomFactor.mean",
        "quantlite.factors.custom.CustomFactor.std",
        "quantlite.factors.custom.CustomFactor.correlation")
def test_custom_factor_mean_std_correlation():
    """mean, sample standard deviation (ddof=1) and Pearson correlation of the series."""
    rng = np.random.RandomState(6)
    x = rng.normal(size=50)
    z = 0.5 * x + rng.normal(size=50)
    f = FU.CustomFactor("x", pd.Series(x, index=pd.date_range("2020-01-01", periods=50)))
    g = FU.CustomFactor("z", z)
    assert len(f) == 50
    assert f.mean() == pytest.approx(np.mean(x), abs=1e-14)
    assert f.std() == pytest.approx(np.std(x, ddof=1), abs=1e-14)
    assert f.correlation(g) == pytest.approx(np.corrcoef(x, z)[0, 1], abs=1e-14)
    assert f.correlation(z) == pytest.approx(np.corrcoef(x, z)[0, 1], abs=1e-14)
    with np.errstate(all="ignore"):
        assert np.isnan(FU.CustomFactor("one", [0.01]).std())  # edge: ddof=1, one point


@checks("quantlite.factors.custom.test_factor_significance")
def test_factor_significance_matches_ols_and_f_equals_t_squared():
    """t of the added factor from OLS, partial F (one restriction) equals t squared."""
    y, F = _sim(7, 400, [0.8, 0.6])
    out = FU.test_factor_significance(y, F[:, 1], [F[:, 0]])
    ref = _ols(y, F)
    assert out["beta"] == pytest.approx(ref["b"][2], abs=1e-12)
    assert out["t_stat"] == pytest.approx(ref["t"][2], rel=1e-8)
    assert out["t_pvalue"] == pytest.approx(ref["p"][2], abs=1e-9)
    assert out["f_stat"] == pytest.approx(ref["t"][2] ** 2, rel=1e-8)
    assert out["f_pvalue"] == pytest.approx(ref["p"][2], abs=1e-9)
    r2_restricted = _ols(y, F[:, :1])["r2"]
    assert out["r_squared_full"] == pytest.approx(ref["r2"], abs=1e-12)
    assert out["r_squared_restricted"] == pytest.approx(r2_restricted, abs=1e-12)
    assert out["marginal_r_squared"] == pytest.approx(ref["r2"] - r2_restricted, abs=1e-12)


@checks("quantlite.factors.custom.test_factor_significance")
def test_factor_significance_false_alarm_rate_under_null():
    """With a factor that has no effect, p < 0.05 should occur about 5% of the time."""
    rng = np.random.RandomState(8)
    n_sim, n = 800, 60
    hits_t = hits_f = 0
    for _ in range(n_sim):
        y = rng.normal(size=n)
        out = FU.test_factor_significance(y, rng.normal(size=n), [rng.normal(size=n)])
        hits_t += out["t_pvalue"] < 0.05
        hits_f += out["f_pvalue"] < 0.05
    # Binomial standard error at p=0.05, 800 draws is 0.0077; allow 4 standard errors.
    se = np.sqrt(0.05 * 0.95 / n_sim)
    assert abs(hits_t / n_sim - 0.05) < 4 * se
    assert abs(hits_f / n_sim - 0.05) < 4 * se


@checks("quantlite.factors.custom.factor_correlation_matrix")
def test_factor_correlation_matrix_matches_numpy():
    """Pearson correlation matrix, largest absolute off-diagonal, pairs with |rho| > 0.5."""
    rng = np.random.RandomState(9)
    a = rng.normal(size=300)
    b = 0.8 * a + 0.6 * rng.normal(size=300)
    c = rng.normal(size=300)
    out = FU.factor_correlation_matrix([FU.CustomFactor("a", a), FU.CustomFactor("b", b), c])
    ref = np.corrcoef(np.column_stack([a, b, c]), rowvar=False)
    np.testing.assert_allclose(out["matrix"], ref, atol=1e-14)
    assert out["names"] == ["a", "b", "factor_2"]
    off = np.abs(ref[np.triu_indices(3, 1)])
    assert out["max_offdiag"] == pytest.approx(off.max(), abs=1e-14)
    assert [(p[0], p[1]) for p in out["pairs"]] == [("a", "b")]
    assert out["pairs"][0][2] == pytest.approx(ref[0, 1], abs=1e-14)


@checks("quantlite.factors.custom.factor_portfolio")
def test_factor_portfolio_quantiles_and_spread_by_hand():
    """Sort by factor value; quantile 1 is lowest; spread is top minus bottom quantile mean."""
    rng = np.random.RandomState(10)
    df = pd.DataFrame(rng.normal(0.0005, 0.01, (250, 10)), columns=list("abcdefghij"))
    fv = rng.permutation(10).astype(float)
    out = FU.factor_portfolio(df, fv, 5)
    means = df.mean().values
    order = np.argsort(fv)
    expected = [means[order[2 * q:2 * q + 2]].mean() for q in range(5)]
    for q in range(5):
        assert out["quantile_returns"][q + 1] == pytest.approx(expected[q], abs=1e-14)
    assert out["spread"] == pytest.approx(expected[4] - expected[0], abs=1e-14)
    d = np.diff(expected)
    assert out["monotonic"] == bool(np.all(d >= 0) or np.all(d <= 0))
    # Uneven split: 7 assets into 3 groups. round(7/3 * k) puts the cuts at 2 and 5.
    fv7 = np.arange(7, dtype=float)
    out7 = FU.factor_portfolio(df.iloc[:, :7], fv7, 3)
    m7 = df.iloc[:, :7].mean().values
    assert out7["quantile_returns"][1] == pytest.approx(m7[:2].mean(), abs=1e-14)
    assert out7["quantile_returns"][2] == pytest.approx(m7[2:5].mean(), abs=1e-14)
    assert out7["quantile_returns"][3] == pytest.approx(m7[5:].mean(), abs=1e-14)


@checks("quantlite.factors.custom.factor_portfolio")
def test_factor_portfolio_has_no_timing_guard():
    """Behaviour: sorting on the same-sample mean return gives a perfect, look-ahead spread.

    The function takes one factor value per asset and applies it to the full-sample mean
    return, so any timing discipline (sort on t-1, earn at t) rests entirely on the caller.
    """
    rng = np.random.RandomState(11)
    df = pd.DataFrame(rng.normal(0.0, 0.01, (100, 10)))
    out = FU.factor_portfolio(df, df.mean().values, 5)
    assert out["monotonic"] is True
    srt = np.sort(df.mean().values)
    assert out["spread"] == pytest.approx(srt[-2:].mean() - srt[:2].mean(), abs=1e-14)


@checks("quantlite.factors.custom.factor_portfolio")
def test_factor_portfolio_more_quantiles_than_assets_is_refused():
    """Edge: more quantiles than assets cannot give disjoint groups; expect ValueError."""
    rng = np.random.RandomState(12)
    df = pd.DataFrame(rng.normal(0.0, 0.01, (100, 4)))
    with pytest.raises(ValueError):
        FU.factor_portfolio(df, np.arange(4.0), 5)


@checks("quantlite.factors.custom.factor_decay")
def test_factor_decay_curve_is_lagged_correlation():
    """Definition: corr(factor_t, return_{t+lag}) for lag 1..max_lag; R2 is its square."""
    rng = np.random.RandomState(13)
    f = rng.normal(size=300)
    y = 0.3 * np.roll(f, 2) + rng.normal(size=300)
    out = FU.factor_decay(y, f, max_lag=8)
    assert [lag for lag, _ in out["decay_curve"]] == list(range(1, 9))
    for lag, corr in out["decay_curve"]:
        assert corr == pytest.approx(np.corrcoef(f[:-lag], y[lag:])[0, 1], abs=1e-14)
    for (lag, corr), (lag2, r2) in zip(out["decay_curve"], out["r_squared_curve"]):
        assert lag == lag2 and r2 == pytest.approx(corr ** 2, abs=1e-14)


@checks("quantlite.factors.custom.factor_decay")
def test_factor_decay_half_life_recovers_constructed_value():
    """Impulse response 0.5**((k-1)/4) on white noise: |corr| halves at lag 5 (half-life 5)."""
    rng = np.random.RandomState(14)
    n = 120000
    f = rng.normal(size=n)
    kernel = np.zeros(20)
    kernel[1:] = 0.5 ** ((np.arange(1, 20) - 1) / 4.0)
    y = np.convolve(f, kernel)[:n] + rng.normal(size=n)
    out = FU.factor_decay(y, f, max_lag=12)
    # Sampling error of each correlation is about 0.003; the curve falls about 0.05 a lag
    # near the crossing, so the half-life is good to about 0.1 lags; allow 0.3.
    assert out["half_life"] == pytest.approx(5.0, abs=0.3)


@checks("quantlite.factors.custom.factor_decay")
def test_factor_decay_edge_cases():
    """Edge: a constant factor gives zero correlations and no half-life; short series stop."""
    rng = np.random.RandomState(15)
    y = rng.normal(size=60)
    with np.errstate(all="ignore"):
        out = FU.factor_decay(y, np.ones(60), max_lag=5)
    assert all(c == 0.0 for _, c in out["decay_curve"])
    assert out["half_life"] is None
    short = FU.factor_decay(rng.normal(size=4), rng.normal(size=4), max_lag=10)
    assert len(short["decay_curve"]) == 1


# ---------------------------------------------------------------------------
# factors.tail_risk
# ---------------------------------------------------------------------------

def _tail_data(seed=21, n=3000):
    y, F = _sim(seed, n, [1.0, 0.5, -0.4], alpha=0.0004, noise=0.006)
    return y, F, ["a", "b", "c"]


@checks("quantlite.factors.tail_risk.factor_cvar_decomposition")
def test_factor_cvar_total_and_component_formula():
    """Total CVaR is the mean of the worst alpha fraction; component i = beta_i * E[f_i|tail]."""
    y, F, names = _tail_data()
    out = FT.factor_cvar_decomposition(y, list(F.T), names, alpha=0.05)
    thr = np.percentile(y, 5)
    mask = y <= thr
    beta = _ols(y, F)["b"]
    assert out["total_cvar"] == pytest.approx(y[mask].mean(), abs=1e-14)
    for i, nm in enumerate(names):
        expected = beta[i + 1] * F[mask, i].mean()
        assert out["factor_contributions"][nm] == pytest.approx(expected, abs=1e-14)
        assert out["pct_contributions"][nm] == pytest.approx(
            expected / y[mask].mean(), abs=1e-12)
        # a factor that adds to the loss has a positive share of it
        assert (out["pct_contributions"][nm] > 0) == (expected < 0)


@checks("quantlite.factors.tail_risk.factor_cvar_decomposition")
def test_factor_cvar_components_sum_to_total():
    """Euler allocation: factor contributions plus residual contribution equal total CVaR."""
    y, F, names = _tail_data()
    out = FT.factor_cvar_decomposition(y, list(F.T), names, alpha=0.05)
    total = sum(out["factor_contributions"].values()) + out["residual_contribution"]
    assert total == pytest.approx(out["total_cvar"], abs=1e-9)


@checks("quantlite.factors.tail_risk.factor_cvar_decomposition")
def test_factor_cvar_edge_too_few_tail_points():
    """Edge: with fewer than two tail points the function returns zero contributions."""
    rng = np.random.RandomState(22)
    y = rng.normal(size=50)
    out = FT.factor_cvar_decomposition(y, [rng.normal(size=50)], ["a"], alpha=0.01)
    assert out["factor_contributions"] == {"a": 0.0}
    assert out["total_cvar"] == pytest.approx(np.percentile(y, 1), abs=1e-14)


@checks("quantlite.factors.tail_risk.regime_factor_exposure")
def test_regime_factor_exposure_matches_groupby_ols():
    """Per-regime OLS of returns on factors (alpha, betas, R2, n); thin regimes give None."""
    rng = np.random.RandomState(23)
    n = 600
    F = rng.normal(0, 0.01, (n, 2))
    regimes = np.array(["bull"] * 300 + ["bear"] * 295 + ["crisis"] * 5)
    beta_by = {"bull": 0.8, "bear": 1.4, "crisis": 2.0}
    y = np.array([beta_by[r] for r in regimes]) * F[:, 0] + rng.normal(0, 0.004, n)
    out = FT.regime_factor_exposure(y, [F[:, 0], F[:, 1]], ["m", "s"], regimes)
    assert set(out) == {"bull", "bear", "crisis"}
    for r in ["bull", "bear"]:
        m = regimes == r
        ref = _ols(y[m], F[m])
        assert out[r]["alpha"] == pytest.approx(ref["b"][0], abs=1e-12)
        assert out[r]["betas"]["m"] == pytest.approx(ref["b"][1], abs=1e-12)
        assert out[r]["betas"]["s"] == pytest.approx(ref["b"][2], abs=1e-12)
        assert out[r]["r_squared"] == pytest.approx(ref["r2"], abs=1e-12)
        assert out[r]["n_obs"] == m.sum()
    # 5 observations, 2 factors: 5 >= 2 + 2 so it is estimated; check n_obs only.
    assert out["crisis"]["n_obs"] == 5
    out2 = FT.regime_factor_exposure(y, [F[:, 0], F[:, 1]], ["m", "s"],
                                     np.array(["x"] * 598 + ["thin"] * 2))
    assert out2["thin"]["alpha"] is None and out2["thin"]["betas"] == {"m": None, "s": None}


@checks("quantlite.factors.tail_risk.factor_crowding_score")
def test_factor_crowding_score_rolling_mean_abs_pairwise_correlation():
    """Rolling mean pairwise correlation (window 50), its latest value, slope and 0.7 flag."""
    rng = np.random.RandomState(24)
    base = rng.normal(size=200)
    f1 = base + 0.5 * rng.normal(size=200)
    f2 = base + 0.5 * rng.normal(size=200)
    f3 = rng.normal(size=200)
    out = FT.factor_crowding_score([f1, f2, f3], rolling_window=50)
    data = np.column_stack([f1, f2, f3])
    expected = []
    for s in range(200 - 50 + 1):
        c = np.corrcoef(data[s:s + 50], rowvar=False)
        expected.append(np.mean([abs(c[0, 1]), abs(c[0, 2]), abs(c[1, 2])]))
    np.testing.assert_allclose(out["crowding_scores"], expected, atol=1e-12)
    assert out["current_score"] == pytest.approx(expected[-1], abs=1e-12)
    assert out["trend"] == pytest.approx(np.polyfit(np.arange(151), expected, 1)[0], abs=1e-12)
    assert out["is_crowded"] == (expected[-1] > 0.7)
    # Edge: fewer observations than the window gives no scores and is_crowded False.
    short = FT.factor_crowding_score([f1[:20], f2[:20]], rolling_window=50)
    assert len(short["crowding_scores"]) == 0 and short["is_crowded"] is False


@checks("quantlite.factors.tail_risk.factor_crowding_score")
def test_factor_crowding_score_is_the_mean_absolute_correlation():
    """Docstring definition: the rolling mean of the absolute pairwise correlations, so two
    factors that are near mirror images count as crowded: they are one bet held twice."""
    rng = np.random.RandomState(25)
    a = rng.normal(size=120)
    b = -a + 0.01 * rng.normal(size=120)
    out = FT.factor_crowding_score([a, b], rolling_window=60)
    assert out["current_score"] == pytest.approx(abs(np.corrcoef(a[-60:], b[-60:])[0, 1]))
    assert out["current_score"] > 0.99


@checks("quantlite.factors.tail_risk.tail_factor_beta")
def test_tail_factor_beta_matches_tail_ols():
    """Each factor's tail beta is its coefficient in the multiple regression restricted to
    the periods when that factor is in its own worst 5%; ratio = tail/full."""
    y, F, names = _tail_data(seed=26, n=4000)
    out = FT.tail_factor_beta(y, list(F.T), names, alpha=0.05)
    ref_f = _ols(y, F)["b"]
    for i, nm in enumerate(names):
        mask = F[:, i] <= np.percentile(F[:, i], 5)
        ref_t = _ols(y[mask], F[mask])["b"]
        assert out["n_tail_obs_by_factor"][nm] == mask.sum()
        assert out["factor_thresholds"][nm] == pytest.approx(np.percentile(F[:, i], 5),
                                                             abs=1e-14)
        assert out["tail_betas"][nm] == pytest.approx(ref_t[i + 1], abs=1e-10)
        assert out["full_betas"][nm] == pytest.approx(ref_f[i + 1], abs=1e-10)
        assert out["beta_ratio"][nm] == pytest.approx(ref_t[i + 1] / ref_f[i + 1], rel=1e-8)
    assert out["var_threshold"] == pytest.approx(np.percentile(y, 5), abs=1e-14)
    thin = FT.tail_factor_beta(y[:60], [F[:60, 0]], ["a"], alpha=0.01)
    assert thin["tail_betas"] == {"a": None} and thin["beta_ratio"] == {"a": None}


@checks("quantlite.factors.tail_risk.tail_factor_beta")
def test_tail_factor_beta_constant_beta_gives_ratio_one():
    """With one constant beta there is no tail effect, so tail beta / full beta should be 1."""
    rng = np.random.RandomState(27)
    n = 20000
    f = rng.normal(0, 0.01, n)
    y = 1.0 * f + rng.normal(0, 0.005, n)
    out = FT.tail_factor_beta(y, [f], ["f"], alpha=0.05)
    # Standard error of a slope from 1000 tail points is about 0.1 at most; allow 0.2.
    assert out["beta_ratio"]["f"] == pytest.approx(1.0, abs=0.2)


@checks("quantlite.factors.tail_risk.tail_factor_beta")
def test_tail_factor_beta_recovers_a_beta_that_doubles_in_the_tail():
    """Beta 2 when the factor is in its worst 5% and 1 otherwise: the tail beta recovers 2."""
    rng = np.random.RandomState(28)
    n = 40000
    f = rng.normal(0, 0.01, n)
    in_tail = f <= np.percentile(f, 5)
    y = np.where(in_tail, 2.0, 1.0) * f + rng.normal(0, 0.003, n)
    out = FT.tail_factor_beta(y, [f], ["f"], alpha=0.05)
    full = out["full_betas"]["f"]
    assert out["tail_betas"]["f"] == pytest.approx(2.0, abs=0.15)
    assert out["beta_ratio"]["f"] == pytest.approx(2.0 / full, abs=0.15)
    # The full-sample beta weights the tail heavily (about 1.23 here), so the ratio is below 2.
    assert full == pytest.approx(1.23, abs=0.05)
    assert 1.5 < out["beta_ratio"]["f"] < 1.75


# ---------------------------------------------------------------------------
# explain.attribution
# ---------------------------------------------------------------------------

W3 = {"A": 0.5, "B": 0.3, "C": 0.2}
WA = np.array([0.5, 0.3, 0.2])
COV3 = np.array([[1.0, 0.5, 0.2], [0.5, 1.5, 0.3], [0.2, 0.3, 0.8]]) * 1e-4


def _gauss_returns(n, seed=31, cov=COV3, cols=("A", "B", "C")):
    rng = np.random.RandomState(seed)
    z = rng.normal(size=(n, len(cols)))
    return pd.DataFrame(z @ np.linalg.cholesky(cov).T, columns=list(cols))


def _cvar_pos(ret, w, alpha=0.05):
    p = ret @ w
    thr = np.percentile(p, alpha * 100)
    return -p[p <= thr].mean()


@checks("quantlite.explain.attribution.compute_risk_attribution",
        "quantlite.explain.attribution.RiskAttribution")
def test_risk_attribution_totals_and_component_cvar_euler():
    """VaR and CVaR as positive losses; component CVaR_i = -w_i E[r_i | portfolio in tail]."""
    R = _gauss_returns(6000)
    att = EA.compute_risk_attribution(R, W3)
    p = R.values @ WA
    thr = np.percentile(p, 5)
    tail = p <= thr
    assert att.total_var == pytest.approx(-thr, abs=1e-14)
    assert att.total_cvar == pytest.approx(-p[tail].mean(), abs=1e-14)
    for i, nm in enumerate(R.columns):
        expected = -WA[i] * R.values[tail, i].mean()
        assert att.component_cvar[nm] == pytest.approx(expected, abs=1e-14)
    assert sum(att.component_cvar.values()) == pytest.approx(att.total_cvar, abs=1e-12)
    assert att.asset_names == ["A", "B", "C"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        att.total_var = 0.0


@checks("quantlite.explain.attribution.compute_risk_attribution")
def test_risk_attribution_component_var_matches_gaussian_closed_form():
    """Gaussian zero-mean: component VaR_i = z w_i (Sigma w)_i / sigma_p; they sum to VaR."""
    R = _gauss_returns(60000, seed=32)
    att = EA.compute_risk_attribution(R, W3)
    sigma = np.sqrt(WA @ COV3 @ WA)
    z = sps.norm.ppf(0.95)
    expected = z * WA * (COV3 @ WA) / sigma
    got = np.array([att.component_var[c] for c in "ABC"])
    # Monte Carlo error of a 5% quantile on 60000 draws is about 0.5% of VaR; the 10% band
    # estimator of E[r_i | r_p = -VaR] adds a little more. Allow 5% of total VaR per asset.
    np.testing.assert_allclose(got, expected, atol=0.05 * z * sigma)
    assert got.sum() == pytest.approx(att.total_var, abs=1e-12)  # forced by rescaling


@checks("quantlite.explain.attribution.marginal_risk_contribution")
def test_marginal_risk_contribution_is_change_when_weight_rises_by_delta():
    """Definition in docstring: CVaR(w + delta e_i) - CVaR(w), delta = 0.01."""
    R = _gauss_returns(4000, seed=3)
    out = EA.marginal_risk_contribution(R, W3, alpha=0.05, delta=0.01)
    for i, nm in enumerate(R.columns):
        wp = WA.copy()
        wp[i] += 0.01
        expected = _cvar_pos(R.values, wp) - _cvar_pos(R.values, WA)
        assert out[nm] == pytest.approx(expected, abs=1e-9)


@checks("quantlite.explain.attribution.regime_conditional_attribution")
def test_regime_conditional_attribution_matches_groupby():
    """Per regime: component CVaR_i = -w_i E[r_i | portfolio return in that regime's tail]."""
    R = _gauss_returns(3600, seed=33)
    labels = np.repeat([0, 1, 2], 1200)
    R.iloc[1200:2400] *= 2.5  # a distinct volatile regime
    out = EA.regime_conditional_attribution(R, W3, labels, alpha=0.05)
    for g in [0, 1, 2]:
        sub = R.values[labels == g]
        p = sub @ WA
        tail = p <= np.percentile(p, 5)
        for i, nm in enumerate(R.columns):
            assert out[g][nm] == pytest.approx(-WA[i] * sub[tail, i].mean(), abs=1e-14)
        assert sum(out[g].values()) == pytest.approx(-p[tail].mean(), abs=1e-12)
    assert sum(out[1].values()) > 2 * sum(out[0].values())
    # Edge: a regime with under ten observations is silently reported as all zeros.
    lab2 = np.array([0] * 3595 + [1] * 5)
    out2 = EA.regime_conditional_attribution(R, W3, lab2)
    assert out2[1] == {"A": 0.0, "B": 0.0, "C": 0.0}


def _capture_design_matrix(monkeypatch):
    seen = []
    real = np.linalg.lstsq

    def spy(a, b, *args, **kwargs):
        seen.append(np.array(a))
        return real(a, b, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "lstsq", spy)
    return seen


def _orthogonal_factors(n, k, seed):
    rng = np.random.RandomState(seed)
    x = rng.normal(0, 0.01, (n, k))
    x = x - x.mean(axis=0)
    q, _ = np.linalg.qr(x)
    return q * 0.01 * np.sqrt(n)  # exactly orthogonal, zero mean, std 0.01


@checks("quantlite.explain.attribution.factor_attribution")
def test_explain_factor_attribution_orthogonal_factors():
    """Orthogonal factors: variance contribution_i = beta_i^2 var(f_i); idio = var(resid)."""
    n = 2000
    Fo = _orthogonal_factors(n, 2, 34)
    rng = np.random.RandomState(34)
    cols = list("ABC")
    R = pd.DataFrame(rng.normal(0, 0.01, (n, 3)), columns=cols)
    port = R.values @ WA
    fr = pd.DataFrame(Fo, columns=["f1", "f2"])
    contrib, idio = EA.factor_attribution(R, W3, fr)
    ref = _ols(port, Fo)
    assert contrib["f1"] == pytest.approx(ref["b"][1] ** 2 * Fo[:, 0].var(), rel=1e-9)
    assert contrib["f2"] == pytest.approx(ref["b"][2] ** 2 * Fo[:, 1].var(), rel=1e-9)
    assert idio == pytest.approx(ref["res"].var(), rel=1e-9)
    assert contrib["f1"] + contrib["f2"] + idio == pytest.approx(port.var(), rel=1e-9)


@checks("quantlite.explain.attribution.factor_attribution")
def test_explain_factor_attribution_correlated_factors_euler():
    """Variance of beta'f is split by Euler: contribution_i = beta_i * (Cov_f beta)_i."""
    rng = np.random.RandomState(35)
    n = 5000
    z = rng.normal(0, 0.01, (n, 2))
    f = np.column_stack([z[:, 0], 0.6 * z[:, 0] + 0.8 * z[:, 1]])
    port_noise = rng.normal(0, 0.003, n)
    R = pd.DataFrame({"A": 1.0 * f[:, 0] + 0.6 * f[:, 1] + port_noise,
                      "B": rng.normal(0, 0.01, n)})
    w = {"A": 1.0, "B": 0.0}
    contrib, idio = EA.factor_attribution(R, w, pd.DataFrame(f, columns=["f1", "f2"]))
    port = R["A"].values
    ref = _ols(port, f)
    beta = ref["b"][1:]
    cov_f = np.cov(f, rowvar=False, ddof=0)
    euler = beta * (cov_f @ beta)
    assert contrib["f1"] == pytest.approx(euler[0], rel=0.02)
    assert contrib["f2"] == pytest.approx(euler[1], rel=0.02)
    assert idio == pytest.approx(ref["res"].var(), rel=1e-9)


@checks("quantlite.explain.attribution.factor_attribution")
def test_explain_factor_attribution_default_factors_describe_the_whole_sample(monkeypatch):
    """The default Size, Value and Momentum factors sort the assets on full-sample volatility,
    full-sample mean return and the last 60 periods' mean return, as the docstring states: they
    describe the sample in hand and are not a signal known at the time. The Market factor is
    the equal-weight return and depends on its own period only."""
    rng = np.random.RandomState(36)
    n = 200
    base = rng.normal(0.0004, 0.01, (n, 6))
    changed = base.copy()
    changed[-60:] = rng.normal(-0.002, 0.03, (60, 6))
    seen = _capture_design_matrix(monkeypatch)
    cols = list("ABCDEF")
    w = {c: 1 / 6 for c in cols}
    EA.factor_attribution(pd.DataFrame(base, columns=cols), w)
    EA.factor_attribution(pd.DataFrame(changed, columns=cols), w)
    x1, x2 = seen[0], seen[1]
    assert x1.shape[1] == 5  # constant, Market, Size, Value, Momentum
    np.testing.assert_allclose(x1[:140, 1], x2[:140, 1], atol=1e-14)
    np.testing.assert_allclose(x1[:140, 1], base[:140].mean(axis=1), atol=1e-14)
    assert "full-sample" in EA.factor_attribution.__doc__
    # the sorted factors change for early periods when only the last 60 rows change
    assert any(not np.allclose(x1[:140, col], x2[:140, col]) for col in (2, 3, 4))


@checks("quantlite.explain.attribution.factor_attribution")
def test_explain_factor_attribution_default_factors_names_and_sum():
    """Default factors give Market, Size, Value, Momentum; parts sum to portfolio variance."""
    rng = np.random.RandomState(37)
    cols = list("ABCDEF")
    R = pd.DataFrame(rng.normal(0.0004, 0.01, (300, 6)), columns=cols)
    w = {c: 1 / 6 for c in cols}
    contrib, idio = EA.factor_attribution(R, w)
    assert list(contrib) == ["Market", "Size", "Value", "Momentum"]
    assert sum(contrib.values()) + idio == pytest.approx((R.values @ np.full(6, 1 / 6)).var(),
                                                         rel=1e-9)
    c2, _ = EA.factor_attribution(R.iloc[:, :3], {c: 1 / 3 for c in "ABC"})
    assert list(c2) == ["Market"]  # fewer than four assets: market only


# ---------------------------------------------------------------------------
# explain.whatif
# ---------------------------------------------------------------------------

def _whatif_data(seed=41, n=1000):
    rng = np.random.RandomState(seed)
    cov = np.array([[1.0, 0.3, 0.1], [0.3, 1.2, 0.2], [0.1, 0.2, 0.9]]) * 1e-4
    df = pd.DataFrame(rng.normal(0.0004, 1, (n, 3)) @ np.linalg.cholesky(cov).T
                      + 0.0003, columns=list("ABC"))
    df.iloc[0] = -0.10  # a first-day loss, so a starting-value-aware drawdown is 10% or more
    return df


def _ref_metrics(df, w, freq=252):
    p = df.values @ np.array([w.get(c, 0.0) for c in df.columns])
    thr = np.percentile(p, 5)
    cum = np.cumprod(1 + p)
    peak = np.maximum(np.maximum.accumulate(cum), 1.0)
    vol = p.std() * np.sqrt(freq)
    return {"ret": p.mean() * freq, "vol": vol, "sharpe": p.mean() * freq / vol,
            "var": -thr, "cvar": -p[p <= thr].mean(), "mdd": -(cum / peak - 1).min()}


def _assert_metrics(m, ref):
    assert m.annual_return == pytest.approx(ref["ret"], abs=1e-12)
    assert m.annual_vol == pytest.approx(ref["vol"], abs=1e-12)
    assert m.sharpe == pytest.approx(ref["sharpe"], abs=1e-10)
    assert m.var_95 == pytest.approx(ref["var"], abs=1e-12)
    assert m.cvar_95 == pytest.approx(ref["cvar"], abs=1e-12)
    assert m.max_drawdown == pytest.approx(ref["mdd"], abs=1e-12)


@checks("quantlite.explain.whatif.remove_asset",
        "quantlite.explain.whatif.ScenarioMetrics",
        "quantlite.explain.whatif.WhatIfResult")
def test_remove_asset_metrics_and_table():
    """Remove an asset, rescale the rest to sum to one, metrics against numpy."""
    df = _whatif_data()
    res = EW.remove_asset(df, W3, "C")
    _assert_metrics(res.base, _ref_metrics(df, W3))
    new_w = {"A": 0.5 / 0.8, "B": 0.3 / 0.8}
    _assert_metrics(res.scenarios[0], _ref_metrics(df[["A", "B"]], new_w))
    assert res.scenarios[0].name == "Remove C"
    assert res.scenarios[0].weights == pytest.approx(new_w)
    tab = res.comparison_table
    assert list(tab.index) == ["Base Case", "Remove C"]
    assert tab.loc["Remove C", "Annual Return"] == pytest.approx(res.scenarios[0].annual_return)
    assert res.base.max_drawdown >= 0.10 - 1e-12  # first-day loss counted from the start
    with pytest.raises(ValueError):
        EW.remove_asset(df, W3, "Z")


@checks("quantlite.explain.whatif.cap_weights")
def test_cap_weights_simple_redistribution():
    """Excess over the cap goes pro rata to uncapped assets; weights end at 0.40/0.36/0.24."""
    df = _whatif_data()
    res = EW.cap_weights(df, {"A": 0.5, "B": 0.3, "C": 0.2}, max_weight=0.4)
    w = res.scenarios[0].weights
    assert w["A"] == pytest.approx(0.4, abs=1e-9)
    assert w["B"] == pytest.approx(0.3 + 0.1 * 0.3 / 0.5, abs=1e-9)
    assert w["C"] == pytest.approx(0.2 + 0.1 * 0.2 / 0.5, abs=1e-9)
    _assert_metrics(res.scenarios[0], _ref_metrics(df, w))
    _assert_metrics(res.base, _ref_metrics(df, {"A": 0.5, "B": 0.3, "C": 0.2}))
    assert res.scenarios[0].name == "Capped at 40%"


@checks("quantlite.explain.whatif.cap_weights")
def test_cap_weights_keeps_fully_invested():
    """Capping and redistributing must keep total weight at 1 and respect the cap."""
    df = _whatif_data()
    res = EW.cap_weights(df, {"A": 0.6, "B": 0.3, "C": 0.1}, max_weight=0.4)
    w = res.scenarios[0].weights
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-6)
    assert max(w.values()) <= 0.4 + 1e-9


@checks("quantlite.explain.whatif.cap_weights")
def test_cap_weights_infeasible_cap_is_refused():
    """Edge: when n * cap < 1 the constraint cannot hold with full investment."""
    df = _whatif_data()
    with pytest.raises(ValueError):
        EW.cap_weights(df, {"A": 0.6, "B": 0.3, "C": 0.1}, max_weight=0.25)


@checks("quantlite.explain.whatif.compare_scenarios")
def test_compare_scenarios_table_and_metrics():
    """One row per scenario; each scenario's metrics against numpy on its own weights."""
    df = _whatif_data()
    scen = {"Tilt A": {"A": 0.7, "B": 0.2, "C": 0.1}, "Two Assets": {"A": 0.5, "B": 0.5}}
    res = EW.compare_scenarios(df, W3, scen)
    assert list(res.comparison_table.index) == ["Base Case", "Tilt A", "Two Assets"]
    _assert_metrics(res.base, _ref_metrics(df, W3))
    _assert_metrics(res.scenarios[0], _ref_metrics(df, scen["Tilt A"]))
    _assert_metrics(res.scenarios[1], _ref_metrics(df[["A", "B"]], scen["Two Assets"]))
    assert list(res.comparison_table.columns) == [
        "Annual Return", "Annual Vol", "Sharpe", "VaR (95%)", "CVaR (95%)", "Max Drawdown"]


@checks("quantlite.explain.whatif.compare_scenarios")
def test_compare_scenarios_same_weights_same_metrics():
    """Like with like: a scenario identical to the base must report identical metrics."""
    df = _whatif_data()
    w = {"A": 0.3, "B": 0.3, "C": 0.3}
    res = EW.compare_scenarios(df, w, {"same": dict(w)})
    assert res.scenarios[0].annual_return == pytest.approx(res.base.annual_return, abs=1e-12)
    assert res.scenarios[0].annual_vol == pytest.approx(res.base.annual_vol, abs=1e-12)


@checks("quantlite.explain.whatif.stress_correlations")
def test_stress_correlations_vol_matches_stressed_covariance():
    """Correlations times 2; the stressed draw's portfolio volatility matches the closed form."""
    rng = np.random.RandomState(42)
    n = 8000
    cov = np.array([[1.0, 0.3, 0.2], [0.3, 1.0, 0.25], [0.2, 0.25, 1.0]]) * 1e-4
    df = pd.DataFrame(rng.normal(size=(n, 3)) @ np.linalg.cholesky(cov).T, columns=list("ABC"))
    res = EW.stress_correlations(df, W3, stress_factor=2.0)
    corr = df.corr().values
    sc = corr * 2.0
    np.fill_diagonal(sc, 1.0)
    sd = df.std().values
    expected_vol = np.sqrt(WA @ (np.outer(sd, sd) * sc) @ WA) * np.sqrt(252)
    base_vol = _ref_metrics(df, W3)["vol"]
    # Relative standard error of a sample standard deviation is 1/sqrt(2n) = 0.8%; allow 4%.
    assert res.scenarios[0].annual_vol == pytest.approx(expected_vol, rel=0.04)
    assert res.scenarios[0].annual_vol > base_vol * 1.08
    _assert_metrics(res.base, _ref_metrics(df, W3))
    assert res.scenarios[0].name == "Stressed (x2.0)"


@checks("quantlite.explain.whatif.stress_correlations")
def test_stress_correlations_factor_one_is_identity():
    """With stress_factor=1 the scenario equals the base case."""
    df = _gauss_returns(4000, seed=3)
    res = EW.stress_correlations(df, W3, stress_factor=1.0)
    assert res.scenarios[0].annual_return == pytest.approx(res.base.annual_return, abs=1e-6)
    assert res.scenarios[0].max_drawdown == pytest.approx(res.base.max_drawdown, abs=1e-6)


@checks("quantlite.explain.whatif.stress_correlations")
def test_stress_correlations_multiplies_so_a_negative_correlation_moves_further_negative():
    """The stress multiplies every correlation by the factor (capped at 0.99 in size), as the
    docstring states. A pair correlated at -0.5 therefore becomes more negatively correlated
    and the 50/50 mix less volatile; to stress a hedge that fails, pass a factor below 1."""
    rng = np.random.RandomState(43)
    z = rng.normal(size=(6000, 2))
    x = 0.01 * z
    y = 0.01 * (-0.5 * z[:, 0] + np.sqrt(0.75) * z[:, 1])
    df = pd.DataFrame({"A": x[:, 0], "B": y})
    w = {"A": 0.5, "B": 0.5}
    res = EW.stress_correlations(df, w, stress_factor=2.0)
    assert res.scenarios[0].annual_vol < res.base.annual_vol
    weaker = EW.stress_correlations(df, w, stress_factor=0.0)
    assert weaker.scenarios[0].annual_vol > weaker.base.annual_vol


# ---------------------------------------------------------------------------
# explain.narratives
# ---------------------------------------------------------------------------

def _regime_data(seed=51):
    rng = np.random.RandomState(seed)
    labels = np.array([0] * 200 + [1] * 150 + [2] * 100 + [0] * 50)
    sd = np.where(labels == 0, 0.006, np.where(labels == 1, 0.012, 0.025))
    mu = np.where(labels == 0, 0.0006, np.where(labels == 1, 0.0, -0.001))
    return rng.normal(mu, sd), labels


def _runs(labels):
    out, cur, run = {}, labels[0], 1
    for x in labels[1:]:
        if x == cur:
            run += 1
        else:
            out.setdefault(int(cur), []).append(run)
            cur, run = x, 1
    out.setdefault(int(cur), []).append(run)
    return out


@checks("quantlite.explain.narratives.generate_narrative",
        "quantlite.explain.narratives.RegimeStats",
        "quantlite.explain.narratives.RegimeNarrative")
def test_generate_narrative_numbers_equal_computed_statistics():
    """Every figure quoted in the text equals the statistic computed from the inputs."""
    r, labels = _regime_data()
    nar = EN.generate_narrative(r, labels, "detailed", freq=252)
    runs = _runs(labels)
    pat = re.compile(r"Regime (\d+) \((.+?)\): mean daily return (-?[\d.]+)%, annualised "
                     r"volatility ([\d.]+)%, average duration (\d+) periods, "
                     r"Sharpe ratio (-?[\d.]+)\.")
    found = {int(m.group(1)): m for m in pat.finditer(nar.summary)}
    assert set(found) == {0, 1, 2}
    for s in nar.regime_stats:
        x = r[labels == s.label]
        mean, vol = x.mean(), x.std() * np.sqrt(252)
        m = found[s.label]
        assert float(m.group(3)) == pytest.approx(mean * 100, abs=5e-5)
        assert float(m.group(4)) == pytest.approx(vol * 100, abs=0.05)
        assert int(m.group(5)) == round(np.mean(runs[s.label]))
        assert float(m.group(6)) == pytest.approx(mean * 252 / vol, abs=0.005)
        assert s.count == (labels == s.label).sum()
        assert s.proportion == pytest.approx((labels == s.label).mean(), abs=1e-14)
        assert s.mean_return == pytest.approx(mean, abs=1e-14)
        assert s.volatility == pytest.approx(vol, abs=1e-12)
        assert s.mean_duration == pytest.approx(np.mean(runs[s.label]), abs=1e-14)
        assert f"({s.proportion:.0%} of observations)" in nar.summary
    assert nar.current_regime == 0 and nar.detail_level == "detailed"
    assert "The model identified 3 regimes" in nar.summary
    # Transition matrix and the transition line in the text.
    counts = np.zeros((3, 3))
    for a, b in zip(labels[:-1], labels[1:]):
        counts[a, b] += 1
    probs = counts / counts.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(nar.transition_matrix.values, probs, atol=1e-14)
    line = [ln for ln in nar.summary.splitlines() if ln.startswith("  From regime 1")][0]
    assert f"2: {probs[1, 2]:.1%}" in line


@checks("quantlite.explain.narratives.generate_narrative")
def test_generate_narrative_levels_dates_and_errors():
    """brief < standard < detailed; dates give 'date: from -> to' lines; length mismatch raises."""
    r, labels = _regime_data()
    dates = pd.date_range("2020-01-01", periods=len(labels), freq="B")
    brief = EN.generate_narrative(r, labels, "brief").summary
    std = EN.generate_narrative(r, labels, "standard").summary
    det = EN.generate_narrative(r, labels, "detailed", dates=dates).summary
    assert std.startswith(brief) and det.startswith(std)
    assert "Transition probabilities" not in std and "Transition probabilities" in det
    first_switch = int(np.nonzero(labels[1:] != labels[:-1])[0][0]) + 1
    assert f"  {dates[first_switch]:%Y-%m-%d}: " in det
    with pytest.raises(ValueError):
        EN.generate_narrative(r[:-1], labels)
    one = EN.generate_narrative(np.array([0.01, -0.02, 0.0]), np.array([1, 1, 1]), "brief")
    assert one.current_regime == 1 and len(one.regime_stats) == 1  # edge: a single regime


@checks("quantlite.explain.narratives.generate_narrative")
def test_generate_narrative_text_respects_frequency():
    """With monthly data (freq=12) the narrative must not call the mean return 'daily'."""
    r, labels = _regime_data()
    text = EN.generate_narrative(r, labels, "standard", freq=12).summary
    assert "daily" not in text


@checks("quantlite.explain.narratives.generate_narrative")
def test_generate_narrative_names_rank_the_regimes_against_each_other():
    """Names are relative, as the docstring states: with two regimes the one with the higher
    volatility is named for it and the other for its lower volatility, however close they are."""
    rng = np.random.RandomState(52)
    labels = np.array([0] * 300 + [1] * 300)
    r = rng.normal(0.0, 0.01, 600)
    nar = EN.generate_narrative(r, labels, "brief")
    by_vol = sorted(nar.regime_stats, key=lambda st: r[labels == st.label].std())
    assert by_vol[0].name in ("low-volatility", "calm")
    assert by_vol[1].name in ("high-volatility", "turbulent")
    assert "relative" in EN.generate_narrative.__doc__


@checks("quantlite.explain.narratives.transition_narrative")
def test_transition_narrative_text_matches_labels():
    """One sentence per switch; destination average duration = mean run length of that regime."""
    labels = np.array([0] * 4 + [1] * 2 + [0] * 6 + [1] * 4)
    text = EN.transition_narrative(labels)
    lines = text.splitlines()
    assert len(lines) == 3
    assert lines[0] == ("Regime shifted from Regime 0 to Regime 1 on period 4. "
                        "Historical Regime 1 periods lasted an average of 3 days.")
    assert "from Regime 1 to Regime 0 on period 6" in lines[1]
    assert "Historical Regime 0 periods lasted an average of 5 days." in lines[1]
    dates = pd.date_range("2021-03-01", periods=len(labels), freq="D")
    named = EN.transition_narrative(labels, dates, {0: "Calm", 1: "Storm"})
    assert f"from Calm to Storm on {dates[4]:%Y-%m-%d}." in named
    assert EN.transition_narrative(np.zeros(5, dtype=int)) == (
        "No regime transitions detected in the sample period.")
    assert EN.transition_narrative(np.array([], dtype=int)).startswith("No regime")


# ---------------------------------------------------------------------------
# explain.audit
# ---------------------------------------------------------------------------

def _audit_returns():
    rng = np.random.RandomState(61)
    return pd.DataFrame(rng.normal(0.0005, 0.01, (120, 2)), columns=["Equity", "Bonds"],
                        index=pd.date_range("2022-01-03", periods=120, freq="B"))


@checks("quantlite.explain.audit.AuditTrail.log", "quantlite.explain.audit.AuditEntry")
def test_audit_log_input_summary_matches_numpy():
    """Logged summary: asset count, observation count, per-asset mean and sample std."""
    df = _audit_returns()
    trail = EU.AuditTrail("Growth")
    e = trail.log("Risk Parity", {"Equity": 0.4, "Bonds": 0.6}, df,
                  constraints={"max_weight": 0.6}, metadata={"run": 1})
    assert isinstance(e, EU.AuditEntry) and trail.entries == [e]
    s = e.input_summary
    assert s["n_assets"] == 2 and s["n_observations"] == 120
    assert s["date_range"] == f"{df.index[0]} to {df.index[-1]}"
    for c in df.columns:
        assert s["mean_returns"][c] == pytest.approx(df[c].values.mean(), abs=1e-15)
        assert s["volatilities"][c] == pytest.approx(df[c].values.std(ddof=1), abs=1e-15)
    assert e.constraints == {"max_weight": 0.6} and e.metadata == {"run": 1}
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", e.timestamp)
    # Auto rationale on a parity method quotes the asset's volatility (per period).
    assert f"volatility {s['volatilities']['Equity']:.4%}" in e.rationale["Equity"]
    assert "capped at maximum weight constraint (60%)" in e.rationale["Bonds"]
    with pytest.raises(IndexError):  # edge: an empty frame is not handled
        trail.log("X", {"A": 1.0}, df.iloc[0:0])


@checks("quantlite.explain.audit.AuditTrail.log")
def test_audit_auto_rationale_quotes_the_actual_weight():
    """The percentage in the generated rationale must equal 100 x the logged weight."""
    trail = EU.AuditTrail()
    e = trail.log("Equal Weight", {"A": 0.3, "B": 0.3})
    pct = float(re.search(r"allocated ([\d.]+)%", e.rationale["A"]).group(1))
    assert pct == pytest.approx(30.0, abs=0.05)


@checks("quantlite.explain.audit.AuditTrail.to_json")
def test_audit_to_json_roundtrip():
    """JSON export parses and holds the logged weights, method and trail name."""
    trail = EU.AuditTrail("Fund")
    trail.log("HRP", {"A": 0.25, "B": 0.75}, _audit_returns().rename(
        columns={"Equity": "A", "Bonds": "B"}))
    data = json.loads(trail.to_json())
    assert data["name"] == "Fund" and len(data["entries"]) == 1
    assert data["entries"][0]["weights"] == {"A": 0.25, "B": 0.75}
    assert data["entries"][0]["method"] == "HRP"
    assert data["entries"][0]["input_summary"]["n_observations"] == 120
    assert json.loads(EU.AuditTrail("Empty").to_json()) == {"name": "Empty", "entries": []}


@checks("quantlite.explain.audit.AuditTrail.to_markdown")
def test_audit_to_markdown_weights_table():
    """Weights table is sorted from largest to smallest and shows four decimals."""
    trail = EU.AuditTrail("Fund")
    trail.log("HRP", {"A": 0.2, "B": 0.5, "C": 0.3}, regime_state={"regime": "bull"})
    md = trail.to_markdown()
    rows = re.findall(r"^\| (\w) \| ([\d.]+) \|$", md, flags=re.M)
    assert rows == [("B", "0.5000"), ("C", "0.3000"), ("A", "0.2000")]
    assert md.startswith("# Audit Trail: Fund") and "- regime: bull" in md
    assert EU.AuditTrail("Nothing").to_markdown().strip() == "# Audit Trail: Nothing"


@checks("quantlite.explain.audit.AuditTrail.to_html")
def test_audit_to_html_table_rows():
    """HTML has one row per asset in descending weight order with the rationale text."""
    trail = EU.AuditTrail("Fund")
    trail.log("HRP", {"A": 0.2, "B": 0.8}, rationale={"A": "small", "B": "large"})
    html = trail.to_html()
    rows = re.findall(r"<tr><td>(\w)</td><td>([\d.]+)</td><td>(\w+)</td></tr>", html)
    assert rows == [("B", "0.8000", "large"), ("A", "0.2000", "small")]
    assert html.startswith("<!DOCTYPE html>") and html.rstrip().endswith("</html>")


@checks("quantlite.explain.audit.AuditTrail.to_html")
def test_audit_to_html_escapes_markup():
    """Text from the user must be HTML-escaped in the export."""
    trail = EU.AuditTrail("Fund")
    trail.log("HRP", {"<script>alert(1)</script>": 1.0})
    assert "<script>" not in trail.to_html()


@checks("quantlite.explain.audit.compare_weights")
def test_compare_weights_text_numbers_equal_weights():
    """Each sentence quotes the old weight, new weight and signed difference at 4 decimals."""
    prev = {"A": 0.40, "B": 0.35, "C": 0.25}
    cur = {"A": 0.55, "B": 0.30, "D": 0.15}
    out = EU.compare_weights(prev, cur, regime_change="a volatility spike")
    assert set(out) == {"A", "B", "C", "D"}
    assert out["A"] == "increased from 0.4000 to 0.5500 (+0.1500) driven by a volatility spike."
    assert out["B"] == "decreased from 0.3500 to 0.3000 (-0.0500) driven by a volatility spike."
    assert out["C"] == "decreased from 0.2500 to 0.0000 (-0.2500) driven by a volatility spike."
    assert out["D"] == "increased from 0.0000 to 0.1500 (+0.1500) driven by a volatility spike."
    assert EU.compare_weights({"A": 0.5}, {"A": 0.5 + 1e-8})["A"] == "unchanged at 0.5000."
    assert EU.compare_weights({}, {}) == {}


# ---------------------------------------------------------------------------
# alerts
# ---------------------------------------------------------------------------

class _Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def time(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(AL, "time", c)
    return c


@checks("quantlite.alerts.AlertStatus", "quantlite.alerts.ThresholdDirection",
        "quantlite.alerts.Alert", "quantlite.alerts.AlertRule")
def test_alert_enums_and_dataclass_defaults():
    """Enum values and dataclass defaults as documented (cooldown 60 s, enabled, triggered)."""
    assert [s.value for s in AL.AlertStatus] == ["triggered", "acknowledged", "resolved"]
    assert [d.value for d in AL.ThresholdDirection] == ["above", "below", "cross"]
    a = AL.Alert(rule_name="r", metric="m", message="x")
    assert a.status is AL.AlertStatus.TRIGGERED and a.value is None and a.metadata == {}
    assert a.timestamp > 1.6e9
    rule = AL.AlertRule(name="r", metric="m", condition="threshold")
    assert rule.cooldown_s == 60.0 and rule.enabled is True
    assert rule.direction is AL.ThresholdDirection.ABOVE and rule.threshold is None


@checks("quantlite.alerts.AlertManager.add_threshold", "quantlite.alerts.AlertManager.check")
def test_threshold_above_and_below_fire_only_when_crossed(clock):
    """Above fires for value > threshold, below for value < threshold; equality does not."""
    mgr = AL.AlertManager()
    mgr.add_threshold("v", 5.0, "above", cooldown_s=0, name="hi")
    mgr.add_threshold("v", 2.0, "BELOW", cooldown_s=0, name="lo")
    fired = {}
    for v in [3.0, 5.0, 5.0001, 2.0, 1.9999, 4.0]:
        fired[v] = sorted(a.rule_name for a in mgr.check("v", v))
    assert fired == {3.0: [], 5.0: [], 5.0001: ["hi"], 2.0: [], 1.9999: ["lo"], 4.0: []}
    other = mgr.check("other", 100.0)  # a different metric never fires these rules
    assert other == []
    msg = mgr.history[0].message
    assert msg == "v is above threshold 5.0: 5.0001" and mgr.history[0].value == 5.0001
    assert mgr.history[0].metadata["threshold"] == 5.0
    with pytest.raises(ValueError):
        mgr.add_threshold("v", 1.0, "sideways")


@checks("quantlite.alerts.AlertManager.check")
def test_nothing_fires_on_nan_or_missing_value(clock):
    """A NaN or None value is not a crossing, in every direction."""
    mgr = AL.AlertManager()
    for d in ["above", "below", "cross"]:
        mgr.add_threshold("v", 5.0, d, cooldown_s=0, name=d)
    assert mgr.check("v", float("nan")) == []
    assert mgr.check("v", None) == []
    assert mgr.check("v", float("nan")) == [] and mgr.history == []


@checks("quantlite.alerts.AlertManager.check")
def test_cooldown_blocks_repeat_firing_until_it_expires(clock):
    """With a 60 s cooldown a second firing is blocked until 60 s after the first."""
    mgr = AL.AlertManager()
    mgr.add_threshold("v", 5.0, "above", cooldown_s=60, name="hi")
    assert len(mgr.check("v", 6.0)) == 1
    for dt in [1, 30, 59.9]:
        clock.t = 1000.0 + dt
        assert mgr.check("v", 7.0) == []
    clock.t = 1060.0
    assert len(mgr.check("v", 7.0)) == 1
    mgr2 = AL.AlertManager()
    mgr2.add_threshold("v", 5.0, "above", cooldown_s=0)
    assert len(mgr2.check("v", 6.0)) == 1 and len(mgr2.check("v", 6.0)) == 1


@checks("quantlite.alerts.AlertManager.add_threshold", "quantlite.alerts.AlertManager.check")
def test_cross_fires_on_each_crossing_not_on_first_value(clock):
    """Cross fires when the value moves from one side of the threshold to the other."""
    mgr = AL.AlertManager()
    mgr.add_threshold("v", 5.0, "cross", cooldown_s=0)
    out = [len(mgr.check("v", v)) for v in [4.0, 4.5, 6.0, 7.0, 4.0, 3.0, 6.0]]
    assert out == [0, 0, 1, 0, 1, 0, 1]


@checks("quantlite.alerts.AlertManager.check")
def test_cross_state_is_updated_during_cooldown(clock):
    """A value that does not cross the threshold relative to its predecessor must not fire."""
    mgr = AL.AlertManager()
    mgr.add_threshold("v", 5.0, "cross", cooldown_s=60)
    mgr.check("v", 4.0)
    clock.t = 1001.0
    assert len(mgr.check("v", 6.0)) == 1
    clock.t = 1010.0
    mgr.check("v", 4.0)  # crossing suppressed by cooldown
    clock.t = 1100.0
    assert mgr.check("v", 3.0) == []  # 4 -> 3 is not a crossing


@checks("quantlite.alerts.AlertManager.check")
def test_cross_survives_a_nan_gap(clock):
    """A missing observation carries no information; 4 then 6 still crosses 5."""
    mgr = AL.AlertManager()
    mgr.add_threshold("v", 5.0, "cross", cooldown_s=0)
    mgr.check("v", 4.0)
    mgr.check("v", float("nan"))
    assert len(mgr.check("v", 6.0)) == 1


@checks("quantlite.alerts.AlertManager.add_rule", "quantlite.alerts.AlertManager.check")
def test_regime_change_rule_fires_only_on_change(clock):
    """Fires when regime differs from previous regime; not when equal or when either is missing."""
    mgr = AL.AlertManager()
    mgr.add_rule("BTC", cooldown_s=0, name="r")
    assert mgr.check("BTC", regime=1, previous_regime=1) == []
    assert mgr.check("BTC", regime=2) == []
    assert mgr.check("BTC", previous_regime=2) == []
    assert mgr.check("ETH", regime=2, previous_regime=1) == []
    (a,) = mgr.check("BTC", regime=2, previous_regime=1, source="test")
    assert a.message == "Regime change on BTC: 1 -> 2" and a.value == 2.0
    assert a.metadata == {"previous_regime": 1, "new_regime": 2, "source": "test"}
    assert a.rule_name == "r" and a.status is AL.AlertStatus.TRIGGERED


@checks("quantlite.alerts.AlertManager.remove_rule", "quantlite.alerts.AlertManager.enable_rule",
        "quantlite.alerts.AlertManager.disable_rule", "quantlite.alerts.AlertManager.rules")
def test_rule_management(clock):
    """Disabled rules do not fire; remove deletes (KeyError if unknown); rules is a copy."""
    mgr = AL.AlertManager()
    mgr.add_threshold("v", 1.0, "above", cooldown_s=0, name="t")
    mgr.disable_rule("t")
    assert mgr.check("v", 5.0) == []
    mgr.enable_rule("t")
    assert len(mgr.check("v", 5.0)) == 1
    snapshot = mgr.rules
    snapshot.clear()
    assert "t" in mgr.rules  # mutating the returned dict does not change the manager
    mgr.remove_rule("t")
    assert mgr.rules == {} and mgr.check("v", 5.0) == []
    with pytest.raises(KeyError):
        mgr.remove_rule("t")
    with pytest.raises(KeyError):
        mgr.disable_rule("t")


@checks("quantlite.alerts.AlertManager.add_rule")
def test_auto_generated_rule_names_do_not_collide():
    """Adding a rule must never silently replace an existing one."""
    mgr = AL.AlertManager()
    first = mgr.add_rule("BTC", name=None)
    mgr.add_rule("BTC", name=None)
    mgr.remove_rule(first.name)
    mgr.add_rule("BTC", name=None)
    assert len(mgr.rules) == 2


@checks("quantlite.alerts.AlertManager.add_rule")
def test_unknown_condition_is_rejected():
    """Unknown option: expect ValueError, not a rule that silently never fires."""
    mgr = AL.AlertManager()
    with pytest.raises(ValueError):
        mgr.add_rule("BTC", condition="regime_chnage")


@checks("quantlite.alerts.AlertManager.on_alert", "quantlite.alerts.AlertManager.history",
        "quantlite.alerts.AlertManager.clear_history")
def test_callbacks_history_and_clear(clock, caplog):
    """Rule and global callbacks run; a failing callback is logged and does not block others."""
    mgr = AL.AlertManager(max_history=3)
    seen_rule, seen_global = [], []

    def boom(alert):
        raise RuntimeError("callback failed")

    mgr.add_threshold("v", 0.0, "above", callback=boom, cooldown_s=0, name="a")
    mgr.add_threshold("v", 0.0, "above", callback=seen_rule.append, cooldown_s=0, name="b")
    mgr.on_alert(boom)
    mgr.on_alert(seen_global.append)
    with caplog.at_level(logging.ERROR):
        fired = mgr.check("v", 1.0)
    assert [a.rule_name for a in fired] == ["a", "b"]
    assert [a.rule_name for a in seen_rule] == ["b"] and len(seen_global) == 2
    assert "Error in alert callback" in caplog.text
    for _ in range(3):
        mgr.check("v", 1.0)
    assert len(mgr.history) == 3  # bounded by max_history, most recent kept
    h = mgr.history
    h.clear()
    assert len(mgr.history) == 3  # history returns a copy
    mgr.clear_history()
    assert mgr.history == []


@checks("quantlite.alerts.AlertManager.history")
def test_max_history_zero_keeps_nothing(clock):
    """A maximum history of zero must keep no alerts."""
    mgr = AL.AlertManager(max_history=0)
    mgr.add_threshold("v", 0.0, "above", cooldown_s=0)
    mgr.check("v", 1.0)
    assert len(mgr.history) == 0


@checks("quantlite.alerts.AlertManager.check_many")
def test_check_many_matches_sequential_checks(clock):
    """check_many equals calling check for each update in order."""
    mgr = AL.AlertManager()
    mgr.add_threshold("a", 1.0, "above", cooldown_s=0, name="a1")
    mgr.add_rule("b", cooldown_s=0, name="b1")
    fired = mgr.check_many([
        {"metric": "a", "value": 2.0},
        {"metric": "a", "value": 0.5},
        {"metric": "b", "regime": 1, "previous_regime": 0},
        {"metric": "b", "regime": 1, "previous_regime": 1},
    ])
    assert [a.rule_name for a in fired] == ["a1", "b1"]
    assert mgr.check_many([]) == []


# ---------------------------------------------------------------------------
# benchmark.compare
# ---------------------------------------------------------------------------

LEVELS = (0.05, 0.01, 0.001)
GAUSS, HIST, EVT = ("Gaussian VaR (parametric)", "Historical VaR (scipy baseline)",
                    "QuantLite EVT VaR (GPD)")


@pytest.fixture(scope="module")
def multi_result():
    return BC.run_comparison(["multi_asset"], alpha=0.05, seed=42)[0]


def _evt(x, a):
    from quantlite.risk.metrics import value_at_risk
    return value_at_risk(x, a, "evt")


def _univariate_expected(sim, offset, seed, n_trials, levels):
    """Re-simulate every trial with the same seeds and count breaches with numpy.

    Returns per-trial breach counts and VaRs: counts[method][level] is a list over trials.
    """
    counts = {m: {a: [] for a in levels} for m in (GAUSS, HIST, EVT)}
    var = {m: {a: [] for a in levels} for m in (GAUSS, HIST, EVT)}
    train_sets = []
    for t in range(n_trials):
        s = sim(5040, BC._comparison_trial_seed(seed, offset, t))
        train, test = s[:2520], s[2520:]
        train_sets.append(train)
        for a in levels:
            est = {GAUSS: train.mean() + train.std(ddof=1) * sps.norm.ppf(a),
                   HIST: np.percentile(train, a * 100),
                   EVT: _evt(train, a)}
            for m, v in est.items():
                counts[m][a].append(int(np.sum(test < v)))
                var[m][a].append(v)
    return counts, var, train_sets


@checks("quantlite.benchmark.compare.ComparisonResult")
def test_comparison_result_defaults():
    """Dataclass holds a dataset name, empty dicts, no coverage rows and one trial by default."""
    r = BC.ComparisonResult(dataset="x")
    assert r.dataset == "x"
    assert r.methods == {} and r.var_violations == {} and r.sharpe_ratios == {}
    assert r.computation_times == {}
    assert r.coverage == [] and r.n_trials == 1


@checks("quantlite.benchmark.compare.run_comparison")
@pytest.mark.parametrize(
    "name, sim, offset",
    [("sp500", BC._simulate_sp500, 0), ("emerging_market", BC._simulate_emerging_market, 2)],
)
def test_run_comparison_coverage_rows_recomputed(name, sim, offset):
    """Every coverage row, and every number in methods, from a fresh simulation with numpy."""
    n_trials, seed, alpha = 4, 11, 0.02
    res = BC.run_comparison([name], alpha=alpha, seed=seed, n_trials=n_trials)[0]
    levels = list(LEVELS) + [alpha]  # alpha is added when it is not among the levels
    counts, var, trains = _univariate_expected(sim, offset, seed, n_trials, levels)
    assert res.dataset == name and res.n_trials == n_trials
    assert len(res.coverage) == 3 * len(levels)
    n_test = n_trials * 2520
    for row in res.coverage:
        c = sum(counts[row["method"]][row["alpha"]])
        assert row["breaches"] == c and row["n_test"] == n_test
        assert row["violation_rate"] == pytest.approx(c / n_test, abs=1e-15)
        assert row["breach_ratio"] == pytest.approx(c / n_test / row["alpha"], abs=1e-12)
        assert row["confidence"] == pytest.approx(1 - row["alpha"], abs=1e-15)
        assert set(row) == {"method", "alpha", "confidence", "breaches", "n_test",
                            "violation_rate", "breach_ratio"}
    assert [(r["method"], r["alpha"]) for r in res.coverage] == [
        (m, a) for m in (GAUSS, HIST, EVT) for a in levels]
    z = sps.norm.ppf(alpha)
    for m in (GAUSS, HIST, EVT):
        mm = res.methods[m]
        assert mm["var"] == pytest.approx(np.mean(var[m][alpha]), abs=1e-12)
        assert mm["violation_rate"] == pytest.approx(sum(counts[m][alpha]) / n_test, abs=1e-15)
        assert mm["expected_rate"] == alpha
        assert res.var_violations[m] == mm["violation_rate"]
        assert res.computation_times[m] > 0
    g_cvar = np.mean([t.mean() - t.std(ddof=1) * sps.norm.pdf(z) / alpha for t in trains])
    assert res.methods[GAUSS]["cvar"] == pytest.approx(g_cvar, abs=1e-12)
    h_cvar = np.mean([t[t <= np.percentile(t, alpha * 100)].mean() for t in trains])
    assert res.methods[HIST]["cvar"] == pytest.approx(h_cvar, abs=1e-12)
    assert res.methods[EVT]["cvar"] == pytest.approx(h_cvar, abs=1e-12)  # historical CVaR


@checks("quantlite.benchmark.compare.run_comparison")
def test_run_comparison_methods_share_one_sample_and_default_levels():
    """With the default alpha the levels are 95%, 99% and 99.9%; alpha is not added twice."""
    res = BC.run_comparison(["sp500"], seed=3, n_trials=2)[0]
    assert sorted({r["alpha"] for r in res.coverage}) == [0.001, 0.01, 0.05]
    assert set(res.methods) == {GAUSS, HIST, EVT}
    assert all(m["expected_rate"] == 0.05 for m in res.methods.values())


@checks("quantlite.benchmark.compare.run_comparison")
def test_run_comparison_far_tail_finding():
    """On Student-t(5) data the Gaussian model is breached far more than stated at 99.9%.

    The tolerance is the Monte Carlo standard error of the mean per-trial breach ratio,
    computed from the spread of the trials (sd / sqrt(n)), not a binomial error: the breaches
    inside one trial share one VaR estimate, so they are not independent. The claim is that
    the Gaussian ratio exceeds 3 and the EVT ratio is below 2 by at least three standard
    errors (the 200-trial figures are about 5.1 and 1.1).
    """
    n_trials, seed = 100, 5
    res = BC.run_comparison(["sp500"], seed=seed, n_trials=n_trials)[0]
    counts, _, _ = _univariate_expected(BC._simulate_sp500, 0, seed, n_trials, [0.001])
    for m in (GAUSS, EVT):
        row = next(r for r in res.coverage if r["method"] == m and r["alpha"] == 0.001)
        assert row["breaches"] == sum(counts[m][0.001])
    g = np.array(counts[GAUSS][0.001]) / (2520 * 0.001)
    e = np.array(counts[EVT][0.001]) / (2520 * 0.001)
    g_se, e_se = g.std(ddof=1) / np.sqrt(n_trials), e.std(ddof=1) / np.sqrt(n_trials)
    assert g.mean() - 3 * g_se > 3.0
    assert e.mean() + 3 * e_se < 2.0


@checks("quantlite.benchmark.compare.run_comparison")
def test_run_comparison_datasets_are_stationary_student_t():
    """sp500 is t(5) at 1% a day plus 0.0003; emerging_market is t(3) at 1.5% plus 0.0003."""
    sp = BC._simulate_sp500(n=300_000, seed=42)
    assert sp.std(ddof=1) == pytest.approx(0.01, rel=0.02)
    assert sp.mean() == pytest.approx(0.0003, abs=5 * 0.01 / np.sqrt(300_000))
    by_hand = np.random.RandomState(42).standard_t(5, 50) / np.sqrt(5 / 3) * 0.01 + 0.0003
    np.testing.assert_allclose(BC._simulate_sp500(n=50, seed=42), by_hand, atol=1e-15)
    em_by_hand = np.random.RandomState(44).standard_t(3, 50) / np.sqrt(3) * 0.015 + 0.0003
    np.testing.assert_allclose(BC._simulate_emerging_market(n=50, seed=44), em_by_hand,
                               atol=1e-15)
    # stationary: the volatility of the two halves of a long series agrees
    a, b = sp[:150_000], sp[150_000:]
    assert a.std() == pytest.approx(b.std(), rel=0.03)


@checks("quantlite.benchmark.compare.run_comparison")
def test_run_comparison_portfolio_weights_by_hand(multi_result):
    """Inverse volatility baseline; inverse CVaR is 1/|CVaR_i|; MVO long-only sums to 1."""
    df = BC._simulate_multi_asset(seed=43)
    train, test = df.iloc[:1260], df.iloc[1260:]
    res = multi_result
    assert res.coverage == [] and res.n_trials == 1
    hrp = np.array(res.methods["Inverse Volatility"]["weights"])
    iv = 1 / train.values.std(axis=0, ddof=1)
    np.testing.assert_allclose(hrp, iv / iv.sum(), atol=1e-8)
    tail = np.array(res.methods["QuantLite Inverse CVaR"]["weights"])
    cv = np.array([abs(_tail_cvar_by_hand(train.values[:, i])) for i in range(4)])
    np.testing.assert_allclose(tail, (1 / cv) / (1 / cv).sum(), atol=1e-8)
    mvo = np.array(res.methods["Gaussian MVO (PyPortfolioOpt-style)"]["weights"])
    assert mvo.sum() == pytest.approx(1.0, abs=1e-12) and (mvo >= 0).all()
    for name, m in res.methods.items():
        w = np.array(m["weights"])
        pr_test = test.values @ w
        assert m["violation_rate"] == pytest.approx(np.mean(pr_test < m["var"]), abs=1e-14)
        assert res.var_violations[name] == m["violation_rate"]
        assert res.sharpe_ratios[name] == m["sharpe"]
        assert res.computation_times[name] > 0


@checks("quantlite.benchmark.compare.run_comparison")
def test_run_comparison_portfolio_max_drawdown_by_hand(multi_result):
    """Maximum drawdown of the test-period portfolio, measured from a starting value of 1."""
    df = BC._simulate_multi_asset(seed=43)
    test = df.iloc[1260:]
    for name, m in multi_result.methods.items():
        p = test.values @ np.array(m["weights"])
        cum = np.cumprod(1 + p)
        peak = np.maximum(np.maximum.accumulate(cum), 1.0)
        assert m["max_drawdown"] == pytest.approx((cum / peak - 1).min(), abs=1e-12), name


@checks("quantlite.benchmark.compare.run_comparison")
def test_run_comparison_sharpe_is_mean_over_std_annualised(multi_result):
    """Sharpe (no risk-free rate): mean / sample std of period returns times sqrt(252)."""
    df = BC._simulate_multi_asset(seed=43)
    test = df.iloc[1260:]
    for name, m in multi_result.methods.items():
        p = test.values @ np.array(m["weights"])
        assert m["sharpe"] == pytest.approx(p.mean() / p.std(ddof=1) * np.sqrt(252), rel=1e-6)


@checks("quantlite.benchmark.compare.run_comparison")
def test_run_comparison_portfolio_var_uses_same_window(multi_result):
    """The Gaussian baseline VaR must use the same training window as the QuantLite one."""
    df = BC._simulate_multi_asset(seed=43)
    train = df.iloc[:1260]
    m = multi_result.methods["Inverse Volatility"]
    p = train.values @ np.array(m["weights"])
    assert m["var"] == pytest.approx(p.mean() + p.std(ddof=1) * sps.norm.ppf(0.05), abs=1e-12)


@checks("quantlite.benchmark.compare.run_comparison")
def test_run_comparison_risk_parity_equalises_risk_contributions(multi_result):
    """Equal risk contribution: w_i (Cov w)_i the same for every asset."""
    df = BC._simulate_multi_asset(seed=43)
    cov = np.cov(df.iloc[:1260].values, rowvar=False)
    w = np.array(multi_result.methods["Simple Risk Parity (Riskfolio-style)"]["weights"])
    rc = w * (cov @ w)
    np.testing.assert_allclose(rc / rc.sum(), 0.25, atol=0.01)
    assert (w >= 0).all()


@checks("quantlite.benchmark.compare.run_comparison")
def test_run_comparison_rejects_bad_input():
    """Unknown dataset, alpha outside (0, 1) and fewer than one trial are errors."""
    with pytest.raises(ValueError, match="sp_500"):
        BC.run_comparison(["sp_500"])
    with pytest.raises(ValueError, match="alpha"):
        BC.run_comparison(["sp500"], alpha=0.0, n_trials=1)
    with pytest.raises(ValueError, match="alpha"):
        BC.run_comparison(["sp500"], alphas=(0.05, 1.5), n_trials=1)
    with pytest.raises(ValueError, match="n_trials"):
        BC.run_comparison(["sp500"], n_trials=0)
    with pytest.raises(ValueError, match="seed"):
        BC.run_comparison(["sp500"], seed=-1, n_trials=1)


@checks("quantlite.benchmark.compare.run_comparison")
def test_run_comparison_default_runs_all_three_datasets():
    """Default datasets are sp500, multi_asset and emerging_market, in that order."""
    res = BC.run_comparison(n_trials=3)
    assert [r.dataset for r in res] == ["sp500", "multi_asset", "emerging_market"]
    assert [bool(r.coverage) for r in res] == [True, False, True]
    counts, _, _ = _univariate_expected(BC._simulate_emerging_market, 2, 42, 3, [0.05])
    row = next(r for r in res[2].coverage if r["method"] == HIST and r["alpha"] == 0.05)
    assert row["breaches"] == sum(counts[HIST][0.05])
    assert res[2].n_trials == 3


@checks("quantlite.benchmark.compare.run_comparison")
def test_run_comparison_is_reproducible():
    """The same seed gives the same coverage rows; a different seed does not."""
    a = BC.run_comparison(["sp500"], seed=9, n_trials=2)[0].coverage
    b = BC.run_comparison(["sp500"], seed=9, n_trials=2)[0].coverage
    c = BC.run_comparison(["sp500"], seed=10, n_trials=2)[0].coverage
    assert a == b and a != c


# ---------------------------------------------------------------------------
# benchmark.tail_events
# ---------------------------------------------------------------------------

# The specifications, typed out from measured closes: key, name, year, source, start, end,
# days, annualised vol, mean daily return, worst day, worst date, skewness, excess kurtosis,
# periods per year.
CRISIS_TABLE = [
    ("gfc_2008", "Global Financial Crisis", 2008, "S&P 500", "2007-10-09", "2009-03-09", 355,
     0.3801, -0.00207, -0.0903, "2008-10-15", 0.16, 4.01, 252),
    ("taper_2013", "Taper Tantrum", 2013, "iShares MSCI Emerging Markets ETF (EEM)",
     "2013-05-21", "2013-06-24", 23, 0.2469, -0.00725, -0.0448, "2013-06-20", -0.22, -0.01, 252),
    ("covid_2020", "COVID Crash", 2020, "S&P 500", "2020-02-19", "2020-03-23", 23, 0.7984,
     -0.01663, -0.1198, "2020-03-16", 0.22, -0.08, 252),
    ("crypto_2022", "Crypto Winter", 2022, "Bitcoin, Coinbase daily close (FRED CBBTCUSD)",
     "2021-11-08", "2022-11-21", 378, 0.6592, -0.00324, -0.1615, "2022-06-13", -0.31, 3.50, 365),
    ("svb_2023", "SVB Collapse", 2023, "SPDR S&P Regional Banking ETF (KRE)", "2023-03-08",
     "2023-05-04", 40, 0.5621, -0.01104, -0.1231, "2023-03-13", -0.83, 1.15, 252),
]
# Pre-crisis sample: key, days, annualised vol, mean daily return, skewness, excess kurtosis.
PRE_TABLE = [
    ("gfc_2008", 756, 0.1140, 0.00046, -0.26, 2.01),
    ("taper_2013", 756, 0.2491, 0.00030, -0.26, 3.17),
    ("covid_2020", 756, 0.1294, 0.00052, -0.61, 5.12),
    ("crypto_2022", 1095, 0.7762, 0.00299, -0.43, 8.71),
    ("svb_2023", 756, 0.4181, 0.00071, 0.07, 5.69),
]
SPEC = {s.key: s for s in BT.CRISES}


@checks("quantlite.benchmark.tail_events.CrisisSpec")
def test_crisis_catalogue_is_the_measured_table():
    """CRISES holds the five measured specifications, figure for figure."""
    assert [c.key for c in BT.CRISES] == [row[0] for row in CRISIS_TABLE]
    for row, spec in zip(CRISIS_TABLE, BT.CRISES):
        key, name, year, source, start, end, days, vol, mean, worst, wdate, skew, kurt, ppy = row
        assert (spec.key, spec.name, spec.year, spec.source) == (key, name, year, source)
        assert (spec.start, spec.end, spec.worst_date) == (start, end, wdate)
        assert (spec.duration_days, spec.periods_per_year) == (days, ppy)
        assert spec.annualised_vol == vol and spec.mean_daily_return == mean
        assert spec.worst_daily_loss == worst
        assert (spec.skewness, spec.kurtosis_excess) == (skew, kurt)
        assert spec.description
    for row in PRE_TABLE:
        spec = SPEC[row[0]]
        assert (spec.pre_crisis_days, spec.pre_crisis_vol, spec.pre_crisis_mean,
                spec.pre_crisis_skewness, spec.pre_crisis_kurtosis_excess) == row[1:]


@checks("quantlite.benchmark.tail_events.CrisisSpec")
def test_crisis_spec_keeps_its_nine_fields_and_defaults_the_new_ones():
    """People build their own specifications from the nine fields; the new ones default."""
    names = [f.name for f in dataclasses.fields(BT.CrisisSpec)]
    assert names[:9] == ["name", "key", "year", "duration_days", "annualised_vol",
                         "worst_daily_loss", "skewness", "kurtosis_excess", "description"]
    assert names[9:] == ["mean_daily_return", "periods_per_year", "source", "start", "end",
                         "worst_date", "pre_crisis_days", "pre_crisis_vol", "pre_crisis_mean",
                         "pre_crisis_skewness", "pre_crisis_kurtosis_excess"]
    mine = BT.CrisisSpec("Mine", "mine", 2024, 30, 0.4, -0.08, -0.2, 1.0, "x")
    assert (mine.mean_daily_return, mine.periods_per_year, mine.source, mine.start, mine.end,
            mine.worst_date) == (-0.001, 252, "", "", "", "")
    assert (mine.pre_crisis_days, mine.pre_crisis_vol, mine.pre_crisis_mean,
            mine.pre_crisis_skewness, mine.pre_crisis_kurtosis_excess) == (756, 0.16, 0.0003,
                                                                           -0.3, 3.0)
    x = BT._simulate_crisis(mine, seed=1)
    assert len(x) == 30 and x.min() == pytest.approx(-0.08, abs=1e-12)


@checks("quantlite.benchmark.tail_events.CrisisSpec")
@pytest.mark.parametrize("key", [row[0] for row in CRISIS_TABLE])
def test_simulated_crisis_has_the_exact_mean_volatility_and_worst_day(key):
    """Mean, sample standard deviation (ddof=1) and minimum are the specification's, to
    floating point, for several seeds; the minimum falls in the middle half of the window."""
    spec = SPEC[key]
    sd = spec.annualised_vol / np.sqrt(spec.periods_per_year)
    for seed in (0, 1, 7, 100, 2024):
        x = BT._simulate_crisis(spec, seed=seed)
        assert len(x) == spec.duration_days
        assert x.mean() == pytest.approx(spec.mean_daily_return, abs=1e-12)
        assert x.std(ddof=1) == pytest.approx(sd, rel=1e-10)
        assert x.min() == pytest.approx(spec.worst_daily_loss, abs=1e-12)
        n = spec.duration_days
        assert n // 4 <= int(np.argmin(x)) < 3 * n // 4
        assert np.sum(x == x.min()) == 1


@checks("quantlite.benchmark.tail_events.CrisisSpec")
@pytest.mark.parametrize("key", [row[0] for row in CRISIS_TABLE])
def test_simulated_crisis_skewness_and_kurtosis_lie_in_the_band_of_the_target(key):
    """Over 300 seeds the target skewness and excess kurtosis sit inside the 10th to 90th
    percentile band of the sample statistic (the band is recomputed here)."""
    spec = SPEC[key]
    paths = [BT._simulate_crisis(spec, seed=s) for s in range(300)]
    skews = np.array([sps.skew(p) for p in paths])
    kurts = np.array([sps.kurtosis(p) for p in paths])
    lo, hi = np.percentile(skews, [10, 90])
    assert lo <= spec.skewness <= hi, (key, lo, hi)
    lo, hi = np.percentile(kurts, [10, 90])
    assert lo <= spec.kurtosis_excess <= hi, (key, lo, hi)


@checks("quantlite.benchmark.tail_events.CrisisSpec")
def test_simulated_crisis_is_reproducible_and_seed_dependent():
    """Same seed, same path; another seed, another path."""
    spec = SPEC["covid_2020"]
    np.testing.assert_array_equal(BT._simulate_crisis(spec, 5), BT._simulate_crisis(spec, 5))
    assert not np.array_equal(BT._simulate_crisis(spec, 5), BT._simulate_crisis(spec, 6))


@checks("quantlite.benchmark.tail_events.CrisisSpec")
def test_simulated_crisis_rejects_a_worst_day_the_volatility_cannot_hold():
    """A worst day so deep that the other days would need negative variance is an error
    that names the specification and a milder worst day."""
    spec = dataclasses.replace(SPEC["gfc_2008"], annualised_vol=0.05, worst_daily_loss=-0.9)
    with pytest.raises(ValueError, match="gfc_2008.*standard deviations.*milder than"):
        BT._simulate_crisis(spec)


@checks("quantlite.benchmark.tail_events.CrisisSpec")
def test_simulated_crisis_rejects_a_worst_day_too_mild_for_its_tails():
    """With excess kurtosis 4 the shocks fall below -1.2 standard deviations in every draw."""
    spec = dataclasses.replace(SPEC["gfc_2008"], worst_daily_loss=-0.03)
    with pytest.raises(ValueError, match="gfc_2008.*too mild"):
        BT._simulate_crisis(spec)


@checks("quantlite.benchmark.tail_events.CrisisSpec")
def test_simulated_crisis_rejects_other_unusable_specifications():
    """A worst day above the mean, a window under four days and an unreachable pair."""
    with pytest.raises(ValueError, match="not below"):
        BT._simulate_crisis(dataclasses.replace(SPEC["svb_2023"], worst_daily_loss=0.01))
    with pytest.raises(ValueError, match="at least 4 days"):
        BT._simulate_crisis(dataclasses.replace(SPEC["svb_2023"], duration_days=3))
    with pytest.raises(ValueError, match="Fleishman"):
        BT._simulate_crisis(dataclasses.replace(SPEC["svb_2023"], skewness=3.0,
                                                kurtosis_excess=1.0))


def _power_moments(a, b, c, d):
    """Mean, variance, skewness and excess kurtosis of a + bZ + cZ^2 + dZ^3, Z standard
    normal, by Gauss-Hermite quadrature (exact for polynomials of this degree)."""
    z, w = np.polynomial.hermite_e.hermegauss(40)
    w = w / w.sum()
    y = a + b * z + c * z ** 2 + d * z ** 3
    m = np.sum(w * y)
    v = np.sum(w * (y - m) ** 2)
    sk = np.sum(w * (y - m) ** 3) / v ** 1.5
    ku = np.sum(w * (y - m) ** 4) / v ** 2 - 3
    return m, v, sk, ku


@checks("quantlite.benchmark.tail_events.CrisisSpec")
def test_fleishman_coefficients_reproduce_every_specified_moment_pair():
    """The power-method transform has zero mean, unit variance and the stated skewness and
    excess kurtosis, for all ten pairs in the tables (population moments by quadrature)."""
    pairs = [(s.skewness, s.kurtosis_excess) for s in BT.CRISES] + [
        (s.pre_crisis_skewness, s.pre_crisis_kurtosis_excess) for s in BT.CRISES]
    for skew, kurt in pairs:
        m, v, sk, ku = _power_moments(*BT._fleishman_coefficients(skew, kurt))
        assert (m, v) == (pytest.approx(0, abs=1e-9), pytest.approx(1, abs=1e-9))
        assert sk == pytest.approx(skew, abs=1e-7) and ku == pytest.approx(kurt, abs=1e-7)


@checks("quantlite.benchmark.tail_events.CrisisSpec")
@pytest.mark.parametrize("key", [row[0] for row in PRE_TABLE])
def test_pre_crisis_sample_has_the_population_moments_of_the_specification(key):
    """The sample is a plain draw (no placing, no rescaling): its population mean and
    volatility are the specification's, and a 400,000-day sample agrees within sampling error;
    the quadrature moments of the transform give the exact skewness and kurtosis."""
    spec = SPEC[key]
    sd = spec.pre_crisis_vol / np.sqrt(spec.periods_per_year)
    x = BT._generate_pre_crisis(spec, n=400_000, seed=3)
    assert len(x) == 400_000
    assert x.mean() == pytest.approx(spec.pre_crisis_mean, abs=5 * sd / np.sqrt(400_000))
    assert x.std(ddof=1) == pytest.approx(sd, rel=0.02)
    assert len(BT._generate_pre_crisis(spec)) == spec.pre_crisis_days
    # not rescaled to exact sample moments: two small samples differ in their sample mean
    a, b = BT._generate_pre_crisis(spec, n=500, seed=1), BT._generate_pre_crisis(spec, n=500,
                                                                                 seed=2)
    assert a.mean() != pytest.approx(spec.pre_crisis_mean, abs=1e-12)
    assert a.std(ddof=1) != pytest.approx(sd, rel=1e-6) and not np.array_equal(a, b)


@checks("quantlite.benchmark.tail_events.CrisisSpec")
@pytest.mark.parametrize("key", [row[0] for row in PRE_TABLE])
def test_pre_crisis_sample_has_the_pre_crisis_skewness_and_kurtosis(key):
    """The pre-crisis sample takes its shape from the pre-crisis columns, which differ from
    the crisis columns in every specification. On 2,000,000 draws the sample skewness and
    excess kurtosis (scipy) match the pre-crisis targets; the crisis targets are far outside
    the tolerance for at least one of the two."""
    spec = SPEC[key]
    x = BT._generate_pre_crisis(spec, n=2_000_000, seed=5)
    skew, kurt = float(sps.skew(x)), float(sps.kurtosis(x))
    # Standard errors of sample skewness and kurtosis grow with the tails; 0.05 and 8% of
    # (kurtosis + 3) are several of them at this sample size for excess kurtosis up to 9.
    tol_s, tol_k = 0.05, 0.08 * (spec.pre_crisis_kurtosis_excess + 3)
    assert skew == pytest.approx(spec.pre_crisis_skewness, abs=tol_s)
    assert kurt == pytest.approx(spec.pre_crisis_kurtosis_excess, abs=tol_k)
    assert (abs(skew - spec.skewness) > tol_s) or (abs(kurt - spec.kurtosis_excess) > tol_k)


@checks("quantlite.benchmark.tail_events.CrisisSpec")
def test_simulated_crisis_takes_its_shape_from_the_power_method():
    """Bands over short paths cannot tell skewed shocks from normal ones, so the shape is
    checked on one long path: 5,000 days asked for skewness -0.8 and excess kurtosis 1.2,
    with a worst day 6.5 standard deviations down. The sample skewness is near -0.8 (normal
    shocks would give about -0.01, the pull of the one placed day) and the kurtosis near 1.2."""
    sd = 0.02
    spec = BT.CrisisSpec("Long", "long", 2024, 5000, sd * np.sqrt(252), -0.001 - 6.5 * sd,
                         -0.8, 1.2, "A long window.", mean_daily_return=-0.001)
    path = BT._simulate_crisis(spec, seed=11)
    assert path.mean() == pytest.approx(-0.001, abs=1e-12)
    assert path.std(ddof=1) == pytest.approx(sd, rel=1e-10)
    assert path.min() == pytest.approx(-0.001 - 6.5 * sd, abs=1e-12)
    assert float(sps.skew(path)) == pytest.approx(-0.8, abs=0.15)
    assert float(sps.kurtosis(path)) == pytest.approx(1.2, abs=0.6)


@checks("quantlite.benchmark.tail_events.run_tail_event_analysis",
        "quantlite.benchmark.compare.run_comparison")
def test_a_repeated_level_is_counted_once():
    """Each level appears once in the coverage rows whatever is passed: a level given twice,
    or given both in `alphas` and as `alpha`, must not double the breaches or the VaR."""
    once = BT.run_tail_event_analysis(["svb_2023"], n_trials=5, alphas=(0.01,), alpha=0.01)[0]
    twice = BT.run_tail_event_analysis(["svb_2023"], n_trials=5, alphas=(0.01, 0.01),
                                       alpha=0.01)[0]
    assert len(once.coverage) == len(twice.coverage) == 3
    assert once.coverage == twice.coverage
    assert all(row["breaches"] <= row["n_days"] == 5 * 40 for row in twice.coverage)
    a = BC.run_comparison(["sp500"], n_trials=2, alphas=(0.01,), alpha=0.01)[0]
    b = BC.run_comparison(["sp500"], n_trials=2, alphas=(0.01, 0.01, 0.01), alpha=0.01)[0]
    assert a.coverage == b.coverage and len(b.coverage) == 3
    for name in a.methods:
        for field in ("var", "cvar", "violation_rate"):
            assert a.methods[name][field] == b.methods[name][field]
        assert -0.06 < b.methods[name]["var"] < -0.01   # a 99% VaR at 1% daily volatility


@checks("quantlite.benchmark.tail_events.run_tail_event_analysis",
        "quantlite.benchmark.tail_events.CrisisSpec")
def test_a_specification_of_your_own_runs_and_bad_ones_name_the_field():
    """`crises` takes CrisisSpec objects as well as keys. The result for an own specification
    is recomputed here for one trial from the simulated paths with numpy; the library crises'
    results do not change when one is added; a specification that cannot be simulated raises
    ValueError naming the field at fault."""
    mine = BT.CrisisSpec("Mine", "mine", 2024, 30, 0.40, -0.08, -0.2, 1.0, "My window.",
                         mean_daily_return=-0.004, pre_crisis_vol=0.18)
    alone = BT.run_tail_event_analysis([mine], n_trials=4, alpha=0.01)[0]
    assert alone.crisis_key == "mine" and alone.actual_worst_loss == pytest.approx(-0.08)
    assert len(alone.crisis_returns) == 30 and len(alone.pre_crisis_returns) == 756
    assert alone.crisis_returns.std(ddof=1) == pytest.approx(0.40 / np.sqrt(252), rel=1e-10)
    one = BT.run_tail_event_analysis([mine], n_trials=1, alpha=0.01)[0]
    pre, path = one.pre_crisis_returns, one.crisis_returns
    gaussian = pre.mean() + pre.std(ddof=1) * sps.norm.ppf(0.01)
    assert one.gaussian_var == pytest.approx(gaussian, rel=1e-12)
    assert one.gaussian_violation_rate == pytest.approx(float(np.mean(path < gaussian)))
    mixed = BT.run_tail_event_analysis([mine, "svb_2023"], n_trials=4, alpha=0.01)
    assert [r.crisis_key for r in mixed] == ["svb_2023", "mine"]
    assert mixed[1].coverage == alone.coverage
    assert mixed[0].coverage == BT.run_tail_event_analysis(["svb_2023"], n_trials=4,
                                                           alpha=0.01)[0].coverage
    with pytest.raises(KeyError, match="pass a CrisisSpec"):
        BT.run_tail_event_analysis(["mine"], n_trials=1)
    for change, field in [({"periods_per_year": 0}, "periods_per_year"),
                          ({"periods_per_year": -1}, "periods_per_year"),
                          ({"annualised_vol": float("nan")}, "annualised_vol"),
                          ({"annualised_vol": 0.0}, "annualised_vol"),
                          ({"pre_crisis_vol": -0.1}, "pre_crisis_vol"),
                          ({"pre_crisis_vol": 0.0}, "pre_crisis_vol"),
                          ({"duration_days": 20.0}, "duration_days"),
                          ({"worst_daily_loss": float("inf")}, "worst_daily_loss"),
                          ({"skewness": float("nan")}, "skewness")]:
        with pytest.raises(ValueError, match=field):
            BT.run_tail_event_analysis([dataclasses.replace(mine, **change)], n_trials=1)
    with pytest.raises(ValueError, match="periods_per_year"):
        BT._generate_pre_crisis(dataclasses.replace(mine, periods_per_year=0))


@checks("quantlite.benchmark.tail_events.CrisisSpec")
def test_fleishman_region_is_as_the_message_says():
    """The power method reaches an excess kurtosis down to about 1.58 * skew**2 - 1.13
    (Fleishman 1978): symmetric shocks with excess kurtosis -1.1 solve, -1.3 do not, and the
    error message gives that bound."""
    assert len(BT._fleishman_coefficients(0.0, -1.1)) == 4
    assert len(BT._fleishman_coefficients(1.0, 0.6)) == 4      # bound at skew 1 is 0.45
    with pytest.raises(ValueError, match=r"1\.58 \* skewness\*\*2 - 1\.13"):
        BT._fleishman_coefficients(0.0, -1.3)
    with pytest.raises(ValueError, match="outside the region"):
        BT._fleishman_coefficients(1.0, 0.2)


@checks("quantlite.benchmark.tail_events.CrisisSpec")
def test_pre_crisis_streams_differ_by_key_and_reject_tiny_samples():
    """The seed is mixed with the key, so two crises with the same seed have their own
    streams; the same key and seed repeat exactly."""
    a = BT._generate_pre_crisis(SPEC["gfc_2008"], n=50, seed=9)
    b = BT._generate_pre_crisis(SPEC["covid_2020"], n=50, seed=9)
    assert not np.array_equal((a - SPEC["gfc_2008"].pre_crisis_mean) / a.std(),
                              (b - SPEC["covid_2020"].pre_crisis_mean) / b.std())
    np.testing.assert_array_equal(a, BT._generate_pre_crisis(SPEC["gfc_2008"], n=50, seed=9))
    with pytest.raises(ValueError, match="at least 2"):
        BT._generate_pre_crisis(SPEC["gfc_2008"], n=1)


@checks("quantlite.benchmark.tail_events.run_tail_event_analysis")
def test_trial_seeds_are_stable_distinct_and_in_range():
    """Seeds depend on (seed, crisis position, trial) only; they are below 2**32 - 1000."""
    s = BT._trial_seeds(42, 3, 7)
    assert s == BT._trial_seeds(42, 3, 7)
    others = {BT._trial_seeds(42, 3, 8), BT._trial_seeds(42, 4, 7), BT._trial_seeds(43, 3, 7)}
    assert s not in others and len(others) == 3
    assert all(0 <= v < 2**32 - 1000 for pair in [s, *others] for v in pair)
    assert s[0] != s[1]
    with pytest.raises(ValueError, match="seed"):
        BT._trial_seeds(-1, 0, 0)


def _tail_expected(key, seed, n_trials, levels):
    """Re-simulate every trial and count breaches by hand; the models are numpy or the library's
    own VaR. Returns per-level lists of the three models' VaRs and breach counts."""
    position = [c.key for c in BT.CRISES].index(key)
    spec = SPEC[key]
    out = {m: {a: {"var": [], "breaches": 0} for a in levels}
           for m in ("Gaussian", "Historical", "EVT")}
    first = None
    days = 0
    for t in range(n_trials):
        pre_seed, crisis_seed = BT._trial_seeds(seed, position, t)
        pre = BT._generate_pre_crisis(spec, seed=pre_seed)
        crisis = BT._simulate_crisis(spec, seed=crisis_seed)
        first = first or (pre, crisis)
        days += len(crisis)
        for a in levels:
            est = {"Gaussian": pre.mean() + pre.std(ddof=1) * sps.norm.ppf(a),
                   "Historical": np.percentile(pre, a * 100), "EVT": _evt(pre, a)}
            for m, v in est.items():
                out[m][a]["var"].append(v)
                out[m][a]["breaches"] += int(np.sum(crisis < v))
    return out, first, days


@checks("quantlite.benchmark.tail_events.run_tail_event_analysis",
        "quantlite.benchmark.tail_events.CrisisResult")
@pytest.mark.parametrize("key", ["gfc_2008", "taper_2013", "svb_2023"])
def test_tail_event_analysis_numbers_recomputed(key):
    """Coverage rows, medians, pooled rates and pass flags from a fresh simulation by hand."""
    seed, n_trials, alpha, tol = 7, 6, 0.01, 3.0
    res = BT.run_tail_event_analysis([key], alpha=alpha, seed=seed, tolerance=tol,
                                     n_trials=n_trials)
    assert len(res) == 1
    r, spec = res[0], SPEC[key]
    levels = [0.05, 0.01, 0.001]
    exp, (pre0, crisis0), days = _tail_expected(key, seed, n_trials, levels)
    assert (r.crisis_key, r.crisis_name, r.year) == (key, spec.name, spec.year)
    assert (r.alpha, r.n_trials) == (alpha, n_trials)
    assert len(r.coverage) == 9
    for row in r.coverage:
        m, a = row["method"], row["alpha"]
        cell = exp[m][a]
        assert row["breaches"] == cell["breaches"] and row["n_days"] == days
        assert row["var"] == pytest.approx(np.median(cell["var"]), abs=1e-12)
        assert row["violation_rate"] == pytest.approx(cell["breaches"] / days, abs=1e-15)
        assert row["confidence"] == pytest.approx(1 - a, abs=1e-15)
        assert row["breach_ratio"] == pytest.approx(cell["breaches"] / days / a, abs=1e-12)
        assert row["worst_over_var"] == pytest.approx(
            spec.worst_daily_loss / np.median(cell["var"]), abs=1e-12)
        assert set(row) == {"method", "alpha", "confidence", "var", "breaches", "n_days",
                            "violation_rate", "breach_ratio", "worst_over_var"}
    assert [(c["method"], c["alpha"]) for c in r.coverage] == [
        (m, a) for m in ("Gaussian", "Historical", "EVT") for a in levels]
    g, h, e = (exp[m][alpha] for m in ("Gaussian", "Historical", "EVT"))
    assert r.gaussian_var == pytest.approx(np.median(g["var"]), abs=1e-12)
    assert r.historical_var == pytest.approx(np.median(h["var"]), abs=1e-12)
    assert r.evt_var == pytest.approx(np.median(e["var"]), abs=1e-12)
    assert r.gaussian_violation_rate == pytest.approx(g["breaches"] / days, abs=1e-15)
    assert r.historical_violation_rate == pytest.approx(h["breaches"] / days, abs=1e-15)
    assert r.evt_violation_rate == pytest.approx(e["breaches"] / days, abs=1e-15)
    assert r.gaussian_pass == (r.gaussian_violation_rate <= alpha * tol)
    assert r.evt_pass == (r.evt_violation_rate <= alpha * tol)
    assert r.actual_worst_loss == pytest.approx(spec.worst_daily_loss, abs=1e-12)
    np.testing.assert_array_equal(r.crisis_returns, crisis0)
    np.testing.assert_array_equal(r.pre_crisis_returns, pre0)


@checks("quantlite.benchmark.tail_events.run_tail_event_analysis")
def test_tail_event_analysis_defaults_alpha_to_one_in_a_thousand_and_adds_it():
    """The default alpha is 0.001 (a 99.9% VaR); an alpha outside alphas gets its own rows."""
    r = BT.run_tail_event_analysis(["svb_2023"], n_trials=3)[0]
    assert r.alpha == 0.001 and len(r.coverage) == 9
    row = next(c for c in r.coverage if c["method"] == "EVT" and c["alpha"] == 0.001)
    assert r.evt_var == row["var"] and r.evt_violation_rate == row["violation_rate"]
    r2 = BT.run_tail_event_analysis(["svb_2023"], alpha=0.02, n_trials=3)[0]
    assert sorted({c["alpha"] for c in r2.coverage}) == [0.001, 0.01, 0.02, 0.05]
    assert len(r2.coverage) == 12
    r3 = BT.run_tail_event_analysis(["svb_2023"], alphas=(0.1,), alpha=0.1, n_trials=3)[0]
    assert {c["alpha"] for c in r3.coverage} == {0.1}


@checks("quantlite.benchmark.tail_events.run_tail_event_analysis")
def test_tail_event_analysis_every_crisis_in_order_and_alone():
    """All five crises in CRISES order; a crisis gives the same numbers alone or with others."""
    allr = BT.run_tail_event_analysis(n_trials=2, seed=3)
    assert [c.crisis_key for c in allr] == [s.key for s in BT.CRISES]
    assert all(isinstance(c, BT.CrisisResult) for c in allr)
    alone = BT.run_tail_event_analysis(["covid_2020"], n_trials=2, seed=3)
    assert [c.crisis_key for c in alone] == ["covid_2020"]
    assert alone[0].coverage == allr[2].coverage
    both = BT.run_tail_event_analysis(["svb_2023", "gfc_2008"], n_trials=2, seed=3)
    assert [c.crisis_key for c in both] == ["gfc_2008", "svb_2023"]


@checks("quantlite.benchmark.tail_events.run_tail_event_analysis")
def test_tail_event_analysis_rejects_bad_input():
    """An unknown key raises KeyError listing the valid keys (it used to be dropped)."""
    with pytest.raises(KeyError, match="gfc_2008"):
        BT.run_tail_event_analysis(["gfc_2009"], n_trials=1)
    with pytest.raises(KeyError, match="gfc_2009"):
        BT.run_tail_event_analysis(["gfc_2008", "gfc_2009"], n_trials=1)
    with pytest.raises(ValueError, match="alpha"):
        BT.run_tail_event_analysis(["gfc_2008"], alpha=0.0, n_trials=1)
    with pytest.raises(ValueError, match="alpha"):
        BT.run_tail_event_analysis(["gfc_2008"], alphas=(2.0,), n_trials=1)
    with pytest.raises(ValueError, match="n_trials"):
        BT.run_tail_event_analysis(["gfc_2008"], n_trials=0)
    with pytest.raises(ValueError, match="alpha=0.3"):  # EVT cannot reach into the body
        BT.run_tail_event_analysis(["gfc_2008"], alpha=0.3, n_trials=1)


@checks("quantlite.benchmark.tail_events.run_tail_event_analysis")
def test_tail_event_far_tail_ordering_in_the_two_regime_changes():
    """In the 2008 and 2020 changes of regime every model estimated on the calm years is
    breached far more than stated at 99.9%, and the Gaussian model most of all."""
    res = {r.crisis_key: r for r in BT.run_tail_event_analysis(
        ["gfc_2008", "covid_2020"], n_trials=60, seed=1)}
    for key, r in res.items():
        by = {c["method"]: c["breach_ratio"] for c in r.coverage if c["alpha"] == 0.001}
        assert min(by.values()) > 20, key
        assert by["Gaussian"] > max(by["Historical"], by["EVT"]), key


@checks("quantlite.benchmark.tail_events.run_tail_event_analysis")
def test_tail_event_analysis_is_reproducible_across_processes():
    """A fixed seed must give the same numbers in every process."""
    src = os.path.dirname(os.path.dirname(quantlite.__file__))
    code = ("import json;from quantlite.benchmark import tail_events as T;"
            "print(json.dumps([[c.gaussian_var, c.evt_var, c.coverage] for c in "
            "T.run_tail_event_analysis(seed=42, n_trials=2)]))")
    outs = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=src)
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                              text=True, check=True)
        outs.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    assert outs[0] == outs[1]
    here = BT.run_tail_event_analysis(seed=42, n_trials=2)
    assert outs[0] == json.loads(json.dumps([[c.gaussian_var, c.evt_var, c.coverage]
                                             for c in here]))


@checks("quantlite.benchmark.tail_events.run_tail_event_analysis")
def test_gaussian_var_uses_the_whole_sample_unless_told_otherwise():
    """lookback=None is the whole sample; lookback=250 is the old behaviour; below 2 is an
    error."""
    x = np.random.RandomState(0).normal(0, 0.01, 600)
    z = sps.norm.ppf(0.01)
    assert BT._gaussian_var(x, 0.01) == pytest.approx(x.mean() + x.std(ddof=1) * z, abs=1e-14)
    recent = x[-250:]
    assert BT._gaussian_var(x, 0.01, lookback=250) == pytest.approx(
        recent.mean() + recent.std(ddof=1) * z, abs=1e-14)
    with pytest.raises(ValueError, match="lookback"):
        BT._gaussian_var(x, 0.01, lookback=1)
    assert BC._gaussian_var(x, 0.01) == pytest.approx(BT._gaussian_var(x, 0.01), abs=1e-15)
    assert BC._gaussian_cvar(x, 0.01, lookback=250) != BC._gaussian_cvar(x, 0.01)


@checks("quantlite.benchmark.tail_events.CrisisResult")
def test_crisis_result_old_construction_still_works():
    """The eleven original fields build a result; the new ones default."""
    r = BT.CrisisResult("n", "k", 2020, -0.1, -0.02, -0.03, 0.2, 0.1, False, True,
                        np.zeros(2), np.zeros(2))
    assert r.alpha == 0.05 and r.n_trials == 1 and r.coverage == []
    assert np.isnan(r.historical_var) and np.isnan(r.historical_violation_rate)


# ---------------------------------------------------------------------------
# benchmark.speed
# ---------------------------------------------------------------------------

@checks("quantlite.benchmark.speed.SpeedResult", "quantlite.benchmark.speed.run_speed_benchmarks")
def test_speed_results_use_baseline_over_quantlite(monkeypatch):
    """speedup = baseline_time / quantlite_time; EVT row only for n >= 500; fields recorded."""
    times = iter([2.0, 6.0, 1.0, 4.0, 5.0, 10.0, 3.0, 3.0, 2.0, 2.0])

    def fake(fn, *args, repeats=3):
        return next(times)

    monkeypatch.setattr(BS, "_time_operation", fake)
    res = BS.run_speed_benchmarks(sizes=[1000, 100], operations=["var", "cvar", "evt_fitting"])
    assert [(r.data_size, r.speedup) for r in res] == [
        (1000, 3.0), (1000, 4.0), (1000, 2.0), (100, 1.0), (100, 1.0)]
    by = {(r.operation, r.data_size): r for r in res}
    assert by[("VaR (Cornish-Fisher, QuantLite vs numpy)", 1000)].quantlite_time == 2.0
    assert by[("VaR (Cornish-Fisher, QuantLite vs numpy)", 1000)].baseline_time == 6.0
    assert by[("VaR (Cornish-Fisher, QuantLite vs numpy)", 1000)].speedup == pytest.approx(3.0)
    assert by[("CVaR (historical, QuantLite vs numpy)", 1000)].speedup == pytest.approx(4.0)
    assert by[("EVT fitting (GPD, QuantLite vs scipy)", 1000)].speedup == pytest.approx(2.0)
    assert not any(r.operation.startswith("EVT") and r.data_size == 100 for r in res)


@checks("quantlite.benchmark.speed.run_speed_benchmarks")
def test_speed_real_run_shape_and_positivity():
    """A real run returns positive timings, one row per operation and size, in order."""
    res = BS.run_speed_benchmarks(sizes=[200, 600], repeats=1)
    assert [(r.operation.split(" ")[0], r.data_size) for r in res] == [
        ("VaR", 200), ("CVaR", 200), ("Full", 200),
        ("VaR", 600), ("CVaR", 600), ("EVT", 600), ("Full", 600)]
    assert all(r.quantlite_time > 0 and r.baseline_time > 0 for r in res)
    assert all(r.speedup == pytest.approx(r.baseline_time / max(r.quantlite_time, 1e-10))
               for r in res)


@checks("quantlite.benchmark.speed.run_speed_benchmarks")
def test_speed_unknown_operation_is_rejected():
    """Unknown option: expect ValueError."""
    with pytest.raises(ValueError):
        BS.run_speed_benchmarks(sizes=[100], operations=["vaar"], repeats=1)


@checks("quantlite.benchmark.speed.run_speed_benchmarks")
def test_speed_pipeline_does_equal_work_on_both_sides(monkeypatch):
    """Both pipelines must run the same set of steps."""
    calls = {"gpd": 0, "naive": 0}
    real_gpd, real_naive = BS.fit_gpd, BS._naive_evt

    def gpd(*a, **k):
        calls["gpd"] += 1
        return real_gpd(*a, **k)

    def naive(*a, **k):
        calls["naive"] += 1
        return real_naive(*a, **k)

    monkeypatch.setattr(BS, "fit_gpd", gpd)
    monkeypatch.setattr(BS, "_naive_evt", naive)
    BS.run_speed_benchmarks(sizes=[100], operations=["full_pipeline"], repeats=1)
    assert calls["gpd"] == calls["naive"]


@checks("quantlite.benchmark.speed.run_speed_benchmarks")
def test_speed_var_sides_compute_the_same_quantity():
    """Both sides of a timing comparison must return the same quantity on the same data."""
    from quantlite.risk.metrics import value_at_risk
    data = BS._generate_data(10000, seed=42)
    ql = value_at_risk(data, 0.05, "cornish-fisher")
    base = BS._naive_var(data, 0.05)
    assert ql == pytest.approx(base, rel=0.01)


@checks("quantlite.benchmark.speed.run_speed_benchmarks")
def test_speed_cvar_and_evt_sides_agree():
    """CVaR sides give identical numbers; the GPD fits give the same shape and scale."""
    from quantlite.risk.evt import fit_gpd
    from quantlite.risk.metrics import cvar
    data = BS._generate_data(10000, seed=42)
    thr = np.percentile(data, 5)
    assert cvar(data, 0.05) == pytest.approx(data[data <= thr].mean(), abs=1e-14)
    assert BS._naive_cvar(data, 0.05) == pytest.approx(data[data <= thr].mean(), abs=1e-14)
    shape, scale = BS._naive_evt(data)
    ql = fit_gpd(data)
    assert shape == pytest.approx(ql.shape, abs=1e-6) and scale == pytest.approx(ql.scale,
                                                                                 abs=1e-9)


# ---------------------------------------------------------------------------
# benchmark.runner
# ---------------------------------------------------------------------------

def _fake_comparison(*ratios, alpha=0.05):
    """A comparison result with coverage rows of the given breach ratios, one per method."""
    r = BC.ComparisonResult(dataset="fake", n_trials=1)
    for i, ratio in enumerate(ratios):
        r.coverage.append({"method": f"m{i}", "alpha": alpha, "confidence": 1 - alpha,
                           "breaches": 10, "n_test": 100, "violation_rate": ratio * alpha,
                           "breach_ratio": ratio})
    return [r]


@checks("quantlite.benchmark.runner.run_benchmarks")
def test_run_benchmarks_summary_rows(monkeypatch):
    """VaR rows come from the coverage rows (ratio, baseline 1, alpha, score in ratio terms);
    crisis rows are one per crisis at the result's alpha; speed rows as defined."""
    monkeypatch.setattr(BR, "run_comparison", lambda **k: _fake_comparison(1.2, 3.0, 0.5, 1.0))
    rep = BR.run_benchmarks(include=["comparison", "tail_events", "speed"], sizes=[100, 10000],
                            seed=42, n_trials=3)
    var_rows = [r for r in rep.summary if r["category"] == "VaR Accuracy"]
    assert [(r["dataset"], r["method"], r["metric"], r["alpha"], r["baseline"])
            for r in var_rows] == [("fake", f"m{i}", "breach_ratio", 0.05, 1.0)
                                   for i in range(4)]
    assert [r["value"] for r in var_rows] == [1.2, 3.0, 0.5, 1.0]
    assert [r["improvement_pct"] for r in var_rows] == pytest.approx([80.0, -100.0, 50.0, 100.0])
    crisis = [r for r in rep.summary if r["category"] == "Crisis Performance"]
    assert len(crisis) == 5
    for row, cr in zip(crisis, rep.crisis_results):
        g, e = cr.gaussian_violation_rate, cr.evt_violation_rate
        assert row["dataset"] == cr.crisis_key and row["method"] == "QuantLite EVT VaR"
        assert row["value"] == e and row["baseline"] == g and row["alpha"] == cr.alpha == 0.001
        assert row["improvement_pct"] == pytest.approx((g - e) / max(g, 1e-10) * 100)
    speed = [r for r in rep.summary if r["category"] == "Speed"]
    assert {r["dataset"] for r in speed} == {"10K observations"}
    assert all(r["improvement_pct"] == pytest.approx((r["value"] - 1.0) * 100) for r in speed)
    assert len(speed) == len([s for s in rep.speed_results if s.data_size == 10000])
    assert rep.elapsed_seconds > 0
    only = BR.run_benchmarks(include=["tail_events"], n_trials=2)
    assert only.comparison_results == [] and only.speed_results == []
    assert len(only.crisis_results) == 5


@checks("quantlite.benchmark.runner.run_benchmarks")
def test_run_benchmarks_passes_n_trials_and_seed_to_both_suites(monkeypatch):
    """n_trials reaches the comparison and the tail event analysis."""
    seen = {}

    def fake_cmp(**k):
        seen["cmp"] = k
        return []

    def fake_tail(**k):
        seen["tail"] = k
        return []

    monkeypatch.setattr(BR, "run_comparison", fake_cmp)
    monkeypatch.setattr(BR, "run_tail_event_analysis", fake_tail)
    BR.run_benchmarks(include=["comparison", "tail_events"], seed=5, n_trials=7)
    assert seen["cmp"] == {"seed": 5, "n_trials": 7}
    assert seen["tail"] == {"seed": 5, "n_trials": 7}


@checks("quantlite.benchmark.runner.run_benchmarks")
def test_run_benchmarks_perfect_calibration_scores_highest(monkeypatch):
    """A breach ratio of exactly 1 is the best result; it must not score 0."""
    monkeypatch.setattr(BR, "run_comparison", lambda **k: _fake_comparison(1.0))
    rep = BR.run_benchmarks(include=["comparison"])
    assert rep.summary[0]["improvement_pct"] == pytest.approx(100.0)


@checks("quantlite.benchmark.runner.run_benchmarks")
def test_run_benchmarks_summary_on_real_coverage():
    """Every real coverage row has a summary row with the same ratio and level."""
    rep = BR.run_benchmarks(include=["comparison"], n_trials=2)
    rows = [r for r in rep.summary if r["category"] == "VaR Accuracy"]
    cov = [(c["method"], c["alpha"], c["breach_ratio"])
           for r in rep.comparison_results for c in r.coverage]
    assert [(r["method"], r["alpha"], r["value"]) for r in rows] == cov
    assert len(rows) == 18 and {r["dataset"] for r in rows} == {"sp500", "emerging_market"}
    for r in rows:
        assert r["improvement_pct"] == pytest.approx((1 - abs(r["value"] - 1)) * 100)


@checks("quantlite.benchmark.runner.BenchmarkReport.to_json")
def test_benchmark_report_to_json_roundtrip(tmp_path):
    """JSON holds every result field, handles numpy types, and is written to the path."""
    cov = [{"method": "m", "alpha": 0.001, "confidence": 0.999, "breaches": np.int64(3),
            "n_test": 100, "violation_rate": 0.03, "breach_ratio": np.float64(30.0)}]
    cr = BC.ComparisonResult("d", methods={"m": {"var": np.float64(-0.02),
                                                   "weights": np.array([0.5, 0.5])}},
                             var_violations={"m": 0.07}, sharpe_ratios={"m": 1.0},
                             computation_times={"m": 0.001}, coverage=cov, n_trials=9)
    crisis = BT.run_tail_event_analysis(["svb_2023"], n_trials=2)
    sp = [BS.SpeedResult("op", 100, 0.002, 0.001, 0.5)]
    rep = BR.BenchmarkReport([cr], crisis, sp, [{"category": "x"}], 1.5)
    path = tmp_path / "sub" / "report.json"
    text = rep.to_json(str(path))
    assert json.loads(path.read_text()) == json.loads(text)
    data = json.loads(text)
    assert data["elapsed_seconds"] == 1.5
    assert data["comparison"][0]["methods"]["m"]["weights"] == [0.5, 0.5]
    assert data["comparison"][0]["n_trials"] == 9
    assert data["comparison"][0]["coverage"] == [
        {"method": "m", "alpha": 0.001, "confidence": 0.999, "breaches": 3, "n_test": 100,
         "violation_rate": 0.03, "breach_ratio": 30.0}]
    c0 = data["crisis"][0]
    assert c0["crisis_key"] == "svb_2023"
    assert c0["gaussian_var"] == pytest.approx(crisis[0].gaussian_var)
    assert (c0["alpha"], c0["n_trials"]) == (0.001, 2)
    assert c0["historical_var"] == pytest.approx(crisis[0].historical_var)
    assert c0["historical_violation_rate"] == pytest.approx(crisis[0].historical_violation_rate)
    assert c0["coverage"] == json.loads(json.dumps(crisis[0].coverage))
    assert data["speed"][0] == {"operation": "op", "data_size": 100, "quantlite_time": 0.002,
                                "baseline_time": 0.001, "speedup": 0.5}
    assert json.loads(BR.BenchmarkReport().to_json())["comparison"] == []


# ---------------------------------------------------------------------------
# Tests for behaviour added by the fixes
# ---------------------------------------------------------------------------

def test_fleishman_rejects_an_unreachable_moment_pair():
    """Skewness 3 with excess kurtosis 1 lies outside the power method's region."""
    with pytest.raises(ValueError, match="Fleishman"):
        BT._fleishman_coefficients(3.0, 1.0)


def test_simulated_crisis_refuses_a_window_too_long_for_its_worst_day():
    """In 20,000 days the shocks fall below any named worst day of a few standard
    deviations, so the specification cannot hold and the error says so."""
    big = dataclasses.replace(BT.CRISES[0], duration_days=20_000)
    with pytest.raises(ValueError, match="gfc_2008.*too mild"):
        BT._simulate_crisis(big, seed=11)


def test_stress_correlations_keeps_the_mean_and_volatilities_of_each_asset():
    """Only the correlations change: per-asset mean and standard deviation are kept."""
    df = _gauss_returns(3000, seed=7)
    res = EW.stress_correlations(df, W3, stress_factor=1.5)
    assert res.scenarios[0].annual_vol > res.base.annual_vol
    same = EW.stress_correlations(df, W3, stress_factor=1.0)
    assert same.scenarios[0].annual_vol == pytest.approx(same.base.annual_vol, abs=1e-12)


def test_stress_correlations_refuses_duplicate_assets():
    """Two identical columns make the sample covariance singular: the error says so."""
    df = _gauss_returns(500, seed=8)
    df["D"] = df["A"]
    with pytest.raises(ValueError, match="positive definite"):
        EW.stress_correlations(df, {"A": 0.5, "D": 0.5})


def test_cap_weights_redistributes_in_several_rounds_and_keeps_the_total():
    """A cap that binds twice still preserves the total weight."""
    df = _whatif_data()
    w = {"A": 0.5, "B": 0.3, "C": 0.15, "D": 0.05}
    df["D"] = df["A"] * 0.5
    res = EW.cap_weights(df, w, max_weight=0.3)
    got = res.scenarios[0].weights
    assert sum(got.values()) == pytest.approx(1.0, abs=1e-12)
    assert max(got.values()) <= 0.3 + 1e-12


def test_compare_scenarios_does_not_renormalise_a_scenario():
    """Weights below one leave cash: the scenario number differs from a fully invested one."""
    df = _whatif_data()
    res = EW.compare_scenarios(df, W3, {"half": {"A": 0.25, "B": 0.15, "C": 0.1}})
    _assert_metrics(res.scenarios[0], _ref_metrics(df, {"A": 0.25, "B": 0.15, "C": 0.1}))


def test_narrative_wording_follows_frequency():
    """Weekly, monthly and other frequencies change the unit in the text."""
    r, labels = _regime_data()
    assert "weekly" in EN.generate_narrative(r, labels, "standard", freq=52).summary
    assert "monthly" in EN.generate_narrative(r, labels, "standard", freq=12).summary
    assert "per period" in EN.generate_narrative(r, labels, "standard", freq=4).summary
    assert "daily" in EN.generate_narrative(r, labels, "standard", freq=365).summary
    text = EN.transition_narrative(np.array([0, 0, 1, 1, 1, 0]), freq=12)
    assert "months" in text and "days" not in text
    assert "days" in EN.transition_narrative(np.array([0, 0, 1, 1, 1, 0]))


def test_marginal_var_uses_the_delta_argument():
    """compute_risk_attribution exposes the bump size used for marginal VaR and CVaR."""
    R = _gauss_returns(4000, seed=3)
    out = EA.compute_risk_attribution(R, W3, delta=0.02)
    for i, nm in enumerate(R.columns):
        wp = WA.copy()
        wp[i] += 0.02
        assert out.marginal_cvar[nm] == pytest.approx(
            _cvar_pos(R.values, wp) - _cvar_pos(R.values, WA), abs=1e-12)
        p = R.values @ wp
        q = R.values @ WA
        assert out.marginal_var[nm] == pytest.approx(
            -np.percentile(p, 5) + np.percentile(q, 5), abs=1e-12)


def test_run_benchmarks_rejects_an_unknown_suite():
    """A typo in include is an error, not an empty report."""
    with pytest.raises(ValueError, match="tail_event"):
        BR.run_benchmarks(include=["tail_event"])


def test_alert_manager_rejects_negative_history():
    """A negative max_history is an error."""
    with pytest.raises(ValueError):
        AL.AlertManager(max_history=-1)


def test_audit_html_escapes_names_method_and_rationale():
    """Every caller-supplied value in the HTML export is escaped."""
    trail = EU.AuditTrail("A & <b>B</b>")
    trail.log("<i>HRP</i>", {"<x>": 1.0}, rationale={"<x>": "a < b & c"})
    html = trail.to_html()
    assert "<b>B</b>" not in html and "<i>HRP</i>" not in html and "<x>" not in html
    assert "a &lt; b &amp; c" in html


def test_factor_cvar_residual_is_intercept_plus_tail_residual():
    """The residual part is the intercept plus the mean tail residual."""
    y, F, names = _tail_data()
    out = FT.factor_cvar_decomposition(y, list(F.T), names, alpha=0.05)
    ref = _ols(y, F)
    mask = y <= np.percentile(y, 5)
    assert out["residual_contribution"] == pytest.approx(
        ref["b"][0] + ref["res"][mask].mean(), abs=1e-12)
