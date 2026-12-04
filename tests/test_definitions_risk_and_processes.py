"""Definition checks for risk metrics, EVT, instruments, simulated processes and ergodicity.

Every expected value comes from a closed form, a published number, an identity, a hand
computation, numpy or scipy directly, or a simulation whose true answer is known by
construction. Statistical tolerances are Monte Carlo standard errors, stated per test.
"""

from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize, stats

from quantlite import antifragile as af
from quantlite import data_generation as dg
from quantlite import ergodicity as eg
from quantlite import metrics as qm
from quantlite import monte_carlo as mc
from quantlite.core.types import GPDFit
from quantlite.distributions import fat_tails as ft
from quantlite.ergodicity import ruin as ruin_mod
from quantlite.instruments import bond_pricing as bp
from quantlite.instruments import exotic_options as eo
from quantlite.instruments import option_pricing as op
from quantlite.risk import evt
from quantlite.risk import gaussian as rg
from quantlite.risk import metrics as rm

norm = stats.norm


def normal_grid(n: int) -> np.ndarray:
    """Deterministic standard normal sample: the n mid-point quantiles."""
    return norm.ppf((np.arange(n) + 0.5) / n)


def sample_se_of_mean(x: np.ndarray) -> float:
    return float(np.std(x, ddof=1) / math.sqrt(len(x)))


def sample_se_of_var(x: np.ndarray) -> float:
    """Standard error of the sample variance from the sample's own fourth moment."""
    d = x - x.mean()
    return float(math.sqrt((np.mean(d**4) - np.mean(d**2) ** 2) / len(x)))


# ---------------------------------------------------------------------------------------
# antifragile
# ---------------------------------------------------------------------------------------


def _mean_gain_loss_exp(a: float) -> tuple[float, float]:
    """Conditional mean gain and loss of f(s) = exp(a s) - 1 for s ~ N(0,1), about 0.

    E[(e^{as} - 1); s > 0] = e^{a^2/2} Phi(a) - 1/2 and
    E[(1 - e^{as}); s < 0] = 1/2 - e^{a^2/2} Phi(-a); each is divided by P = 1/2.
    """
    gain = 2.0 * (math.exp(a * a / 2) * norm.cdf(a) - 0.5)
    loss = 2.0 * (0.5 - math.exp(a * a / 2) * norm.cdf(-a))
    return gain, loss


@pytest.mark.checks("quantlite.antifragile.antifragility_score")
def test_antifragility_score_hand_and_by_construction():
    """Score = mean gain above the median over mean loss below it, minus 1 (docstring).

    Hand: [0,1,2,3,10] has median 2, gains 1 and 8 (mean 4.5), losses 2 and 1 (mean 1.5),
    so 4.5 / 1.5 - 1 = 2. By construction: a linear payoff of symmetric shocks scores 0, a
    convex one (e^{0.5 s} - 1) scores above 0, its mirror (concave) below 0, in closed form.
    """
    assert af.antifragility_score([0, 1, 2, 3, 10]) == pytest.approx(2.0, abs=1e-12)
    s = normal_grid(20000)
    assert af.antifragility_score(0.01 * s) == pytest.approx(0.0, abs=1e-9)
    gain, loss = _mean_gain_loss_exp(0.5)
    convex = af.antifragility_score(np.exp(0.5 * s) - 1)
    concave = af.antifragility_score(1 - np.exp(-0.5 * s))
    # grid error is O(1/n); tolerance 2e-3 is far above it
    assert convex == pytest.approx(gain / loss - 1, abs=2e-3)
    assert concave == pytest.approx(loss / gain - 1, abs=2e-3)
    assert convex > 0 > concave
    assert af.antifragility_score([1.0, 1.0, 1.0]) == 0.0
    with pytest.raises(ValueError):
        af.antifragility_score([])


@pytest.mark.checks("quantlite.antifragile.convexity_score")
def test_convexity_score_is_quadratic_coefficient():
    """Convexity = second-order coefficient of the least-squares quadratic fit (docstring).

    Exact payoffs: 3 s^2 - 2 s + 1 gives 3, -1.5 s^2 + s gives -1.5, a line gives 0.
    """
    s = np.linspace(-2, 2, 41)
    assert af.convexity_score(3 * s**2 - 2 * s + 1, s) == pytest.approx(3.0, abs=1e-9)
    assert af.convexity_score(-1.5 * s**2 + s, s) == pytest.approx(-1.5, abs=1e-9)
    assert af.convexity_score(0.7 * s + 2, s) == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError):
        af.convexity_score([1, 2], [1, 2])
    with pytest.raises(ValueError):
        af.convexity_score([1, 2, 3], [1, 2])


@pytest.mark.checks("quantlite.antifragile.fourth_quadrant")
def test_fourth_quadrant_tail_to_body_ratio_by_hand():
    """Ratio = (mean |x| of lowest tenth + mean |x| of top tenth) / mean |x| of the middle.

    Hand: ten returns, tenth = 1 observation each end: tails 4 and 3, body mean |x| = 1,
    so the ratio is 7 (definition as stated in the function's docstring).
    """
    r = np.array([-4, -2, -1, -1, 0, 0, 1, 1, 2, 3], dtype=float)
    out = af.fourth_quadrant(r)
    assert out["payoff_nonlinearity"] == pytest.approx(7.0, abs=1e-12)
    assert set(out) >= {"kurtosis", "fat_tailed", "payoff_nonlinearity", "normal_benchmark",
                        "fourth_quadrant", "warning"}


@pytest.mark.checks("quantlite.antifragile.fourth_quadrant")
def test_fourth_quadrant_normal_benchmark_and_flags():
    """Benchmark = the same ratio for a normal; by integration it is about 6.29 (docstring: 6.3).

    A normal quantile grid has ratio near the benchmark and is not flagged; a Student-t(3)
    sample is fat-tailed and has a larger ratio, so it is flagged.
    """
    z90 = norm.ppf(0.9)
    tail, _ = integrate.quad(lambda z: z * norm.pdf(z), z90, np.inf)
    body, _ = integrate.quad(lambda z: abs(z) * norm.pdf(z), -z90, z90)
    benchmark = 2 * (tail / 0.1) / (body / 0.8)
    out = af.fourth_quadrant(normal_grid(10000))
    assert out["normal_benchmark"] == pytest.approx(benchmark, rel=1e-6)
    assert 6.2 < benchmark < 6.4
    assert out["payoff_nonlinearity"] == pytest.approx(benchmark, rel=0.01)
    assert out["fat_tailed"] is False and out["fourth_quadrant"] is False
    heavy = af.fourth_quadrant(stats.t.rvs(3, size=20000, random_state=4))
    assert heavy["fat_tailed"] is True
    assert heavy["payoff_nonlinearity"] > benchmark
    assert heavy["fourth_quadrant"] is True


@pytest.mark.checks("quantlite.antifragile.fourth_quadrant")
def test_fourth_quadrant_kurtosis_matches_excess_kurtosis():
    """Excess kurtosis = m4 / m2^2 - 3 (Pearson), or the bias-corrected G2; scipy gives both."""
    r = stats.t.rvs(5, size=40, random_state=7)
    got = af.fourth_quadrant(r)["kurtosis"]
    pop = stats.kurtosis(r)
    unbiased = stats.kurtosis(r, bias=False)
    assert min(abs(got - pop), abs(got - unbiased)) < 1e-9


@pytest.mark.checks("quantlite.antifragile.FourthQuadrantResult.summary")
def test_fourth_quadrant_summary_is_the_warning_with_numbers():
    """summary() returns the 'warning' text, which quotes the measured kurtosis and ratio."""
    r = np.array([-4, -2, -1, -1, 0, 0, 1, 1, 2, 3], dtype=float)
    out = af.fourth_quadrant(r)
    text = out.summary()
    assert text == out["warning"]
    assert f"{out['payoff_nonlinearity']:.1f} times" in text
    assert "6.3 for normal returns" in text


@pytest.mark.checks("quantlite.antifragile.barbell_allocation")
def test_barbell_allocation_by_hand():
    """Blend = w c + (1 - w) a per period; arithmetic mean, geometric mean, worst, top tenth.

    Hand: ten periods, conservative 1% each, aggressive [-0.5, 1, 0, 0, 0.2, 0, 0, 0, 0, 0.1],
    w = 0.9: blended = 0.009 + 0.1 a, mean 0.017, worst -0.041, top period 0.109.
    """
    c = [0.01] * 10
    a = [-0.5, 1.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.1]
    blended = [0.009 + 0.1 * x for x in a]
    out = af.barbell_allocation(c, a, 0.9)
    assert out["conservative_pct"] == 0.9
    assert out["aggressive_pct"] == pytest.approx(0.1, abs=1e-15)
    assert out["blended_arithmetic"] == pytest.approx(0.017, abs=1e-12)
    geo = math.prod(1 + b for b in blended) ** (1 / 10) - 1
    assert out["blended_geometric"] == pytest.approx(geo, abs=1e-12)
    assert out["max_loss"] == pytest.approx(-0.041, abs=1e-12)
    assert out["upside_capture"] == pytest.approx(0.109, abs=1e-12)
    # unequal lengths: documented truncation to the shorter, with a note
    short = af.barbell_allocation(c, a[:8], 0.9)
    assert "notes" in short
    assert short["blended_arithmetic"] == pytest.approx(0.009 + 0.1 * np.mean(a[:8]), abs=1e-12)


@pytest.mark.checks("quantlite.antifragile.BarbellResult.summary")
def test_barbell_summary_quotes_the_numbers():
    """summary() states the split, the mean, the compounding rate, worst loss and top tenth."""
    c = [0.01] * 10
    a = [-0.5, 1.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.1]
    out = af.barbell_allocation(c, a, 0.9)
    text = out.summary()
    assert "90% in the conservative leg and 10% in the aggressive one" in text
    assert "+1.700% a period" in text
    assert "The worst period lost 4.10%" in text
    assert "+10.90%" in text


@pytest.mark.checks("quantlite.antifragile.lindy_estimate")
def test_lindy_estimate_pareto_alpha_one_survival():
    """Pareto(alpha=1): P(T > a + t | T > a) = a / (a + t) (docstring; Taleb, Antifragile).

    Conditional on T > a the lifetime is T = a / U with U uniform, so the remaining life is
    a / U - a. The reported bounds must have survival probabilities c and 1 - c, the median
    must give 1/2. Monte Carlo with 400,000 draws: standard error at most 8e-4; tolerance 3e-3.
    """
    age, c = 10.0, 0.95
    out = af.lindy_estimate(age, c)
    u = np.random.default_rng(11).random(400_000)
    remaining = age / u - age
    assert np.mean(remaining > out["median_remaining"]) == pytest.approx(0.5, abs=3e-3)
    assert np.mean(remaining > out["lower_bound"]) == pytest.approx(c, abs=3e-3)
    assert np.mean(remaining > out["upper_bound"]) == pytest.approx(1 - c, abs=3e-3)
    assert out["lower_bound"] == pytest.approx(age * 0.05 / 0.95, rel=1e-12)
    assert out["upper_bound"] == pytest.approx(age * 0.95 / 0.05, rel=1e-12)
    assert out["total_expected"] == 2 * age
    with pytest.raises(ValueError):
        af.lindy_estimate(0)
    with pytest.raises(ValueError):
        af.lindy_estimate(5, 1.0)


@pytest.mark.checks("quantlite.antifragile.LindyResult.summary")
def test_lindy_summary_quotes_the_numbers():
    """summary() states the age, the median remaining life and both bounds."""
    text = af.lindy_estimate(10.0, 0.95).summary()
    assert "Having lasted 10, it has even odds of lasting another 10." in text
    assert "at least another 0.526" in text
    assert "gone within another 190" in text


@pytest.mark.checks("quantlite.antifragile.skin_in_game_score")
def test_skin_in_game_score_by_hand():
    """Score = 0.4 corr + 0.4 min(downside ratio, 1) + 0.2 max(0, 1 - |upside ratio - 1|).

    Components as stated in the docstring. Hand: fund [.1,-.1,.2,-.2], manager
    [.05,-.1,.1,-.3]: downside ratio (-0.2)/(-0.15) = 4/3 (capped at 1), upside ratio
    0.075/0.15 = 0.5. Identical series score exactly 1.
    """
    f = np.array([0.1, -0.1, 0.2, -0.2])
    m = np.array([0.05, -0.1, 0.1, -0.3])
    out = af.skin_in_game_score(m, f)
    corr = np.corrcoef(m, f)[0, 1]
    assert out["alignment"] == pytest.approx(corr, abs=1e-12)
    assert out["downside_sharing"] == pytest.approx(4 / 3, abs=1e-12)
    assert out["upside_asymmetry"] == pytest.approx(0.5, abs=1e-12)
    assert out["score"] == pytest.approx(0.4 * corr + 0.4 * 1.0 + 0.2 * 0.5, abs=1e-12)
    same = af.skin_in_game_score(f, f)
    assert same["score"] == pytest.approx(1.0, abs=1e-12)
    assert same["downside_sharing"] == pytest.approx(1.0, abs=1e-12)
    # no losing period in the fund: documented fallback of 1.0
    assert af.skin_in_game_score([0.1, 0.2], [0.1, 0.3])["downside_sharing"] == 1.0


@pytest.mark.checks("quantlite.antifragile.SkinInGameResult.summary")
def test_skin_in_game_summary_quotes_the_numbers():
    """summary() quotes the correlation, both ratios and the composite score."""
    f = np.array([0.1, -0.1, 0.2, -0.2])
    m = np.array([0.05, -0.1, 0.1, -0.3])
    out = af.skin_in_game_score(m, f)
    text = out.summary()
    assert f"correlate at {out['alignment']:.2f}" in text
    assert "1.33 times the fund's" in text
    assert "0.50 times the fund's" in text
    assert f"Composite score {out['score']:.2f} out of 1" in text


# ---------------------------------------------------------------------------------------
# data_generation and distributions.fat_tails
# ---------------------------------------------------------------------------------------


@pytest.mark.checks("quantlite.data_generation.geometric_brownian_motion")
def test_gbm_log_return_moments_and_validation():
    """GBM: log returns are N((mu - sigma^2/2) dt, sigma^2 dt); sigma is the standard deviation.

    100,000 steps with dt = 1/12. Tolerances: four standard errors of the sample mean and of
    the sample variance (computed from the sample's own fourth moment).
    """
    mu, sigma, dt, n = 0.05, 0.2, 1 / 12, 100_000
    x = dg.geometric_brownian_motion(100.0, mu, sigma, dt, n, rng_seed=3)
    assert len(x) == n + 1 and x[0] == 100.0
    inc = np.diff(np.log(x))
    assert inc.mean() == pytest.approx((mu - sigma**2 / 2) * dt, abs=4 * sample_se_of_mean(inc))
    assert inc.var(ddof=1) == pytest.approx(sigma**2 * dt, abs=4 * sample_se_of_var(inc))
    s = dg.geometric_brownian_motion(50.0, steps=5, rng_seed=1, return_as="series")
    assert isinstance(s, pd.Series) and len(s) == 6 and s.iloc[0] == 50.0
    again = dg.geometric_brownian_motion(rng_seed=9)
    assert np.array_equal(again, dg.geometric_brownian_motion(rng_seed=9))
    with pytest.raises(ValueError):
        dg.geometric_brownian_motion(steps=0)
    with pytest.raises(ValueError):
        dg.geometric_brownian_motion(sigma=-0.1)


@pytest.mark.checks("quantlite.data_generation.correlated_gbm")
def test_correlated_gbm_matches_covariance_and_drift():
    """Correlated GBM: log-return covariance per step = cov * dt, mean = (mu - diag/2) dt.

    cov_matrix is read as the annualised covariance (docstring: 'Covariance matrix', with mu
    annualised). 60,000 steps, dt = 1/12. Tolerance: four standard errors, with
    se_ij = sqrt((c_ii c_jj + c_ij^2) / n) for the sample covariance of Gaussian data.
    """
    cov = np.array([[0.04, 0.012], [0.012, 0.09]])
    mu = [0.08, 0.03]
    dt, n = 1 / 12, 60_000
    df = dg.correlated_gbm([100.0, 50.0], mu, cov, steps=n, dt=dt, rng_seed=5)
    assert df.shape == (n + 1, 2) and list(df.columns) == ["Asset_0", "Asset_1"]
    inc = np.diff(np.log(df.to_numpy()), axis=0)
    for j in range(2):
        se = sample_se_of_mean(inc[:, j])
        assert inc[:, j].mean() == pytest.approx((mu[j] - cov[j, j] / 2) * dt, abs=4 * se)
    sample = np.cov(inc.T)
    target = cov * dt
    for i, j in itertools.product(range(2), range(2)):
        se = math.sqrt((target[i, i] * target[j, j] + target[i, j] ** 2) / n)
        assert sample[i, j] == pytest.approx(target[i, j], abs=4 * se)
    arr = dg.correlated_gbm([100.0, 50.0], mu, cov, steps=3, rng_seed=1, return_as="array")
    assert isinstance(arr, np.ndarray) and arr.shape == (4, 2)
    with pytest.raises(ValueError):
        dg.correlated_gbm([100.0], mu, cov)
    with pytest.raises(ValueError):
        dg.correlated_gbm([100.0, 50.0], mu, np.eye(3))


@pytest.mark.checks("quantlite.data_generation.ornstein_uhlenbeck")
def test_ornstein_uhlenbeck_stationary_moments_and_drift():
    """OU dX = theta (mu - X) dt + sigma dW: stationary mean mu, variance sigma^2 / (2 theta).

    One path of 400,000 steps (dt = 0.01, theta = 2, so T = 4000 and about 8,000 effective
    samples). Tolerances: mean +/- 0.012 and variance +/- 6% (four standard errors with an
    effective sample size of n (1 - phi^2) / (1 + phi^2), phi = 1 - theta dt). The regression of
    the increment on the level has slope -theta dt, with its own regression standard error.
    """
    x0, theta, mu, sigma, dt, n = 1.0, 2.0, 1.0, 0.5, 0.01, 400_000
    x = dg.ornstein_uhlenbeck(x0, theta, mu, sigma, dt, n, rng_seed=2)
    assert len(x) == n + 1 and x[0] == x0
    burn = x[2000:]
    assert burn.mean() == pytest.approx(mu, abs=0.012)
    assert burn.var() == pytest.approx(sigma**2 / (2 * theta), rel=0.06)
    res = stats.linregress(x[:-1], np.diff(x))
    assert res.slope == pytest.approx(-theta * dt, abs=4 * res.stderr)
    assert res.intercept == pytest.approx(theta * mu * dt, abs=4 * res.intercept_stderr)
    assert dg.ornstein_uhlenbeck(steps=3, return_as="series").name == "OU"
    with pytest.raises(ValueError):
        dg.ornstein_uhlenbeck(steps=0)
    with pytest.raises(ValueError):
        dg.ornstein_uhlenbeck(sigma=-1)


@pytest.mark.checks("quantlite.data_generation.merton_jump_diffusion")
def test_merton_log_return_moments():
    """Merton (1976): log increment = (mu - s^2/2) dt + s dW + sum of N(m, d^2) jumps.

    Implied moments per step: mean (mu - s^2/2) dt + lam dt m, variance
    s^2 dt + lam dt (d^2 + m^2). Parameters: mu 0.1, sigma 0.2, lam 3, m -0.05, d 0.1,
    dt = 1/12, 100,000 steps. Tolerance: four standard errors from the sample's moments.
    """
    mu, s, lam, m, d, dt, n = 0.1, 0.2, 3.0, -0.05, 0.1, 1 / 12, 100_000
    x = dg.merton_jump_diffusion(100.0, mu, s, lam, m, d, dt, n, rng_seed=3)
    inc = np.diff(np.log(x))
    mean_exp = (mu - s * s / 2) * dt + lam * dt * m
    var_exp = s * s * dt + lam * dt * (d * d + m * m)
    assert inc.mean() == pytest.approx(mean_exp, abs=4 * sample_se_of_mean(inc))
    assert inc.var(ddof=1) == pytest.approx(var_exp, abs=4 * sample_se_of_var(inc))
    assert dg.merton_jump_diffusion(steps=4, return_as="series").name == "MJD"
    with pytest.raises(ValueError):
        dg.merton_jump_diffusion(steps=0)


@pytest.mark.checks("quantlite.data_generation.merton_jump_diffusion")
def test_merton_expected_price_growth_equals_mu():
    """E[S_{t+dt} / S_t] = exp(mu dt) when mu is the expected return (Merton 1976)."""
    mu, s, lam, m, d, dt, n = 0.1, 0.2, 3.0, -0.05, 0.1, 1 / 12, 100_000
    x = dg.merton_jump_diffusion(100.0, mu, s, lam, m, d, dt, n, rng_seed=3, compensated=True)
    growth = np.exp(np.diff(np.log(x)))
    assert growth.mean() == pytest.approx(math.exp(mu * dt), abs=4 * sample_se_of_mean(growth))


@pytest.mark.checks("quantlite.distributions.fat_tails.student_t_process")
def test_student_t_process_sigma_is_standard_deviation():
    """Scaled Student-t with variance sigma^2 (docstring: 'Scale so that variance equals sigma^2').

    nu = 6, mu = 0.001, sigma = 0.02, 200,000 draws; tolerance four standard errors.
    """
    r = ft.student_t_process(6.0, 0.001, 0.02, 200_000, rng_seed=8)
    assert r.shape == (200_000,)
    assert r.mean() == pytest.approx(0.001, abs=4 * sample_se_of_mean(r))
    assert r.var(ddof=1) == pytest.approx(0.02**2, abs=4 * sample_se_of_var(r))
    with pytest.raises(ValueError):
        ft.student_t_process(nu=2.0)


@pytest.mark.checks("quantlite.distributions.fat_tails.levy_stable_process")
def test_levy_stable_sigma_is_scale_not_standard_deviation():
    """Symmetric stable: E exp(i t (X - mu)) = exp(-(sigma |t|)^alpha) (sigma = scale).

    alpha = 1.7, mu = 0.2, sigma = 0.5, 100,000 draws; tolerance four times sqrt(1/(2n)),
    the bound on the standard error of an empirical characteristic function. At alpha = 2 the
    variance is 2 sigma^2, so sigma is the scale c of the characteristic function and not the
    standard deviation (contrast student_t_process, where sigma is the standard deviation).
    """
    x = ft.levy_stable_process(1.7, 0.0, 0.2, 0.5, 100_000, rng_seed=6)
    tol = 4 * math.sqrt(0.5 / len(x))
    for t in (1.0, 2.0):
        phi = np.mean(np.exp(1j * t * (x - 0.2)))
        assert phi.real == pytest.approx(math.exp(-((0.5 * t) ** 1.7)), abs=tol)
        assert phi.imag == pytest.approx(0.0, abs=tol)
    g = ft.levy_stable_process(2.0, 0.0, 0.0, 1.0, 100_000, rng_seed=1)
    assert g.var(ddof=1) == pytest.approx(2.0, abs=4 * sample_se_of_var(g))
    with pytest.raises(ValueError):
        ft.levy_stable_process(alpha=2.5)
    with pytest.raises(ValueError):
        ft.levy_stable_process(beta=1.5)


@pytest.mark.checks("quantlite.distributions.fat_tails.levy_stable_process")
def test_levy_stable_skewed_uses_s1_parameterisation_not_the_commented_one():
    """Skewed stable, Samorodnitsky-Taqqu S1: phi(t) = exp(i mu t - s^a |t|^a (1 - i b tan(pi a/2)))

    for alpha != 1. The code comment says scipy uses Zolotarev's (M), which is the S0
    form; the measured characteristic function matches S1 (location = mean for alpha > 1), so
    the comment is wrong but the behaviour is the usual S1. alpha 1.5, beta 0.8, 200,000 draws.
    """
    a, b = 1.5, 0.8
    x = ft.levy_stable_process(a, b, 0.0, 1.0, 200_000, rng_seed=1)
    tol = 4 * math.sqrt(0.5 / len(x))
    phi = np.mean(np.exp(1j * x))
    s1 = np.exp(-(1 - 1j * b * math.tan(math.pi * a / 2)))
    assert phi.real == pytest.approx(s1.real, abs=tol)
    assert phi.imag == pytest.approx(s1.imag, abs=tol)


@pytest.mark.checks("quantlite.distributions.fat_tails.regime_switching_gbm")
def test_regime_switching_gbm_occupancy_and_regime_moments():
    """Markov-switching GBM: regime k has log-return mean (mu_k - s_k^2/2) dt, variance s_k^2 dt.

    Chain [[0.95, 0.05], [0.10, 0.90]] has stationary law (2/3, 1/3), starts in regime 0
    (docstring: step regimes[t] uses regime regimes[t]). 60,000 steps, dt = 1/12. Tolerances:
    four standard errors per regime; occupancy and transition frequencies 0.02 and 0.01
    (the chain's effective sample size is about 10,000).
    """
    params = [ft.RegimeParams(0.06, 0.15), ft.RegimeParams(-0.1, 0.4)]
    pm = np.array([[0.95, 0.05], [0.10, 0.90]])
    dt, n = 1 / 12, 60_000
    prices, reg = ft.regime_switching_gbm(params, pm, n, dt, 100.0, rng_seed=2)
    assert prices.shape == (n + 1,) and reg.shape == (n,) and prices[0] == 100.0
    assert reg[0] == 0
    inc = np.diff(np.log(prices))
    for k, p in enumerate(params):
        sel = inc[reg == k]
        assert sel.mean() == pytest.approx((p.mu - p.sigma**2 / 2) * dt,
                                           abs=4 * sample_se_of_mean(sel))
        assert sel.var(ddof=1) == pytest.approx(p.sigma**2 * dt, abs=4 * sample_se_of_var(sel))
    assert np.mean(reg == 0) == pytest.approx(2 / 3, abs=0.02)
    for i in range(2):
        nxt = reg[1:][reg[:-1] == i]
        assert np.mean(nxt == 0) == pytest.approx(pm[i, 0], abs=0.01)
    with pytest.raises(ValueError):
        ft.regime_switching_gbm(params, np.eye(3))


@pytest.mark.checks("quantlite.distributions.fat_tails.RegimeParams")
def test_regime_params_is_frozen_and_prints_four_places():
    """RegimeParams(mu, sigma) is a frozen dataclass; repr shows four decimals (docstring)."""
    p = ft.RegimeParams(0.05, 0.2)
    assert repr(p) == "RegimeParams(mu=0.0500, sigma=0.2000)"
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.mu = 1.0  # type: ignore[misc]


@pytest.mark.checks("quantlite.distributions.fat_tails.kou_double_exponential_jump")
def test_kou_log_return_moments():
    """Kou (2002): jump J is Exp(eta1) up w.p. p, minus Exp(eta2) down w.p. 1 - p.

    E[J] = p/eta1 - (1-p)/eta2 and E[J^2] = 2p/eta1^2 + 2(1-p)/eta2^2, so per step the log
    return has mean (mu - s^2/2) dt + lam dt E[J] and variance s^2 dt + lam dt E[J^2].
    lam 3, p 0.4, eta1 10, eta2 5, mu 0.2, dt = 1/12, 30,000 steps; four standard errors.
    """
    mu, s, lam, p, e1, e2, dt, n = 0.2, 0.2, 3.0, 0.4, 10.0, 5.0, 1 / 12, 30_000
    x = ft.kou_double_exponential_jump(
        100.0, mu, s, lam, p, e1, e2, dt, n, rng_seed=3)
    assert len(x) == n + 1
    inc = np.diff(np.log(x))
    ej = p / e1 - (1 - p) / e2
    ej2 = 2 * p / e1**2 + 2 * (1 - p) / e2**2
    assert inc.mean() == pytest.approx((mu - s * s / 2) * dt + lam * dt * ej,
                                       abs=4 * sample_se_of_mean(inc))
    assert inc.var(ddof=1) == pytest.approx(s * s * dt + lam * dt * ej2,
                                            abs=4 * sample_se_of_var(inc))
    with pytest.raises(ValueError):
        ft.kou_double_exponential_jump(eta1=1.0)


@pytest.mark.checks("quantlite.distributions.fat_tails.kou_double_exponential_jump")
def test_kou_expected_price_growth_equals_mu():
    """E[S_{t+dt} / S_t] = exp(mu dt) when mu is the expected return (Kou 2002, eq. 2.2)."""
    mu, s, lam, p, e1, e2, dt, n = 0.2, 0.2, 3.0, 0.4, 10.0, 5.0, 1 / 12, 30_000
    x = ft.kou_double_exponential_jump(
        100.0, mu, s, lam, p, e1, e2, dt, n, rng_seed=3, compensated=True)
    growth = np.exp(np.diff(np.log(x)))
    assert growth.mean() == pytest.approx(math.exp(mu * dt), abs=4 * sample_se_of_mean(growth))


# ---------------------------------------------------------------------------------------
# ergodicity
# ---------------------------------------------------------------------------------------


@pytest.mark.checks("quantlite.ergodicity.time_average",
                    "quantlite.ergodicity.ensemble_average",
                    "quantlite.ergodicity.ergodicity_gap")
def test_time_ensemble_identities():
    """Time average = (prod (1 + r))^(1/n) - 1; ensemble average = arithmetic mean.

    Hand: [+0.5, -0.4]: ensemble 0.05, time sqrt(1.5 * 0.6) - 1 = -0.0513167; gap their
    difference. Identity: one path compounds to (1 + time_average)^n exactly, while the
    expected wealth multiple of the ensemble is (1 + ensemble)^n (iid draws, exact enumeration).
    """
    r = [0.5, -0.4]
    assert eg.ensemble_average(r) == pytest.approx(0.05, abs=1e-15)
    assert eg.time_average(r) == pytest.approx(math.sqrt(0.9) - 1, abs=1e-15)
    assert eg.ergodicity_gap(r) == pytest.approx(0.05 - (math.sqrt(0.9) - 1), abs=1e-15)
    rng = np.random.default_rng(1)
    path = rng.normal(0.01, 0.1, 40)
    assert (1 + eg.time_average(path)) ** 40 == pytest.approx(np.prod(1 + path), rel=1e-12)
    n = 6
    mean_wealth = np.mean([np.prod([1 + x for x in combo])
                           for combo in itertools.product(r, repeat=n)])
    assert mean_wealth == pytest.approx((1 + eg.ensemble_average(r)) ** n, rel=1e-12)
    assert eg.ergodicity_gap(path) >= 0
    with pytest.raises(ValueError):
        eg.time_average([])


@pytest.mark.checks("quantlite.ergodicity.time_average", "quantlite.ergodicity.ensemble_average")
def test_lognormal_growth_gap_is_half_variance():
    """If 1 + r = exp(Y), Y ~ N(m, s^2): time growth e^m - 1, ensemble e^{m + s^2/2} - 1.

    Normal quantile grid of 100,000 points keeps the sampling error below 1e-4.
    """
    m, s = 0.01, 0.2
    r = np.exp(m + s * normal_grid(100_000)) - 1
    assert eg.time_average(r) == pytest.approx(math.exp(m) - 1, abs=1e-4)
    assert eg.ensemble_average(r) == pytest.approx(math.exp(m + s * s / 2) - 1, abs=1e-4)


@pytest.mark.checks("quantlite.ergodicity.kelly_fraction")
def test_kelly_fraction_two_point_closed_form():
    """Kelly maximises E log(1 + f x). For gain b w.p. p and loss a w.p. q: f* = p/a - q/b.

    +/-0.5 with p = 0.6 gives 0.4; with risk-free 0.01 the excess returns are +0.49 and -0.51,
    so f* = 0.6/0.51 - 0.4/0.49. The function rounds to four decimals (tolerance 6e-5).
    """
    r = [0.5] * 60 + [-0.5] * 40
    assert eg.kelly_fraction(r) == pytest.approx(0.4, abs=6e-5)
    assert eg.kelly_fraction(r, risk_free=0.01) == pytest.approx(0.6 / 0.51 - 0.4 / 0.49,
                                                                  abs=6e-5)
    # a losing bet has a negative Kelly fraction: -0.4 when p = 0.4
    assert eg.kelly_fraction([0.5] * 40 + [-0.5] * 60) == pytest.approx(-0.4, abs=6e-5)


@pytest.mark.checks("quantlite.ergodicity.leverage_effect")
def test_leverage_effect_two_point_closed_form():
    """Leveraged time growth with +/-0.1 returns, equal odds: sqrt(1 - 0.01 L^2) - 1.

    Wipe-out (a leveraged return of -100% or worse) is reported as -1 (docstring comment).
    """
    out = eg.leverage_effect([0.1, -0.1], [1.0, 2.0, 5.0, 9.0, 10.0, 12.0])
    for lev in (1.0, 2.0, 5.0, 9.0):
        assert out[lev] == pytest.approx(math.sqrt(1 - 0.01 * lev * lev) - 1, abs=1e-12)
    assert out[10.0] == -1.0 and out[12.0] == -1.0
    assert set(eg.leverage_effect([0.1, -0.1])) == {1.0, 2.0, 3.0, 5.0}


@pytest.mark.checks("quantlite.ergodicity.geometric_mean_dominance")
def test_geometric_mean_dominance_matches_paired_t_test():
    """Dominant = higher geometric mean; paired t-test on log(1+a) - log(1+b) (docstring).

    Independent: scipy.stats.ttest_rel on the log growth series, and counts by numpy.
    """
    rng = np.random.default_rng(3)
    a = rng.normal(0.002, 0.01, 200)
    b = rng.normal(0.0, 0.01, 200)
    out = eg.geometric_mean_dominance(a, b)
    ref = stats.ttest_rel(np.log1p(a), np.log1p(b))
    assert out["t_statistic"] == pytest.approx(ref.statistic, rel=1e-10)
    assert out["p_value"] == pytest.approx(ref.pvalue, rel=1e-8)
    assert out["g_mean_a"] == pytest.approx(np.prod(1 + a) ** (1 / 200) - 1, rel=1e-10)
    assert out["margin"] == pytest.approx(abs(out["g_mean_a"] - out["g_mean_b"]), abs=1e-15)
    assert out["dominant"] == "A"
    assert out["periods_a_ahead"] == int(np.sum(a > b)) and out["n_paired"] == 200
    ragged = eg.geometric_mean_dominance(a, b[:150])
    assert math.isnan(ragged["p_value"]) and ragged["n_paired"] == 0
    assert eg.geometric_mean_dominance([0.01] * 5, [0.01] * 5)["dominant"] == "neither"


@pytest.mark.checks("quantlite.ergodicity.DominanceResult.summary")
def test_dominance_summary_quotes_the_numbers():
    """summary() quotes both compounding rates, the margin and the periods ahead."""
    rng = np.random.default_rng(3)
    a = rng.normal(0.002, 0.01, 200)
    b = rng.normal(0.0, 0.01, 200)
    out = eg.geometric_mean_dominance(a, b)
    text = out.summary()
    assert f"A compounds at {out['g_mean_a']:+.3%} a period and B at {out['g_mean_b']:+.3%}" in text
    assert f"A was ahead in {int(np.sum(a > b)):,} of the 200 periods" in text
    always = eg.geometric_mean_dominance([0.02] * 10, [0.01] * 10).summary()
    assert "A was ahead in every one of the 10 periods" in always


def _two_point_returns(p_up: float = 0.6, step: float = 0.1, n: int = 100) -> np.ndarray:
    up = int(round(p_up * n))
    return np.array([step] * up + [-step] * (n - up))


def _exact_ruin_probability(p_up: float, gross_up: float, gross_down: float, horizon: int,
                            floor: float) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Enumerate all 2^horizon paths: first-passage prob, terminal prob, wealth, weights."""
    combos = np.array(list(itertools.product([1, 0], repeat=horizon)))
    gross = np.where(combos == 1, gross_up, gross_down)
    wealth = np.cumprod(gross, axis=1)
    weight = np.prod(np.where(combos == 1, p_up, 1 - p_up), axis=1)
    first_passage = float(weight[(wealth <= floor).any(axis=1)].sum())
    terminal = float(weight[wealth[:, -1] <= floor].sum())
    return first_passage, terminal, wealth[:, -1], weight


@pytest.mark.checks("quantlite.ergodicity.ruin.ruin_check")
def test_ruin_check_first_passage_probability_matches_enumeration():
    """P(ruin) = P(wealth touches the floor at any time within the horizon) (docstring).

    Sample of 60 x +0.1 and 40 x -0.1, block size 1 (iid bootstrap), leverage 1.5 so each
    period multiplies wealth by 1.15 or 0.85, horizon 12, floor 0.5: all 4,096 paths are
    enumerated. Monte Carlo with 40,000 paths: tolerance four binomial standard errors.
    The probability of ending at or below the floor is lower, so 'ever touched' versus 'ended
    at' is distinguished.
    """
    first, terminal, _, _ = _exact_ruin_probability(0.6, 1.15, 0.85, 12, 0.5)
    rep = ruin_mod.ruin_check(_two_point_returns(), leverage=1.5, horizon=12, ruin_level=0.5,
                              n_paths=40_000, block_size=1, seed=3)
    se = math.sqrt(first * (1 - first) / 40_000)
    assert rep.prob_ruin == pytest.approx(first, abs=4 * se)
    assert first > terminal + 0.02
    assert abs(rep.prob_ruin - terminal) > 0.02
    lo, hi = rep.prob_ruin_lower, rep.prob_ruin_upper
    assert lo < rep.prob_ruin < hi


@pytest.mark.checks("quantlite.ergodicity.ruin.ruin_check")
def test_ruin_check_growth_rates_leverage_thresholds_and_terminal_wealth():
    """Growth identities for +/-0.1 returns with 60% ups (p = 0.6, b = 0.1).

    Time growth at leverage L, annualised over freq: exp(freq (p ln(1+0.1 L) + q ln(1-0.1 L)))
    - 1. Ensemble: (1 + L (p - q) 0.1)^freq - 1. Kelly leverage (p - q)/b = 2. Zero-growth
    leverage: root of p ln(1 + 0.1 L) + q ln(1 - 0.1 L) = 0 by scipy.brentq. Terminal wealth:
    1.15^u 0.85^(12 - u) with u ~ Binomial(12, 0.6); its median is at u = 7. Monte Carlo
    medians sit on a discrete atom, so the check is exact up to a 1e-12 relative error.
    """
    p, q, b, lev, freq = 0.6, 0.4, 0.1, 1.5, 252
    rep = ruin_mod.ruin_check(_two_point_returns(), leverage=lev, horizon=12, n_paths=20_000,
                              block_size=1, seed=5, freq=freq)
    g = p * math.log(1 + b * lev) + q * math.log(1 - b * lev)
    assert rep.time_average_growth == pytest.approx(math.expm1(freq * g), rel=1e-10)
    assert rep.ensemble_growth == pytest.approx((1 + lev * (p - q) * b) ** freq - 1, rel=1e-10)
    assert rep.growth_optimal_leverage == pytest.approx((p - q) / b, abs=1e-5)
    zero = optimize.brentq(lambda x: p * math.log(1 + b * x) + q * math.log(1 - b * x),
                           2.0, 9.99, xtol=1e-12)
    assert rep.zero_growth_leverage == pytest.approx(zero, abs=1e-5)
    assert rep.worst_period_return == pytest.approx(-0.15, abs=1e-12)
    assert rep.median_terminal_wealth == pytest.approx(1.15**7 * 0.85**5, rel=1e-12)
    assert rep.n_obs == 100 and rep.block_size == 1 and rep.horizon == 12


@pytest.mark.checks("quantlite.ergodicity.ruin.ruin_check")
def test_ruin_check_gaussian_comparison_and_wilson_interval():
    """prob_ruin_gaussian: ruin under N(mean, sd^2) returns with the sample's mean and sd;
    the interval is Wilson (1927): centre (p + z^2/2n)/(1 + z^2/n), half z sqrt(p(1-p)/n +
    z^2/4n^2)/(1 + z^2/n), z = 1.96.

    Independent normal simulation with numpy (40,000 paths, own seed): the difference of two
    estimates has standard error sqrt(2 p (1 - p) / n); tolerance is four times that.
    """
    r = _two_point_returns()
    rep = ruin_mod.ruin_check(r, leverage=1.5, horizon=12, ruin_level=0.5, n_paths=40_000,
                              block_size=1, seed=3)
    rng = np.random.default_rng(99)
    sims = rng.normal(r.mean(), r.std(ddof=1), size=(40_000, 12))
    wealth = np.cumprod(1 + 1.5 * sims, axis=1)
    p_gauss = float(np.mean((wealth <= 0.5).any(axis=1)))
    se = math.sqrt(2 * max(p_gauss * (1 - p_gauss), 1e-4) / 40_000)
    assert rep.prob_ruin_gaussian == pytest.approx(p_gauss, abs=4 * se)
    n, p, z = 40_000, rep.prob_ruin, 1.959963984540054
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    assert rep.prob_ruin_lower == pytest.approx(centre - half, abs=1e-12)
    assert rep.prob_ruin_upper == pytest.approx(centre + half, abs=1e-12)


@pytest.mark.checks("quantlite.ergodicity.ruin.ruin_check")
def test_ruin_check_rejects_bad_input():
    """Documented ValueErrors: too few observations, NaN, constant, bad leverage and floor."""
    ok = _two_point_returns()
    for bad in (ok[:30], np.r_[ok, np.nan], np.full(100, 0.01)):
        with pytest.raises(ValueError):
            ruin_mod.ruin_check(bad)
    with pytest.raises(ValueError):
        ruin_mod.ruin_check(ok, leverage=0)
    with pytest.raises(ValueError):
        ruin_mod.ruin_check(ok, ruin_level=1.5)
    with pytest.raises(ValueError):
        ruin_mod.ruin_check(ok, block_size=500)
    clean = ruin_mod.ruin_check(np.r_[ok, np.nan], dropna=True, n_paths=200, seed=1, horizon=5)
    assert clean.n_obs == 100


@pytest.mark.checks("quantlite.ergodicity.ruin.RuinReport.summary")
def test_ruin_report_summary_quotes_the_numbers():
    """summary() quotes the leverage, growth rates, ruin probability and its interval."""
    rep = ruin_mod.ruin_check(_two_point_returns(), leverage=1.5, horizon=12, ruin_level=0.5,
                              n_paths=2000, block_size=1, seed=3)
    text = rep.summary()
    assert f"At 1.5x, the typical path grows at {rep.time_average_growth:+.1%} a year" in text
    assert f"{rep.prob_ruin:.1%} (95% interval {rep.prob_ruin_lower:.1%} to " in text
    assert "within 12 periods" in text and "2,000 bootstrap paths" in text
    assert f"Growth is highest at {rep.growth_optimal_leverage:.2f}x" in text


# ---------------------------------------------------------------------------------------
# instruments
# ---------------------------------------------------------------------------------------


def _bs(kind: str, s: float, k: float, t: float, r: float, sig: float) -> float:
    """Black-Scholes (1973) closed form, written independently with scipy's normal cdf."""
    d1 = (math.log(s / k) + (r + sig * sig / 2) * t) / (sig * math.sqrt(t))
    d2 = d1 - sig * math.sqrt(t)
    if kind == "call":
        return s * norm.cdf(d1) - k * math.exp(-r * t) * norm.cdf(d2)
    return k * math.exp(-r * t) * norm.cdf(-d2) - s * norm.cdf(-d1)


@pytest.mark.checks("quantlite.instruments.option_pricing.black_scholes_call",
                    "quantlite.instruments.option_pricing.black_scholes_put")
def test_black_scholes_prices_hull_and_parity():
    """Hull, Options Futures and Other Derivatives, Example 15.6: S=42, K=40, r=10%, sigma=20%,
    T=0.5 gives call 4.76 and put 0.81 (published to two decimals). Put-call parity:
    C - P = S - K e^{-rT}. At expiry the price is the intrinsic value.
    """
    c = op.black_scholes_call(42, 40, 0.5, 0.10, 0.20)
    p = op.black_scholes_put(42, 40, 0.5, 0.10, 0.20)
    assert c == pytest.approx(4.76, abs=0.005) and p == pytest.approx(0.81, abs=0.005)
    cases = [(100, 100, 1, 0.05, 0.2), (80, 100, 2, 0.01, 0.4), (120, 90, 0.25, 0.08, 0.3)]
    for s, k, t, r, sig in cases:
        cc = op.black_scholes_call(s, k, t, r, sig)
        pp = op.black_scholes_put(s, k, t, r, sig)
        assert cc - pp == pytest.approx(s - k * math.exp(-r * t), abs=1e-10)
        assert cc == pytest.approx(_bs("call", s, k, t, r, sig), abs=1e-12)
    assert op.black_scholes_call(110, 100, 0, 0.05, 0.2) == 10.0
    assert op.black_scholes_put(90, 100, 0, 0.05, 0.2) == 10.0
    assert op.black_scholes_call(90, 100, 0, 0.05, 0.2) == 0.0


@pytest.mark.checks("quantlite.instruments.option_pricing.black_scholes_greeks")
def test_black_scholes_greeks_hull_and_finite_differences():
    """Hull Example 19.x: S=49, K=50, r=5%, sigma=20%, T=20 weeks: call delta 0.522, gamma
    0.066, theta -4.31 per year, vega 12.1 per unit of volatility, rho 8.91 (published
    rounding gives the tolerances). Independent check: central finite differences of the
    closed-form price, step 1e-4 (error well under the 1e-5 relative tolerance).
    Put: delta = call delta - 1, theta and rho from differentiating put-call parity.
    """
    s, k, t, r, sig = 49.0, 50.0, 20 / 52, 0.05, 0.20
    g = op.black_scholes_greeks(s, k, t, r, sig, "call")
    assert g.delta == pytest.approx(0.522, abs=5e-4) and g.gamma == pytest.approx(0.066, abs=5e-4)
    assert g.theta == pytest.approx(-4.31, abs=5e-3) and g.vega == pytest.approx(12.1, abs=0.05)
    assert g.rho == pytest.approx(8.91, abs=5e-3)
    h = 1e-4
    for kind in ("call", "put"):
        gr = op.black_scholes_greeks(s, k, t, r, sig, kind)
        fd_delta = (_bs(kind, s + h, k, t, r, sig) - _bs(kind, s - h, k, t, r, sig)) / (2 * h)
        fd_gamma = (_bs(kind, s + h, k, t, r, sig) - 2 * _bs(kind, s, k, t, r, sig)
                    + _bs(kind, s - h, k, t, r, sig)) / h**2
        fd_vega = (_bs(kind, s, k, t, r, sig + h) - _bs(kind, s, k, t, r, sig - h)) / (2 * h)
        fd_theta = -(_bs(kind, s, k, t + h, r, sig) - _bs(kind, s, k, t - h, r, sig)) / (2 * h)
        fd_rho = (_bs(kind, s, k, t, r + h, sig) - _bs(kind, s, k, t, r - h, sig)) / (2 * h)
        assert gr.delta == pytest.approx(fd_delta, rel=1e-6)
        assert gr.gamma == pytest.approx(fd_gamma, rel=1e-4)
        assert gr.vega == pytest.approx(fd_vega, rel=1e-6)
        assert gr.theta == pytest.approx(fd_theta, rel=1e-6)
        assert gr.rho == pytest.approx(fd_rho, rel=1e-6)


@pytest.mark.checks("quantlite.instruments.option_pricing.black_scholes_greeks")
def test_black_scholes_greeks_at_expiry_have_unit_delta_in_the_money():
    """As T -> 0+, delta of an ITM call -> 1 and of an ITM put -> -1 (limit of N(d1))."""
    assert op.black_scholes_greeks(120, 100, 0.0, 0.05, 0.2, "call").delta == 1.0
    assert op.black_scholes_greeks(80, 100, 0.0, 0.05, 0.2, "put").delta == -1.0


@pytest.mark.checks("quantlite.instruments.option_pricing.black_scholes_greeks")
def test_black_scholes_greeks_unknown_option_type_raises():
    """An unknown option type is an error, not a put."""
    with pytest.raises(ValueError):
        op.black_scholes_greeks(100, 100, 1, 0.05, 0.2, "straddle")


def _price(face: float, c: float, y: float, years: int, m: int = 1) -> float:
    return sum(face * c / m / (1 + y / m) ** t for t in range(1, years * m + 1)) + (
        face / (1 + y / m) ** (years * m))


@pytest.mark.checks("quantlite.instruments.bond_pricing.bond_price")
def test_bond_price_sum_of_discounted_cash_flows():
    """Price = sum of coupons and principal discounted at the per-period rate (par = coupon
    rate gives price = face value; a zero-coupon bond gives face / (1 + y)^n).

    Hand: 100 face, 5% annual coupon, 6% yield, 3 years: 5/1.06 + 5/1.06^2 + 105/1.06^3.
    """
    hand = 5 / 1.06 + 5 / 1.06**2 + 105 / 1.06**3
    assert bp.bond_price(100, 0.05, 0.06, 3) == pytest.approx(hand, abs=1e-12)
    assert bp.bond_price(100, 0.05, 0.05, 7) == pytest.approx(100.0, abs=1e-10)
    assert bp.bond_price(100, 0.0, 0.04, 5) == pytest.approx(100 / 1.04**5, abs=1e-12)
    assert bp.bond_price(100, 0.06, 0.07, 4, 2) == pytest.approx(_price(100, 0.06, 0.07, 4, 2),
                                                                  abs=1e-10)
    assert bp.bond_price(100, 0.05, 0.0, 3) == pytest.approx(115.0, abs=1e-12)


@pytest.mark.checks("quantlite.instruments.bond_pricing.bond_duration")
def test_bond_duration_is_macaulay_in_years():
    """The function returns Macaulay duration in years (docstring): the present-value weighted
    average time of the cash flows. Independent closed form (Fabozzi), per period with coupon
    rate c and yield y per period: D = (1+y)/y - (1 + y + n (c - y)) / (c ((1+y)^n - 1) + y),
    divided by the payments per year. A zero-coupon bond has duration equal to its maturity, and
    modified duration -dP/dy / P equals Macaulay / (1 + y/m) (finite difference of an
    independent price).
    """
    def closed_form(c: float, y: float, years: int, m: int) -> float:
        n, cc, yy = years * m, c / m, y / m
        return ((1 + yy) / yy - (1 + yy + n * (cc - yy)) / (cc * ((1 + yy) ** n - 1) + yy)) / m

    for c, y, years, m in [(0.05, 0.06, 3, 1), (0.08, 0.05, 10, 2), (0.03, 0.07, 6, 4)]:
        assert bp.bond_duration(100, c, y, years, m) == pytest.approx(
            closed_form(c, y, years, m), abs=1e-10)
    assert bp.bond_duration(100, 0.0, 0.05, 5) == pytest.approx(5.0, abs=1e-10)
    c, y, years, m, h = 0.08, 0.05, 10, 2, 1e-6
    p0 = _price(100, c, y, years, m)
    modified = -(_price(100, c, y + h, years, m) - _price(100, c, y - h, years, m)) / (2 * h * p0)
    assert bp.bond_duration(100, c, y, years, m) == pytest.approx(modified * (1 + y / m), rel=1e-7)


@pytest.mark.checks("quantlite.instruments.bond_pricing.bond_yield_to_maturity")
def test_bond_yield_to_maturity_round_trip():
    """YTM is the discount rate that reprices the bond (docstring). Round trip from an
    independently computed price; the bisection stops at a price error of 1e-7, which moves the
    yield by less than 1e-8 for these bonds, so the tolerance is 1e-6.
    """
    for c, y, years, m in [(0.05, 0.06, 3, 1), (0.08, 0.02, 10, 2), (0.03, 0.30, 5, 4),
                           (0.0, 0.04, 8, 1)]:
        price = _price(100, c, y, years, m)
        assert bp.bond_yield_to_maturity(100, c, price, years, m) == pytest.approx(y, abs=1e-6)


@pytest.mark.checks("quantlite.instruments.bond_pricing.bond_yield_to_maturity")
def test_bond_yield_to_maturity_outside_zero_one():
    """The yield that reprices a bond is unique and may be negative."""
    price = _price(100, 0.05, -0.01, 3)
    assert bp.bond_yield_to_maturity(100, 0.05, price, 3) == pytest.approx(-0.01, abs=1e-6)


@pytest.mark.checks("quantlite.instruments.exotic_options.asian_option_arithmetic")
def test_asian_arithmetic_against_geometric_bound_and_moment_matching():
    """Arithmetic Asian price >= geometric Asian price (AM >= GM), and close to the
    lognormal moment-matching price (Levy 1992; Turnbull and Wakeman 1991), which uses the
    exact first two moments of the arithmetic average. Parity: C - P = e^{-rT}(E[A] - K) with
    E[A] exact. The average includes S0 (26 fixings at t = 0, T/25, ..., T), as the code does.

    S0 = K = 100, T = 1, r = 5%, sigma = 20%, 25 steps, 200,000 paths. Monte Carlo standard
    error of the price about 0.025; the moment-matching approximation is within about 0.02 of
    the exact price at this volatility, so tolerance is 0.12 (about 4 standard errors plus the
    approximation error). The parity tolerance is four standard errors of the sample mean.
    """
    s0, k, t, r, s, n, sims = 100.0, 100.0, 1.0, 0.05, 0.2, 25, 200_000
    ti = np.arange(n + 1) * t / n
    big_m = n + 1
    mean_log = math.log(s0) + (r - s * s / 2) * ti.mean()
    var_log = s * s / big_m**2 * np.minimum.outer(ti, ti).sum()
    d1 = (mean_log + var_log - math.log(k)) / math.sqrt(var_log)
    geo = math.exp(-r * t) * (math.exp(mean_log + var_log / 2) * norm.cdf(d1)
                              - k * norm.cdf(d1 - math.sqrt(var_log)))
    m1 = s0 * np.exp(r * ti).mean()
    expo = r * np.add.outer(ti, ti) + s * s * np.minimum.outer(ti, ti)
    m2 = s0**2 / big_m**2 * np.exp(expo).sum()
    v = math.log(m2 / m1**2)
    e1 = (math.log(m1 / k) + v / 2) / math.sqrt(v)
    levy = math.exp(-r * t) * (m1 * norm.cdf(e1) - k * norm.cdf(e1 - math.sqrt(v)))
    call = eo.asian_option_arithmetic(s0, k, t, r, s, "call", n, sims, rng_seed=1)
    put = eo.asian_option_arithmetic(s0, k, t, r, s, "put", n, sims, rng_seed=1)
    se_price = 0.025
    assert call > geo - 4 * se_price
    assert call == pytest.approx(levy, abs=0.12)
    se_parity = math.exp(-r * t) * math.sqrt((m2 - m1 * m1) / sims)
    assert call - put == pytest.approx(math.exp(-r * t) * (m1 - k), abs=4 * se_parity)
    assert geo < levy


@pytest.mark.checks("quantlite.instruments.exotic_options.barrier_option_knock_out")
def test_barrier_down_and_out_call_against_reiner_rubinstein():
    """Down-and-out call, continuous monitoring (Merton 1973; Reiner and Rubinstein 1991), for
    H <= K: c_do = c - c_di, with c_di = S (H/S)^{2 lam} N(y)
    - K e^{-rT} (H/S)^{2 lam - 2} N(y - s sqrt T),
    lam = (r + s^2/2)/s^2, y = ln(H^2 / (S K)) / (s sqrt T) + lam s sqrt T. The simulation
    monitors at 200 dates, so the barrier is shifted down by exp(-0.5826 s sqrt(dt)) (Broadie,
    Glasserman and Kou 1997). S = K = 100, H = 90, T = 1, r = 5%, s = 20%, 80,000 paths. Monte
    Carlo standard error about 0.05; tolerance 0.25 allows the residual of the shift correction.
    """
    s0, k, h, t, r, s, steps = 100.0, 100.0, 90.0, 1.0, 0.05, 0.2, 200
    h_eff = h * math.exp(-0.5826 * s * math.sqrt(t / steps))
    lam = (r + s * s / 2) / s**2
    sq = s * math.sqrt(t)
    y = math.log(h_eff**2 / (s0 * k)) / sq + lam * sq
    d1 = (math.log(s0 / k) + (r + s * s / 2) * t) / sq
    vanilla = s0 * norm.cdf(d1) - k * math.exp(-r * t) * norm.cdf(d1 - sq)
    c_di = (s0 * (h_eff / s0) ** (2 * lam) * norm.cdf(y)
            - k * math.exp(-r * t) * (h_eff / s0) ** (2 * lam - 2) * norm.cdf(y - sq))
    expected = vanilla - c_di
    got = eo.barrier_option_knock_out(s0, k, h, t, r, s, "call", "down-and-out", steps, 80_000,
                                      rng_seed=1)
    assert got == pytest.approx(expected, abs=0.25)
    assert got < vanilla - 1.0


@pytest.mark.checks("quantlite.instruments.exotic_options.barrier_option_knock_out")
def test_barrier_up_and_out_call_with_barrier_below_strike_is_worthless():
    """Up-and-out call with H = 105 below K = 110 and S0 = 100: any path ending above K has
    crossed H, so the option is worth exactly 0."""
    got = eo.barrier_option_knock_out(100, 110, 105, 1.0, 0.05, 0.2, "call", "up-and-out",
                                      steps=100, sims=5000, rng_seed=1)
    assert got == 0.0


# ---------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------


@pytest.mark.checks("quantlite.metrics.annualised_return",
                    "quantlite.metrics.annualised_volatility")
def test_metrics_annualised_return_and_volatility_by_hand():
    """Annualised return = (prod(1 + r))^(freq/n) - 1; volatility = sample sd (ddof 1) x sqrt(freq).

    Hand: [0.1, -0.1] at freq 2 gives (1.1 x 0.9)^1 - 1 = -0.01; [0.1, 0, -0.1] has sd 0.1.
    Empty input returns 0.0 (documented behaviour of the code).
    """
    assert qm.annualised_return([0.1, -0.1], freq=2) == pytest.approx(-0.01, abs=1e-15)
    assert qm.annualised_return([0.1, -0.1], freq=252) == pytest.approx(0.99**126 - 1, abs=1e-12)
    assert qm.annualised_volatility([0.1, 0.0, -0.1], freq=252) == pytest.approx(
        0.1 * math.sqrt(252), abs=1e-12)
    assert qm.annualised_volatility([0.1, 0.0, -0.1], freq=12) == pytest.approx(
        0.1 * math.sqrt(12), abs=1e-12)
    assert qm.annualised_return([]) == 0.0 and qm.annualised_volatility([]) == 0.0


@pytest.mark.checks("quantlite.metrics.sharpe_ratio")
def test_sharpe_ratio_is_mean_excess_over_sd_scaled_by_root_freq():
    """Sharpe (1994): (mean(r) - rf/freq) / sd(r) x sqrt(freq) for per-period returns."""
    rng = np.random.default_rng(2)
    r = rng.normal(0.0008, 0.01, 500)
    expected = (r.mean() - 0.02 / 252) / r.std(ddof=1) * math.sqrt(252)
    assert qm.sharpe_ratio(r, risk_free_rate=0.02, freq=252) == pytest.approx(expected, rel=1e-6)


@pytest.mark.checks("quantlite.metrics.sharpe_ratio")
def test_sharpe_ratio_zero_volatility_is_nan():
    """Docstring: 'nan if volatility is zero'."""
    assert math.isnan(qm.sharpe_ratio([0.01, 0.01, 0.01]))


@pytest.mark.checks("quantlite.metrics.max_drawdown")
def test_metrics_max_drawdown_by_hand():
    """Max drawdown = min over t of W_t / max(1, max_{s<=t} W_s) - 1 with W the wealth path.

    Hand: [0.1, -0.2, -0.1, 0.3]: wealth 1.1, 0.88, 0.792; peak 1.1; drawdown 0.792/1.1 - 1 =
    -0.28. A first-period loss counts against the starting value: [-0.1] gives -0.1.
    """
    assert qm.max_drawdown([0.1, -0.2, -0.1, 0.3]) == pytest.approx(-0.28, abs=1e-12)
    assert qm.max_drawdown([-0.1]) == pytest.approx(-0.1, abs=1e-15)
    assert qm.max_drawdown([0.1, 0.2]) == 0.0
    assert qm.max_drawdown([]) == 0.0


# ---------------------------------------------------------------------------------------
# monte_carlo
# ---------------------------------------------------------------------------------------


def _price_series(n: int = 60) -> pd.Series:
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.Series(100.0 + np.arange(n) * 0.5, index=idx)


def _capture_paths(mode: str, n_sims: int, noise_scale: float, seed: int = 4) -> np.ndarray:
    """Simulated price paths seen by the signal function at index 0, one row per simulation."""
    seen: list[np.ndarray] = []

    def sig(i: int, px: pd.Series) -> int:
        if i == 0:
            seen.append(px.to_numpy().copy())
        return 0

    mc.run_monte_carlo_sims(_price_series(), sig, n_sims=n_sims, noise_scale=noise_scale,
                            mode=mode, rng_seed=seed)
    return np.array(seen)


@pytest.mark.checks("quantlite.monte_carlo.run_monte_carlo_sims")
def test_run_monte_carlo_sims_perturb_and_replace_noise_scales():
    """'perturb': sim = base x (1 + e), e ~ N(0, noise_scale^2) independently per point.
    'replace': simple returns ~ N(0, noise_scale^2) from the first base price (docstring and
    code comment). 200 simulations; tolerance 3% on the standard deviation (relative standard
    error about 0.7%) and four standard errors on the mean.
    """
    base = _price_series().to_numpy()
    perturb = _capture_paths("perturb", 200, 0.02) / base - 1
    assert perturb.std(ddof=1) == pytest.approx(0.02, rel=0.03)
    assert perturb.mean() == pytest.approx(0.0, abs=4 * 0.02 / math.sqrt(perturb.size))
    replace = _capture_paths("replace", 200, 0.02)
    assert np.all(replace[:, 0] == base[0])
    rets = replace[:, 1:] / replace[:, :-1] - 1
    assert rets.std(ddof=1) == pytest.approx(0.02, rel=0.03)
    assert rets.mean() == pytest.approx(0.0, abs=4 * 0.02 / math.sqrt(rets.size))


@pytest.mark.checks("quantlite.monte_carlo.run_monte_carlo_sims")
def test_run_monte_carlo_sims_results_and_errors():
    """One backtest result per simulation; a signal that never trades ends at the initial
    capital of 10,000 (legacy engine default); same seed gives the same results; an unknown
    mode and a non-Series raise ValueError.
    """
    res = mc.run_monte_carlo_sims(_price_series(), lambda i, p: 0, n_sims=7, mode="gbm",
                                  rng_seed=1)
    assert len(res) == 7
    assert all(r["final_value"] == 10_000.0 and r["trades"] == [] for r in res)
    a = mc.run_monte_carlo_sims(_price_series(), lambda i, p: 1, n_sims=3, rng_seed=5)
    b = mc.run_monte_carlo_sims(_price_series(), lambda i, p: 1, n_sims=3, rng_seed=5)
    assert [r["final_value"] for r in a] == [r["final_value"] for r in b]
    with pytest.raises(ValueError):
        mc.run_monte_carlo_sims(_price_series(), lambda i, p: 0, n_sims=2, mode="bogus")
    with pytest.raises(ValueError):
        mc.run_monte_carlo_sims(_price_series().to_numpy(), lambda i, p: 0)  # type: ignore


@pytest.mark.checks("quantlite.monte_carlo.run_monte_carlo_sims")
def test_run_monte_carlo_sims_gbm_estimates_parameters_from_the_data():
    """'gbm' mode estimates the drift and volatility from the series' log returns and
    noise_scale multiplies the volatility: at noise_scale 1 the simulated log-return standard
    deviation is the data's, at 0.5 it is half, and the mean log return is the data's at both.
    200 paths of 59 steps; tolerance 3% on the standard deviation and four standard errors on
    the mean.
    """
    log_ret = np.diff(np.log(_price_series().to_numpy()))
    for scale in (1.0, 0.5):
        paths = _capture_paths("gbm", 200, scale)
        sim = np.diff(np.log(paths), axis=1)
        assert paths[:, 0].tolist() == [100.0] * 200
        assert sim.std(ddof=1) == pytest.approx(scale * log_ret.std(ddof=1), rel=0.03)
        assert sim.mean() == pytest.approx(
            log_ret.mean(), abs=4 * sim.std(ddof=1) / math.sqrt(sim.size))


@pytest.mark.checks("quantlite.monte_carlo.run_monte_carlo_sims")
def test_run_monte_carlo_sims_gbm_honours_noise_scale():
    """An argument that sets the noise scale should change the noise in every mode."""
    small = _capture_paths("gbm", 3, 0.01, seed=7)
    large = _capture_paths("gbm", 3, 0.5, seed=7)
    assert not np.allclose(small, large)


# ---------------------------------------------------------------------------------------
# risk.evt
# ---------------------------------------------------------------------------------------


@pytest.mark.checks("quantlite.risk.evt.fit_gpd")
def test_fit_gpd_recovers_known_parameters():
    """GPD(xi, sigma) exceedances over a threshold u are GPD(xi, sigma + xi u) (Pickands 1975;
    Balkema and de Haan 1974). 20,000 draws from xi = 0.3, sigma = 1 (losses = -returns):
    threshold 0 recovers (0.3, 1); threshold 1 gives scale 1.3 and an exceedance fraction
    (1 + 0.3)^(-1/0.3). MLE standard errors about (1 + xi)/sqrt(n_u) for the shape and 1.5
    sigma/sqrt(n_u) for the scale; tolerances are four times those.
    """
    loss = stats.genpareto.rvs(0.3, scale=1.0, size=20_000, random_state=11)
    fit0 = evt.fit_gpd(-loss, threshold=0.0)
    assert fit0.shape == pytest.approx(0.3, abs=4 * 1.3 / math.sqrt(20_000))
    assert fit0.scale == pytest.approx(1.0, abs=4 * 1.5 / math.sqrt(20_000))
    assert fit0.n_exceedances == 20_000 and fit0.n_total == 20_000 and fit0.threshold == 0.0
    fit1 = evt.fit_gpd(-loss, threshold=1.0)
    n1 = int(np.sum(loss > 1.0))
    assert fit1.n_exceedances == n1
    assert n1 / 20_000 == pytest.approx(1.3 ** (-1 / 0.3), abs=4 * 0.003)
    assert fit1.shape == pytest.approx(0.3, abs=4 * 1.3 / math.sqrt(n1))
    assert fit1.scale == pytest.approx(1.3, abs=4 * 1.5 * 1.3 / math.sqrt(n1))
    default = evt.fit_gpd(-loss)
    assert default.threshold == pytest.approx(np.percentile(loss, 95), rel=1e-12)
    assert default.n_exceedances == int(np.sum(loss > default.threshold))
    with pytest.raises(ValueError):
        evt.fit_gpd(-loss[:200], threshold=loss.max() - 1e-9)


@pytest.mark.checks("quantlite.risk.evt.fit_gev")
def test_fit_gev_gumbel_block_maxima():
    """Maxima of 365 unit exponentials are Gumbel with location ln 365 and scale 1 (xi = 0).

    2,000 blocks. Asymptotic MLE standard errors: location 1.1/sqrt(n) = 0.025, scale 0.78 /
    sqrt(n) = 0.017, shape about 0.03 (finite-block bias of order 1/365 is negligible);
    tolerances 0.10, 0.07 and 0.12.
    """
    maxima = np.random.default_rng(3).exponential(size=(2000, 365)).max(axis=1)
    fit = evt.fit_gev(maxima)
    assert fit.loc == pytest.approx(math.log(365), abs=0.10)
    assert fit.scale == pytest.approx(1.0, abs=0.07)
    assert fit.shape == pytest.approx(0.0, abs=0.12)
    with pytest.raises(ValueError):
        evt.fit_gev([1.0, 2.0, 3.0])


@pytest.mark.checks("quantlite.risk.evt.fit_gev")
def test_fit_gev_shape_follows_coles_sign_convention():
    """Coles (2001): G(x) = exp(-(1 + xi (x - mu)/sigma)^{-1/xi}); heavy tails have xi > 0.

    Data: 3,000 draws from the GEV with xi = 0.3, mu = 0, sigma = 1, generated through the
    inverse of that cdf, x = mu + sigma ((-ln u)^{-xi} - 1)/xi, so the sign is fixed by hand.
    MLE standard error of xi about 0.02; tolerance 0.08.
    """
    u = np.random.default_rng(5).random(3000)
    xi = 0.3
    x = ((-np.log(u)) ** (-xi) - 1) / xi
    assert evt.fit_gev(x).shape == pytest.approx(xi, abs=0.08)


@pytest.mark.checks("quantlite.risk.evt.hill_estimator")
def test_hill_estimator_on_exact_pareto_quantiles():
    """Hill (1975): 1/alpha_hat = mean_{i<=k} ln(X_(i) / X_(k+1)) over the k largest losses.

    Exact Pareto quantile grid with alpha = 2, n = 10,000: the i-th largest value has survival
    probability (i - 1/2)/n, so ln(X_(i)/X_(k+1)) = (1/alpha) ln((k + 1/2)/(i - 1/2)) and the
    estimate is alpha / mean_i ln((k + 1/2)/(i - 1/2)), written out by hand here. A seeded
    random Pareto(3) sample with k = 500 has standard error alpha / sqrt(k) = 0.13; tolerance
    four times that.
    """
    n, alpha, k = 10_000, 2.0, 200
    ranks = np.arange(1, n + 1)
    grid = ((ranks - 0.5) / n) ** (-1 / alpha)  # descending: rank 1 is the largest
    mean_log = math.fsum(math.log((k + 0.5) / (i - 0.5)) for i in range(1, k + 1)) / k
    est = evt.hill_estimator(-grid, k=k)
    assert est.k == k
    assert est.tail_index == pytest.approx(alpha / mean_log, rel=1e-9)
    assert est.tail_index == pytest.approx(alpha, rel=0.03)
    pareto = stats.pareto.rvs(3.0, size=20_000, random_state=7)
    est = evt.hill_estimator(-pareto, k=500)
    assert est.tail_index == pytest.approx(3.0, abs=4 * 3 / math.sqrt(500))
    assert evt.hill_estimator(-pareto).k == int(math.sqrt(20_000))


@pytest.mark.checks("quantlite.risk.evt.hill_estimator")
def test_hill_estimator_rejects_bad_k_and_non_tail_data():
    """k below 2 or not below n raises; an all-gain series (no positive losses) raises."""
    x = -stats.pareto.rvs(3.0, size=100, random_state=1)
    with pytest.raises(ValueError):
        evt.hill_estimator(x, k=1)
    with pytest.raises(ValueError):
        evt.hill_estimator(x, k=100)
    with pytest.raises(ValueError):
        evt.hill_estimator(np.abs(x), k=10)


@pytest.mark.checks("quantlite.risk.evt.peaks_over_threshold")
def test_peaks_over_threshold_returns_losses_above_threshold_and_matching_fit():
    """POT: losses above u (default the 90th percentile), with a GPD fitted to their excesses.

    BEHAVIOUR: the returned array holds the raw losses above u, not the excesses over u that
    fit_gpd fits, so the array and the GPD are on different scales (see report). The fit equals
    fit_gpd at the same threshold.
    """
    loss = stats.genpareto.rvs(0.2, scale=1.0, size=5000, random_state=2)
    exc, fit = evt.peaks_over_threshold(-loss)
    u = np.percentile(loss, 90)
    assert fit.threshold == pytest.approx(u, rel=1e-12)
    assert np.sort(exc) == pytest.approx(np.sort(loss[loss > u]), rel=1e-12)
    ref = evt.fit_gpd(-loss, threshold=u)
    assert fit.shape == pytest.approx(ref.shape, abs=1e-12)
    assert fit.scale == pytest.approx(ref.scale, abs=1e-12)
    assert fit.n_exceedances == len(exc)


@pytest.mark.checks("quantlite.risk.evt.return_level")
def test_return_level_against_gpd_quantile():
    """Return level x_m solves zeta P(L > x | L > u) = 1/m, with zeta = n_u / n and the GPD
    tail P(L > x | L > u) = (1 + xi (x - u)/sigma)^{-1/xi} (Coles 2001, eq. 4.12). Independent
    check through scipy's genpareto inverse survival function. Also the xi = 0 limit
    u + sigma ln(m zeta), and the n_obs override (zeta halves when n_obs doubles).
    """
    fit = GPDFit(shape=0.2, scale=1.0, threshold=2.0, n_exceedances=50, n_total=1000)
    zeta = 0.05
    for m in (100, 1000, 25_000):
        expected = 2.0 + stats.genpareto.isf(1 / (m * zeta), 0.2, scale=1.0)
        assert evt.return_level(fit, m) == pytest.approx(expected, rel=1e-12)
    expo = GPDFit(shape=0.0, scale=1.5, threshold=1.0, n_exceedances=50, n_total=1000)
    assert evt.return_level(expo, 400) == pytest.approx(1.0 + 1.5 * math.log(400 * 0.05),
                                                        rel=1e-12)
    assert evt.return_level(fit, 1000, n_obs=2000) == pytest.approx(
        2.0 + stats.genpareto.isf(1 / (1000 * 0.025), 0.2, scale=1.0), rel=1e-12)
    # and against the true quantile of the generating distribution
    loss = stats.genpareto.rvs(0.3, scale=1.0, size=40_000, random_state=3)
    gf = evt.fit_gpd(-loss, threshold=1.0)
    truth = stats.genpareto.isf(1 / 20_000, 0.3, scale=1.0)
    assert evt.return_level(gf, 20_000) == pytest.approx(truth, rel=0.15)


@pytest.mark.checks("quantlite.risk.evt.tail_risk_summary")
def test_tail_risk_summary_fields_match_their_definitions():
    """The summary bundles: GPD fit at the 95th percentile of losses, Hill with k = floor(sqrt n),
    historical VaR (percentile) and CVaR (mean of returns at or below VaR), the return level for
    m = 100 and the excess kurtosis. Each recomputed here with numpy and scipy. BEHAVIOUR: VaR and
    CVaR are negative returns, the return level a positive loss.
    """
    r = stats.t.rvs(3, size=2000, random_state=9) * 0.01
    s = evt.tail_risk_summary(r)
    loss = -r
    u = np.percentile(loss, 95)
    assert s.gpd_fit.threshold == pytest.approx(u, rel=1e-12)
    assert s.gpd_fit.n_exceedances == int(np.sum(loss > u)) and s.gpd_fit.n_total == 2000
    assert s.hill_estimate.k == int(math.sqrt(2000))
    for alpha, v, c in ((0.05, s.var_95, s.cvar_95), (0.01, s.var_99, s.cvar_99)):
        q = np.percentile(r, alpha * 100)
        assert v == pytest.approx(q, rel=1e-12)
        assert c == pytest.approx(r[r <= q].mean(), rel=1e-12)
    zeta = s.gpd_fit.n_exceedances / 2000
    expected = u + stats.genpareto.isf(1 / (100 * zeta), s.gpd_fit.shape, scale=s.gpd_fit.scale)
    assert s.return_level_100 == pytest.approx(expected, rel=1e-9)
    assert s.excess_kurtosis == pytest.approx(stats.kurtosis(r), rel=1e-12)
    assert s.var_95 < 0 < s.return_level_100


# ---------------------------------------------------------------------------------------
# risk.metrics
# ---------------------------------------------------------------------------------------


@pytest.mark.checks("quantlite.risk.metrics.value_at_risk")
def test_value_at_risk_historical_parametric_cornish_fisher():
    """Historical: the alpha-percentile with linear interpolation (Hyndman and Fan type 7).
    Hand: twenty values -0.10, -0.09, ..., 0.09 give -0.10 + 0.95 x 0.01 = -0.0905 at 5%.
    Parametric: mu + sigma z_alpha (sample sd, ddof 1). Cornish-Fisher (Cornish and Fisher 1937;
    Zangari 1996): z + (z^2-1) S/6 + (z^3-3z) K/24 - (2z^3-5z) S^2/36 with excess kurtosis K.
    A normal quantile grid has S = 0 and K close to 0, so all three agree at the normal quantile.
    """
    arr = np.arange(-10, 10) / 100
    assert rm.value_at_risk(arr, 0.05) == pytest.approx(-0.0905, abs=1e-12)
    g = 0.01 * normal_grid(5000) + 0.0003
    z = norm.ppf(0.01)
    mu, sd = g.mean(), g.std(ddof=1)
    assert rm.value_at_risk(g, 0.01, "parametric") == pytest.approx(mu + sd * z, abs=1e-12)
    assert rm.value_at_risk(g, 0.01) == pytest.approx(0.0003 + 0.01 * z, abs=2e-4)
    skewed = stats.skewnorm.rvs(4, size=3000, random_state=2) * 0.02
    sk, ku = stats.skew(skewed), stats.kurtosis(skewed)
    zcf = z + (z * z - 1) * sk / 6 + (z**3 - 3 * z) * ku / 24 - (2 * z**3 - 5 * z) * sk * sk / 36
    expected = skewed.mean() + skewed.std(ddof=1) * zcf
    assert rm.value_at_risk(skewed, 0.01, "cornish-fisher") == pytest.approx(expected, abs=1e-12)
    with pytest.raises(ValueError):
        rm.value_at_risk(arr, 0.05, "bogus")
    with pytest.raises(ValueError):
        rm.value_at_risk([0.1], 0.05)


@pytest.mark.checks("quantlite.risk.metrics.value_at_risk")
def test_value_at_risk_evt_matches_peaks_over_threshold():
    """EVT VaR (McNeil and Frey 2000): u + (sigma/xi)((n/n_u alpha)^{-xi} - 1) on the 90th
    percentile of losses, computed here with scipy; true quantile -0.0825 for the generator."""
    loss = stats.genpareto.rvs(0.05, scale=0.01, size=5000, random_state=2)
    u = np.percentile(loss, 90)
    xi, _, sigma = stats.genpareto.fit(loss[loss > u] - u, floc=0)
    n_u = int(np.sum(loss > u))
    pot = -(u + sigma / xi * ((5000 / n_u * 0.001) ** (-xi) - 1))
    truth = -stats.genpareto.ppf(1 - 0.001, 0.05, scale=0.01)
    assert pot == pytest.approx(truth, rel=0.15)  # the reference is itself accurate
    assert rm.value_at_risk(-loss, 0.001, "evt") == pytest.approx(pot, rel=0.05)


@pytest.mark.checks("quantlite.risk.metrics.cvar")
def test_cvar_normal_closed_form_and_hand():
    """Expected shortfall of a normal: mu - sigma phi(z_alpha)/alpha (Acerbi and Tasche 2002).

    On a 100,000-point normal quantile grid the historical value is within 5e-4 sigma of it.
    Hand: with twenty values -0.10..0.09 the 5% VaR is -0.0905 and only -0.10 lies below it.
    """
    g = 0.02 * normal_grid(100_000) + 0.001
    for a in (0.05, 0.01):
        z = norm.ppf(a)
        assert rm.cvar(g, a) == pytest.approx(0.001 - 0.02 * norm.pdf(z) / a, abs=1e-5)
    assert rm.cvar(np.arange(-10, 10) / 100, 0.05) == pytest.approx(-0.10, abs=1e-12)
    with pytest.raises(ValueError):
        rm.cvar([0.1])


@pytest.mark.checks("quantlite.risk.metrics.sortino_ratio")
def test_sortino_ratio_downside_deviation_over_all_periods():
    """Sortino = (mean r - T) / TDD, TDD = sqrt(sum min(r - T, 0)^2 / N) over all N periods.

    freq = 1 so that compounding of the mean plays no part.
    """
    r = np.array([0.03, -0.02, 0.01, -0.04, 0.05, 0.02, -0.01, 0.0])
    tdd = math.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    assert rm.sortino_ratio(r, 0.0, freq=1) == pytest.approx(r.mean() / tdd, rel=1e-9)


@pytest.mark.checks("quantlite.risk.metrics.sortino_ratio")
def test_sortino_ratio_numerator_is_arithmetic_mean_scaled():
    """All periods negative: the denominator uses every period, so only the numerator differs
    from the definition mean(excess) x freq / (TDD x sqrt(freq)) = mean(excess)/TDD x sqrt(freq)."""
    r = np.array([-0.001, -0.002, -0.0005, -0.0015] * 10)
    tdd = math.sqrt(np.mean(r**2))
    assert rm.sortino_ratio(r, 0.0, freq=252) == pytest.approx(
        r.mean() / tdd * math.sqrt(252), rel=1e-6)


@pytest.mark.checks("quantlite.risk.metrics.sortino_ratio")
def test_sortino_ratio_no_downside_is_infinite():
    """No period below the target: infinite (documented); empty input is NaN."""
    assert rm.sortino_ratio([0.01, 0.02, 0.03]) == math.inf
    assert math.isnan(rm.sortino_ratio([]))


@pytest.mark.checks("quantlite.risk.metrics.calmar_ratio")
def test_calmar_ratio_constant_returns_by_hand():
    """Calmar = annual compound return / |max drawdown| (Young 1991). For constant returns
    of -0.1% over 100 days the compound annual rate is 0.999^252 - 1 exactly and the drawdown is
    0.999^100 - 1, so the ratio is their quotient. No drawdown gives infinity (documented).
    """
    r = [-0.001] * 100
    expected = (0.999**252 - 1) / abs(0.999**100 - 1)
    assert rm.calmar_ratio(r) == pytest.approx(expected, rel=1e-10)
    assert rm.calmar_ratio([0.01, 0.02]) == math.inf
    assert math.isnan(rm.calmar_ratio([]))


@pytest.mark.checks("quantlite.risk.metrics.calmar_ratio")
def test_calmar_ratio_uses_compound_annual_return():
    """Young (1991): CAGR / max drawdown, CAGR = (prod(1 + r))^(freq/n) - 1."""
    r = np.random.default_rng(1).normal(0.0005, 0.01, 500)
    wealth = np.concatenate([[1.0], np.cumprod(1 + r)])
    mdd = float(np.min(wealth / np.maximum.accumulate(wealth) - 1))
    cagr = float(np.prod(1 + r) ** (252 / 500) - 1)
    assert rm.calmar_ratio(r) == pytest.approx(cagr / abs(mdd), rel=1e-6)


@pytest.mark.checks("quantlite.risk.metrics.max_drawdown_duration")
def test_max_drawdown_duration_by_hand():
    """Max drawdown from the wealth path including the starting value 1; duration is the number
    of periods from the peak to the trough (peak-to-trough, not time to recovery).

    Hand: [0.1, -0.2, -0.1, 0.3]: wealth 1.1, 0.88, 0.792, 1.0296; peak after period 1, trough
    after period 3, drawdown 0.792/1.1 - 1 = -0.28, duration 2 (indices 0 to 2 of the returns).
    A first-period loss counts: [-0.1, -0.1] gives -0.19 over 2 periods.
    """
    info = rm.max_drawdown_duration([0.1, -0.2, -0.1, 0.3])
    assert info.max_drawdown == pytest.approx(-0.28, abs=1e-12)
    assert info.duration == 2 and info.start_idx == 0 and info.end_idx == 2
    first = rm.max_drawdown_duration([-0.1, -0.1])
    assert first.max_drawdown == pytest.approx(-0.19, abs=1e-12) and first.duration == 2
    none = rm.max_drawdown_duration([0.1, 0.1])
    assert none.max_drawdown == 0.0 and none.duration == 0
    assert rm.max_drawdown_duration([]).max_drawdown == 0.0


@pytest.mark.checks("quantlite.risk.metrics.return_moments")
def test_return_moments_by_hand():
    """Mean; volatility = sample sd (ddof 1); skewness m3/m2^1.5 and excess kurtosis
    m4/m2^2 - 3 from the population central moments (scipy's defaults).

    Hand: [1, 2, 3, 4, 10]/100 has mean 0.04, m2 = 0.000904 ... computed below from the raw
    deviations rather than through any helper.
    """
    x = np.array([1, 2, 3, 4, 10]) / 100
    d = x - x.sum() / 5
    m2, m3, m4 = (d**2).sum() / 5, (d**3).sum() / 5, (d**4).sum() / 5
    mom = rm.return_moments(x)
    assert mom.mean == pytest.approx(0.04, abs=1e-15)
    assert mom.volatility == pytest.approx(math.sqrt((d**2).sum() / 4), abs=1e-15)
    assert mom.skewness == pytest.approx(m3 / m2**1.5, abs=1e-12)
    assert mom.kurtosis == pytest.approx(m4 / m2**2 - 3, abs=1e-12)
    with pytest.raises(ValueError):
        rm.return_moments([0.1, 0.2, 0.3])


@pytest.mark.checks("quantlite.risk.metrics.omega_ratio")
def test_omega_ratio_by_hand():
    """Omega (Keating and Shadwick 2002) = sum of gains above the threshold over sum of
    shortfalls below it. Hand: [0.02, -0.01, 0.03, -0.02]: threshold 0 gives 0.05/0.03; threshold
    0.01 gives gains 0.01 + 0.02 = 0.03 over shortfalls 0.02 + 0.03 = 0.05, i.e. 0.6.
    """
    r = [0.02, -0.01, 0.03, -0.02]
    assert rm.omega_ratio(r) == pytest.approx(0.05 / 0.03, abs=1e-12)
    assert rm.omega_ratio(r, threshold=0.01) == pytest.approx(0.6, abs=1e-12)
    assert rm.omega_ratio([0.01, 0.02]) == math.inf
    assert math.isnan(rm.omega_ratio([]))


@pytest.mark.checks("quantlite.risk.metrics.tail_ratio")
def test_tail_ratio_by_hand():
    """Tail ratio = |P_{100(1-alpha)} / P_{100 alpha}| (percentiles with linear interpolation).

    Hand: -5, -4, ..., 15 (21 values): 95th percentile at position 19 is 14, 5th at position
    1 is -4, ratio 3.5. Fewer than 2 observations gives NaN (documented).
    """
    r = np.arange(21) - 5
    assert rm.tail_ratio(r) == pytest.approx(3.5, abs=1e-12)
    assert rm.tail_ratio(0.01 * normal_grid(1000)) == pytest.approx(1.0, abs=1e-9)
    assert math.isnan(rm.tail_ratio([0.1]))


# ---------------------------------------------------------------------------------------
# risk.gaussian
# ---------------------------------------------------------------------------------------


@pytest.mark.checks("quantlite.risk.gaussian.versus_gaussian")
def test_versus_gaussian_var_and_cvar_against_normal_closed_forms():
    """'gaussian' is the normal model with the sample's mean and sd (ddof 1): VaR mu + sigma z,
    CVaR mu - sigma phi(z)/alpha (Acerbi and Tasche 2002). The data's number is the historical
    percentile and the mean of returns at or below it. On a 2,000-point normal quantile grid the
    ratio is within 2% of 1.
    """
    g = 0.012 * normal_grid(2000) + 0.0004
    mu, sd = g.mean(), g.std(ddof=1)
    for a in (0.05, 0.01):
        z = norm.ppf(a)
        v = rg.versus_gaussian(g, alpha=a, metric="var")
        assert v.gaussian == pytest.approx(mu + sd * z, abs=1e-12)
        assert v.fat_tail == pytest.approx(np.percentile(g, a * 100), abs=1e-12)
        assert v.ratio == pytest.approx(v.fat_tail / v.gaussian, abs=1e-12)
        assert v.ratio == pytest.approx(1.0, abs=0.02)
        c = rg.versus_gaussian(g, alpha=a, metric="cvar")
        assert c.gaussian == pytest.approx(mu - sd * norm.pdf(z) / a, abs=1e-12)
        tail = g[g <= np.percentile(g, a * 100)]
        assert c.fat_tail == pytest.approx(tail.mean(), abs=1e-12)
        assert c.ratio == pytest.approx(1.0, abs=0.02)
    out = rg.versus_gaussian(g)
    assert out.metric == "cvar" and out.alpha == 0.01 and out.n_obs == 2000
    assert out.skewness == pytest.approx(stats.skew(g), abs=1e-12)


@pytest.mark.checks("quantlite.risk.gaussian.versus_gaussian")
def test_versus_gaussian_sigma_move_and_worst_loss():
    """sigma_move: share of periods with |r - mean| >= k sd against 2 (1 - Phi(k)).
    worst_loss: mean of non-overlapping window minima (the most recent complete windows)
    against mu - sigma E[max of h standard normals]. Published constants for the expected
    maximum: 1/sqrt(pi) = 0.5642 for h = 2 and 1.5388 for h = 10 (Harter 1961).
    """
    r = stats.t.rvs(4, size=3000, random_state=3) * 0.01
    sm = rg.versus_gaussian(r, metric="sigma_move", k=2.5)
    mu, sd = r.mean(), r.std(ddof=1)
    assert sm.fat_tail == pytest.approx(np.sum(np.abs(r - mu) >= 2.5 * sd) / 3000, abs=1e-15)
    assert sm.gaussian == pytest.approx(2 * (1 - norm.cdf(2.5)), abs=1e-15)
    assert sm.ratio == pytest.approx(sm.fat_tail / sm.gaussian, abs=1e-12)
    r2 = r[:105]
    wl = rg.versus_gaussian(r2, metric="worst_loss", horizon=10)
    blocks = r2[5:].reshape(10, 10)  # the most recent 100 observations
    assert wl.fat_tail == pytest.approx(blocks.min(axis=1).mean(), abs=1e-15)
    assert wl.gaussian == pytest.approx(r2.mean() - r2.std(ddof=1) * 1.5388, abs=2e-5)
    w2 = rg.versus_gaussian(r2, metric="worst_loss", horizon=2)
    assert w2.gaussian == pytest.approx(r2.mean() - r2.std(ddof=1) / math.sqrt(math.pi), abs=1e-9)
    with pytest.raises(ValueError):
        rg.versus_gaussian(r2, metric="worst_loss", horizon=200)


@pytest.mark.checks("quantlite.risk.gaussian.versus_gaussian")
def test_versus_gaussian_validation_and_bootstrap_interval():
    """Documented ValueErrors (NaN without dropna, constant, unknown metric, alpha out of range,
    fewer than 30 observations) and a block-bootstrap interval that brackets the point value."""
    g = 0.01 * normal_grid(400)
    with pytest.raises(ValueError):
        rg.versus_gaussian(np.r_[g, np.nan])
    assert rg.versus_gaussian(np.r_[g, np.nan], dropna=True).n_obs == 400
    for kwargs in ({"metric": "bogus"}, {"alpha": 0.6}, {"alpha": 0.0}):
        with pytest.raises(ValueError):
            rg.versus_gaussian(g, **kwargs)
    with pytest.raises(ValueError):
        rg.versus_gaussian(np.full(100, 0.01))
    with pytest.raises(ValueError):
        rg.versus_gaussian(g[:20])
    ci = rg.versus_gaussian(g, alpha=0.05, metric="var", with_ci=True, n_bootstrap=100, seed=1)
    assert ci.ci_lower < ci.fat_tail < ci.ci_upper and ci.confidence == 0.95


@pytest.mark.checks("quantlite.risk.gaussian.versus_gaussian")
def test_versus_gaussian_small_tail_var_is_extreme_value_estimate():
    """With 5 observations in the 1% tail the data's VaR is documented as an extreme-value
    estimate: McNeil and Frey (2000) POT on the 90th percentile of losses, computed with scipy."""
    loss = stats.genpareto.rvs(0.05, scale=0.01, size=500, random_state=1)
    u = np.percentile(loss, 90)
    xi, _, sigma = stats.genpareto.fit(loss[loss > u] - u, floc=0)
    n_u = int(np.sum(loss > u))
    pot = -(u + sigma / xi * ((500 / n_u * 0.01) ** (-xi) - 1))
    out = rg.versus_gaussian(-loss, alpha=0.01, metric="var")
    assert out.method == "evt"
    assert out.fat_tail == pytest.approx(pot, rel=0.03)


@pytest.mark.checks("quantlite.risk.gaussian.VersusGaussian.summary")
def test_versus_gaussian_summary_quotes_the_numbers():
    """summary() quotes the data's and the normal model's number at the stated level, the
    verdict from the ratio, and the sample moments."""
    r = stats.t.rvs(3, size=2000, random_state=5) * 0.01
    out = rg.versus_gaussian(r, alpha=0.01, metric="cvar")
    text = out.summary()
    assert f"Your 99% CVaR (expected shortfall) is {out.fat_tail:.2%} per period." in text
    assert f"A normal model would have told you {out.gaussian:.2%}." in text
    assert f"{out.ratio:.1f}x" in text and "understates your tail" in text
    assert f"volatility {out.volatility:.2%} per period" in text
    s = rg.versus_gaussian(r, metric="sigma_move", k=3).summary()
    assert "standard deviations occurred in" in s


# ---------------------------------------------------------------------------------------
# New behaviour introduced with the fixes
# ---------------------------------------------------------------------------------------


def test_value_at_risk_evt_is_always_peaks_over_threshold_and_student_t_is_separate():
    """'evt' needs 10 exceedances and raises otherwise; 'student-t' is the fitted t quantile;
    alpha inside the body (at or above the exceedance fraction) raises; the xi -> 0 branch
    matches the exponential quantile u + sigma ln(N_u / (n alpha))."""
    rng = np.random.default_rng(5)
    r = -rng.exponential(0.01, size=4000)
    expected = -stats.expon.ppf(1 - 0.001, scale=0.01)
    assert rm.value_at_risk(r, 0.001, "evt") == pytest.approx(expected, rel=0.1)
    df, loc, scale = stats.t.fit(r)
    assert rm.value_at_risk(r, 0.01, "student-t") == pytest.approx(
        stats.t.ppf(0.01, df, loc=loc, scale=scale), abs=1e-12)
    with pytest.raises(ValueError, match="at least 10"):
        rm.value_at_risk(r[:50], 0.01, "evt")
    with pytest.raises(ValueError, match="body of the distribution"):
        rm.value_at_risk(r, 0.2, "evt")
    with pytest.raises(ValueError, match="student-t"):
        rm.value_at_risk(r, 0.01, "bogus")


def test_return_level_raises_inside_the_body_of_the_distribution():
    """With 25 exceedances in 500 observations the threshold is passed every 20 periods, so a
    return period of 10 lies in the body and 20 is the shortest supported."""
    fit = GPDFit(shape=0.2, scale=0.01, threshold=0.03, n_exceedances=25, n_total=500)
    with pytest.raises(ValueError, match="20"):
        evt.return_level(fit, 10)
    assert evt.return_level(fit, 20) == pytest.approx(0.03, abs=1e-12)
    assert evt.return_level(fit, 200) > 0.03


def test_bond_yield_to_maturity_raises_when_no_yield_matches():
    """A price above the value at -99% (or not positive) cannot be matched."""
    with pytest.raises(ValueError, match="No yield"):
        bp.bond_yield_to_maturity(100, 0.05, 1e9, 3)
    with pytest.raises(ValueError, match="No yield"):
        bp.bond_yield_to_maturity(100, 0.05, -5.0, 3)
    price = _price(100, 0.05, 1.5, 3)
    assert bp.bond_yield_to_maturity(100, 0.05, price, 3) == pytest.approx(1.5, abs=1e-6)


def test_bond_duration_accepts_fractional_maturity():
    """A fractional maturity gives the analytic Macaulay duration consistent with bond_price:
    (1 + y/m) times modified duration (finite difference of bond_price), in years."""
    for c, y, years, m in [(0.05, 0.06, 2.5, 1), (0.08, 0.05, 7.25, 2), (0.0, 0.04, 3.5, 1),
                           (0.05, 0.0001, 2.5, 1)]:
        h = 1e-6
        p0 = bp.bond_price(100, c, y, years, m)
        modified = -(bp.bond_price(100, c, y + h, years, m)
                     - bp.bond_price(100, c, y - h, years, m)) / (2 * h * p0)
        assert bp.bond_duration(100, c, y, years, m) == pytest.approx(
            modified * (1 + y / m), rel=1e-6)
    # the zero-rate branch is the limit of the general formula
    assert bp.bond_duration(100, 0.05, 0.0, 2.5) == pytest.approx(
        bp.bond_duration(100, 0.05, 1e-7, 2.5), rel=1e-6)
    assert bp.bond_duration(100, 0.05, 0.06, 5.0) == pytest.approx(
        bp.bond_duration(100, 0.05, 0.06, 5), abs=1e-12)


def test_black_scholes_greeks_at_expiry_and_option_type_cases():
    """At expiry delta is 1 for an in-the-money call, -1 for an in-the-money put, 0 out of the
    money and 0.5 (-0.5 for a put) at the money, the limit of N(d1) as T falls to zero; the
    option type is case-insensitive and others raise."""
    assert op.black_scholes_greeks(110, 100, 0, 0.01, 0.2, "call").delta == 1.0
    assert op.black_scholes_greeks(90, 100, 0, 0.01, 0.2, "call").delta == 0.0
    assert op.black_scholes_greeks(90, 100, 0, 0.01, 0.2, "put").delta == -1.0
    assert op.black_scholes_greeks(110, 100, 0, 0.01, 0.2, "put").delta == 0.0
    assert op.black_scholes_greeks(100, 100, 0, 0.01, 0.2, "call").delta == 0.5
    assert op.black_scholes_greeks(100, 100, 0, 0.01, 0.2, "put").delta == -0.5
    assert op.black_scholes_greeks(110, 100, 0, 0.01, 0.2, "call").gamma == 0.0
    assert op.black_scholes_greeks(110, 100, 1, 0.01, 0.2, "CALL").delta == pytest.approx(
        op.black_scholes_greeks(110, 100, 1, 0.01, 0.2, "call").delta)
    with pytest.raises(ValueError, match="straddle"):
        op.black_scholes_greeks(100, 100, 0, 0.01, 0.2, "straddle")


def test_run_monte_carlo_sims_validates_mode_and_gbm_input():
    """An unknown mode raises even with no simulations; gbm needs 3 positive prices."""
    with pytest.raises(ValueError, match="Unknown mode"):
        mc.run_monte_carlo_sims(_price_series(), lambda i, p: 0, n_sims=0, mode="bogus")
    with pytest.raises(ValueError, match="at least 3 prices"):
        mc.run_monte_carlo_sims(_price_series(2), lambda i, p: 0, n_sims=1, mode="gbm")
    with pytest.raises(ValueError, match="positive"):
        mc.run_monte_carlo_sims(_price_series(5) - 100.0, lambda i, p: 0, n_sims=1, mode="gbm")
    assert mc.run_monte_carlo_sims(_price_series(), lambda i, p: 0, n_sims=0) == []


def test_jump_models_default_paths_unchanged_and_compensated_removes_the_jump_drift():
    """compensated=False is the old path bit for bit (it equals compensated=True when there
    are no jumps); with jumps the two differ."""
    a = dg.merton_jump_diffusion(rng_seed=9)
    assert np.array_equal(a, dg.merton_jump_diffusion(rng_seed=9, compensated=False))
    assert np.array_equal(
        dg.merton_jump_diffusion(lamb=0.0, rng_seed=9),
        dg.merton_jump_diffusion(lamb=0.0, rng_seed=9, compensated=True))
    assert not np.array_equal(a, dg.merton_jump_diffusion(rng_seed=9, compensated=True))
    k = ft.kou_double_exponential_jump(rng_seed=9)
    assert np.array_equal(k, ft.kou_double_exponential_jump(rng_seed=9, compensated=False))
    assert not np.array_equal(k, ft.kou_double_exponential_jump(rng_seed=9, compensated=True))


def test_jump_model_and_regime_inputs_are_validated():
    """Kou needs eta2 > 0 and p in [0, 1]; the regime transition matrix must be row-stochastic."""
    with pytest.raises(ValueError, match="eta2"):
        ft.kou_double_exponential_jump(eta2=0.0)
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="p must"):
            ft.kou_double_exponential_jump(p=bad)
    params = [ft.RegimeParams(0.1, 0.1), ft.RegimeParams(-0.1, 0.3)]
    with pytest.raises(ValueError, match="sum to 1"):
        ft.regime_switching_gbm(params, np.array([[0.9, 0.2], [0.1, 0.9]]), n_steps=10)
    with pytest.raises(ValueError, match="negative"):
        ft.regime_switching_gbm(params, np.array([[1.1, -0.1], [0.1, 0.9]]), n_steps=10)
    prices, regimes = ft.regime_switching_gbm(
        params, np.array([[0.9, 0.1], [0.2, 0.8]]), n_steps=10, rng_seed=1)
    assert len(prices) == 11 and len(regimes) == 10


def test_skin_in_game_score_rejects_unequal_lengths():
    """The two series must cover the same periods."""
    with pytest.raises(ValueError, match="same periods"):
        af.skin_in_game_score([0.01] * 12, [0.01] * 10)
    assert af.skin_in_game_score([0.01, -0.02, 0.03], [0.01, -0.02, 0.03])["score"] > 0.9
