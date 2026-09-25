"""Tests for quantlite.volatility.garch."""

from __future__ import annotations

import math

import numpy as np
import pytest

from quantlite.volatility import (
    GARCHFit,
    arch_lm_test,
    fit_garch,
    ljung_box_test,
)

# True parameters in percentage units: unconditional variance is
# omega / (1 - alpha - beta) = 0.02 / 0.02 = 1, i.e. 1% daily vol.
TRUE_OMEGA = 0.02
TRUE_ALPHA = 0.08
TRUE_BETA = 0.90
TRUE_NU = 8.0


def _standard_t(rng: np.random.RandomState, nu: float, n: int) -> np.ndarray:
    """Unit-variance Student-t draws."""
    return rng.standard_t(nu, n) * math.sqrt((nu - 2.0) / nu)


def _simulate_garch(
    n: int,
    omega: float = TRUE_OMEGA,
    alpha: float = TRUE_ALPHA,
    beta: float = TRUE_BETA,
    gamma: float = 0.0,
    nu: float | None = TRUE_NU,
    seed: int = 5,
) -> np.ndarray:
    """Simulate GARCH or GJR returns independently of the library code.

    Percentage units internally; returns come back in return units.
    """
    rng = np.random.RandomState(seed)
    z = _standard_t(rng, nu, n) if nu is not None else rng.standard_normal(n)
    persistence = alpha + beta + gamma / 2.0
    s2 = omega / (1.0 - persistence)
    out = np.empty(n)
    for t in range(n):
        eps = math.sqrt(s2) * z[t]
        out[t] = eps
        shock = alpha + (gamma if eps < 0 else 0.0)
        s2 = omega + shock * eps**2 + beta * s2
    return out / 100.0


def _simulate_egarch(
    n: int,
    omega: float = 0.0,
    alpha: float = 0.15,
    gamma: float = -0.08,
    beta: float = 0.97,
    nu: float = TRUE_NU,
    seed: int = 5,
) -> np.ndarray:
    """Simulate EGARCH returns independently of the library code."""
    rng = np.random.RandomState(seed)
    z = _standard_t(rng, nu, n)
    e_abs_samples = np.abs(_standard_t(np.random.RandomState(999), nu, 200_000))
    e_abs = float(np.mean(e_abs_samples))
    log_s2 = omega / (1.0 - beta)
    out = np.empty(n)
    for t in range(n):
        s2 = math.exp(log_s2)
        out[t] = math.sqrt(s2) * z[t]
        log_s2 = omega + alpha * (abs(z[t]) - e_abs) + gamma * z[t] + beta * log_s2
    return out / 100.0


@pytest.fixture(scope="module")
def garch_returns() -> np.ndarray:
    return _simulate_garch(20_000)


@pytest.fixture(scope="module")
def garch_fit(garch_returns) -> GARCHFit:
    return fit_garch(garch_returns)


class TestParameterRecovery:
    def test_garch_t_recovers_parameters(self, garch_fit):
        assert garch_fit.converged
        assert garch_fit.params["alpha"] == pytest.approx(TRUE_ALPHA, abs=0.02)
        assert garch_fit.params["beta"] == pytest.approx(TRUE_BETA, abs=0.02)
        assert garch_fit.params["nu"] == pytest.approx(TRUE_NU, rel=0.30)
        assert garch_fit.persistence == pytest.approx(TRUE_ALPHA + TRUE_BETA, abs=0.02)

    def test_unconditional_vol_recovered(self, garch_fit):
        # True unconditional: 1% daily, annualised by sqrt(252).
        true_annual = 0.01 * math.sqrt(252)
        assert garch_fit.unconditional_vol == pytest.approx(true_annual, rel=0.10)

    def test_gjr_detects_leverage(self):
        returns = _simulate_garch(20_000, alpha=0.03, gamma=0.10, seed=9)
        fit = fit_garch(returns, model="gjr")
        assert fit.converged
        assert fit.params["gamma"] > 0.04  # asymmetry found
        assert fit.params["gamma"] == pytest.approx(0.10, abs=0.05)

    def test_egarch_recovers_persistence_and_sign(self):
        returns = _simulate_egarch(15_000, seed=21)
        fit = fit_garch(returns, model="egarch")
        assert fit.converged
        assert fit.params["beta"] == pytest.approx(0.97, abs=0.03)
        assert fit.params["gamma"] < 0  # bad news raises volatility

    def test_t_beats_normal_on_fat_tailed_data(self, garch_returns):
        fit_t = fit_garch(garch_returns, dist="t")
        fit_n = fit_garch(garch_returns, dist="normal")
        assert fit_t.loglik > fit_n.loglik
        assert fit_t.aic < fit_n.aic
        assert fit_t.params["nu"] < 15


class TestFitProperties:
    def test_conditional_volatility_shape_and_positivity(self, garch_fit, garch_returns):
        assert len(garch_fit.conditional_volatility) == len(garch_returns)
        assert (garch_fit.conditional_volatility > 0).all()

    def test_standardised_residuals_are_standardised(self, garch_fit):
        z = garch_fit.standardised_residuals
        assert float(np.std(z)) == pytest.approx(1.0, abs=0.05)
        assert float(np.mean(z)) == pytest.approx(0.0, abs=0.05)

    def test_half_life_matches_persistence(self, garch_fit):
        expected = math.log(0.5) / math.log(garch_fit.persistence)
        assert garch_fit.half_life == pytest.approx(expected)

    def test_diagnostics_pass_on_wellspecified_model(self, garch_fit):
        diag = garch_fit.diagnostics()
        # The model is correctly specified, so no leftover clustering.
        assert diag["ljung_box_pvalue"] > 0.01
        assert diag["max_abs_residual"] > 0


class TestForecast:
    def test_reverts_to_unconditional(self, garch_fit):
        vols = garch_fit.forecast(horizon=500)
        assert len(vols) == 500
        assert vols[-1] == pytest.approx(garch_fit.unconditional_vol, rel=0.02)

    def test_monotone_towards_long_run(self, garch_fit):
        vols = garch_fit.forecast(horizon=100)
        gaps = np.abs(vols - garch_fit.unconditional_vol)
        assert (np.diff(gaps) <= 1e-12).all()  # gap shrinks every step

    def test_bad_horizon_raises(self, garch_fit):
        with pytest.raises(ValueError, match="horizon"):
            garch_fit.forecast(horizon=0)

    def test_egarch_forecast_is_seeded_and_positive(self):
        returns = _simulate_egarch(5_000, seed=3)
        fit = fit_garch(returns, model="egarch")
        a = fit.forecast(horizon=10, n_paths=2_000, seed=42)
        b = fit.forecast(horizon=10, n_paths=2_000, seed=42)
        assert np.array_equal(a, b)
        assert (a > 0).all()


class TestSimulateAndVar:
    def test_simulate_shapes_and_determinism(self, garch_fit):
        paths = garch_fit.simulate(n_periods=252, n_paths=8, seed=11)
        assert paths.shape == (8, 252)
        again = garch_fit.simulate(n_periods=252, n_paths=8, seed=11)
        assert np.array_equal(paths, again)

    def test_simulated_vol_matches_unconditional(self, garch_fit):
        paths = garch_fit.simulate(n_periods=252, n_paths=400, seed=13)
        realised = float(np.std(paths, ddof=1)) * math.sqrt(252)
        assert realised == pytest.approx(garch_fit.unconditional_vol, rel=0.15)

    def test_bad_simulate_args_raise(self, garch_fit):
        with pytest.raises(ValueError, match="n_periods"):
            garch_fit.simulate(n_periods=0)
        with pytest.raises(ValueError, match="n_paths"):
            garch_fit.simulate(n_periods=10, n_paths=0)

    def test_forecast_var_is_a_sensible_loss(self, garch_fit):
        var_5 = garch_fit.forecast_var(alpha=0.05)
        var_1 = garch_fit.forecast_var(alpha=0.01)
        assert var_5 < 0
        assert var_1 < var_5  # deeper tail, bigger loss

    def test_forecast_var_bad_alpha_raises(self, garch_fit):
        with pytest.raises(ValueError, match="alpha"):
            garch_fit.forecast_var(alpha=1.5)


class TestInputValidation:
    def test_too_few_observations_raise(self):
        with pytest.raises(ValueError, match="at least 50"):
            fit_garch(np.random.RandomState(0).normal(0, 0.01, 30))

    def test_nan_raises_with_position(self):
        returns = _simulate_garch(300)
        returns[17] = np.nan
        with pytest.raises(ValueError, match=r"NaN.*17"):
            fit_garch(returns)

    def test_constant_returns_raise(self):
        with pytest.raises(ValueError, match="constant"):
            fit_garch(np.full(300, 0.001))

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="unknown model"):
            fit_garch(_simulate_garch(300), model="magic")

    def test_unknown_dist_raises(self):
        with pytest.raises(ValueError, match="unknown dist"):
            fit_garch(_simulate_garch(300), dist="cauchy")

    def test_short_sample_carries_a_note(self):
        fit = fit_garch(_simulate_garch(120, seed=2))
        assert any("observations" in note for note in fit.notes)

    def test_two_dimensional_input_raises(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            fit_garch(np.zeros((10, 10)))


class TestDiagnosticTests:
    def test_arch_lm_detects_clustering(self, garch_returns):
        stat, pvalue = arch_lm_test(garch_returns[:5000])
        assert pvalue < 0.01

    def test_arch_lm_passes_iid_data(self):
        # Any single draw can produce a small p-value by chance, so test
        # the behaviour across seeds: under the null the median p-value
        # should be comfortably large.
        pvalues = []
        for seed in range(10):
            rng = np.random.RandomState(seed)
            _, pvalue = arch_lm_test(rng.normal(0, 0.01, 5000))
            pvalues.append(pvalue)
        assert float(np.median(pvalues)) > 0.10

    def test_ljung_box_passes_iid_data(self):
        rng = np.random.RandomState(8)
        stat, pvalue = ljung_box_test(rng.normal(0, 1, 5000))
        assert pvalue > 0.05

    def test_ljung_box_detects_autocorrelation(self):
        rng = np.random.RandomState(15)
        noise = rng.normal(0, 1, 5000)
        ar = np.empty(5000)
        ar[0] = noise[0]
        for t in range(1, 5000):
            ar[t] = 0.5 * ar[t - 1] + noise[t]
        stat, pvalue = ljung_box_test(ar)
        assert pvalue < 0.01

    def test_diagnostic_input_validation(self):
        with pytest.raises(ValueError, match="lags"):
            arch_lm_test(np.random.RandomState(0).normal(0, 1, 100), lags=0)
        with pytest.raises(ValueError, match="constant"):
            ljung_box_test(np.full(100, 2.0))


class TestVarianceTargetingToggle:
    def test_free_omega_close_to_targeted(self, garch_returns):
        targeted = fit_garch(garch_returns)
        free = fit_garch(garch_returns, variance_targeting=False)
        assert free.converged
        assert free.params["omega"] == pytest.approx(targeted.params["omega"], rel=0.5)
        assert free.persistence == pytest.approx(targeted.persistence, abs=0.03)
