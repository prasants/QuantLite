"""Tests for quantlite.volatility.dcc."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quantlite.volatility import DCCFit, fit_dcc
from quantlite.volatility.dcc import _correlation_path

RBAR = np.array([[1.0, 0.4, 0.2], [0.4, 1.0, 0.3], [0.2, 0.3, 1.0]])


def simulate_dcc(t_len, rbar, a, b, seed, nu=None):
    """GARCH(1,1) marginals with DCC correlation, in return units."""
    rng = np.random.default_rng(seed)
    n = rbar.shape[0]
    omega, alpha, beta = 0.02, 0.08, 0.90
    q = rbar.copy()
    s2 = np.full(n, omega / (1 - alpha - beta))
    out = np.empty((t_len, n))
    for t in range(t_len):
        d = 1 / np.sqrt(np.diag(q))
        e = rng.multivariate_normal(np.zeros(n), q * np.outer(d, d))
        if nu is not None:
            e = e * math.sqrt((nu - 2) / nu) / math.sqrt(rng.chisquare(nu) / nu)
        eps = np.sqrt(s2) * e
        out[t] = eps / 100.0
        q = (1 - a - b) * rbar + a * np.outer(e, e) + b * q
        s2 = omega + alpha * eps**2 + beta * s2
    return out


@pytest.fixture(scope="module")
def dynamic():
    x = simulate_dcc(4000, RBAR, 0.05, 0.93, seed=1)
    return pd.DataFrame(x, columns=["a", "b", "c"]), fit_dcc(x, dist="normal")


@pytest.fixture(scope="module")
def constant():
    return fit_dcc(simulate_dcc(3000, RBAR, 0.0, 0.0, seed=3), dist="normal")


@pytest.fixture(scope="module")
def crisis():
    rng = np.random.default_rng(11)
    n = 2520
    mask = np.zeros(n, bool)
    for s in (600, 1500, 2200):
        mask[s:s + 60] = True
    rows = [rng.multivariate_normal([0.0003, 0.0003], np.array([[1, r], [r, 1]]) * v**2)
            for r, v in ((0.8, 0.025) if c else (0.2, 0.01) for c in mask)]
    df = pd.DataFrame(rows, columns=["equities", "credit"], index=pd.bdate_range("2016-01-04", periods=n))
    return df, mask, fit_dcc(df)


class TestEstimation:
    def test_recovers_known_parameters(self, dynamic):
        _, fit = dynamic
        assert fit.a == pytest.approx(0.05, abs=0.02)
        assert fit.b == pytest.approx(0.93, abs=0.03)
        assert fit.persistence < 1.0
        assert fit.constant_correlation_pvalue < 1e-6
        assert fit.converged

    def test_constant_correlation_is_not_dressed_up(self, constant):
        assert constant.a < 0.01
        assert constant.constant_correlation_pvalue > 0.05
        assert "little evidence that correlations move" in constant.summary()

    def test_constant_model_path_is_the_average(self):
        z = np.random.default_rng(0).normal(size=(300, 3))
        qbar = z.T @ z / 300
        r, _ = _correlation_path(z, qbar, 0.0, 0.0)
        d = 1 / np.sqrt(np.diag(qbar))
        assert np.allclose(r, qbar * np.outer(d, d), atol=1e-12)

    def test_vectorised_path_matches_the_recursion(self):
        z = np.random.default_rng(1).normal(size=(400, 3))
        qbar = z.T @ z / 400
        fast, next_q = _correlation_path(z, qbar, 0.06, 0.9)
        q = qbar.copy()
        for t in range(400):
            d = 1 / np.sqrt(np.diag(q))
            assert np.allclose(fast[t], q * np.outer(d, d), atol=1e-12)
            q = 0.04 * qbar + 0.06 * np.outer(z[t], z[t]) + 0.9 * q
        assert np.allclose(next_q, q, atol=1e-12)

    def test_fat_tailed_student_t_marginals(self):
        fit = fit_dcc(simulate_dcc(3000, RBAR, 0.04, 0.94, seed=5, nu=6))
        assert all(m.dist == "t" for m in fit.marginals)
        assert fit.a == pytest.approx(0.04, abs=0.025)

    def test_correlations_are_valid_matrices(self, dynamic):
        _, fit = dynamic
        r = fit.conditional_correlation
        assert np.allclose(np.einsum("tii->ti", r), 1.0)
        assert np.allclose(r, np.transpose(r, (0, 2, 1)))
        assert (np.linalg.eigvalsh(r) > 0).all()


class TestNames:
    def test_dataframe_columns_become_names(self, crisis):
        _, _, fit = crisis
        assert fit.names == ("equities", "credit")

    def test_arrays_get_default_names(self, dynamic):
        _, fit = dynamic
        assert fit.names == ("asset_0", "asset_1", "asset_2")


class TestDates:
    def test_dataframe_index_is_kept(self, crisis):
        df, _, fit = crisis
        assert fit.dates.equals(df.index)
        worst = fit.dates[fit.stress_periods()]
        assert len(worst) == fit.stress_periods().sum()

    def test_arrays_have_no_dates(self, dynamic):
        _, fit = dynamic
        assert fit.dates is None

    def test_dropna_drops_the_matching_dates(self):
        idx = pd.bdate_range("2020-01-01", periods=400)
        df = pd.DataFrame(np.random.default_rng(0).normal(0, 0.01, (400, 2)), columns=["x", "y"], index=idx)
        df.iloc[9, 0] = np.nan
        fit = fit_dcc(df, dropna=True)
        assert len(fit.dates) == fit.n_obs == 399
        assert idx[9] not in fit.dates


class TestValidation:
    def test_repeated_names(self):
        x = np.random.default_rng(0).normal(0, 0.01, (300, 2))
        df = pd.DataFrame(x, columns=["spy", "spy"])
        with pytest.raises(ValueError, match="unique.*'spy'"):
            fit_dcc(df)

    def test_one_asset_points_to_fit_garch(self):
        with pytest.raises(ValueError, match="use fit_garch"):
            fit_dcc(np.random.default_rng(0).normal(0, 0.01, (300, 1)))

    def test_one_dimensional_input(self):
        with pytest.raises(ValueError, match="two-dimensional"):
            fit_dcc(np.random.default_rng(0).normal(0, 0.01, 300))

    def test_too_many_assets(self):
        with pytest.raises(ValueError, match="more than 30"):
            fit_dcc(np.random.default_rng(0).normal(0, 0.01, (300, 31)))

    def test_too_few_observations(self):
        with pytest.raises(ValueError, match="too few"):
            fit_dcc(np.random.default_rng(0).normal(0, 0.01, (99, 2)))

    def test_nan_needs_explicit_dropna(self):
        x = np.random.default_rng(0).normal(0, 0.01, (400, 2))
        x[7, 1] = np.nan
        with pytest.raises(ValueError, match="first at row 7"):
            fit_dcc(x)
        assert fit_dcc(x, dropna=True).n_obs == 399

    def test_non_finite(self):
        x = np.random.default_rng(0).normal(0, 0.01, (400, 2))
        x[3, 0] = np.inf
        with pytest.raises(ValueError, match="non-finite"):
            fit_dcc(x)

    def test_constant_column_is_named(self):
        df = pd.DataFrame({"x": np.random.default_rng(0).normal(0, 0.01, 300), "cash": 0.0001})
        with pytest.raises(ValueError, match="'cash' has constant returns"):
            fit_dcc(df)

    def test_duplicate_asset_is_named(self):
        x = np.random.default_rng(0).normal(0, 0.01, 400)
        df = pd.DataFrame({"spy": x, "voo": x, "gld": np.random.default_rng(1).normal(0, 0.01, 400)})
        with pytest.raises(ValueError, match="'spy' and 'voo' are almost perfectly correlated"):
            fit_dcc(df)

    def test_short_sample_is_noted(self):
        fit = fit_dcc(simulate_dcc(300, RBAR[:2, :2], 0.03, 0.9, seed=8), dist="normal")
        assert any("short for correlation dynamics" in n for n in fit.notes)


class TestUse:
    def test_correlation_by_name_and_index(self, crisis):
        _, _, fit = crisis
        by_name = fit.correlation("equities", "credit")
        assert np.array_equal(by_name, fit.correlation(0, 1))
        assert np.array_equal(by_name, fit.correlation("credit", "equities"))
        assert len(by_name) == fit.n_obs

    @pytest.mark.parametrize(("args", "error"), [(("equities", "equities"), ValueError),
                                                 (("equities", "gold"), KeyError),
                                                 ((0, 5), IndexError)])
    def test_bad_pairs(self, crisis, args, error):
        _, _, fit = crisis
        with pytest.raises(error):
            fit.correlation(*args)

    def test_correlations_rise_in_the_crisis(self, crisis):
        _, mask, fit = crisis
        path = fit.correlation(0, 1)
        assert path[mask].mean() > path[~mask].mean() + 0.2

    def test_portfolio_volatility_matches_hand_computation(self, dynamic):
        _, fit = dynamic
        w = np.array([0.5, 0.3, 0.2])
        t = 1234
        h = np.outer(fit.conditional_volatility[t], fit.conditional_volatility[t]) * fit.conditional_correlation[t]
        assert fit.portfolio_volatility(w)[t] == pytest.approx(math.sqrt(w @ h @ w), rel=1e-12)

    def test_dynamic_correlation_raises_crisis_risk(self, crisis):
        _, mask, fit = crisis
        w = {"equities": 0.5, "credit": 0.5}
        dyn = fit.portfolio_volatility(w)
        avg = fit.portfolio_volatility(w, correlation="constant")
        assert dyn[mask].mean() > avg[mask].mean()

    def test_constant_option_is_the_constant_correlation_model(self, dynamic):
        _, fit = dynamic
        w = np.array([0.5, 0.3, 0.2])
        t = 77
        h = np.outer(fit.conditional_volatility[t], fit.conditional_volatility[t]) * fit.long_run_correlation
        assert fit.portfolio_volatility(w, correlation="constant")[t] == pytest.approx(math.sqrt(w @ h @ w), rel=1e-12)

    def test_no_dynamics_means_dynamic_equals_constant(self, constant):
        w = [0.4, 0.4, 0.2]
        assert np.allclose(constant.portfolio_volatility(w), constant.portfolio_volatility(w, correlation="constant"))

    def test_long_run_correlation_is_that_of_the_standardised_returns(self, dynamic):
        _, fit = dynamic
        z = np.column_stack([m.standardised_residuals for m in fit.marginals])
        q = z.T @ z / len(z)
        d = 1 / np.sqrt(np.diag(q))
        assert np.allclose(fit.long_run_correlation, q * np.outer(d, d), atol=1e-12)
        assert np.allclose(np.diag(fit.long_run_correlation), 1.0)

    def test_weight_validation(self, crisis):
        _, _, fit = crisis
        with pytest.raises(ValueError, match="one entry per asset"):
            fit.portfolio_volatility([1.0])
        with pytest.raises(KeyError, match="unknown assets"):
            fit.portfolio_volatility({"gold": 1.0})
        with pytest.raises(ValueError, match="'dynamic' or 'constant'"):
            fit.portfolio_volatility([0.5, 0.5], correlation="average")
        with pytest.raises(ValueError, match="finite"):
            fit.portfolio_volatility([0.5, np.nan])

    def test_stress_periods_and_correlation(self, crisis):
        _, _, fit = crisis
        worst = fit.stress_periods(0.05)
        assert worst.mean() == pytest.approx(0.05, abs=0.002)
        overall, stressed = fit.stress_correlation()
        assert stressed > overall
        with pytest.raises(ValueError, match="quantile"):
            fit.stress_periods(0.6)

    def test_forecast_reverts_to_the_average(self, dynamic):
        _, fit = dynamic
        fc = fit.forecast(2000)
        assert fc["correlation"].shape == (2000, 3, 3)
        assert fc["volatility"].shape == (2000, 3)
        assert np.allclose(fc["correlation"][-1], fit.long_run_correlation, atol=1e-3)
        d = 1 / np.sqrt(np.diag(fit._next_q))
        assert np.allclose(fc["correlation"][0], fit._next_q * np.outer(d, d))
        with pytest.raises(ValueError, match="horizon"):
            fit.forecast(0)


class TestResult:
    def test_explain(self, crisis):
        _, _, fit = crisis
        text = fit.explain()
        assert text.startswith("DCC fitted to 2 assets")
        assert "Correlations move" in text and "worst 5% of days" in text

    def test_frozen(self, crisis):
        _, _, fit = crisis
        with pytest.raises(AttributeError):
            fit.a = 0.0

    def test_notebook_rendering(self, crisis):
        _, _, fit = crisis
        html = fit._repr_html_()
        assert "DCCFit" in html and "long_run_correlation" in html
        assert "_next_q" not in html

    def test_accessor(self, crisis):
        import quantlite.accessor  # noqa: F401

        df, _, _ = crisis
        assert isinstance(df.iloc[-600:].ql.dcc(), DCCFit)


class TestChart:
    def test_pair_chart_with_dates(self, crisis):
        from quantlite.viz.volatility import plot_conditional_correlation

        df, _, fit = crisis
        fig, ax = plot_conditional_correlation(fit, dates=df.index)
        texts = " ".join(t.get_text() for t in ax.texts)
        assert "average" in texts and "worst 5% of days" in texts
        assert ax.get_legend() is None
        plt.close(fig)

    def test_uses_the_fits_own_dates(self, crisis):
        from matplotlib.dates import num2date

        from quantlite.viz.volatility import plot_conditional_correlation

        df, _, fit = crisis
        fig, ax = plot_conditional_correlation(fit)
        first_x = ax.lines[0].get_xdata()[0]
        assert pd.Timestamp(num2date(first_x) if isinstance(first_x, float) else first_x).date() == df.index[0].date()
        plt.close(fig)

    def test_average_pairwise_default_for_three_assets(self, dynamic):
        from quantlite.viz.volatility import plot_conditional_correlation

        _, fit = dynamic
        fig, ax = plot_conditional_correlation(fit)
        assert "average pairwise correlation" in ax.get_title(loc="left")
        plt.close(fig)

    def test_chart_validation(self, crisis):
        from quantlite.viz.volatility import plot_conditional_correlation

        _, _, fit = crisis
        with pytest.raises(ValueError, match="both assets"):
            plot_conditional_correlation(fit, first="equities")
        with pytest.raises(ValueError, match="dates"):
            plot_conditional_correlation(fit, dates=np.arange(10))
