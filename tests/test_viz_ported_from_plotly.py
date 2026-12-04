"""Tests for the charts that existed only in the removed Plotly backend.

Eight charts had no matplotlib version when the Plotly backend was
removed in 1.12: VaR comparison, Q-Q, GPD fit, Hill, risk bullets,
weight comparison, HRP dendrogram, and changepoints. They were ported
to matplotlib before the removal, so no chart was lost. These tests
hold them to the checkable parts of the house style, and check that
every former ``backend="plotly"`` entry point refuses clearly.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import inspect
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from quantlite.datasets import load


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def returns():
    return load("four_assets", returns=True)


def _no_layout_warnings(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        return fn(*args, **kwargs)


def _texts(ax):
    return [t.get_text() for t in ax.texts]


def _no_legend(fig):
    assert all(ax.get_legend() is None for ax in fig.axes), "chart uses a legend; label directly"


class TestRiskCharts:
    def test_var_comparison(self, returns):
        from quantlite.risk.metrics import cvar, value_at_risk
        from quantlite.viz.risk import plot_var_comparison

        c = returns["crypto"].to_numpy()
        fig, ax = _no_layout_warnings(plot_var_comparison, c, alpha=0.01)
        assert isinstance(fig, Figure)
        _no_legend(fig)
        widths = sorted(round(p.get_width(), 10) for p in ax.patches)
        expected = sorted(round(abs(value_at_risk(c, alpha=0.01, method=m)), 10)
                          for m in ["historical", "parametric", "cornish-fisher", "evt"])
        assert widths == expected
        # The CVaR does not depend on the VaR method: one line, one label,
        # inside the axes (the Plotly version repeated it per method).
        tail = abs(cvar(c, alpha=0.01))
        label = [t for t in ax.texts if "historical CVaR" in t.get_text()]
        assert len(label) == 1 and f"{tail:.2%}" in label[0].get_text()
        assert ax.get_ylim()[0] <= label[0].get_position()[1] <= ax.get_ylim()[1]
        assert not any(g.get_visible() for g in ax.yaxis.get_gridlines())

    def test_var_comparison_custom_methods(self, returns):
        from quantlite.viz.risk import plot_var_comparison

        _, ax = plot_var_comparison(returns["equity"].to_numpy(), methods=["historical", "parametric"])
        assert len(ax.patches) == 2

    def test_qq_flags_tail_points(self, returns):
        from quantlite.viz.risk import plot_qq

        fig, ax = _no_layout_warnings(plot_qq, returns["crypto"].to_numpy())
        _no_legend(fig)
        assert any("far from the line" in t for t in _texts(ax))

    def test_qq_student_t_needs_shape(self, returns):
        from quantlite.viz.risk import plot_qq

        fig, _ = plot_qq(returns["crypto"].to_numpy(), dist="t", sparams=(4,))
        assert isinstance(fig, Figure)

    def test_qq_too_short(self):
        from quantlite.viz.risk import plot_qq

        with pytest.raises(ValueError, match="at least 3"):
            plot_qq([0.01, -0.02])

    def test_gpd_fit_fits_when_not_given(self, returns):
        from quantlite.viz.risk import plot_gpd_fit

        fig, ax = _no_layout_warnings(plot_gpd_fit, returns["crypto"].to_numpy())
        _no_legend(fig)
        assert ax.get_yscale() == "log"
        assert any("GPD fit, shape" in t for t in _texts(ax))

    def test_gpd_fit_accepts_a_fit(self, returns):
        from quantlite.risk.evt import fit_gpd
        from quantlite.viz.risk import plot_gpd_fit

        c = returns["crypto"].to_numpy()
        fit = fit_gpd(c)
        _, ax = plot_gpd_fit(c, gpd_fit=fit)
        assert f"shape {fit.shape:.2f}" in " ".join(_texts(ax))

    def test_hill_matches_the_estimator(self, returns):
        from quantlite.viz.risk import plot_hill

        c = returns["crypto"].to_numpy()
        _, ax = _no_layout_warnings(plot_hill, c, max_k=50)
        ks, xi = ax.lines[0].get_data()
        losses = np.sort(-c[c < 0])[::-1]
        k = 20
        expected = np.mean(np.log(losses[:k])) - np.log(losses[k])
        assert xi[list(ks).index(k)] == pytest.approx(expected, rel=1e-12)

    def test_hill_needs_losses(self):
        from quantlite.viz.risk import plot_hill

        with pytest.raises(ValueError, match="at least 12"):
            plot_hill(np.abs(np.random.default_rng(0).normal(0, 0.01, 200)))

    def test_risk_bullet(self):
        from quantlite.viz.risk import plot_risk_bullet

        metrics = {"Sortino": {"value": 1.1, "target": 1.5, "ranges": [0.5, 1.0, 2.0]},
                   "Omega": {"value": 1.35, "target": 1.2, "ranges": [1.0, 1.2, 1.6]}}
        fig, axes = _no_layout_warnings(plot_risk_bullet, metrics)
        assert len(axes) == 2
        _no_legend(fig)

    @pytest.mark.parametrize("bad", [{}, {"x": {"value": 1.0}}, {"x": {"value": 1, "target": 1, "ranges": [1, 2]}}])
    def test_risk_bullet_validates(self, bad):
        from quantlite.viz.risk import plot_risk_bullet

        with pytest.raises(ValueError):
            plot_risk_bullet(bad)


class TestPortfolioCharts:
    def test_weight_comparison_small_multiples(self):
        from quantlite.viz.portfolio import plot_weight_comparison

        w = {"HRP": {"equity": 0.2, "bonds": 0.8}, "equal": {"equity": 0.5, "bonds": 0.5, "gold": 0.0}}
        fig, axes = _no_layout_warnings(plot_weight_comparison, w)
        assert len(axes) == 2
        _no_legend(fig)
        assert [t.get_text() for t in axes[0].get_yticklabels()] == ["equity", "bonds", "gold"]

    def test_weight_comparison_empty(self):
        from quantlite.viz.portfolio import plot_weight_comparison

        with pytest.raises(ValueError):
            plot_weight_comparison({})

    def test_dendrogram_matches_hrp_clustering(self, returns):
        from quantlite.viz.portfolio import plot_hrp_dendrogram

        fig, ax = _no_layout_warnings(plot_hrp_dendrogram, returns)
        labels = {t.get_text() for t in ax.get_xticklabels()}
        assert labels == {"equity", "gold", "bonds", "crypto"}
        assert "single linkage" in ax.get_title(loc="left")

    def test_dendrogram_needs_two_assets(self, returns):
        from quantlite.viz.portfolio import plot_hrp_dendrogram

        with pytest.raises(ValueError, match="two assets"):
            plot_hrp_dendrogram(returns[["equity"]])


class TestChangepoints:
    def test_accepts_detector_output_and_dates(self, returns):
        from quantlite.regimes.changepoint import detect_changepoints
        from quantlite.viz.regimes import plot_changepoints

        # The bundled equity series has one volatility throughout, so the
        # detector finds nothing in it. Triple the volatility over two
        # stretches to give it four breaks to find.
        eq = returns["equity"].iloc[-750:].copy()
        eq.iloc[150:300] *= 3
        eq.iloc[450:600] *= 3
        cps = detect_changepoints(eq)
        assert [cp.direction for cp in cps] == [
            "increase_variance", "decrease_variance", "increase_variance", "decrease_variance",
        ]
        fig, ax = _no_layout_warnings(plot_changepoints, eq, cps)
        labels = _texts(ax)
        assert len(labels) == 4 and all(t.strip()[:2] == "20" for t in labels)
        # Close neighbours are staggered onto different rows.
        from quantlite.regimes.changepoint import ChangePoint

        close = [
            ChangePoint(index=i, date=eq.index[i], confidence=0.8, direction="increase_mean")
            for i in (300, 310, 320)
        ]
        fig, ax = _no_layout_warnings(plot_changepoints, eq, close)
        ys = [t.get_position()[1] for t in ax.texts]
        assert len(set(ys)) > 1

    def test_many_changepoints_are_not_labelled(self, returns):
        from quantlite.viz.regimes import plot_changepoints

        eq = returns["equity"].iloc[-500:]
        _, ax = plot_changepoints(eq, list(range(10, 500, 40)))
        assert len(ax.texts) == 0
        assert "13 detected" in ax.get_title(loc="left")

    def test_plain_integers(self):
        from quantlite.viz.regimes import plot_changepoints

        r = np.random.default_rng(0).normal(0, 0.01, 200)
        _, ax = plot_changepoints(r, [50, 150])
        assert [t.get_text().strip() for t in ax.texts] == ["50", "150"]

    def test_out_of_range_raises(self):
        from quantlite.viz.regimes import plot_changepoints

        with pytest.raises(ValueError, match="outside the series"):
            plot_changepoints(np.zeros(10), [12])


FORMER_PLOTLY_ENTRY_POINTS = [
    ("quantlite.viz.risk", "plot_tail_distribution"),
    ("quantlite.viz.risk", "plot_return_levels"),
    ("quantlite.viz.risk", "plot_drawdown"),
    ("quantlite.viz.dependency", "plot_copula_contour"),
    ("quantlite.viz.dependency", "plot_correlation_matrix"),
    ("quantlite.viz.dependency", "plot_stress_correlation"),
    ("quantlite.viz.dependency", "plot_correlation_dynamics"),
    ("quantlite.viz.portfolio", "plot_efficient_frontier"),
    ("quantlite.viz.portfolio", "plot_monthly_returns"),
    ("quantlite.viz.regimes", "plot_regime_timeline"),
    ("quantlite.viz.regimes", "plot_regime_distributions"),
    ("quantlite.viz.regimes", "plot_transition_matrix"),
]


@pytest.mark.parametrize(("module", "name"), FORMER_PLOTLY_ENTRY_POINTS, ids=[n for _, n in FORMER_PLOTLY_ENTRY_POINTS])
def test_plotly_backend_is_refused_with_an_explanation(module, name):
    import importlib

    fn = getattr(importlib.import_module(module), name)
    required = [p for p in inspect.signature(fn).parameters.values()
                if p.default is inspect.Parameter.empty and p.name != "backend"]
    # The refusal happens before any argument is used, so placeholders do.
    with pytest.raises(ValueError, match="Plotly backend was removed in QuantLite 1.12"):
        fn(*[None] * len(required), backend="plotly")


def test_plotly_backend_package_is_gone():
    with pytest.raises(ImportError):
        import quantlite.viz.plotly_backend  # noqa: F401
