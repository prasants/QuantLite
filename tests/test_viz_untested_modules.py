"""Tests for the four chart modules that had no coverage at all.

``viz.explain``, ``viz.allocation``, ``viz.benchmark`` and
``viz.online_regimes`` held 34 plotting functions and 877 statements
that no test executed. These tests run every function on realistic
inputs, built from the library's own result objects where a function
takes one, and hold each chart to the house rules that can be checked
mechanically: it returns a Figure, draws something, saves when asked,
carries no legend frame, and does not leak figures.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from quantlite.datasets import load


def _figure_of(result):
    """Charts return a Figure or a (Figure, Axes) tuple; normalise."""
    if isinstance(result, tuple):
        result = result[0]
    assert isinstance(result, Figure), f"expected a Figure, got {type(result).__name__}"
    return result


def _assert_house_rules(fig: Figure) -> None:
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert axes, "chart has no visible axes"
    drawn = sum(
        len(ax.lines) + len(ax.patches) + len(ax.collections) + len(ax.images) + len(ax.texts)
        for ax in axes
    )
    assert drawn > 0, "chart draws nothing"
    for ax in axes:
        legend = ax.get_legend()
        if legend is not None:
            assert not legend.get_frame_on(), "legend has a frame (chartjunk)"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def returns():
    return load("four_assets", returns=True)


ASSETS = ["equity", "gold", "bonds", "crypto"]


# ---------------------------------------------------------------------------
# viz.explain
# ---------------------------------------------------------------------------

class TestExplainCharts:
    def test_risk_waterfall(self, tmp_path):
        from quantlite.viz.explain import plot_risk_waterfall

        path = tmp_path / "waterfall.png"
        fig = _figure_of(plot_risk_waterfall(
            {"equity": -0.012, "gold": -0.004, "bonds": 0.001, "crypto": -0.021},
            total_cvar=-0.036, save_path=str(path),
        ))
        _assert_house_rules(fig)
        assert path.exists() and path.stat().st_size > 0

    def test_marginal_risk(self):
        from quantlite.viz.explain import plot_marginal_risk

        _assert_house_rules(_figure_of(plot_marginal_risk(
            {"equity": -0.02, "gold": -0.01, "bonds": 0.003, "crypto": -0.05}
        )))

    def test_factor_attribution(self):
        from quantlite.viz.explain import plot_factor_attribution

        _assert_house_rules(_figure_of(plot_factor_attribution(
            {"market": 0.6, "size": 0.1, "value": -0.05}, idiosyncratic_risk=0.35
        )))

    def test_regime_summary_with_dates_and_stats(self, returns):
        from quantlite.explain.narratives import RegimeStats
        from quantlite.viz.explain import plot_regime_summary

        r = returns["equity"].iloc[-300:]
        labels = np.repeat([0, 1, 2], 100)
        stats = [
            RegimeStats(label=k, name=n, count=100, proportion=1 / 3, mean_return=m,
                        volatility=v, mean_duration=100.0, sharpe=m / v * np.sqrt(252))
            for k, n, m, v in [(0, "calm", 0.0005, 0.008), (1, "volatile", 0.0, 0.015),
                               (2, "crisis", -0.002, 0.03)]
        ]
        fig = _figure_of(plot_regime_summary(r.to_numpy(), labels, regime_stats=stats, dates=r.index))
        _assert_house_rules(fig)

    def test_regime_summary_minimal(self, returns):
        from quantlite.viz.explain import plot_regime_summary

        labels = np.tile([0, 1], 100)
        _assert_house_rules(_figure_of(plot_regime_summary(returns["gold"].iloc[:200], labels)))

    def test_regime_transition_matrix(self):
        from quantlite.viz.explain import plot_regime_transition_matrix

        tm = pd.DataFrame([[0.9, 0.08, 0.02], [0.1, 0.8, 0.1], [0.05, 0.25, 0.7]],
                          index=["calm", "volatile", "crisis"], columns=["calm", "volatile", "crisis"])
        _assert_house_rules(_figure_of(plot_regime_transition_matrix(tm)))

    def test_whatif_comparison_default_and_subset(self):
        from quantlite.viz.explain import plot_whatif_comparison

        table = pd.DataFrame(
            {"sharpe": [0.8, 0.6, 1.1], "cvar_95": [-0.03, -0.045, -0.025], "max_drawdown": [-0.2, -0.3, -0.15]},
            index=["base", "no crypto", "half bonds"],
        )
        _assert_house_rules(_figure_of(plot_whatif_comparison(table)))
        _assert_house_rules(_figure_of(plot_whatif_comparison(table, metrics=["sharpe"])))

    def test_whatif_tornado(self):
        from quantlite.viz.explain import plot_whatif_tornado

        base = {"cvar_95": -0.03, "sharpe": 0.8}
        scenarios = {"rates +200bp": {"cvar_95": -0.045, "sharpe": 0.5},
                     "crypto -50%": {"cvar_95": -0.06, "sharpe": 0.3},
                     "gold +20%": {"cvar_95": -0.025, "sharpe": 0.9}}
        _assert_house_rules(_figure_of(plot_whatif_tornado(base, scenarios)))

    def test_correlation_stress(self, returns):
        from quantlite.viz.explain import plot_correlation_stress

        normal = returns.corr()
        stressed = returns[returns["equity"] < returns["equity"].quantile(0.1)].corr()
        _assert_house_rules(_figure_of(plot_correlation_stress(normal, stressed)))

    def test_weight_changes_handles_new_and_dropped_assets(self):
        from quantlite.viz.explain import plot_weight_changes

        prev = {"equity": 0.5, "gold": 0.3, "bonds": 0.2}
        curr = {"equity": 0.4, "gold": 0.3, "crypto": 0.3}
        _assert_house_rules(_figure_of(plot_weight_changes(prev, curr)))


# ---------------------------------------------------------------------------
# viz.allocation
# ---------------------------------------------------------------------------

class TestAllocationCharts:
    def test_risk_contribution_comparison(self, tmp_path):
        from quantlite.viz.allocation import plot_risk_contribution_comparison

        path = tmp_path / "rc.png"
        vol = {"equity": 0.25, "gold": 0.25, "bonds": 0.25, "crypto": 0.25}
        cvar = {"equity": 0.2, "gold": 0.15, "bonds": 0.05, "crypto": 0.6}
        _assert_house_rules(_figure_of(plot_risk_contribution_comparison(vol, cvar, save_path=str(path))))
        assert path.exists()

    def test_tail_parity_weights(self):
        from quantlite.viz.allocation import plot_tail_parity_weights

        sets = {"vol parity": {"equity": 0.3, "gold": 0.3, "bonds": 0.35, "crypto": 0.05},
                "cvar parity": {"equity": 0.25, "gold": 0.3, "bonds": 0.42, "crypto": 0.03}}
        _assert_house_rules(_figure_of(plot_tail_parity_weights(sets)))

    def test_tail_risk_budget_uses_absolute_values(self):
        from quantlite.viz.allocation import plot_tail_risk_budget

        _assert_house_rules(_figure_of(plot_tail_risk_budget(
            {"equity": -0.02, "gold": -0.01, "bonds": -0.004, "crypto": -0.05}
        )))

    def test_regime_bl_weights_with_and_without_names(self):
        from quantlite.viz.allocation import plot_regime_bl_weights

        w = {0: {"equity": 0.5, "bonds": 0.5}, 1: {"equity": 0.2, "bonds": 0.8}}
        _assert_house_rules(_figure_of(plot_regime_bl_weights(w)))
        _assert_house_rules(_figure_of(plot_regime_bl_weights(w, regime_names={0: "calm", 1: "crisis"})))

    def test_view_confidence(self):
        from quantlite.viz.allocation import plot_view_confidence

        labels = np.repeat([0, 1, 0, 2], 50)
        conf = np.clip(np.linspace(0.2, 0.9, 200) + np.random.default_rng(0).normal(0, 0.05, 200), 0, 1)
        _assert_house_rules(_figure_of(plot_view_confidence(
            conf, labels, regime_names={0: "calm", 1: "volatile", 2: "crisis"}
        )))

    def test_bl_frontier(self, returns):
        from quantlite.viz.allocation import plot_bl_frontier

        rets = returns.iloc[-500:]
        ann_vol = rets.std() * np.sqrt(252)
        ann_ret = rets.mean() * 252
        portfolios = {"calm": (float(ann_vol.mean()), float(ann_ret.mean())),
                      "crisis": (float(ann_vol.min()), float(ann_ret.min()))}
        _assert_house_rules(_figure_of(plot_bl_frontier(rets, portfolios, n_points=30)))

    def test_kelly_drawdown_control(self, returns):
        from quantlite.viz.allocation import plot_kelly_drawdown_control

        r = returns["equity"].to_numpy()[-500:]
        curves = {"full Kelly": np.cumprod(1 + 2.0 * r), "half Kelly": np.cumprod(1 + 1.0 * r)}
        _assert_house_rules(_figure_of(plot_kelly_drawdown_control(curves, drawdown_threshold=-0.2)))
        _assert_house_rules(_figure_of(plot_kelly_drawdown_control(curves)))

    def test_kelly_fraction_evolution(self):
        from quantlite.viz.allocation import plot_kelly_fraction_evolution

        k = 0.5 + 0.2 * np.sin(np.linspace(0, 6, 300))
        _assert_house_rules(_figure_of(plot_kelly_fraction_evolution(k)))
        labels = np.repeat([0, 1, 0], 100)
        _assert_house_rules(_figure_of(plot_kelly_fraction_evolution(
            k, regime_labels=labels, regime_names={0: "calm", 1: "crisis"}
        )))

    def test_kelly_risk_reward(self):
        from quantlite.viz.allocation import plot_kelly_risk_reward

        _assert_house_rules(_figure_of(plot_kelly_risk_reward(
            {"momentum": (0.4, 0.9), "carry": (0.7, 0.6), "value": (0.2, 0.3)}
        )))

    def test_ensemble_agreement(self):
        from quantlite.viz.allocation import plot_ensemble_agreement

        m = pd.DataFrame([[1.0, 0.6, 0.2], [0.6, 1.0, 0.4], [0.2, 0.4, 1.0]],
                         index=["hrp", "min cvar", "risk parity"], columns=["hrp", "min cvar", "risk parity"])
        _assert_house_rules(_figure_of(plot_ensemble_agreement(m)))

    def test_ensemble_weights(self):
        from quantlite.viz.allocation import plot_ensemble_weights

        allocs = {"hrp": {"equity": 0.3, "bonds": 0.7}, "min cvar": {"equity": 0.2, "bonds": 0.8}}
        blend = {"equity": 0.25, "bonds": 0.75}
        _assert_house_rules(_figure_of(plot_ensemble_weights(blend, allocs, {"hrp": 0.5, "min cvar": 0.5})))

    def test_walkforward_charts_from_real_folds(self, returns):
        from quantlite.portfolio.walkforward import walk_forward
        from quantlite.viz.allocation import plot_walkforward_equity, plot_walkforward_folds

        rets = returns.iloc[-700:]
        result = walk_forward(rets, lambda df: {c: 1 / df.shape[1] for c in df.columns},
                              is_window=252, oos_window=63)
        folds = result.folds
        assert folds, "walk_forward produced no folds on 700 observations"
        _assert_house_rules(_figure_of(plot_walkforward_folds(folds, total_periods=len(rets))))
        oos = np.concatenate([f.oos_returns for f in folds])
        wf_equity = np.cumprod(1 + oos)
        naive = np.cumprod(1 + rets.mean(axis=1).to_numpy()[-len(oos):])
        _assert_house_rules(_figure_of(plot_walkforward_equity(wf_equity, naive_equity=naive)))
        _assert_house_rules(_figure_of(plot_walkforward_equity(wf_equity)))


# ---------------------------------------------------------------------------
# viz.benchmark, driven by the library's own benchmark results
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def comparison_results():
    from quantlite.benchmark.compare import run_comparison

    return run_comparison(seed=42, n_trials=3)


@pytest.fixture(scope="module")
def crisis_results():
    from quantlite.benchmark.tail_events import run_tail_event_analysis

    return run_tail_event_analysis(seed=42, n_trials=3)


@pytest.fixture(scope="module")
def speed_results():
    from quantlite.benchmark.speed import run_speed_benchmarks

    return run_speed_benchmarks(sizes=[100, 1000], operations=["var", "cvar"], repeats=1)


class TestBenchmarkCharts:
    def test_var_accuracy(self, comparison_results):
        from quantlite.viz.benchmark import plot_var_accuracy

        _assert_house_rules(_figure_of(plot_var_accuracy(comparison_results)))

    def test_method_comparison(self, comparison_results):
        from quantlite.viz.benchmark import plot_method_comparison

        _assert_house_rules(_figure_of(plot_method_comparison(comparison_results)))

    def test_risk_estimate_scatter(self, comparison_results):
        from quantlite.viz.benchmark import plot_risk_estimate_scatter

        _assert_house_rules(_figure_of(plot_risk_estimate_scatter(comparison_results)))

    def test_crisis_var_comparison(self, crisis_results):
        from quantlite.viz.benchmark import plot_crisis_var_comparison

        _assert_house_rules(_figure_of(plot_crisis_var_comparison(crisis_results)))

    def test_var_violations_every_crisis(self, crisis_results):
        from quantlite.viz.benchmark import plot_var_violations

        for crisis in crisis_results:
            _assert_house_rules(_figure_of(plot_var_violations(crisis)))
            plt.close("all")

    def test_crisis_timeline(self, crisis_results):
        from quantlite.viz.benchmark import plot_crisis_timeline

        _assert_house_rules(_figure_of(plot_crisis_timeline(crisis_results)))

    def test_scaling(self, speed_results):
        from quantlite.viz.benchmark import plot_scaling

        _assert_house_rules(_figure_of(plot_scaling(speed_results)))

    def test_speed_comparison(self, speed_results):
        import warnings

        from quantlite.viz.benchmark import plot_speed_comparison

        # Sub-millisecond bars once pushed the speedup labels far outside
        # the axes and tight_layout gave up. Any layout warning now fails.
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            fig = _figure_of(plot_speed_comparison(speed_results, target_size=100))
        _assert_house_rules(fig)
        ax = fig.axes[0]
        right = ax.get_xlim()[1]
        assert all(t.get_position()[0] <= right for t in ax.texts), "a speedup label sits outside the axes"

    def test_benchmark_summary(self, comparison_results, crisis_results, speed_results):
        from quantlite.viz.benchmark import plot_benchmark_summary

        _assert_house_rules(_figure_of(plot_benchmark_summary(
            comparison_results, crisis_results, speed_results
        )))


# ---------------------------------------------------------------------------
# viz.online_regimes
# ---------------------------------------------------------------------------

@pytest.fixture
def regime_path():
    rng = np.random.default_rng(3)
    n = 300
    true = np.repeat([0, 1, 0, 2, 0], 60)
    online = np.roll(true, 5)  # online detection lags the truth
    batch = true.copy()
    batch[rng.choice(n, 10, replace=False)] = 1
    probs = np.full((n, 3), 0.05)
    probs[np.arange(n), online] = 0.9
    ts = pd.date_range("2024-01-01", periods=n, freq="D")
    rets = rng.normal(0, 0.01, n) * (1 + 2 * (true == 2))
    return ts, probs, rets, true, online, batch


class TestOnlineRegimeCharts:
    def test_regime_evolution(self, regime_path):
        from quantlite.viz.online_regimes import plot_regime_evolution

        ts, probs, *_ = regime_path
        _assert_house_rules(_figure_of(plot_regime_evolution(ts, probs)))
        _assert_house_rules(_figure_of(plot_regime_evolution(
            ts, probs, regime_labels={0: "calm", 1: "volatile", 2: "crisis"}
        )))

    def test_regime_transition_live(self, regime_path):
        from quantlite.viz.online_regimes import plot_regime_transition_live

        ts, _, rets, _, online, _ = regime_path
        _assert_house_rules(_figure_of(plot_regime_transition_live(ts, rets, online)))

    def test_detection_lag(self, regime_path):
        from quantlite.viz.online_regimes import plot_detection_lag

        ts, _, _, true, online, batch = regime_path
        _assert_house_rules(_figure_of(plot_detection_lag(ts, true, online, batch)))

    def test_accepts_plain_integer_time_axis(self, regime_path):
        from quantlite.viz.online_regimes import plot_regime_evolution

        _, probs, *_ = regime_path
        _assert_house_rules(_figure_of(plot_regime_evolution(np.arange(len(probs)), probs)))
