"""Definition checks for the chart functions, first half.

A chart is correct when the numbers it draws and prints are the numbers of the data it was
given. Each test builds the figure with the Agg backend on a small input, computes the
expected numbers independently with numpy, scipy or by hand, reads back what was drawn
(line data, bar rectangles, text and annotation strings, tick labels, titles) and compares.

Where a chart uses a legend the test records it with ``record_property("legend_used", ...)``
and never fails on it (the house style is direct labels).
"""

from __future__ import annotations

import itertools
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy import stats  # noqa: E402

from quantlite.benchmark.compare import ComparisonResult  # noqa: E402
from quantlite.benchmark.speed import SpeedResult  # noqa: E402
from quantlite.benchmark.tail_events import CrisisResult  # noqa: E402
from quantlite.explain.narratives import RegimeStats  # noqa: E402
from quantlite.portfolio.walkforward import WalkForwardFold  # noqa: E402
from quantlite.viz import alerts as v_alerts  # noqa: E402
from quantlite.viz import allocation as v_alloc  # noqa: E402
from quantlite.viz import benchmark as v_bench  # noqa: E402
from quantlite.viz import dependency as v_dep  # noqa: E402
from quantlite.viz import explain as v_exp  # noqa: E402
from quantlite.viz import funding as v_fund  # noqa: E402
from quantlite.viz import gaussian as v_gauss  # noqa: E402
from quantlite.viz import online_regimes as v_online  # noqa: E402

# Palette values the charts promise (hex, lower case).
PRIMARY = "#4e79a7"
SECONDARY = "#f28e2b"
NEGATIVE = "#e15759"
POSITIVE = "#59a14f"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# ---------------------------------------------------------------------------
# Readers: what was drawn
# ---------------------------------------------------------------------------

def _texts(ax):
    return [t.get_text() for t in ax.texts]


def _rects(ax):
    """(x, y, width, height) of every Rectangle patch, in draw order."""
    return [
        (p.get_x(), p.get_y(), p.get_width(), p.get_height())
        for p in ax.patches
        if isinstance(p, Rectangle)
    ]


def _heights(ax):
    return np.array([r[3] for r in _rects(ax)])


def _span_x(p):
    if isinstance(p, Rectangle):
        return (p.get_x(), p.get_x() + p.get_width())
    xy = np.asarray(p.get_xy())
    return (float(xy[:, 0].min()), float(xy[:, 0].max()))


def _vlines_x(ax):
    """x positions of axvline-style lines (x constant, y spanning 0 to 1 in axes units)."""
    out = []
    for ln in ax.lines:
        x = np.asarray(ln.get_xdata(orig=False), dtype=float)
        y = np.asarray(ln.get_ydata(orig=False), dtype=float)
        if len(x) == 2 and x[0] == x[1] and list(y) == [0.0, 1.0]:
            out.append(float(x[0]))
    return out


def _hlines_y(ax):
    out = []
    for ln in ax.lines:
        x, y = np.asarray(ln.get_xdata(), dtype=float), np.asarray(ln.get_ydata(), dtype=float)
        if len(x) == 2 and y[0] == y[1] and list(x) == [0.0, 1.0]:
            out.append(float(y[0]))
    return out


def _fills(ax):
    return [c for c in ax.collections if type(c).__name__.endswith("PolyCollection")]


def _legend_texts(ax):
    leg = ax.get_legend()
    return [] if leg is None else [t.get_text() for t in leg.get_texts()]


def _legend(record_property, *axes):
    record_property("legend_used", any(a.get_legend() is not None for a in axes))


def _first_float(s):
    return float(re.search(r"[-+]?\d+(?:\.\d+)?", s.replace(",", "")).group())


def _run_bounds(labels):
    """(label, start, end_exclusive) of each run of equal labels, by hand with groupby."""
    out, pos = [], 0
    for lab, grp in itertools.groupby(labels):
        n = len(list(grp))
        out.append((lab, pos, pos + n))
        pos += n
    return out


# ===========================================================================
# quantlite.viz.alerts
# ===========================================================================

@pytest.mark.checks("quantlite.viz.alerts.plot_alert_timeline")
def test_alert_timeline_draws_prices_and_one_line_per_alert(record_property):
    """Price line equals the prices; one vertical line per alert at timestamps[index];
    legend entries are the alert types (definition as stated in the function's docstring)."""
    rng = np.random.RandomState(1)
    t = np.arange(20, dtype=float)
    p = 100 + np.cumsum(rng.normal(0, 1, 20))
    idx = np.array([3, 9, 15])
    fig, ax = v_alerts.plot_alert_timeline(t, p, idx, ["regime", "threshold", "threshold"])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), p, rtol=0, atol=0)
    np.testing.assert_allclose(ax.lines[0].get_xdata(), t)
    assert sorted(_vlines_x(ax)) == [3.0, 9.0, 15.0]
    assert _legend_texts(ax) == ["Regime", "Threshold"]  # one entry per type, not per alert
    assert ax.get_title() == "BTC-USD Price with Alert Triggers"
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.alerts.plot_alert_timeline")
def test_alert_timeline_datetime_axis_and_default_types():
    """With datetime stamps the alert lines sit at the stamp of the alert index; with no
    types given every alert is a 'threshold' alert."""
    ts = pd.date_range("2024-01-01", periods=10, freq="D").to_numpy()
    p = np.linspace(10, 19, 10)
    fig, ax = v_alerts.plot_alert_timeline(ts, p, [2, 7], None, symbol="ETH-USD")
    expected = sorted(mdates.date2num(ts[[2, 7]]))
    np.testing.assert_allclose(sorted(_vlines_x(ax)), expected)
    assert _legend_texts(ax) == ["Threshold"]
    assert ax.get_title() == "ETH-USD Price with Alert Triggers"


@pytest.mark.checks("quantlite.viz.alerts.plot_alert_timeline")
def test_alert_timeline_no_alerts_draws_only_prices():
    """Edge case: no alerts means no vertical lines."""
    t = np.arange(5.0)
    fig, ax = v_alerts.plot_alert_timeline(t, t * 2, np.array([], dtype=int))
    assert _vlines_x(ax) == []
    np.testing.assert_allclose(ax.lines[0].get_ydata(), t * 2)


@pytest.mark.checks("quantlite.viz.alerts.plot_alert_timeline")
def test_alert_timeline_mismatched_types_do_not_drop_alerts():
    """Every index in alert_indices is an alert that fired, so a types list of another length
    is an error rather than a silently dropped alert."""
    t = np.arange(10.0)
    with pytest.raises(ValueError, match="alert_types has 2 labels but alert_indices has 3"):
        v_alerts.plot_alert_timeline(t, t, np.array([1, 3, 5]), ["regime", "threshold"])
    with pytest.raises(ValueError):
        v_alerts.plot_alert_timeline(t, t, np.array([1]), ["regime", "threshold"])


@pytest.mark.checks("quantlite.viz.alerts.plot_threshold_monitor")
def test_threshold_monitor_lines_labels_and_shaded_zones():
    """Threshold lines sit at the thresholds, labelled with 3 decimals; the shaded zone covers
    exactly the stretches where values exceed (upper) or fall below (lower) the threshold."""
    t = np.arange(40, dtype=float)
    v = np.sin(t / 4.0)
    up, lo = 0.5, -0.5
    fig, ax = v_alerts.plot_threshold_monitor(t, v, upper_threshold=up, lower_threshold=lo,
                                              metric_name="Vol")
    np.testing.assert_allclose(ax.lines[0].get_ydata(), v)
    assert sorted(_hlines_y(ax)) == [lo, up]
    assert "  Upper: 0.500" in _texts(ax) and "  Lower: -0.500" in _texts(ax)
    fills = _fills(ax)
    assert len(fills) == 2
    up_v = np.vstack([p.vertices for p in fills[0].get_paths()])
    lo_v = np.vstack([p.vertices for p in fills[1].get_paths()])
    # upper zone: between the threshold and the series peak, nowhere else
    assert up_v[:, 1].min() == pytest.approx(up)
    assert up_v[:, 1].max() == pytest.approx(v.max())
    assert lo_v[:, 1].max() == pytest.approx(lo)
    assert lo_v[:, 1].min() == pytest.approx(v.min())
    # the shaded x-range lies inside the region where the series is beyond the threshold
    above = np.where(v > up)[0]
    assert up_v[:, 0].min() >= above.min() - 1 and up_v[:, 0].max() <= above.max() + 1
    assert ax.get_ylabel() == "Vol" and ax.get_title() == "Vol Threshold Monitor"


@pytest.mark.checks("quantlite.viz.alerts.plot_threshold_monitor")
def test_threshold_monitor_no_thresholds_and_unbreached():
    """Edge cases: no thresholds draws no threshold lines or labels; a threshold the series
    never crosses shades nothing."""
    t = np.arange(10.0)
    v = np.full(10, 0.2)
    fig, ax = v_alerts.plot_threshold_monitor(t, v)
    assert _hlines_y(ax) == [] and _texts(ax) == []
    fig2, ax2 = v_alerts.plot_threshold_monitor(t, v, upper_threshold=1.0)
    assert _hlines_y(ax2) == [1.0]
    verts = [len(p.vertices) for c in _fills(ax2) for p in c.get_paths()]
    assert sum(1 for n in verts if n > 2) == 0


@pytest.mark.checks("quantlite.viz.alerts.plot_alert_history")
def test_alert_history_stacks_threshold_then_regime(record_property):
    """Stacked bars: threshold counts from zero, regime counts stacked on top, one bar per
    period, so the bar top is the total alert count."""
    periods = ["Mon", "Tue", "Wed", "Thu"]
    reg = np.array([1, 0, 3, 2])
    thr = np.array([2, 4, 0, 1])
    fig, ax = v_alerts.plot_alert_history(periods, reg, thr)
    rects = _rects(ax)
    assert len(rects) == 8
    np.testing.assert_allclose([r[3] for r in rects[:4]], thr)
    np.testing.assert_allclose([r[1] for r in rects[:4]], 0)
    np.testing.assert_allclose([r[3] for r in rects[4:]], reg)
    np.testing.assert_allclose([r[1] for r in rects[4:]], thr)
    tops = np.array([r[1] + r[3] for r in rects[4:]])
    np.testing.assert_allclose(tops, reg + thr)
    assert [t.get_text() for t in ax.get_xticklabels()] == periods
    assert _legend_texts(ax) == ["Threshold breach", "Regime change"]
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.alerts.plot_alert_history")
def test_alert_history_empty_input():
    """Edge case: no periods draws no bars and does not raise."""
    fig, ax = v_alerts.plot_alert_history([], np.array([]), np.array([]))
    assert _rects(ax) == []


# ===========================================================================
# quantlite.viz.allocation
# ===========================================================================

@pytest.mark.checks("quantlite.viz.allocation.plot_risk_contribution_comparison")
def test_risk_contribution_comparison_percentages(record_property):
    """Each contribution is shown as a percentage of the sum of absolute contributions; the
    'Equal' line is at 100/n percent."""
    vol = {"A": 0.02, "B": 0.01, "C": 0.03}
    cvar = {"A": 0.05, "B": 0.03, "C": 0.02}
    fig = v_alloc.plot_risk_contribution_comparison(vol, cvar)
    ax = fig.axes[0]
    h = _heights(ax)
    np.testing.assert_allclose(h[:3], np.array([2, 1, 3]) / 6 * 100)
    np.testing.assert_allclose(h[3:], np.array([5, 3, 2]) / 10 * 100)
    assert "Equal = 33.3%" in _texts(ax)
    assert any(y == pytest.approx(100 / 3) for y in _hlines_y(ax))
    for val in ["33.3%", "16.7%", "50.0%", "50.0%", "30.0%", "20.0%"]:
        assert val in _texts(ax)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["A", "B", "C"]
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.allocation.plot_risk_contribution_comparison")
def test_risk_contribution_comparison_negative_and_zero():
    """Edge cases: a negative contribution is drawn as its absolute value (the sign is lost);
    all-zero contributions draw zero bars without error."""
    fig = v_alloc.plot_risk_contribution_comparison({"A": 0.03, "B": -0.01}, {"A": 0, "B": 0})
    h = _heights(fig.axes[0])
    np.testing.assert_allclose(h[:2], [75.0, 25.0])  # |-0.01| / 0.04: sign dropped
    np.testing.assert_allclose(h[2:], [0.0, 0.0])


@pytest.mark.checks("quantlite.viz.allocation.plot_tail_parity_weights")
def test_tail_parity_weights_bars_and_labels(record_property):
    """Weights are shown in percent, one bar per (method, asset), grouped by asset, with a
    value label only for bars above 2%."""
    ws = {"Vol": {"A": 0.5, "B": 0.49, "C": 0.01},
          "CVaR": {"A": 0.2, "B": 0.3, "C": 0.5}}
    fig = v_alloc.plot_tail_parity_weights(ws)
    ax = fig.axes[0]
    rects = _rects(ax)
    np.testing.assert_allclose([r[3] for r in rects[:3]], [50, 49, 1])
    np.testing.assert_allclose([r[3] for r in rects[3:]], [20, 30, 50])
    width = 0.8 / 2
    np.testing.assert_allclose([r[2] for r in rects], width)
    centres = np.array([r[0] + r[2] / 2 for r in rects])
    np.testing.assert_allclose(centres[:3], np.arange(3) - width / 2)
    np.testing.assert_allclose(centres[3:], np.arange(3) + width / 2)
    labels = _texts(ax)
    assert "50.0%" in labels and "1.0%" not in labels  # 1% is under the 2% label floor
    assert [t.get_text() for t in ax.get_xticklabels()] == ["A", "B", "C"]
    assert _legend_texts(ax) == ["Vol", "CVaR"]
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.allocation.plot_tail_parity_weights")
def test_tail_parity_weights_assets_come_from_first_method_only():
    """Behaviour: the asset list is taken from the first method; an asset missing from a later
    method is drawn as 0, and an asset that only a later method has is not drawn."""
    ws = {"M1": {"A": 0.6, "B": 0.4}, "M2": {"A": 1.0, "Z": 0.5}}
    fig = v_alloc.plot_tail_parity_weights(ws)
    ax = fig.axes[0]
    np.testing.assert_allclose(_heights(ax), [60, 40, 100, 0])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["A", "B"]


@pytest.mark.checks("quantlite.viz.allocation.plot_tail_risk_budget")
def test_tail_risk_budget_segments_sum_to_100():
    """The stacked bar splits the absolute CVaR contributions into percentages of their sum,
    left to right, summing to 100; labels appear only on segments above 3%."""
    c = {"A": 0.04, "B": -0.03, "C": 0.01, "D": 0.0002}
    fig = v_alloc.plot_tail_risk_budget(c)
    ax = fig.axes[0]
    vals = np.abs(np.array(list(c.values())))
    pct = vals / vals.sum() * 100
    rects = _rects(ax)
    np.testing.assert_allclose([r[2] for r in rects], pct)
    np.testing.assert_allclose([r[0] for r in rects], np.concatenate([[0], np.cumsum(pct)[:-1]]))
    assert sum(r[2] for r in rects) == pytest.approx(100.0)
    assert ax.get_xlim() == (0.0, 100.0)
    assert f"A\n{pct[0]:.1f}%" in _texts(ax)
    assert not any(t.startswith("D") for t in _texts(ax))  # 0.25% is under the 3% floor


@pytest.mark.checks("quantlite.viz.allocation.plot_regime_bl_weights")
def test_regime_bl_weights_one_series_per_regime(record_property):
    """Each regime's weights are drawn in percent as one named series; names default to
    'Regime <k>'. An incomplete name map raises KeyError rather than inventing a name."""
    rw = {0: {"A": 0.6, "B": 0.4}, 1: {"A": 0.2, "B": 0.8}}
    fig = v_alloc.plot_regime_bl_weights(rw, {0: "Calm", 1: "Crisis"})
    ax = fig.axes[0]
    np.testing.assert_allclose(_heights(ax), [60, 40, 20, 80])
    assert _legend_texts(ax) == ["Calm", "Crisis"]
    fig2 = v_alloc.plot_regime_bl_weights(rw)
    assert _legend_texts(fig2.axes[0]) == ["Regime 0", "Regime 1"]
    with pytest.raises(KeyError):
        v_alloc.plot_regime_bl_weights(rw, {0: "Calm"})
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.allocation.plot_view_confidence")
def test_view_confidence_line_and_regime_spans(record_property):
    """The line is the confidence series; each run of a regime is shaded from its first index
    to the first index after the run."""
    conf = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.4, 0.3, 0.2, 0.1, 0.0])
    lab = np.array([0, 0, 1, 1, 1, 0, 0, 2, 2, 2])
    fig = v_alloc.plot_view_confidence(conf, lab, {0: "Calm", 1: "Mid", 2: "Crisis"})
    ax = fig.axes[0]
    np.testing.assert_allclose(ax.lines[0].get_ydata(), conf)
    spans = sorted(_span_x(p) for p in ax.patches)
    expected = sorted((float(s), float(e)) for _, s, e in _run_bounds(lab.tolist()))
    assert spans == expected
    assert _legend_texts(ax) == ["Calm", "Mid", "Crisis"]
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.allocation.plot_view_confidence")
def test_view_confidence_single_regime_default_names():
    """Edge case: one regime throughout is one span over the whole series, default name."""
    fig = v_alloc.plot_view_confidence(np.array([0.1, 0.2, 0.3]), np.array([4, 4, 4]))
    ax = fig.axes[0]
    assert [_span_x(p) for p in ax.patches] == [(0.0, 3.0)]
    assert _legend_texts(ax) == ["Regime 4"]


@pytest.mark.checks("quantlite.viz.allocation.plot_bl_frontier")
def test_bl_frontier_cloud_bounds_and_marked_portfolios():
    """Every long-only portfolio's annualised return lies between the smallest and largest
    asset mean (times 252) and its volatility between sqrt(lambda_min / n) and the largest asset
    volatility (times sqrt 252); marked regime portfolios are drawn at the (risk, return) given."""
    rng = np.random.RandomState(5)
    n_obs = 400
    cov_true = np.array([[1.0, 0.3, 0.1], [0.3, 1.5, 0.2], [0.1, 0.2, 0.8]]) * 1e-4
    r = pd.DataFrame(rng.multivariate_normal([4e-4, 2e-4, 1e-4], cov_true, n_obs),
                     columns=["A", "B", "C"])
    pts = {"Calm": (0.10, 0.05), "Crisis": (0.20, -0.02)}
    fig = v_alloc.plot_bl_frontier(r, pts)
    ax = fig.axes[0]
    cloud = ax.collections[0].get_offsets()
    assert cloud.shape == (5000, 2)
    mu = r.to_numpy().mean(axis=0) * 252
    cov = np.cov(r.to_numpy(), rowvar=False) * 252
    assert cloud[:, 1].min() >= mu.min() - 1e-12 and cloud[:, 1].max() <= mu.max() + 1e-12
    lam_min = np.linalg.eigvalsh(cov).min()
    assert cloud[:, 0].min() >= np.sqrt(lam_min / 3) - 1e-12
    assert cloud[:, 0].max() <= np.sqrt(np.diag(cov)).max() + 1e-12
    marked = [tuple(c.get_offsets()[0]) for c in ax.collections[1:]]
    assert marked == [(0.10, 0.05), (0.20, -0.02)]
    assert "Calm" in _texts(ax) and "Crisis" in _texts(ax)


@pytest.mark.checks("quantlite.viz.allocation.plot_bl_frontier")
def test_bl_frontier_n_points_is_used():
    """n_points is the number of frontier points drawn."""
    rng = np.random.RandomState(6)
    r = pd.DataFrame(rng.normal(0, 0.01, (100, 3)), columns=list("ABC"))
    fig = v_alloc.plot_bl_frontier(r, {}, n_points=50)
    assert len(fig.axes[0].collections[0].get_offsets()) == 50


@pytest.mark.checks("quantlite.viz.allocation.plot_kelly_drawdown_control")
def test_kelly_drawdown_control_curves_and_end_labels():
    """Each equity curve is drawn as given and labelled with its name at its last point."""
    a = np.array([1.0, 1.1, 1.3, 1.2, 1.5])
    b = np.array([1.0, 0.9, 1.0, 1.1, 1.2])
    fig = v_alloc.plot_kelly_drawdown_control({"Full": a, "Half": b})
    ax = fig.axes[0]
    np.testing.assert_allclose(ax.lines[0].get_ydata(), a)
    np.testing.assert_allclose(ax.lines[1].get_ydata(), b)
    assert sorted(_texts(ax)) == ["  Full", "  Half"]
    xs = {t.get_text(): t.get_position()[0] for t in ax.texts}
    assert xs["  Full"] == 4 and xs["  Half"] == 4


@pytest.mark.checks("quantlite.viz.allocation.plot_kelly_drawdown_control")
def test_kelly_drawdown_control_threshold_line_drawn():
    """A supplied drawdown_threshold draws a reference line."""
    a = np.array([1.0, 1.1, 1.3, 1.2, 1.5])
    fig = v_alloc.plot_kelly_drawdown_control({"Full": a, "Half": a * 0.9}, drawdown_threshold=0.2)
    assert len(fig.axes[0].lines) == 3


@pytest.mark.checks("quantlite.viz.allocation.plot_kelly_drawdown_control")
def test_kelly_drawdown_control_empty_input_raises():
    """Edge case: no curves is an error (loud), not an empty chart."""
    with pytest.raises(ValueError):
        v_alloc.plot_kelly_drawdown_control({})


@pytest.mark.checks("quantlite.viz.allocation.plot_kelly_fraction_evolution")
def test_kelly_fraction_evolution_line_and_regimes(record_property):
    """The line is the Kelly fraction series; regimes, when given, are shaded run by run."""
    kf = np.array([0.1, 0.3, 0.5, 0.4, 0.2, 0.1])
    lab = np.array([0, 0, 1, 1, 1, 0])
    fig = v_alloc.plot_kelly_fraction_evolution(kf, lab, {0: "Calm", 1: "Crisis"})
    ax = fig.axes[0]
    np.testing.assert_allclose(ax.lines[0].get_ydata(), kf)
    spans = sorted(_span_x(p) for p in ax.patches)
    assert spans == sorted((float(s), float(e)) for _, s, e in _run_bounds(lab.tolist()))
    assert _legend_texts(ax) == ["Calm", "Crisis"]
    fig2 = v_alloc.plot_kelly_fraction_evolution(kf)
    assert fig2.axes[0].get_legend() is None and len(fig2.axes[0].patches) == 0
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.allocation.plot_kelly_risk_reward")
def test_kelly_risk_reward_points_at_kelly_fraction_and_sharpe():
    """Each strategy is a point at x = Kelly fraction, y = Sharpe, labelled by name."""
    s = {"S1": (0.25, 1.1), "S2": (0.6, 0.4), "S3": (0.1, 1.9)}
    fig = v_alloc.plot_kelly_risk_reward(s)
    ax = fig.axes[0]
    pts = [tuple(c.get_offsets()[0]) for c in ax.collections]
    assert pts == [(0.25, 1.1), (0.6, 0.4), (0.1, 1.9)]
    assert sorted(_texts(ax)) == ["S1", "S2", "S3"]
    assert ax.get_xlabel() == "Kelly Fraction"


@pytest.mark.checks("quantlite.viz.allocation.plot_ensemble_agreement")
def test_ensemble_agreement_shows_the_matrix():
    """The heatmap cells, annotations and tick labels are the matrix passed in; the colour scale
    is fixed to [-1, 1]. The matrix here is a correlation matrix computed with numpy."""
    rng = np.random.RandomState(2)
    x = rng.normal(size=(200, 3))
    x[:, 1] += 0.5 * x[:, 0]
    c = np.corrcoef(x, rowvar=False)
    df = pd.DataFrame(c, index=["s1", "s2", "s3"], columns=["s1", "s2", "s3"])
    fig = v_alloc.plot_ensemble_agreement(df)
    ax = fig.axes[0]
    np.testing.assert_allclose(ax.images[0].get_array(), c)
    assert ax.images[0].get_clim() == (-1.0, 1.0)
    assert _texts(ax) == [f"{v:.2f}" for v in c.ravel()]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["s1", "s2", "s3"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["s1", "s2", "s3"]


@pytest.mark.checks("quantlite.viz.allocation.plot_ensemble_weights")
def test_ensemble_weights_stack_is_strategy_weight_times_allocation(record_property):
    """For each asset the stack is sum over strategies of strategy_weight x allocation, in
    percent. With a consistent blend this equals the blended weight."""
    alloc = {"S1": {"A": 0.6, "B": 0.4}, "S2": {"A": 0.2, "B": 0.8}}
    sw = {"S1": 0.75, "S2": 0.25}
    blended = {"A": 0.75 * 0.6 + 0.25 * 0.2, "B": 0.75 * 0.4 + 0.25 * 0.8}
    fig = v_alloc.plot_ensemble_weights(blended, alloc, sw)
    ax = fig.axes[0]
    rects = _rects(ax)
    np.testing.assert_allclose([r[3] for r in rects[:2]], [45.0, 30.0])
    np.testing.assert_allclose([r[3] for r in rects[2:]], [5.0, 20.0])
    tops = np.array([r[1] + r[3] for r in rects[2:]])
    np.testing.assert_allclose(tops, [blended["A"] * 100, blended["B"] * 100])
    assert _legend_texts(ax) == ["S1", "S2"]
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.allocation.plot_ensemble_weights")
def test_ensemble_weights_uses_blended_weight_values():
    """A blended_weights that disagrees with the blend the strategies imply is an error naming
    the asset; one that agrees is drawn."""
    alloc = {"S1": {"A": 0.2, "B": 0.8}}
    with pytest.raises(ValueError, match="asset 'A'"):
        v_alloc.plot_ensemble_weights({"A": 0.9, "B": 0.1}, alloc, {"S1": 1.0})
    fig = v_alloc.plot_ensemble_weights({"A": 0.2, "B": 0.8}, alloc, {"S1": 1.0})
    tops = [r[1] + r[3] for r in _rects(fig.axes[0])]
    np.testing.assert_allclose(tops, [20.0, 80.0])


@pytest.mark.checks("quantlite.viz.allocation.plot_walkforward_folds")
def test_walkforward_folds_windows_and_scores(record_property):
    """Each fold draws an in-sample bar [is_start, is_end) and an out-of-sample bar
    [oos_start, oos_end) on row fold_index, with the out-of-sample score printed to 2 dp."""
    folds = [
        WalkForwardFold(0, 0, 100, 100, 150, 1.0, 0.8123, {}, np.zeros(1)),
        WalkForwardFold(1, 0, 150, 150, 200, 1.1, -0.456, {}, np.zeros(1)),
    ]
    fig = v_alloc.plot_walkforward_folds(folds, 200)
    ax = fig.axes[0]
    rects = _rects(ax)
    got = [(r[0], r[0] + r[2], round(r[1] + r[3] / 2, 9)) for r in rects]
    assert got == [(0, 100, 0.0), (100, 150, 0.0), (0, 150, 1.0), (150, 200, 1.0)]
    assert "score: 0.81" in _texts(ax) and "score: -0.46" in _texts(ax)
    assert _legend_texts(ax) == ["In-Sample", "Out-of-Sample"]
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.allocation.plot_walkforward_folds")
def test_walkforward_folds_total_periods_sets_axis():
    """The time axis spans the whole dataset, total_periods."""
    f = [WalkForwardFold(0, 0, 100, 100, 150, 1.0, 0.5, {}, np.zeros(1))]
    fig = v_alloc.plot_walkforward_folds(f, 1000)
    assert fig.axes[0].get_xlim()[1] >= 1000


@pytest.mark.checks("quantlite.viz.allocation.plot_walkforward_folds")
def test_walkforward_folds_label_names_the_scoring_function():
    """The score label is the scoring name when known (keyword, or a result's
    scoring_function), otherwise the neutral word 'score'."""
    from quantlite.portfolio.walkforward import WalkForwardResult

    f = [WalkForwardFold(0, 0, 10, 10, 20, 0.0, 3.5, {}, np.zeros(1))]
    assert "score: 3.50" in _texts(v_alloc.plot_walkforward_folds(f, 20).axes[0])
    assert "sortino: 3.50" in _texts(
        v_alloc.plot_walkforward_folds(f, 20, score_name="sortino").axes[0])
    res = WalkForwardResult(f, 3.5, 0.0, np.zeros(1), "calmar", "expanding")
    assert "calmar: 3.50" in _texts(v_alloc.plot_walkforward_folds(res, 20).axes[0])


@pytest.mark.checks("quantlite.viz.allocation.plot_walkforward_equity")
def test_walkforward_equity_lines_and_direct_labels():
    """Both curves are drawn as given, each labelled at its last point."""
    wf = np.array([1.0, 1.02, 1.05, 1.01])
    nv = np.array([1.0, 1.10, 1.20, 1.30])
    fig = v_alloc.plot_walkforward_equity(wf, nv)
    ax = fig.axes[0]
    np.testing.assert_allclose(ax.lines[0].get_ydata(), wf)
    np.testing.assert_allclose(ax.lines[1].get_ydata(), nv)
    pos = {t.get_text(): t.get_position() for t in ax.texts}
    assert pos["  Walk-Forward"] == (3, 1.01) and pos["  Naive"] == (3, 1.30)
    fig2 = v_alloc.plot_walkforward_equity(wf)
    assert len(fig2.axes[0].lines) == 1 and _texts(fig2.axes[0]) == ["  Walk-Forward"]


@pytest.mark.checks("quantlite.viz.allocation.plot_walkforward_equity")
def test_walkforward_equity_save_path_writes_and_closes(tmp_path):
    """With save_path the figure is written to the file and closed."""
    out = tmp_path / "wf.png"
    fig = v_alloc.plot_walkforward_equity(np.array([1.0, 1.1]), save_path=str(out))
    assert out.exists() and out.stat().st_size > 0
    assert not plt.fignum_exists(fig.number)


# ===========================================================================
# quantlite.viz.benchmark
# ===========================================================================

def _cmp(name, viol=None, sharpe=None, methods=None, coverage=None, n_trials=1):
    return ComparisonResult(dataset=name, methods=methods or {}, var_violations=viol or {},
                            sharpe_ratios=sharpe or {}, coverage=coverage or [],
                            n_trials=n_trials)


def _crisis(name, year, gv, ev, worst, rets, gr=0.0, er=0.0, alpha=0.05, hv=float("nan"),
            hr=float("nan")):
    return CrisisResult(
        crisis_name=name, crisis_key=name.lower(), year=year, actual_worst_loss=worst,
        gaussian_var=gv, evt_var=ev, gaussian_violation_rate=gr, evt_violation_rate=er,
        gaussian_pass=True, evt_pass=True, crisis_returns=np.asarray(rets, dtype=float),
        pre_crisis_returns=np.zeros(3), alpha=alpha, historical_var=hv,
        historical_violation_rate=hr,
    )


def _cov(ratios, levels=(0.05, 0.01, 0.001)):
    """Coverage rows from {method: [ratio at each level]}."""
    return [{"method": m, "alpha": a, "confidence": 1 - a, "breaches": 1, "n_test": 100,
             "violation_rate": r * a, "breach_ratio": r}
            for m, rs in ratios.items() for a, r in zip(levels, rs)]


def _line_end_labels(ax):
    return {t.get_text(): t.get_position()[1] for t in ax.texts if t.get_text().endswith("x")
            and t.get_text() != "as stated"}


_RATIOS = {"Gaussian VaR (parametric)": [0.9, 1.5, 5.3],
           "Historical VaR (scipy baseline)": [1.0, 1.0, 1.2],
           "QuantLite EVT VaR (GPD)": [1.0, 0.95, 0.0]}


@pytest.mark.checks("quantlite.viz.benchmark.plot_var_accuracy")
def test_var_accuracy_draws_breach_ratios_by_level_on_a_log_axis(record_property):
    """One panel per dataset with coverage rows; x is the three confidence levels as evenly
    spaced categories; y is the breach ratio on a log scale, one marked line per method in
    its own colour, with the ratio at 99.9% printed at the line's end and a line at 1."""
    res = [_cmp("sp500", coverage=_cov(_RATIOS), n_trials=200), _cmp("multi_asset"),
           _cmp("emerging_market", coverage=_cov(_RATIOS), n_trials=200)]
    fig = v_bench.plot_var_accuracy(res)
    assert len(fig.axes) == 2  # the dataset without coverage rows has no panel
    ax = fig.axes[0]
    assert ax.get_yscale() == "log"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["95%", "99%", "99.9%"]
    assert len(ax.lines) == 3
    for ln, (m, rs) in zip(ax.lines, _RATIOS.items()):
        np.testing.assert_allclose(ln.get_xdata(), [0, 1, 2])
        # a zero ratio is drawn at the foot of the axis, not at minus infinity
        np.testing.assert_allclose(ln.get_ydata(), [r if r > 0 else 0.1 for r in rs])
        assert ln.get_marker() == "o"
    assert [to_hex(ln.get_color()).lower() for ln in ax.lines] == [NEGATIVE, "#76b7b2",
                                                                    POSITIVE]
    labels = _line_end_labels(ax)
    assert set(labels) == {"Gaussian 5.3x", "Historical 1.2x", "EVT 0x"}
    assert "as stated" in _texts(ax)
    ref = [seg[0][1] for coll in ax.collections for seg in coll.get_segments()]
    assert ref == [1.0]
    assert ax.get_legend() is None
    assert "200 Simulations" in ax.get_xlabel()
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.benchmark.plot_var_accuracy")
def test_var_accuracy_end_labels_do_not_overprint():
    """Two lines ending within a hair of each other (1.10x and 1.12x) still get labels that
    sit apart, in the same order as the lines."""
    cov = _cov({"Historical VaR (scipy baseline)": [1.0, 1.0, 1.12],
                "QuantLite EVT VaR (GPD)": [1.0, 1.0, 1.10],
                "Gaussian VaR (parametric)": [0.9, 1.5, 5.0]})
    ax = v_bench.plot_var_accuracy([_cmp("sp500", coverage=cov)]).axes[0]
    y = _line_end_labels(ax)
    gap = np.log10(y["Historical 1.1x"]) - np.log10(y["EVT 1.1x"])
    assert gap > 0.03


@pytest.mark.checks("quantlite.viz.benchmark.plot_var_accuracy")
def test_var_accuracy_printed_numbers_equal_the_coverage_rows():
    """The number on each label is the 99.9% breach ratio of the data, formatted to one
    decimal (no decimals from 10 up)."""
    cov = _cov({"Gaussian VaR (parametric)": [1, 2, 160.14],
                "QuantLite EVT VaR (GPD)": [1, 1, 12.87]})
    ax = v_bench.plot_var_accuracy([_cmp("sp500", coverage=cov)]).axes[0]
    assert set(_line_end_labels(ax)) == {"Gaussian 160x", "EVT 13x"}


@pytest.mark.checks("quantlite.viz.benchmark.plot_var_accuracy")
def test_var_accuracy_bars_are_mean_violation_rates(record_property):
    """Without coverage rows (hand-built results) the chart falls back to bars: each is the
    mean violation rate of a method over the datasets; the reference line is at alpha; bars
    are green within 30% of alpha, red above 1.5 alpha, amber otherwise."""
    res = [
        _cmp("d1", {"Gaussian (parametric)": 0.08, "EVT (QuantLite)": 0.05, "Hist (x)": 0.058}),
        _cmp("d2", {"Gaussian (parametric)": 0.06, "EVT (QuantLite)": 0.052, "Hist (x)": 0.058}),
    ]
    fig = v_bench.plot_var_accuracy(res, alpha=0.05)
    ax = fig.axes[0]
    h = _heights(ax)
    np.testing.assert_allclose(h, [(0.08 + 0.06) / 2, 0.051, 0.058])
    assert any(y == pytest.approx(0.05) for y in _hlines_y(ax))
    assert "7.0%" in _texts(ax) and "5.1%" in _texts(ax) and "5.8%" in _texts(ax)
    assert "Expected rate (5%)" in _texts(ax)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Gaussian", "EVT", "Hist"]
    cols = [to_hex(p.get_facecolor()).lower() for p in ax.patches]
    # 0.07 is neither within 0.015 of 0.05 nor above 0.075: amber; 0.051 and 0.058 are green
    assert cols == [SECONDARY, POSITIVE, POSITIVE]
    assert ax.get_legend() is None
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.benchmark.plot_var_accuracy")
def test_var_accuracy_reference_label_states_alpha():
    """The label of the expected-rate line states alpha (2.5% for alpha = 0.025)."""
    fig = v_bench.plot_var_accuracy([_cmp("d", {"M": 0.03})], alpha=0.025)
    assert "Expected rate (2.5%)" in _texts(fig.axes[0])


@pytest.mark.checks("quantlite.viz.benchmark.plot_var_accuracy")
def test_var_accuracy_empty_results():
    """Edge case: no results draws no bars and does not raise."""
    fig = v_bench.plot_var_accuracy([])
    assert _rects(fig.axes[0]) == []


@pytest.mark.checks("quantlite.viz.benchmark.plot_method_comparison")
def test_method_comparison_bars_are_sharpe_ratios():
    """One bar per method with height equal to its Sharpe ratio, labelled to 2 dp."""
    res = [_cmp("multi_asset", sharpe={"Gaussian MV": 0.5, "QuantLite (CVaR)": 0.9, "Neg": -0.2})]
    fig = v_bench.plot_method_comparison(res)
    ax = fig.axes[0]
    np.testing.assert_allclose(_heights(ax), [0.5, 0.9, -0.2])
    assert {"0.50", "0.90", "-0.20"} <= set(_texts(ax))
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Gaussian MV", "QuantLite", "Neg"]


@pytest.mark.checks("quantlite.viz.benchmark.plot_method_comparison")
def test_method_comparison_later_dataset_overwrites_and_empty_message():
    """Behaviour: if two datasets report the same method the last one wins (no averaging); with
    no Sharpe data a message is drawn instead of bars."""
    res = [_cmp("a", sharpe={"M": 1.0}), _cmp("b", sharpe={"M": 3.0})]
    fig = v_bench.plot_method_comparison(res)
    np.testing.assert_allclose(_heights(fig.axes[0]), [3.0])
    fig2 = v_bench.plot_method_comparison([_cmp("a")])
    assert _texts(fig2.axes[0]) == ["No portfolio-level data available"]
    assert _rects(fig2.axes[0]) == []


@pytest.mark.checks("quantlite.viz.benchmark.plot_risk_estimate_scatter")
def test_risk_estimate_scatter_points(record_property):
    """Each point is (|VaR|, |VaR| x violation_rate / 0.05): the 'implied actual loss' scales the
    predicted loss by the violation rate relative to 5%."""
    m = {"Gaussian (p)": {"var": -0.02, "violation_rate": 0.08},
         "QuantLite EVT": {"var": -0.03, "violation_rate": 0.05},
         "Other": {"var": -0.04}}  # no violation rate: skipped
    fig = v_bench.plot_risk_estimate_scatter([_cmp("d", methods=m)])
    ax = fig.axes[0]
    pts = [tuple(c.get_offsets()[0]) for c in ax.collections]
    np.testing.assert_allclose(pts, [(0.02, 0.02 * 0.08 / 0.05), (0.03, 0.03)])
    assert _legend_texts(ax) == ["Gaussian", "QuantLite EVT"]
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.benchmark.plot_risk_estimate_scatter")
def test_risk_estimate_scatter_calibrated_one_percent_var_on_the_line():
    """A method whose violation rate equals its own alpha (here 1%) is perfectly calibrated and
    belongs on the 45-degree line."""
    m = {"QuantLite EVT": {"var": -0.05, "violation_rate": 0.01}}
    fig = v_bench.plot_risk_estimate_scatter([_cmp("d", methods=m)], alpha=0.01)
    x, y = fig.axes[0].collections[0].get_offsets()[0]
    assert y == pytest.approx(x)
    assert "1%" in fig.axes[0].get_ylabel() and "Actual" not in fig.axes[0].get_ylabel()
    with pytest.raises(ValueError):
        v_bench.plot_risk_estimate_scatter([_cmp("d", methods=m)], alpha=0.0)


@pytest.mark.checks("quantlite.viz.benchmark.plot_crisis_var_comparison")
def test_crisis_var_comparison_dots_are_absolute_losses(record_property):
    """One row per crisis on a shared loss axis: the worst day in blue and the three models'
    VaR in red, teal and green, each dot labelled with its name and its loss in percent."""
    res = [
        _crisis("Global Financial Crisis", 2008, -0.03, -0.06, -0.09, [0.0], alpha=0.001,
                hv=-0.05),
        _crisis("Some Other Event", 2020, -0.02, -0.05, -0.04, [0.0], alpha=0.001, hv=-0.045),
    ]
    fig = v_bench.plot_crisis_var_comparison(res)
    ax = fig.axes[0]
    expected = {"Gaussian 3.0%": 0.03, "Historical 5.0%": 0.05, "EVT 6.0%": 0.06,
                "Worst day 9.0%": 0.09, "Gaussian 2.0%": 0.02, "Historical 4.5%": 0.045,
                "EVT 5.0%": 0.05, "Worst day 4.0%": 0.04}
    got = {t.get_text(): t.get_position()[0] for t in ax.texts}
    assert set(got) == set(expected)
    for text, x in expected.items():
        assert got[text] == pytest.approx(x)
    # rows: the first crisis on top; every label sits within half a row of its crisis
    for t in ax.texts:
        row = 1.0 if t.get_text() in list(expected)[:4] else 0.0
        assert abs(t.get_position()[1] - row) < 0.5
    assert [t.get_text() for t in ax.get_yticklabels()] == ["GFC (2008)", "Some Oth (2020)"]
    dots = {to_hex(c.get_facecolor()[0]).lower(): c.get_offsets()[0] for c in ax.collections}
    assert set(dots) == {PRIMARY, NEGATIVE, POSITIVE, "#76b7b2"}
    assert ax.get_title() == "The Worst Day Against Each Model's 99.9% VaR"
    assert ax.get_legend() is None
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.benchmark.plot_crisis_var_comparison")
def test_crisis_var_comparison_skips_a_model_with_no_var_and_handles_no_results():
    """A hand-built result with no historical VaR (NaN) has no historical dot; no results
    draws an empty chart without raising."""
    res = [_crisis("COVID Crash", 2020, -0.02, -0.05, -0.04, [0.0])]
    ax = v_bench.plot_crisis_var_comparison(res).axes[0]
    assert sorted(_texts(ax)) == ["EVT 5.0%", "Gaussian 2.0%", "Worst day 4.0%"]
    assert ax.get_title() == "The Worst Day Against Each Model's 95% VaR"
    assert _texts(v_bench.plot_crisis_var_comparison([]).axes[0]) == []


@pytest.mark.checks("quantlite.viz.benchmark.plot_var_violations")
def test_var_violations_counts_returns_below_each_var(record_property):
    """A violation is a return strictly below the VaR (a negative number). The counts in the
    legend, the marked points and the stored violation rates agree."""
    rng = np.random.RandomState(4)
    rets = rng.normal(0, 0.02, 60)
    g_var, e_var = -0.03, -0.045
    n_g = int(np.sum(rets < g_var))
    n_e = int(np.sum(rets < e_var))
    cr = _crisis("COVID Crash", 2020, g_var, e_var, float(rets.min()), rets,
                 gr=n_g / 60, er=n_e / 60)
    fig = v_bench.plot_var_violations(cr)
    ax = fig.axes[0]
    np.testing.assert_allclose(_heights(ax), rets)
    assert sorted(_hlines_y(ax)) == [e_var, g_var]
    assert _legend_texts(ax) == [f"Gaussian violations ({n_g})", f"EVT violations ({n_e})"]
    x_marked = ax.collections[0].get_offsets()[:, 0]
    np.testing.assert_allclose(sorted(x_marked), np.where(rets < g_var)[0])
    assert n_g > 0 and n_e > 0 and n_g >= n_e
    assert ax.get_title() == "VaR Violations: COVID Crash (2020)"
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.benchmark.plot_var_violations")
def test_var_violations_alpha_only_labels_and_no_violations():
    """alpha only labels the VaR lines (the VaR values are taken as given), so the bars are the
    same for 0.05 and 0.01 and the label states the level. Edge case: with no return below
    either VaR no violation markers are drawn."""
    rets = np.array([0.01, -0.01, 0.02, -0.005])
    cr = _crisis("Taper Tantrum", 2013, -0.05, -0.08, -0.01, rets)
    a = v_bench.plot_var_violations(cr, alpha=0.05).axes[0]
    b = v_bench.plot_var_violations(cr, alpha=0.01).axes[0]
    assert "Gaussian VaR (95%)" in _texts(a) and "Gaussian VaR (99%)" in _texts(b)
    assert a.get_title() == b.get_title()
    np.testing.assert_allclose(_heights(a), _heights(b))
    assert sorted(_hlines_y(a)) == sorted(_hlines_y(b))
    assert len(a.collections) == 0


@pytest.mark.checks("quantlite.viz.benchmark.plot_var_violations")
def test_var_violations_alpha_defaults_to_the_results_alpha_and_labels_do_not_overlap():
    """With alpha left out the lines are labelled with the result's own level (99.9% for
    alpha = 0.001); an explicit alpha overrides it. Each label sits above its line; when the
    two lines are close the lower line's label hangs below it so they never overprint."""
    rets = np.array([0.01, -0.03, 0.02, -0.06])
    cr = _crisis("Taper Tantrum", 2013, -0.020, -0.021, -0.06, rets, alpha=0.001)
    ax = v_bench.plot_var_violations(cr).axes[0]
    assert "Gaussian VaR (99.9%)" in _texts(ax) and "EVT VaR (99.9%)" in _texts(ax)
    assert "Gaussian VaR (95%)" in _texts(v_bench.plot_var_violations(cr, alpha=0.05).axes[0])
    by = {t.get_text().split(" VaR")[0]: t for t in ax.texts}
    assert by["Gaussian"].get_position()[1] > -0.020  # higher line: label above it
    assert by["EVT"].get_position()[1] < -0.021  # close, lower line: label below it
    far = _crisis("Taper Tantrum", 2013, -0.050, -0.021, -0.06, rets, alpha=0.001)
    by2 = {t.get_text().split(" VaR")[0]: t for t in
           v_bench.plot_var_violations(far).axes[0].texts}
    assert by2["Gaussian"].get_position()[1] > -0.050  # far apart: both above their lines
    assert by2["EVT"].get_position()[1] > -0.021


@pytest.mark.checks("quantlite.viz.benchmark.plot_crisis_timeline")
def test_crisis_timeline_cumulative_path():
    """The path is the compounded cumulative return prod(1 + r) - 1, one panel per crisis."""
    r1 = np.array([-0.02, 0.01, -0.03, 0.005])
    r2 = np.array([0.01, -0.01, -0.02])
    res = [_crisis("COVID Crash", 2020, -0.03, -0.05, -0.03, r1),
           _crisis("SVB Collapse", 2023, -0.02, -0.04, -0.02, r2)]
    fig = v_bench.plot_crisis_timeline(res)
    assert len(fig.axes) == 2
    exp1 = np.cumprod(1 + r1) - 1
    exp2 = np.cumprod(1 + r2) - 1
    np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), exp1)
    np.testing.assert_allclose(fig.axes[1].lines[0].get_ydata(), exp2)
    assert fig.axes[0].get_title(loc="left") == "COVID Crash (2020)"
    one = v_bench.plot_crisis_timeline(res[:1])
    assert len(one.axes) == 1


@pytest.mark.checks("quantlite.viz.benchmark.plot_crisis_timeline")
def test_crisis_timeline_envelope_is_root_days_times_var():
    """The 'VaR envelope' at day k is VaR x sqrt(k) (square-root-of-time), for both VaRs, and
    the chart says so."""
    r = np.array([-0.02, 0.01, -0.03, 0.005])
    cr = _crisis("Taper Tantrum", 2013, -0.03, -0.05, -0.03, r)
    ax = v_bench.plot_crisis_timeline([cr]).axes[0]
    np.testing.assert_allclose(ax.lines[1].get_ydata(), np.sqrt(np.arange(1, 5)) * -0.03)
    np.testing.assert_allclose(ax.lines[2].get_ydata(), np.sqrt(np.arange(1, 5)) * -0.05)
    assert any("sqrt" in x for x in _texts(ax))


@pytest.mark.checks("quantlite.viz.benchmark.plot_crisis_timeline")
def test_crisis_timeline_envelope_is_not_a_linear_sum_of_daily_vars():
    """At day 5 a daily VaR of -0.05 gives an envelope of -0.05 x sqrt(5), not the linear
    5 x -0.05 = -0.25 that sat beside a compounded path."""
    var = -0.05
    cr = _crisis("Taper Tantrum", 2013, var, var, var, np.full(5, var))
    ax = v_bench.plot_crisis_timeline([cr]).axes[0]
    assert ax.lines[1].get_ydata()[-1] == pytest.approx(var * np.sqrt(5))


@pytest.mark.checks("quantlite.viz.benchmark.plot_crisis_timeline")
def test_crisis_timeline_stops_the_axis_at_minus_100_percent_and_says_where_lines_leave():
    """A cumulative return cannot pass -100%. When a root-of-time envelope does (a 12% daily
    VaR over 100 days reaches -120%) the axis stops at -105%, the envelope data are kept
    whole, and the label gives the day the line leaves the panel (day 70: 0.12 x sqrt(70)
    first exceeds 1.0)."""
    r = np.full(100, -0.004)
    cr = _crisis("Crypto Winter", 2022, -0.12, -0.20, -0.004, r, alpha=0.001)
    ax = v_bench.plot_crisis_timeline([cr]).axes[0]
    assert ax.get_ylim()[0] == pytest.approx(-1.05)
    np.testing.assert_allclose(ax.lines[1].get_ydata(), np.sqrt(np.arange(1, 101)) * -0.12)
    texts = _texts(ax)
    assert any("Gaussian" in t and "below -100% from day 70" in t for t in texts)
    assert any("EVT" in t and "below -100% from day 26" in t for t in texts)
    # an envelope that stays on the panel is labelled at its end with no such note
    ok = _crisis("Taper Tantrum", 2013, -0.03, -0.05, -0.03, np.array([-0.02, 0.01, -0.03]))
    ax2 = v_bench.plot_crisis_timeline([ok]).axes[0]
    assert not any("below -100%" in t for t in _texts(ax2))
    assert ax2.get_title(loc="left") == "Taper Tantrum (2013)"


@pytest.mark.checks("quantlite.viz.benchmark.plot_crisis_timeline")
def test_crisis_timeline_no_crises_raises():
    """Edge case: an empty list is an error (loud), not an empty figure."""
    with pytest.raises(ValueError):
        v_bench.plot_crisis_timeline([])


def _speed(op, n, ql, bl):
    return SpeedResult(operation=op, data_size=n, quantlite_time=ql, baseline_time=bl,
                       speedup=bl / ql)


@pytest.mark.checks("quantlite.viz.benchmark.plot_scaling")
def test_scaling_lines_are_time_against_size(record_property):
    """One line per operation: x = data size, y = QuantLite time in seconds, log-log axes."""
    res = [_speed("VaR (hist)", 100, 0.001, 0.002), _speed("VaR (hist)", 1000, 0.004, 0.01),
           _speed("CVaR (hist)", 100, 0.002, 0.004), _speed("CVaR (hist)", 1000, 0.009, 0.03)]
    fig = v_bench.plot_scaling(res)
    ax = fig.axes[0]
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [100, 1000])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [0.001, 0.004])
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [0.002, 0.009])
    assert ax.get_xscale() == "log" and ax.get_yscale() == "log"
    assert _legend_texts(ax) == ["VaR", "CVaR"]
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.benchmark.plot_scaling")
def test_scaling_unsorted_sizes_are_sorted_before_joining():
    """Points are sorted by data size before they are joined, with times kept paired."""
    res = [_speed("Op", 1000, 0.01, 0.02), _speed("Op", 100, 0.001, 0.002)]
    ax = v_bench.plot_scaling(res).axes[0]
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [100, 1000])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [0.001, 0.01])


@pytest.mark.checks("quantlite.viz.benchmark.plot_speed_comparison")
def test_speed_comparison_bars_in_milliseconds(record_property):
    """Bars are times in milliseconds (seconds x 1000) at the target size, with the speed-up
    printed beside them."""
    res = [_speed("VaR (hist)", 10_000, 0.002, 0.01), _speed("CVaR (hist)", 10_000, 0.004, 0.02),
           _speed("VaR (hist)", 1_000, 0.0005, 0.001)]
    fig = v_bench.plot_speed_comparison(res)
    ax = fig.axes[0]
    w = [r[2] for r in _rects(ax)]
    np.testing.assert_allclose(w, [2.0, 4.0, 10.0, 20.0])
    assert {"5.0x"} <= set(_texts(ax))
    assert [t.get_text() for t in ax.get_yticklabels()] == ["VaR", "CVaR"]
    assert ax.get_title() == "Speed Comparison at 10,000 Observations"
    assert _legend_texts(ax) == ["QuantLite", "Baseline"]
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.benchmark.plot_speed_comparison")
def test_speed_comparison_nearest_size_and_empty():
    """Behaviour: with no result at target_size the nearest available size is shown and named in
    the title; with no results the chart is empty and does not raise."""
    res = [_speed("Op", 1_000, 0.001, 0.003), _speed("Op", 100_000, 0.1, 0.2)]
    ax = v_bench.plot_speed_comparison(res, target_size=10_000).axes[0]
    np.testing.assert_allclose([r[2] for r in _rects(ax)], [1.0, 3.0])
    assert ax.get_title() == "Speed Comparison at 1,000 Observations"
    ax2 = v_bench.plot_speed_comparison([]).axes[0]
    assert _rects(ax2) == []


@pytest.mark.checks("quantlite.viz.benchmark.plot_speed_comparison")
def test_speed_comparison_label_is_the_stored_speedup():
    """Behaviour: the printed factor is the stored speedup field, not baseline / quantlite
    recomputed. Here the stored value (9.0) disagrees with the times (0.01 / 0.002 = 5)."""
    bad = SpeedResult("Op", 10_000, 0.002, 0.01, 9.0)
    ax = v_bench.plot_speed_comparison([bad]).axes[0]
    assert "9.0x" in _texts(ax) and "5.0x" not in _texts(ax)


@pytest.mark.checks("quantlite.viz.benchmark.plot_benchmark_summary")
def test_benchmark_summary_four_panels_carry_the_inputs():
    """Top-left: mean violation rates; top-right: Sharpe ratios; bottom-left: stored violation
    rates per crisis; bottom-right: speed-ups at 10,000 observations."""
    comp = [_cmp("d1", {"G (x)": 0.08, "E (y)": 0.05}, {"G (x)": 0.4, "QuantLite (y)": 0.7}),
            _cmp("d2", {"G (x)": 0.06, "E (y)": 0.04}, {})]
    cr = [_crisis("COVID Crash", 2020, -0.03, -0.05, -0.1, [0.0], gr=0.2, er=0.05),
          _crisis("SVB Collapse", 2023, -0.03, -0.05, -0.1, [0.0], gr=0.1, er=0.0)]
    sp = [_speed("A (x)", 10_000, 0.002, 0.01), _speed("B (x)", 10_000, 0.01, 0.005)]
    fig = v_bench.plot_benchmark_summary(comp, cr, sp, alpha=0.05)
    ax = fig.axes
    np.testing.assert_allclose(_heights(ax[0]), [0.07, 0.045])
    np.testing.assert_allclose(_heights(ax[1]), [0.4, 0.7])
    h3 = _heights(ax[2])
    np.testing.assert_allclose(h3[:2], [0.2, 0.1])
    np.testing.assert_allclose(h3[2:], [0.05, 0.0])
    np.testing.assert_allclose([r[2] for r in _rects(ax[3])], [5.0, 0.5])
    assert any(y == pytest.approx(0.05) for y in _hlines_y(ax[0]))


@pytest.mark.checks("quantlite.viz.benchmark.plot_benchmark_summary")
def test_benchmark_summary_var_panel_is_the_99_9_percent_breach_ratio():
    """With coverage rows the VaR panel shows each method's breach ratio at the highest
    confidence level, averaged over the datasets, with a reference line at 1 and the ratio
    printed over each bar; the crisis panel title names the results' level."""
    g, h, e = ("Gaussian VaR (parametric)", "Historical VaR (scipy baseline)",
               "QuantLite EVT VaR (GPD)")
    comp = [_cmp("sp500", coverage=_cov({g: [0.9, 1.5, 5.0], h: [1, 1, 1.2], e: [1, 1, 1.0]})),
            _cmp("emerging_market",
                 coverage=_cov({g: [0.7, 1.5, 7.0], h: [1, 1, 1.4], e: [1, 1, 1.2]}))]
    cr = [_crisis("COVID Crash", 2020, -0.03, -0.05, -0.1, [0.0], gr=0.4, er=0.3, alpha=0.001)]
    fig = v_bench.plot_benchmark_summary(comp, cr, [])
    ax = fig.axes[0]
    np.testing.assert_allclose(_heights(ax), [6.0, 1.3, 1.1])
    assert {"6.0x", "1.3x", "1.1x"} <= set(_texts(ax))
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Gaussian", "Historical", "EVT"]
    assert any(y == pytest.approx(1.0) for y in _hlines_y(ax))
    assert ax.get_title() == "VaR Accuracy at 99.9% (breaches / stated rate)"
    assert fig.axes[2].get_title() == "Crisis VaR Violations at 99.9%"
    cols = [to_hex(p.get_facecolor()).lower() for p in ax.patches]
    # One colour per model, the same as in the coverage chart; the bar's height carries the
    # ratio. (A colour by closeness to 1 drew a 1.32x bar like a 6.0x one.)
    assert cols == [NEGATIVE, v_bench.NEUTRAL.lower(), POSITIVE]


@pytest.mark.checks("quantlite.viz.benchmark.plot_benchmark_summary")
def test_benchmark_summary_empty_inputs_and_colour_rule_differs():
    """Edge case: empty inputs draw four empty panels. Behaviour: the VaR panel colours a 7% rate
    red, while plot_var_accuracy colours the same rate amber (two colour rules for one quantity)."""
    fig = v_bench.plot_benchmark_summary([], [], [])
    assert len(fig.axes) == 4
    comp = [_cmp("d", {"M": 0.07})]
    summary = v_bench.plot_benchmark_summary(comp, [], [])
    c_sum = to_hex(summary.axes[0].patches[0].get_facecolor()).lower()
    c_acc = to_hex(v_bench.plot_var_accuracy(comp).axes[0].patches[0].get_facecolor()).lower()
    assert (c_sum, c_acc) == (NEGATIVE, SECONDARY)


# ===========================================================================
# quantlite.viz.dependency
# ===========================================================================

class _StubCopula:
    """A copula stand-in with known tail dependence and uniform samples."""

    def __init__(self, lower, upper, degenerate=False):
        self._l, self._u, self._deg = lower, upper, degenerate

    def simulate(self, n, rng_seed=None):
        if self._deg:
            return np.full((n, 2), 0.5)
        rng = np.random.RandomState(rng_seed)
        u = rng.uniform(size=n)
        return np.column_stack([u, np.clip(u + rng.normal(0, 0.2, n), 0.001, 0.999)])

    def tail_dependence(self):
        return {"lower": self._l, "upper": self._u}


def _bivariate(n=300, seed=3):
    rng = np.random.RandomState(seed)
    return rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], n)


@pytest.mark.checks("quantlite.viz.dependency.plot_copula_contour")
def test_copula_contour_scatter_ranks_tail_text_and_marginals():
    """Scatter points are the pseudo-observations rank/(n+1); the annotated tail dependence is
    what the copula reports; the marginal histograms are densities (area 1)."""
    data = _bivariate()
    n = len(data)
    fig, ax = v_dep.plot_copula_contour(_StubCopula(0.123, 0.045), data)
    ranks = np.argsort(np.argsort(data, axis=0), axis=0) + 1
    np.testing.assert_allclose(ax.collections[0].get_offsets(), ranks / (n + 1))
    assert "Lower tail dep: 0.123" in _texts(ax) and "Upper tail dep: 0.045" in _texts(ax)
    assert ax.get_xlim() == (0.0, 1.0) and ax.get_ylim() == (0.0, 1.0)
    assert ax.get_title() == "_StubCopula vs Gaussian (grey)"
    for a in fig.axes:
        if a is not ax:
            area = sum(p.get_width() * p.get_height() for p in a.patches) if a is fig.axes[1] \
                else sum(p.get_width() * p.get_height() for p in a.patches)
            assert area == pytest.approx(1.0, rel=1e-6)


@pytest.mark.checks("quantlite.viz.dependency.plot_copula_contour")
def test_copula_contour_clayton_lower_tail_closed_form():
    """Clayton's lower tail dependence is 2^(-1/theta) and its upper is 0 (Joe 1997). For
    theta = 2 the chart prints 0.707 and 0.000."""
    from quantlite.dependency.copulas import ClaytonCopula

    cop = ClaytonCopula()
    cop.theta = 2.0
    fig, ax = v_dep.plot_copula_contour(cop, _bivariate())
    assert f"Lower tail dep: {2 ** -0.5:.3f}" in _texts(ax)
    assert "Upper tail dep: 0.000" in _texts(ax)


@pytest.mark.checks("quantlite.viz.dependency.plot_copula_contour")
def test_copula_contour_degenerate_samples_drop_contour_with_a_note():
    """When the fitted copula's samples cannot be smoothed (all identical) the blue contour is
    skipped and a note on the chart says the density contour was not drawn."""
    data = _bivariate()
    ok_fig, ok_ax = v_dep.plot_copula_contour(_StubCopula(0.1, 0.1), data)
    bad_fig, bad_ax = v_dep.plot_copula_contour(_StubCopula(0.1, 0.1, degenerate=True), data)
    assert len(bad_ax.collections) < len(ok_ax.collections)
    assert any("contour not drawn" in t.lower() and "degenerate" in t for t in _texts(bad_ax))
    assert not any("contour not drawn" in t.lower() for t in _texts(ok_ax))


@pytest.mark.checks("quantlite.viz.dependency.plot_copula_contour")
@pytest.mark.checks("quantlite.viz.dependency.plot_correlation_matrix")
@pytest.mark.checks("quantlite.viz.dependency.plot_stress_correlation")
@pytest.mark.checks("quantlite.viz.dependency.plot_correlation_dynamics")
def test_dependency_charts_refuse_unknown_backend():
    """An unknown backend raises ValueError (no silent fallback)."""
    c = pd.DataFrame(np.eye(2), columns=["a", "b"], index=["a", "b"])
    with pytest.raises(ValueError):
        v_dep.plot_copula_contour(_StubCopula(0, 0), _bivariate(), backend="plotly")
    with pytest.raises(ValueError):
        v_dep.plot_correlation_matrix(c, backend="plotly")
    with pytest.raises(ValueError):
        v_dep.plot_stress_correlation(c, c, backend="plotly")
    with pytest.raises(ValueError):
        v_dep.plot_correlation_dynamics(np.arange(5.0), np.arange(5.0), backend="plotly")


@pytest.mark.checks("quantlite.viz.dependency.plot_correlation_matrix")
def test_correlation_matrix_cells_labels_and_default_size():
    """Cells, annotations and tick labels are the matrix as given (no reordering, although the
    docstring mentions optional clustering); colour scale [-1, 1]; default size from n."""
    rng = np.random.RandomState(8)
    x = rng.normal(size=(100, 4))
    x[:, 2] -= x[:, 0]
    c = np.corrcoef(x, rowvar=False)
    names = ["w", "x", "y", "z"]
    df = pd.DataFrame(c, index=names, columns=names)
    fig, ax = v_dep.plot_correlation_matrix(df)
    np.testing.assert_allclose(ax.images[0].get_array(), c)
    assert ax.images[0].get_clim() == (-1.0, 1.0)
    cells = [t for t in ax.texts]
    assert [t.get_text() for t in cells] == [f"{v:.2f}" for v in c.ravel()]
    assert [t.get_text() for t in ax.get_xticklabels()] == names
    assert [t.get_text() for t in ax.get_yticklabels()] == names
    np.testing.assert_allclose(fig.get_size_inches(), (max(6, 4 * 0.8), max(5, 4 * 0.7)))


@pytest.mark.checks("quantlite.viz.dependency.plot_stress_correlation")
def test_stress_correlation_panels_show_each_matrix():
    """Left panel is the calm matrix, right the stress matrix, same [-1, 1] scale."""
    calm = pd.DataFrame([[1, .2], [.2, 1]], index=list("AB"), columns=list("AB"))
    stress = pd.DataFrame([[1, .9], [.9, 1]], index=list("AB"), columns=list("AB"))
    fig, axes = v_dep.plot_stress_correlation(calm, stress)
    np.testing.assert_allclose(axes[0].images[0].get_array(), calm.values)
    np.testing.assert_allclose(axes[1].images[0].get_array(), stress.values)
    assert _texts(axes[0]) == ["1.00", "0.20", "0.20", "1.00"]
    assert _texts(axes[1]) == ["1.00", "0.90", "0.90", "1.00"]
    assert axes[0].images[0].get_clim() == axes[1].images[0].get_clim() == (-1.0, 1.0)


@pytest.mark.checks("quantlite.viz.dependency.plot_stress_correlation")
def test_stress_correlation_average_change_two_assets():
    """With two assets the average change is the single off-diagonal difference 0.9 - 0.2."""
    calm = pd.DataFrame([[1, .2], [.2, 1]], index=list("AB"), columns=list("AB"))
    stress = pd.DataFrame([[1, .9], [.9, 1]], index=list("AB"), columns=list("AB"))
    fig, _ = v_dep.plot_stress_correlation(calm, stress)
    assert fig._suptitle.get_text() == "Correlation: Calm vs Stress (avg change: +0.700)"


@pytest.mark.checks("quantlite.viz.dependency.plot_stress_correlation")
def test_stress_correlation_average_change_three_assets():
    """Average correlation change = mean of the off-diagonal (upper-triangle) entries of the
    stress matrix minus the same for the calm matrix."""
    calm = pd.DataFrame([[1, .2, .3], [.2, 1, .4], [.3, .4, 1]], index=list("ABC"),
                        columns=list("ABC"))
    stress = pd.DataFrame([[1, .6, .7], [.6, 1, .8], [.7, .8, 1]], index=list("ABC"),
                          columns=list("ABC"))
    iu = np.triu_indices(3, 1)
    expected = stress.values[iu].mean() - calm.values[iu].mean()
    fig, _ = v_dep.plot_stress_correlation(calm, stress)
    shown = float(re.search(r"avg change: ([+-][\d.]+)", fig._suptitle.get_text()).group(1))
    assert shown == pytest.approx(expected, abs=5e-4)


@pytest.mark.checks("quantlite.viz.dependency.plot_correlation_dynamics")
def test_correlation_dynamics_rolling_and_overall_correlation():
    """The line is the rolling Pearson correlation over a trailing window (NaN until the window
    is full); the dotted line and its label are the full-sample Pearson correlation."""
    rng = np.random.RandomState(9)
    x = rng.normal(size=120)
    y = 0.5 * x + rng.normal(size=120)
    w = 30
    fig, ax = v_dep.plot_correlation_dynamics(x, y, window=w)
    yd = np.asarray(ax.lines[0].get_ydata(), dtype=float)
    assert len(yd) == 120 and np.isnan(yd[: w - 1]).all()
    expected = [np.corrcoef(x[i - w + 1:i + 1], y[i - w + 1:i + 1])[0, 1]
                for i in range(w - 1, 120)]
    np.testing.assert_allclose(yd[w - 1:], expected, atol=1e-12)
    overall = np.corrcoef(x, y)[0, 1]
    assert any(v == pytest.approx(overall) for v in _hlines_y(ax))
    assert f"Overall: {overall:.3f}" in _texts(ax)
    assert ax.get_title() == "Rolling 30-Period Correlation"
    assert ax.get_ylim() == (-1.05, 1.05)


@pytest.mark.checks("quantlite.viz.dependency.plot_correlation_dynamics")
def test_correlation_dynamics_constant_series_and_short_input():
    """Edge cases: a constant series has undefined correlation, drawn as NaN with label
    'Overall: nan'; a window longer than the data draws an all-NaN line without raising."""
    fig, ax = v_dep.plot_correlation_dynamics(np.ones(50), np.arange(50.0), window=10)
    assert np.isnan(np.asarray(ax.lines[0].get_ydata(), dtype=float)).all()
    assert "Overall: nan" in _texts(ax)
    fig2, ax2 = v_dep.plot_correlation_dynamics(np.arange(5.0), np.arange(5.0)[::-1], window=60)
    assert np.isnan(np.asarray(ax2.lines[0].get_ydata(), dtype=float)).all()


# ===========================================================================
# quantlite.viz.explain
# ===========================================================================

@pytest.mark.checks("quantlite.viz.explain.plot_risk_waterfall")
def test_risk_waterfall_bars_stack_to_total():
    """Waterfall: components stack from zero; diversification = total - sum(components) steps
    back down to the total; the last bar is the total from zero; labels are 4 dp."""
    comp = {"A": 0.03, "B": 0.02, "C": 0.01}
    fig = v_exp.plot_risk_waterfall(comp, 0.05)
    ax = fig.axes[0]
    rects = _rects(ax)
    bottoms = [r[1] for r in rects]
    heights = [r[3] for r in rects]
    np.testing.assert_allclose(bottoms, [0.0, 0.03, 0.05, 0.05, 0.0])
    np.testing.assert_allclose(heights, [0.03, 0.02, 0.01, 0.01, 0.05])
    # the diversification bar ends where the total bar ends
    assert bottoms[3] == pytest.approx(heights[4])
    assert [t.get_text() for t in ax.get_xticklabels()] == \
        ["A", "B", "C", "Diversification", "Total CVaR"]
    assert _texts(ax) == ["0.0300", "0.0200", "0.0100", "-0.0100", "0.0500"]


@pytest.mark.checks("quantlite.viz.explain.plot_risk_waterfall")
def test_risk_waterfall_negative_component():
    """A negative component steps down from the running total; the final step still lands on
    the total. Components 0.03 and -0.01 sum to 0.02; with total 0.015 the diversification
    step is -0.005."""
    fig = v_exp.plot_risk_waterfall({"A": 0.03, "B": -0.01}, 0.015)
    rects = _rects(fig.axes[0])
    np.testing.assert_allclose([r[1] for r in rects], [0.0, 0.02, 0.015, 0.0])
    np.testing.assert_allclose([r[3] for r in rects], [0.03, 0.01, 0.005, 0.015])


@pytest.mark.checks("quantlite.viz.explain.plot_marginal_risk")
def test_marginal_risk_sorted_by_magnitude_largest_on_top():
    """Bars are sorted by absolute value, ascending from the bottom so the largest is on top;
    labels carry the sign."""
    m = {"A": 0.002, "B": -0.005, "C": 0.001}
    fig = v_exp.plot_marginal_risk(m)
    ax = fig.axes[0]
    names = [t.get_text() for t in ax.get_yticklabels()]
    assert names == ["C", "A", "B"]
    np.testing.assert_allclose([r[2] for r in _rects(ax)], [0.001, 0.002, -0.005])
    assert _texts(ax) == ["+0.0010", "+0.0020", "-0.0050"]
    cols = [to_hex(p.get_facecolor()).lower() for p in ax.patches]
    assert cols == [NEGATIVE, NEGATIVE, POSITIVE]  # positive marginal CVaR red, negative green


@pytest.mark.checks("quantlite.viz.explain.plot_marginal_risk")
def test_marginal_risk_empty():
    """Edge case: no assets draws no bars without raising."""
    fig = v_exp.plot_marginal_risk({})
    assert _rects(fig.axes[0]) == []


@pytest.mark.checks("quantlite.viz.explain.plot_factor_attribution")
def test_factor_attribution_shares_sum_to_100():
    """Each bar is the factor's share of the total (factors plus idiosyncratic), in percent."""
    fig = v_exp.plot_factor_attribution({"Market": 0.6, "Size": 0.2}, 0.2)
    ax = fig.axes[0]
    np.testing.assert_allclose(_heights(ax), [60.0, 20.0, 20.0])
    assert sum(_heights(ax)) == pytest.approx(100.0)
    assert _texts(ax) == ["60.0%", "20.0%", "20.0%"]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Market", "Size", "Idiosyncratic"]


@pytest.mark.checks("quantlite.viz.explain.plot_factor_attribution")
def test_factor_attribution_zero_total():
    """Edge case: all-zero risks draw zero-height bars labelled 0.0%."""
    fig = v_exp.plot_factor_attribution({"Market": 0.0}, 0.0)
    assert list(_heights(fig.axes[0])) == [0.0, 0.0]
    assert _texts(fig.axes[0]) == ["0.0%", "0.0%"]


@pytest.mark.checks("quantlite.viz.explain.plot_regime_summary")
def test_regime_summary_shading_and_fallback_table():
    """Regime runs are shaded [start, first index after the run); the fallback table gives, per
    regime, the observation count, the mean return and sample std (ddof=1) x sqrt(252)."""
    rng = np.random.RandomState(10)
    ret = rng.normal(0.0005, 0.01, 12)
    lab = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 2, 2, 2])
    fig = v_exp.plot_regime_summary(pd.Series(ret), lab)
    top, bot = fig.axes
    spans = sorted(_span_x(p) for p in top.patches)
    assert spans == sorted((float(s), float(e)) for _, s, e in _run_bounds(lab.tolist()))
    table = bot.tables[0]
    cells = {k: c.get_text().get_text() for k, c in table.get_celld().items()}
    assert [cells[(0, j)] for j in range(4)] == ["Regime", "Observations", "Mean Return",
                                                 "Volatility"]
    for row, regime in enumerate([0, 1, 2], start=1):
        r = ret[lab == regime]
        assert cells[(row, 0)] == str(regime)
        assert cells[(row, 1)] == str(len(r))
        assert cells[(row, 2)] == f"{r.mean():.4%}"
        assert cells[(row, 3)] == f"{r.std(ddof=1) * np.sqrt(252):.1%}"


@pytest.mark.checks("quantlite.viz.explain.plot_regime_summary")
def test_regime_summary_stats_table_prints_given_statistics():
    """With RegimeStats the table prints those figures: proportion as %, annualised volatility
    to 1 dp of a percent, mean duration with a 'd' suffix (days), Sharpe to 2 dp."""
    ret = np.array([0.01, -0.01, 0.02, -0.02, 0.01, 0.0])
    lab = np.array([0, 0, 1, 1, 0, 0])
    stats_ = [RegimeStats(0, "Calm", 4, 4 / 6, 0.003, 0.1234, 2.0, 0.567),
              RegimeStats(1, "Crisis", 2, 2 / 6, -0.01, 0.4567, 2.0, -1.234)]
    fig = v_exp.plot_regime_summary(ret, lab, regime_stats=stats_)
    cells = {k: c.get_text().get_text() for k, c in fig.axes[1].tables[0].get_celld().items()}
    assert [cells[(1, j)] for j in range(6)] == ["0", "Calm", "67%", "12.3%", "2d", "0.57"]
    assert [cells[(2, j)] for j in range(6)] == ["1", "Crisis", "33%", "45.7%", "2d", "-1.23"]


@pytest.mark.checks("quantlite.viz.explain.plot_regime_summary")
def test_regime_summary_with_dates_shades_to_last_date():
    """With dates, a run is shaded from its first date to the first date of the next run; the
    final run ends at the last date."""
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    lab = np.array([0, 0, 1, 1, 1, 1])
    fig = v_exp.plot_regime_summary(np.full(6, 0.001), lab, dates=dates)
    spans = sorted(_span_x(p) for p in fig.axes[0].patches)
    d = mdates.date2num(dates)
    assert spans == [(d[0], d[2]), (d[2], d[5])]


@pytest.mark.checks("quantlite.viz.explain.plot_regime_summary")
def test_regime_summary_cumulative_return_axis_is_a_return():
    """An axis labelled 'Cumulative Return' shows prod(1 + r) - 1."""
    ret = np.array([0.10, 0.10])
    fig = v_exp.plot_regime_summary(ret, np.array([0, 0]))
    top = fig.axes[0]
    assert top.get_ylabel() == "Cumulative Return"
    np.testing.assert_allclose(top.lines[0].get_ydata(), [0.10, 0.21])


@pytest.mark.checks("quantlite.viz.explain.plot_regime_transition_matrix")
def test_regime_transition_matrix_cells_and_labels():
    """Cells and percentage annotations are the matrix given; rows are 'From', columns 'To'."""
    p = np.array([[0.9, 0.1, 0.0], [0.2, 0.7, 0.1], [0.0, 0.5, 0.5]])
    df = pd.DataFrame(p, index=["calm", "mid", "crisis"], columns=["calm", "mid", "crisis"])
    fig = v_exp.plot_regime_transition_matrix(df)
    ax = fig.axes[0]
    np.testing.assert_allclose(ax.images[0].get_array(), p)
    assert ax.images[0].get_clim() == (0.0, 1.0)
    assert _texts(ax) == [f"{v:.1%}" for v in p.ravel()]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["To calm", "To mid", "To crisis"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["From calm", "From mid", "From crisis"]


@pytest.mark.checks("quantlite.viz.explain.plot_regime_transition_matrix")
def test_regime_transition_matrix_does_not_check_rows_sum_to_one():
    """Behaviour: a matrix whose rows do not sum to 1 is drawn as given, without warning."""
    p = np.array([[0.5, 0.1], [0.2, 0.2]])
    df = pd.DataFrame(p, index=["a", "b"], columns=["a", "b"])
    fig = v_exp.plot_regime_transition_matrix(df)
    assert _texts(fig.axes[0]) == ["50.0%", "10.0%", "20.0%", "20.0%"]


@pytest.mark.checks("quantlite.viz.explain.plot_whatif_comparison")
def test_whatif_comparison_bars_per_scenario_and_metric(record_property):
    """Bars: one per (scenario, metric) with height equal to the table entry, grouped by metric;
    default metrics are Sharpe, CVaR (95%) and Max Drawdown."""
    df = pd.DataFrame(
        {"Sharpe": [0.8, 1.1], "CVaR (95%)": [0.04, 0.03], "Max Drawdown": [0.2, 0.15],
         "Vol": [0.1, 0.09]},
        index=["Base", "Hedged"],
    )
    fig = v_exp.plot_whatif_comparison(df)
    ax = fig.axes[0]
    np.testing.assert_allclose(_heights(ax), [0.8, 0.04, 0.2, 1.1, 0.03, 0.15])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Sharpe", "CVaR (95%)", "Max Drawdown"]
    assert _texts(ax) == ["0.800", "0.040", "0.200", "1.100", "0.030", "0.150"]
    assert _legend_texts(ax) == ["Base", "Hedged"]
    _legend(record_property, ax)


@pytest.mark.checks("quantlite.viz.explain.plot_whatif_comparison")
def test_whatif_comparison_fallback_columns_and_unknown_metric():
    """With none of the default names present the first three columns are used; an unknown
    metric name raises KeyError."""
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0], "c": [5.0, 6.0], "d": [7.0, 8.0]},
                      index=["s1", "s2"])
    fig = v_exp.plot_whatif_comparison(df)
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ["a", "b", "c"]
    with pytest.raises(KeyError):
        v_exp.plot_whatif_comparison(df, metrics=["zzz"])


@pytest.mark.checks("quantlite.viz.explain.plot_whatif_tornado")
def test_whatif_tornado_deltas_sorted_by_impact():
    """Each bar is scenario metric minus base metric; sorted by absolute size, largest on top."""
    base = {"cvar_95": 0.05}
    sc = {"A": {"cvar_95": 0.08}, "B": {"cvar_95": 0.04}, "C": {"cvar_95": 0.055}}
    fig = v_exp.plot_whatif_tornado(base, sc)
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["C", "B", "A"]
    np.testing.assert_allclose([r[2] for r in _rects(ax)], [0.005, -0.01, 0.03], atol=1e-12)
    assert _texts(ax) == ["+0.0050", "-0.0100", "+0.0300"]
    assert ax.get_xlabel() == "Change in cvar_95 vs Base Case"


@pytest.mark.checks("quantlite.viz.explain.plot_whatif_tornado")
def test_whatif_tornado_missing_metric_is_an_error():
    """A scenario without the requested metric has no delta to draw; that is an error."""
    with pytest.raises((KeyError, ValueError)):
        v_exp.plot_whatif_tornado({"cvar_95": 0.05}, {"A": {"cvar_95": 0.06}, "B": {}})


@pytest.mark.checks("quantlite.viz.explain.plot_whatif_tornado")
def test_whatif_tornado_colour_assumes_higher_is_worse():
    """Behaviour: an increase is always red and a decrease green, whatever the metric, so a
    Sharpe improvement is drawn red."""
    fig = v_exp.plot_whatif_tornado({"sharpe": 1.0}, {"Better": {"sharpe": 1.5}}, metric="sharpe")
    assert to_hex(fig.axes[0].patches[0].get_facecolor()).lower() == NEGATIVE


@pytest.mark.checks("quantlite.viz.explain.plot_correlation_stress")
def test_correlation_stress_panels_show_each_matrix():
    """Left panel is the normal matrix, right the stressed matrix, annotated to 2 dp."""
    n = pd.DataFrame([[1, .1], [.1, 1]], index=["A", "B"], columns=["A", "B"])
    s = pd.DataFrame([[1, .8], [.8, 1]], index=["A", "B"], columns=["A", "B"])
    fig = v_exp.plot_correlation_stress(n, s)
    a1, a2 = fig.axes[:2]
    np.testing.assert_allclose(a1.images[0].get_array(), n.values)
    np.testing.assert_allclose(a2.images[0].get_array(), s.values)
    assert _texts(a1) == ["1.00", "0.10", "0.10", "1.00"]
    assert _texts(a2) == ["1.00", "0.80", "0.80", "1.00"]
    assert [t.get_text() for t in a1.get_xticklabels()] == ["A", "B"]


@pytest.mark.checks("quantlite.viz.explain.plot_correlation_stress")
def test_correlation_stress_labels_follow_each_matrix():
    """A stressed matrix in another asset order is reindexed to the first matrix's order, so
    each cell carries its own pair of names; different assets raise ValueError."""
    n = pd.DataFrame(np.eye(3), index=list("ABC"), columns=list("ABC"))
    s_vals = pd.DataFrame(np.eye(3), index=list("ABC"), columns=list("ABC"))
    s_vals.loc["A", "C"] = s_vals.loc["C", "A"] = 0.8
    s = s_vals.loc[list("CBA"), list("CBA")]
    fig = v_exp.plot_correlation_stress(n, s)
    assert [t.get_text() for t in fig.axes[1].get_xticklabels()] == list("ABC")
    np.testing.assert_allclose(fig.axes[1].images[0].get_array(), s_vals.values)
    bad = pd.DataFrame(np.eye(3), index=list("ABD"), columns=list("ABD"))
    with pytest.raises(ValueError, match="same assets"):
        v_exp.plot_correlation_stress(n, bad)


@pytest.mark.checks("quantlite.viz.explain.plot_weight_changes")
def test_weight_changes_dots_arrows_and_deltas():
    """Assets are the sorted union; a missing weight counts as 0; every change larger than 1e-6
    gets an arrow and a signed label to 3 dp, green for an increase and red for a decrease."""
    prev = {"B": 0.4, "A": 0.5, "C": 0.1}
    curr = {"A": 0.3, "B": 0.4, "D": 0.3}
    fig = v_exp.plot_weight_changes(prev, curr)
    ax = fig.axes[0]
    assets = ["A", "B", "C", "D"]
    assert [t.get_text() for t in ax.get_yticklabels()] == assets
    np.testing.assert_allclose(ax.collections[0].get_offsets()[:, 0], [0.5, 0.4, 0.1, 0.0])
    np.testing.assert_allclose(ax.collections[1].get_offsets()[:, 0], [0.3, 0.4, 0.0, 0.3])
    np.testing.assert_allclose(ax.collections[0].get_offsets()[:, 1], [0, 1, 2, 3])
    labels = [t for t in ax.texts if t.get_text()]
    assert sorted(t.get_text() for t in labels) == ["+0.300", "-0.100", "-0.200"]
    colour = {t.get_text(): to_hex(t.get_color()).lower() for t in labels}
    assert colour["+0.300"] == POSITIVE and colour["-0.200"] == NEGATIVE
    arrows = [t for t in ax.texts if t.get_text() == ""]
    assert len(arrows) == 3  # B is unchanged: no arrow


@pytest.mark.checks("quantlite.viz.explain.plot_weight_changes")
def test_weight_changes_empty():
    """Edge case: two empty dicts draw an empty chart without raising."""
    fig = v_exp.plot_weight_changes({}, {})
    assert [t for t in fig.axes[0].texts if t.get_text()] == []


# ===========================================================================
# quantlite.viz.funding
# ===========================================================================

def _rates(values, hours=8, start="2024-01-01"):
    idx = pd.date_range(start=start, periods=len(values), freq=f"{hours}h", tz="UTC")
    return pd.Series(np.asarray(values, dtype=float), index=idx)


@pytest.mark.checks("quantlite.viz.funding.plot_funding_carry")
def test_funding_carry_annualised_rates_and_cumulative_carry():
    """Top panel: rate x (8760 / interval hours) x 100, in percent per year (0.01% per 8 hours is
    10.95% a year). Bottom panel: cumulative carry of the pair in money, house short and hedge
    long, ending at notional x (sum of house rates - sum of hedge rates)."""
    rng = np.random.RandomState(12)
    h = rng.normal(1e-4, 3e-5, 30)
    g = rng.normal(2e-4, 3e-5, 30)
    notional = 250_000.0
    fig, (top, bottom) = v_fund.plot_funding_carry(_rates(h), _rates(g), notional, "short")
    np.testing.assert_allclose(top.lines[0].get_ydata(), h * 3 * 365 * 100)
    np.testing.assert_allclose(top.lines[1].get_ydata(), g * 3 * 365 * 100)
    final = notional * (h.sum() - g.sum())
    ydata = np.asarray(bottom.lines[0].get_ydata())
    assert ydata[-1] == pytest.approx(final, rel=1e-9)
    assert f"  {final:+,.0f}" in _texts(bottom)
    assert top.get_ylabel() == "funding, % per year"
    # a 1e-4 per-8h rate is 10.95 % a year
    fig2, (t2, _) = v_fund.plot_funding_carry(_rates([1e-4] * 10), _rates([1e-4] * 10), 1.0, "long")
    assert t2.lines[0].get_ydata()[0] == pytest.approx(10.95)


@pytest.mark.checks("quantlite.viz.funding.plot_funding_carry")
def test_funding_carry_hourly_venue_annualises_by_its_own_interval():
    """A venue settling every hour is annualised by 8760 settlements, not 1095."""
    house = _rates([1e-5] * 48, hours=1)
    hedge = _rates([1e-5] * 48, hours=1)
    fig, (top, _) = v_fund.plot_funding_carry(house, hedge, 1000.0, "long")
    assert top.lines[0].get_ydata()[0] == pytest.approx(1e-5 * 8760 * 100)


@pytest.mark.checks("quantlite.viz.funding.plot_funding_carry")
def test_funding_carry_direct_labels_and_sign(record_property):
    """Venue names are direct labels (no legend); the final carry label is negative when the
    hedge venue charges more than the house venue pays."""
    fig, (top, bottom) = v_fund.plot_funding_carry(_rates([1e-4] * 30), _rates([3e-4] * 30),
                                                   100_000.0, "short")
    assert "  house venue" in _texts(top) and "  hedge venue" in _texts(top)
    # house short receives 1e-4 x 100000 = 10 per settlement; hedge long pays 30: net -20 x 30
    assert "  -600" in _texts(bottom)
    _legend(record_property, top, bottom)


@pytest.mark.checks("quantlite.viz.funding.plot_funding_carry")
def test_funding_carry_non_overlapping_series_raise():
    """Edge case: two series that never overlap in time are an error (loud)."""
    with pytest.raises(ValueError):
        v_fund.plot_funding_carry(_rates([1e-4] * 10, start="2024-01-01"),
                                  _rates([1e-4] * 10, start="2025-01-01"), 1000.0, "long")


# ===========================================================================
# quantlite.viz.gaussian
# ===========================================================================

def _fat(n=3000, seed=21):
    return np.random.RandomState(seed).standard_t(4, n) * 0.01


@pytest.mark.checks("quantlite.viz.gaussian.plot_versus_gaussian")
def test_versus_gaussian_cvar_numbers_and_ratio():
    """99% CVaR: the data's number is the mean of returns at or below the 1% quantile; the normal
    model's is mu - sigma * phi(z_alpha) / alpha with sample mean and sd (ddof 1); the gap text
    is their ratio."""
    r = _fat()
    a = 0.01
    mu, sd = r.mean(), r.std(ddof=1)
    q = np.percentile(r, 1)
    data = r[r <= q].mean()
    z = stats.norm.ppf(a)
    norm_cvar = mu - sd * stats.norm.pdf(z) / a
    fig, ax = v_gauss.plot_versus_gaussian(r, alpha=a, metric="cvar")
    xs = sorted(_vlines_x_data(ax))
    np.testing.assert_allclose(xs, sorted([data, norm_cvar]), rtol=1e-9)
    ratio = data / norm_cvar
    txt = " | ".join(_texts(ax))
    shown = {k: _first_float(v) for k, v in
             [("data", next(t for t in _texts(ax) if t.startswith("data"))),
              ("normal", next(t for t in _texts(ax) if t.startswith("normal ") or
                              t.startswith("  normal -")))]}
    assert shown["data"] / 100 == pytest.approx(data, abs=6e-5)
    assert shown["normal"] / 100 == pytest.approx(norm_cvar, abs=6e-5)
    gap = next(t for t in _texts(ax) if "stated" in t)
    if ratio >= 1:
        assert gap.startswith("understated") and _first_float(gap) == pytest.approx(ratio, abs=0.05)
    assert "99% CVAR" in ax.get_title(loc="left"), txt


def _vlines_x_data(ax):
    """x of axvlines drawn in data coordinates."""
    return _vlines_x(ax)


@pytest.mark.checks("quantlite.viz.gaussian.plot_versus_gaussian")
def test_versus_gaussian_var_numbers():
    """99% VaR: the data's number is the 1% empirical quantile; the normal model's is
    mu + sigma * z_0.01."""
    r = _fat(seed=22)
    mu, sd = r.mean(), r.std(ddof=1)
    data = np.percentile(r, 1)
    gauss = mu + sd * stats.norm.ppf(0.01)
    fig, ax = v_gauss.plot_versus_gaussian(r, alpha=0.01, metric="var")
    np.testing.assert_allclose(sorted(_vlines_x(ax)), sorted([data, gauss]), rtol=1e-9)
    assert ax.get_title(loc="left") == "Your tail versus the normal model: 99% VAR"


@pytest.mark.checks("quantlite.viz.gaussian.plot_versus_gaussian")
def test_versus_gaussian_curve_and_histogram():
    """The dashed curve is the normal density with the sample mean and sd (ddof 1) over
    [min, max]; the histogram is a density (area 1); the x axis prints fractions as percent."""
    r = _fat(seed=23)
    fig, ax = v_gauss.plot_versus_gaussian(r, bins=60)
    x = np.asarray(ax.lines[0].get_xdata())
    np.testing.assert_allclose([x[0], x[-1]], [r.min(), r.max()])
    np.testing.assert_allclose(ax.lines[0].get_ydata(),
                               stats.norm.pdf(x, r.mean(), r.std(ddof=1)))
    assert len(ax.patches) >= 60
    area = sum(p.get_width() * p.get_height() for p in ax.patches[:60])  # bars are drawn first
    assert area == pytest.approx(1.0, rel=1e-9)
    assert ax.xaxis.get_major_formatter()(0.05) == "5.0%"


@pytest.mark.checks("quantlite.viz.gaussian.plot_versus_gaussian")
def test_versus_gaussian_sigma_move_counts():
    """3-sigma moves: the count is the number of |r - mu| >= 3 sd (ddof 1); the normal expects
    n x 2 x (1 - Phi(3)); the shaded edges are mu -/+ 3 sd."""
    r = _fat(seed=24)
    mu, sd = r.mean(), r.std(ddof=1)
    count = int(np.sum(np.abs(r - mu) >= 3 * sd))
    expected = len(r) * 2 * (1 - stats.norm.cdf(3))
    fig, ax = v_gauss.plot_versus_gaussian(r, metric="sigma_move", k=3.0)
    texts = _texts(ax)
    assert f"{count} moves beyond 3 sigma  " in texts
    assert f"  normal expects {expected:.1f}" in texts
    np.testing.assert_allclose(sorted(_vlines_x(ax)), [mu - 3 * sd, mu + 3 * sd])
    assert ax.get_title(loc="left") == "Your tail versus the normal model: 3-sigma moves"


@pytest.mark.checks("quantlite.viz.gaussian.plot_versus_gaussian")
def test_versus_gaussian_thin_tailed_data_says_overstated():
    """For a thin-tailed sample (uniform) the 99% CVaR is smaller in magnitude than the normal
    model's, and the chart says 'overstated', with factor normal / data."""
    r = np.random.RandomState(25).uniform(-0.02, 0.02, 3000)
    mu, sd = r.mean(), r.std(ddof=1)
    q = np.percentile(r, 1)
    data = r[r <= q].mean()
    norm_cvar = mu - sd * stats.norm.pdf(stats.norm.ppf(0.01)) / 0.01
    assert data / norm_cvar < 1
    fig, ax = v_gauss.plot_versus_gaussian(r, metric="cvar")
    gap = next(t for t in _texts(ax) if "stated" in t)
    assert gap.startswith("overstated")
    assert _first_float(gap) == pytest.approx(norm_cvar / data, abs=0.05)


@pytest.mark.checks("quantlite.viz.gaussian.plot_versus_gaussian")
def test_versus_gaussian_rejects_bad_input():
    """An unknown metric, 'worst_loss', NaN, too few observations and constant returns all
    raise ValueError."""
    r = _fat(200)
    for metric in ("worst_loss", "nonsense"):
        with pytest.raises(ValueError):
            v_gauss.plot_versus_gaussian(r, metric=metric)
    bad = r.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError):
        v_gauss.plot_versus_gaussian(bad)
    with pytest.raises(ValueError):
        v_gauss.plot_versus_gaussian(r[:10])
    with pytest.raises(ValueError):
        v_gauss.plot_versus_gaussian(np.full(100, 0.01))


@pytest.mark.checks("quantlite.viz.gaussian.plot_versus_gaussian")
def test_versus_gaussian_title_states_the_level_asked_for():
    """A chart for alpha = 0.025 is a 97.5% chart and its title must say so."""
    fig, ax = v_gauss.plot_versus_gaussian(_fat(seed=26), alpha=0.025, metric="cvar")
    assert "97.5% CVAR" in ax.get_title(loc="left")


# ===========================================================================
# quantlite.viz.online_regimes
# ===========================================================================

@pytest.mark.checks("quantlite.viz.online_regimes.plot_regime_evolution")
def test_regime_evolution_lines_are_the_probability_columns():
    """Each regime's line is its posterior-probability column; each is labelled at the end of
    the series with its name (default Calm, Transitional, Crisis) in its line colour."""
    rng = np.random.RandomState(14)
    raw = rng.uniform(size=(25, 3))
    probs = raw / raw.sum(axis=1, keepdims=True)
    t = np.arange(25.0)
    fig, ax = v_online.plot_regime_evolution(t, probs)
    for i in range(3):
        np.testing.assert_allclose(ax.lines[i].get_ydata(), probs[:, i])
        np.testing.assert_allclose(ax.lines[i].get_xdata(), t)
    names = {"  Calm": 0, "  Transitional": 1, "  Crisis": 2}
    assert sorted(_texts(ax)) == sorted(names)
    for txt in ax.texts:
        i = names[txt.get_text()]
        assert to_hex(txt.get_color()).lower() == to_hex(ax.lines[i].get_color()).lower()
        assert txt.get_position()[0] == t[-1]
    assert ax.get_ylim() == (-0.05, 1.05)
    assert ax.get_legend() is None


@pytest.mark.checks("quantlite.viz.online_regimes.plot_regime_evolution")
def test_regime_evolution_custom_and_missing_labels_and_stagger():
    """A label map is used; a regime without an entry is 'Regime <i>'. Labels whose end values
    coincide are pushed apart by at least 0.08 so they stay readable."""
    probs = np.tile([0.25, 0.25, 0.25, 0.25], (10, 1))
    fig, ax = v_online.plot_regime_evolution(np.arange(10.0), probs, {0: "A", 1: "B"})
    got = {t.get_text(): t.get_position()[1] for t in ax.texts}
    assert set(got) == {"  A", "  B", "  Regime 2", "  Regime 3"}
    ys = sorted(got.values())
    assert min(np.diff(ys)) >= 0.08 - 1e-12


@pytest.mark.checks("quantlite.viz.online_regimes.plot_regime_transition_live")
def test_regime_transition_live_transitions_spans_and_labels():
    """A dotted line marks each index where the regime differs from the one before; each regime
    run is shaded to the start of the next run (the last to the last stamp); each regime is
    named once, centred in its longest run (the first, if tied)."""
    t = np.arange(12.0)
    reg = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 0, 0, 0])
    ret = np.array([0.01, -0.02, 0.03, -0.01, 0.02, -0.03, 0.01, 0.02, -0.02, 0.01, 0.0, 0.015])
    fig, ax = v_online.plot_regime_transition_live(t, ret, reg)
    line = [ln for ln in ax.lines if len(ln.get_xdata()) == 12][0]
    np.testing.assert_allclose(line.get_ydata(), ret)
    assert sorted(_vlines_x(ax)) == [float(i) for i in np.where(np.diff(reg) != 0)[0] + 1]
    assert sorted(_span_x(p) for p in ax.patches) == [(0.0, 3.0), (3.0, 5.0), (5.0, 9.0),
                                                      (9.0, 11.0)]
    pos = {t_.get_text(): t_.get_position() for t_ in ax.texts}
    assert set(pos) == {"Calm", "Transitional", "Crisis"}
    assert pos["Calm"] == (1.0, ret.max() * 0.9)       # longest Calm run starts at 0, length 3
    assert pos["Transitional"] == (4.0, ret.max() * 0.9)  # run starts at 3, length 2, mid 3 + 1
    assert pos["Crisis"] == (7.0, ret.max() * 0.9)     # run starts at 5, length 4, mid 5 + 2


@pytest.mark.checks("quantlite.viz.online_regimes.plot_regime_transition_live")
def test_regime_transition_live_single_regime_and_custom_names():
    """Edge case: one regime throughout has no transition lines; custom names are used."""
    t = np.arange(6.0)
    fig, ax = v_online.plot_regime_transition_live(t, np.linspace(0.1, 0.2, 6), np.zeros(6, int),
                                                   {0: "Quiet"})
    assert _vlines_x(ax) == [] and _texts(ax) == ["Quiet"]


@pytest.mark.checks("quantlite.viz.online_regimes.plot_detection_lag")
def test_detection_lag_step_series_and_labels():
    """Truth, batch and online regimes are drawn as step series exactly as given; each is named
    at its last value (batch nudged up and online down by 0.08); y ticks are the true regimes."""
    t = np.arange(10.0)
    truth = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    batch = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    online = np.array([0, 0, 0, 0, 0, 1, 1, 1, 2, 2])
    fig, ax = v_online.plot_detection_lag(t, truth, online, batch)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), truth)
    np.testing.assert_allclose(ax.lines[1].get_ydata(), batch)
    np.testing.assert_allclose(ax.lines[2].get_ydata(), online)
    pos = {t_.get_text(): t_.get_position() for t_ in ax.texts}
    assert pos["  Truth"] == (9.0, 2) and pos["  Batch"] == (9.0, 2.08)
    assert pos["  Online"] == (9.0, 1.92)
    assert list(ax.get_yticks()) == [0, 1, 2]
    # the lag the chart is meant to show: first index at which online equals the new true regime
    first_true = int(np.argmax(truth == 1))
    first_online = int(np.argmax(online == 1))
    assert first_online - first_true == 2


@pytest.mark.checks("quantlite.viz.online_regimes.plot_detection_lag")
def test_detection_lag_regime_absent_from_truth_has_no_tick():
    """Behaviour: y ticks come from the true regimes only, so a regime the online detector
    reports but the truth never has is drawn without a tick."""
    t = np.arange(4.0)
    fig, ax = v_online.plot_detection_lag(t, np.array([0, 0, 1, 1]), np.array([0, 2, 2, 1]),
                                          np.array([0, 0, 1, 1]))
    assert list(ax.get_yticks()) == [0, 1]


# ---------------------------------------------------------------------------
# New behaviour introduced by the fixes
# ---------------------------------------------------------------------------

def test_kelly_threshold_line_level_label_and_validation():
    """The reference line sits at start x (1 - limit), the sign of the threshold is ignored, and
    a threshold outside (0, 1) raises."""
    a = np.array([2.0, 2.2, 2.6])
    fig = v_alloc.plot_kelly_drawdown_control({"Full": a}, drawdown_threshold=-0.25)
    ax = fig.axes[0]
    assert _hlines_y(ax) == [pytest.approx(1.5)] or any(
        y == pytest.approx(1.5) for y in _hlines_y(ax))
    assert "Drawdown limit: 25% below start" in _texts(ax)
    with pytest.raises(ValueError):
        v_alloc.plot_kelly_drawdown_control({"Full": a}, drawdown_threshold=1.5)


def test_bl_frontier_freq_and_title():
    """freq replaces the literal 252 in the annualisation; the cloud is titled as random
    long-only portfolios, not as an efficient frontier."""
    rng = np.random.RandomState(8)
    r = pd.DataFrame(rng.normal(0.001, 0.01, (200, 2)), columns=list("AB"))
    ax = v_alloc.plot_bl_frontier(r, {}, n_points=20, freq=12).axes[0]
    cloud = ax.collections[0].get_offsets()
    mu = r.mean().to_numpy() * 12
    assert cloud[:, 1].min() >= mu.min() - 1e-12 and cloud[:, 1].max() <= mu.max() + 1e-12
    assert "Efficient" not in ax.get_title() and "Random Long-Only" in ax.get_title()
    with pytest.raises(ValueError):
        v_alloc.plot_bl_frontier(r, {}, n_points=0)


def test_regime_summary_fallback_table_uses_sample_std_and_freq():
    """Fallback table volatility is the sample standard deviation times sqrt(freq)."""
    ret = np.array([0.01, -0.02, 0.03, 0.0, 0.01, -0.01])
    lab = np.array([0, 0, 0, 1, 1, 1])
    fig = v_exp.plot_regime_summary(ret, lab, freq=12)
    cells = [c.get_text().get_text() for c in fig.axes[1].tables[0].get_celld().values()]
    expected = f"{np.std(ret[:3], ddof=1) * np.sqrt(12):.1%}"
    assert expected in cells
