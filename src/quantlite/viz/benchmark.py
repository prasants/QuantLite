"""Benchmark visualisations following Stephen Few principles.

Muted palette, maximum data-ink ratio, direct labels, no chartjunk.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..benchmark.compare import ComparisonResult
from ..benchmark.speed import SpeedResult
from ..benchmark.tail_events import CrisisResult

# ---------------------------------------------------------------------------
# Palette & theme
# ---------------------------------------------------------------------------

PRIMARY = "#4E79A7"
SECONDARY = "#F28E2B"
NEGATIVE = "#E15759"
POSITIVE = "#59A14F"
NEUTRAL = "#76B7B2"
LIGHT_GREY = "#E0E0E0"
TEXT_GREY = "#4A4A4A"

_PALETTE = [PRIMARY, SECONDARY, NEGATIVE, POSITIVE, NEUTRAL, "#EDC948", "#B07AA1"]


def _pct(x: float) -> str:
    """Format a fraction as a percentage with only the decimals it needs (0.025 -> 2.5%)."""
    return f"{x * 100:g}%"


def _apply_theme(ax: Axes) -> None:
    """Apply Stephen Few theme to an axes.

    Args:
        ax: Matplotlib axes to style.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(LIGHT_GREY)
    ax.yaxis.grid(True, color=LIGHT_GREY, linewidth=0.5)
    ax.xaxis.grid(False)
    ax.tick_params(colors=TEXT_GREY, labelsize=9)
    ax.set_axisbelow(True)


def _direct_label(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    colour: str = TEXT_GREY,
    fontsize: int = 8,
    va: str = "bottom",
) -> None:
    """Add a direct label to a chart element.

    Args:
        ax: Axes to annotate.
        x: X position.
        y: Y position.
        text: Label text.
        colour: Text colour.
        fontsize: Font size.
        va: Vertical alignment.
    """
    ax.text(x, y, text, ha="center", va=va, fontsize=fontsize,
            color=colour, fontweight="medium")


# ---------------------------------------------------------------------------
# Head-to-Head charts
# ---------------------------------------------------------------------------

_METHOD_COLOURS = {"Gaussian": NEGATIVE, "Historical": NEUTRAL, "EVT": POSITIVE}

_DATASET_TITLES = {
    "sp500": "S&P 500 Style (Student-t, 5 Degrees of Freedom)",
    "emerging_market": "Emerging Market Style (Student-t, 3 Degrees of Freedom)",
}


def _short_method(name: str) -> str:
    """Short label for a method: 'Gaussian VaR (parametric)' becomes 'Gaussian'."""
    if "Gaussian" in name:
        return "Gaussian"
    if "Historical" in name:
        return "Historical"
    if "EVT" in name:
        return "EVT"
    return name.split("(")[0].strip()


def _method_colour(name: str) -> str:
    """Colour of a method in the coverage charts, from its short label."""
    return _METHOD_COLOURS.get(_short_method(name), PRIMARY)


def _fmt_ratio(ratio: float) -> str:
    """Format a breach ratio for a label: 5.3x, 12x, 0x."""
    if ratio == 0:
        return "0x"
    return f"{ratio:.0f}x" if ratio >= 10 else f"{ratio:.1f}x"


def _spread(values: list[float], min_gap: float) -> list[float]:
    """Move values apart so neighbours are at least ``min_gap`` apart, keeping their order.

    Used to stop direct labels at the end of two nearby lines from overprinting.

    Args:
        values: Positions to spread, in any order.
        min_gap: Smallest allowed distance between neighbours.

    Returns:
        New positions, in the order of the input.
    """
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = list(values)
    for prev, cur in zip(order, order[1:]):
        if out[cur] - out[prev] < min_gap:
            out[cur] = out[prev] + min_gap
    # centre the spread block on the original positions
    if order:
        shift = (sum(values) - sum(out)) / len(values)
        out = [v + shift for v in out]
    return out


def plot_var_accuracy(
    results: list[ComparisonResult],
    alpha: float | None = None,
    figsize: tuple[float, float] = (12, 6),
) -> Figure:
    """Breaches as a multiple of the stated rate, by confidence level.

    One panel per dataset with coverage rows. The x axis has the confidence
    levels (95%, 99%, 99.9%) as evenly spaced categories; the y axis is the
    pooled breach ratio (breaches over the stated rate) on a log scale, with
    a reference line at 1 labelled "as stated". Each method is one line with
    markers, labelled at its right-hand end with its method and its ratio at
    the highest confidence level (for example "Gaussian 5.3x"). A ratio of
    zero is drawn at the foot of the axis and labelled "0x".

    When no result has coverage rows (results built by hand) the chart falls
    back to bars of the mean violation rate of each method, with a reference
    line at ``alpha``.

    Args:
        results: Comparison results from ``run_comparison()``.
        alpha: Expected violation rate for the bar fallback. Defaults to
            0.05. Ignored when the results have coverage rows.
        figsize: Figure size.

    Returns:
        Matplotlib Figure.

    Notes:
        Before QuantLite 1.13 the chart showed bars of one violation rate per
        method at one level, averaged over the datasets, and every method
        sat near the same height (0.9%, 1.3% and 1.1% for the Gaussian,
        historical and EVT methods on the S&P 500 series at the 5% level).
        It now shows the breach ratio at 95%, 99% and 99.9%, where the
        methods differ (Gaussian 5.1x, EVT 1.1x at 99.9%).
    """
    covered = [r for r in results if r.coverage]
    if not covered:
        return _plot_var_accuracy_bars(results, 0.05 if alpha is None else alpha, figsize)

    fig, axes_arr = plt.subplots(1, len(covered), figsize=figsize, dpi=150, sharey=True,
                                 squeeze=False)
    axes = list(axes_arr[0])
    floor = 0.1
    all_ratios = [c["breach_ratio"] for r in covered for c in r.coverage]
    positive = [x for x in all_ratios if x > 0]
    y_lo = min(([floor] if len(positive) < len(all_ratios) else []) + positive + [0.5]) * 0.8
    y_hi = max(all_ratios + [1.0]) * 1.8

    for ax, r in zip(axes, covered):
        _apply_theme(ax)
        levels = sorted({c["alpha"] for c in r.coverage}, reverse=True)
        methods = list(dict.fromkeys(c["method"] for c in r.coverage))
        x = np.arange(len(levels))
        ax.set_yscale("log")
        ax.hlines(1.0, -0.5, len(levels) - 1 + 0.05, color=TEXT_GREY, linewidth=1,
                  linestyle="--", alpha=0.6)
        ax.text(-0.45, 1.06, "as stated", ha="left", va="bottom", fontsize=8,
                color=TEXT_GREY, fontstyle="italic")
        ends: list[float] = []
        for m in methods:
            by_level = {c["alpha"]: c["breach_ratio"] for c in r.coverage if c["method"] == m}
            ys = [by_level[a] for a in levels]
            drawn = [v if v > 0 else floor for v in ys]
            ax.plot(x, drawn, "-o", color=_method_colour(m), linewidth=2, markersize=6)
            ends.append(drawn[-1])
        gap = 0.07
        span = float(np.log10(y_hi) - np.log10(y_lo))
        placed = _spread([float(np.log10(v)) for v in ends], gap * span)
        for m, end, y_text in zip(methods, ends, placed):
            ratio = next(c["breach_ratio"] for c in r.coverage
                         if c["method"] == m and c["alpha"] == levels[-1])
            ax.text(x[-1] + 0.12, 10 ** y_text, f"{_short_method(m)} {_fmt_ratio(ratio)}",
                    ha="left", va="center", fontsize=9, color=_method_colour(m),
                    fontweight="bold")
        ax.set_xlim(-0.5, len(levels) - 1 + 1.35)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xticks(x)
        ax.set_xticklabels([_pct(1 - a) for a in levels], fontsize=9)
        ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500)
                 if y_lo <= t <= y_hi]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:g}x" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel(f"VaR Confidence Level ({r.n_trials} Simulations Pooled)",
                      fontsize=9, color=TEXT_GREY)
        ax.set_title(_DATASET_TITLES.get(r.dataset, r.dataset), fontsize=10,
                     color=TEXT_GREY, loc="left")
    axes[0].set_ylabel("Breaches as a Multiple of the Stated Rate (Log Scale)", fontsize=10,
                       color=TEXT_GREY)
    fig.suptitle("Breaches Against the Stated Rate by Confidence Level",
                 fontsize=13, color=TEXT_GREY, fontweight="bold")
    fig.tight_layout()
    return fig


def _plot_var_accuracy_bars(
    results: list[ComparisonResult],
    alpha: float,
    figsize: tuple[float, float],
) -> Figure:
    """Bars of the mean violation rate of each method, for results without coverage rows.

    Args:
        results: Comparison results.
        alpha: Expected violation rate, drawn as the reference line.
        figsize: Figure size.

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    _apply_theme(ax)

    all_methods: dict[str, list[float]] = {}
    for r in results:
        for method, rate in r.var_violations.items():
            all_methods.setdefault(method, []).append(rate)

    methods = list(all_methods.keys())
    avg_rates = [float(np.mean(v)) for v in all_methods.values()]

    colours = []
    for rate in avg_rates:
        if abs(rate - alpha) < alpha * 0.3:
            colours.append(POSITIVE)
        elif rate > alpha * 1.5:
            colours.append(NEGATIVE)
        else:
            colours.append(SECONDARY)

    x = np.arange(len(methods))
    bars = ax.bar(x, avg_rates, color=colours, width=0.6, edgecolor="none")

    ax.axhline(y=alpha, color=PRIMARY, linewidth=1.5, linestyle="--", alpha=0.7)
    ax.text(len(methods) - 0.5, alpha + 0.003, f"Expected rate ({_pct(alpha)})",
            ha="right", va="bottom", fontsize=8, color=PRIMARY, fontstyle="italic")

    for i, (bar, rate) in enumerate(zip(bars, avg_rates)):
        _direct_label(ax, i, rate + 0.003, f"{rate:.1%}",
                      colour=colours[i])

    ax.set_xticks(x)
    ax.set_xticklabels([m.split("(")[0].strip() for m in methods],
                       rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("VaR Violation Rate", fontsize=10, color=TEXT_GREY)
    ax.set_title("VaR Accuracy: Violation Rates by Method",
                 fontsize=13, color=TEXT_GREY, fontweight="bold", pad=15)

    fig.tight_layout()
    return fig


def plot_method_comparison(
    results: list[ComparisonResult],
    figsize: tuple[float, float] = (12, 6),
) -> Figure:
    """Grouped bar chart comparing Sharpe ratios across methods.

    Args:
        results: Comparison results (should include multi_asset dataset).
        figsize: Figure size.

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    _apply_theme(ax)

    # Get portfolio-level results
    sharpe_data: dict[str, float] = {}
    for r in results:
        for method, sr in r.sharpe_ratios.items():
            sharpe_data[method] = sr

    if not sharpe_data:
        ax.text(0.5, 0.5, "No portfolio-level data available",
                transform=ax.transAxes, ha="center", fontsize=12, color=TEXT_GREY)
        return fig

    methods = list(sharpe_data.keys())
    values = list(sharpe_data.values())

    colours = [POSITIVE if m.startswith("QuantLite") else NEGATIVE for m in methods]

    x = np.arange(len(methods))
    bars = ax.bar(x, values, color=colours, width=0.6, edgecolor="none")

    for i, (bar, val) in enumerate(zip(bars, values)):
        _direct_label(ax, i, val + 0.02 if val >= 0 else val - 0.05,
                      f"{val:.2f}", colour=colours[i])

    ax.set_xticks(x)
    ax.set_xticklabels([m.split("(")[0].strip() for m in methods],
                       rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Sharpe Ratio", fontsize=10, color=TEXT_GREY)
    ax.set_title("Portfolio Sharpe Ratios: Baseline vs QuantLite Methods",
                 fontsize=13, color=TEXT_GREY, fontweight="bold", pad=15)

    fig.tight_layout()
    return fig


def plot_risk_estimate_scatter(
    results: list[ComparisonResult],
    figsize: tuple[float, float] = (12, 6),
    *,
    alpha: float = 0.05,
) -> Figure:
    """Scatter of |VaR| against |VaR| scaled by observed over expected violations.

    The x value is the predicted loss, |VaR|. The y value is |VaR| multiplied
    by the observed violation rate over ``alpha``, the rate a correct VaR
    would show. It is a calibration measure, not a measured loss. A method
    that violates at exactly ``alpha`` sits on the 45-degree line; a method
    above the line violates more often than ``alpha`` (it understates risk).

    Args:
        results: Comparison results.
        figsize: Figure size.
        alpha: Expected VaR violation rate (the VaR level's tail probability).

    Returns:
        Matplotlib Figure.

    Raises:
        ValueError: If ``alpha`` is not between 0 and 1.

    Notes:
        Before QuantLite 1.13 the violation rate was divided by a fixed 0.05
        and the axis was labelled "Implied Actual Loss". A calibrated 1% VaR
        (violation rate 0.01, |VaR| 0.05) was plotted at 0.01 instead of on the
        line at 0.05.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}; for a 95% VaR pass 0.05.")
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    _apply_theme(ax)

    for r in results:
        for method, metrics in r.methods.items():
            if "var" in metrics and "violation_rate" in metrics:
                predicted = abs(metrics["var"])
                # |VaR| scaled by observed over expected violation rate
                actual = predicted * (metrics["violation_rate"] / alpha)
                colour = NEGATIVE if "Gaussian" in method else (
                    POSITIVE if "QuantLite" in method else NEUTRAL)
                marker = "o" if "Gaussian" in method else "s"
                ax.scatter(predicted, actual, c=colour, s=80, marker=marker,
                           alpha=0.7, edgecolors="white", linewidth=0.5,
                           label=method.split("(")[0].strip())

    # 45-degree line
    lims = ax.get_xlim()
    ax.plot([0, max(lims[1], 0.1)], [0, max(lims[1], 0.1)],
            "--", color=NEUTRAL, linewidth=1, alpha=0.7)
    ax.text(max(lims[1], 0.08) * 0.7, max(lims[1], 0.08) * 0.75,
            "Perfect prediction", fontsize=8, color=NEUTRAL, fontstyle="italic",
            rotation=35)

    ax.set_xlabel("Predicted Loss (|VaR|)", fontsize=10, color=TEXT_GREY)
    ax.set_ylabel(f"|VaR| x Observed / Expected Violation Rate (expected {_pct(alpha)})",
                  fontsize=10, color=TEXT_GREY)
    ax.set_title("Risk Estimation Accuracy: VaR vs Violation-Scaled VaR",
                 fontsize=13, color=TEXT_GREY, fontweight="bold", pad=15)

    # De-duplicate legend
    handles, labels = ax.get_legend_handles_labels()
    first_handle: dict[str, Any] = {}
    for h, lab in zip(handles, labels):
        first_handle.setdefault(lab, h)
    if first_handle:
        ax.legend(list(first_handle.values()), list(first_handle.keys()),
                  frameon=False, fontsize=8, loc="upper left")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Tail Event charts
# ---------------------------------------------------------------------------

_CRISIS_SHORT = {
    "Global Financial Crisis": "GFC",
    "Taper Tantrum": "Taper",
    "COVID Crash": "COVID",
    "Crypto Winter": "Crypto",
    "SVB Collapse": "SVB",
}


def plot_crisis_var_comparison(
    results: list[CrisisResult],
    figsize: tuple[float, float] = (14, 6),
) -> Figure:
    """Dot plot of each crisis's worst day against each model's VaR.

    One row per crisis on a shared loss axis (losses as positive
    percentages). The named worst day is the blue dot; the Gaussian,
    historical and EVT VaR at the results' ``alpha`` (the median across
    trials) are the red, teal and green dots. Every dot is labelled with its
    name and value. A VaR dot to the left of the worst day means the model
    stated a smaller loss than the day delivered. A model with no VaR (a
    result built by hand without a historical VaR) has no dot.

    Args:
        results: Crisis analysis results.
        figsize: Figure size.

    Returns:
        Matplotlib Figure.

    Notes:
        Before QuantLite 1.13 this was grouped bars of the Gaussian VaR, the
        EVT VaR and the worst loss at 95%. For 2008 the old bars read 0.95%
        and 2.2% against a worst loss of 16.6% that the named -8.9% did not
        match. The chart now shows the worst day against the median 99.9%
        VaR of three models (2.2% Gaussian, 2.9% EVT, worst day 9.0%).
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    _apply_theme(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=LIGHT_GREY, linewidth=0.5)

    alpha = results[0].alpha if results else 0.05
    ys = np.arange(len(results))[::-1].astype(float)
    slots = [0.14, -0.14, 0.34, -0.34]
    x_max = 0.0
    for y, r in zip(ys, results):
        points = [
            ("Gaussian", abs(r.gaussian_var), NEGATIVE),
            ("Historical", abs(r.historical_var), NEUTRAL),
            ("EVT", abs(r.evt_var), POSITIVE),
            ("Worst day", abs(r.actual_worst_loss), PRIMARY),
        ]
        points = [p for p in points if np.isfinite(p[1])]
        xs = [p[1] for p in points]
        x_max = max(x_max, max(xs))
        ax.plot([min(xs), max(xs)], [y, y], color=LIGHT_GREY, linewidth=1.5, zorder=1)
        models = sorted((p for p in points if p[0] != "Worst day"), key=lambda p: p[1])
        placed = [(p, slots[0]) for p in points if p[0] == "Worst day"]
        placed += [(p, slots[1 + k % 3]) for k, p in enumerate(models)]
        for (name, x, colour), offset in placed:
            big = name == "Worst day"
            ax.scatter([x], [y], s=130 if big else 70, color=colour, zorder=3,
                       edgecolors="white", linewidths=0.8)
            ax.text(x, y + offset, f"{name} {x:.1%}", ha="center",
                    va="bottom" if offset > 0 else "top", fontsize=8, color=colour,
                    fontweight="bold" if big else "medium")

    ax.set_yticks(ys)
    ax.set_yticklabels([f"{_CRISIS_SHORT.get(r.crisis_name, r.crisis_name[:8])} ({r.year})"
                        for r in results], fontsize=9)
    ax.set_ylim(-0.75, max(len(results) - 1, 0) + 0.75)
    ax.set_xlim(0, x_max * 1.12 if x_max > 0 else 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("Loss in One Day", fontsize=10, color=TEXT_GREY)
    ax.set_title(f"The Worst Day Against Each Model's {_pct(1 - alpha)} VaR",
                 fontsize=13, color=TEXT_GREY, fontweight="bold", pad=15)

    fig.tight_layout()
    return fig


def plot_var_violations(
    crisis_result: CrisisResult,
    alpha: float | None = None,
    figsize: tuple[float, float] = (14, 6),
) -> Figure:
    """Timeline of daily returns with VaR threshold lines and violations.

    The path is the first trial's simulated crisis. The two lines are the
    Gaussian and EVT VaR at the result's ``alpha``, each the median across
    the trials, so the counts in the legend are this one path's days below
    those median lines; the pooled counts over all trials are in
    ``crisis_result.coverage``. The historical VaR lies between the two
    lines or just beyond the EVT one and is left to the coverage table to
    keep the chart to two lines. The VaR values are taken as given from
    ``crisis_result``; ``alpha`` does not change what is drawn and only
    labels the VaR lines with the confidence level they were computed at.

    Args:
        crisis_result: A single crisis result.
        alpha: Tail probability the VaR values were computed at (0.05 labels
            them as 95% VaR). Defaults to ``crisis_result.alpha``.
        figsize: Figure size.

    Returns:
        Matplotlib Figure.
    """
    if alpha is None:
        alpha = crisis_result.alpha
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    _apply_theme(ax)

    rets = crisis_result.crisis_returns
    days = np.arange(len(rets))
    g_var = crisis_result.gaussian_var
    e_var = crisis_result.evt_var

    # Plot returns
    ax.bar(days, rets, width=0.8, color=NEUTRAL, alpha=0.6, edgecolor="none")

    # VaR lines
    ax.axhline(y=g_var, color=NEGATIVE, linewidth=1.5, linestyle="--")
    ax.axhline(y=e_var, color=POSITIVE, linewidth=1.5, linestyle="-")

    # Violations
    g_mask = rets < g_var
    e_mask = rets < e_var
    if np.any(g_mask):
        ax.scatter(days[g_mask], rets[g_mask], c=NEGATIVE, s=30, zorder=5,
                   label=f"Gaussian violations ({int(g_mask.sum())})")
    if np.any(e_mask):
        ax.scatter(days[e_mask], rets[e_mask], c=POSITIVE, s=30, zorder=5,
                   marker="D",
                   label=f"EVT violations ({int(e_mask.sum())})")

    # Labels on lines
    # Each label sits above its line. When the two lines are close (within 6% of the axis
    # range) the lower label hangs below its line instead, so they never print over each other.
    pad = 0.003
    lo, hi = ax.get_ylim()
    close = abs(g_var - e_var) < 0.06 * (hi - lo)
    g_high = g_var >= e_var
    g_below = close and not g_high
    e_below = close and g_high
    ax.text(len(rets) - 1, g_var - pad if g_below else g_var + pad,
            f"Gaussian VaR ({_pct(1 - alpha)})", ha="right",
            va="top" if g_below else "bottom", fontsize=8, color=NEGATIVE, fontstyle="italic")
    ax.text(len(rets) - 1, e_var - pad if e_below else e_var + pad,
            f"EVT VaR ({_pct(1 - alpha)})", ha="right",
            va="top" if e_below else "bottom", fontsize=8, color=POSITIVE, fontstyle="italic")

    ax.set_xlabel("Trading Day", fontsize=10, color=TEXT_GREY)
    ax.set_ylabel("Daily Return", fontsize=10, color=TEXT_GREY)
    ax.set_title(f"VaR Violations: {crisis_result.crisis_name} ({crisis_result.year})",
        fontsize=13, color=TEXT_GREY, fontweight="bold", pad=15)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=9, loc="best")

    fig.tight_layout()
    return fig


def plot_crisis_timeline(
    results: list[CrisisResult],
    figsize: tuple[float, float] = (14, 10),
) -> Figure:
    """Multi-panel: cumulative loss paths with VaR envelopes per crisis.

    The envelope at day k is the daily VaR times the square root of k (the
    square-root-of-time rule for independent days), drawn beside the
    compounded cumulative return.

    Args:
        results: Crisis analysis results.
        figsize: Figure size.

    Returns:
        Matplotlib Figure.

    Notes:
        Before QuantLite 1.13 the envelope was k times the daily VaR, a straight
        line that adds daily VaRs linearly beside a compounded path. With a daily
        VaR of -0.05 it read -0.25 at day 5; it now reads -0.05 x sqrt(5) =
        -0.112.
    """
    n_crises = len(results)
    fig, axes = plt.subplots(n_crises, 1, figsize=figsize, dpi=150)
    if n_crises == 1:
        axes = [axes]

    for ax, cr in zip(axes, results):
        _apply_theme(ax)
        cum = np.cumprod(1 + cr.crisis_returns) - 1
        days = np.arange(len(cum))

        ax.plot(days, cum, color=PRIMARY, linewidth=1.5)
        ax.fill_between(days, cum, 0, where=(cum < 0), color=PRIMARY, alpha=0.1)

        # VaR envelopes: daily VaR x sqrt(k) at day k (square-root-of-time rule)
        root_k = np.sqrt(np.arange(1, len(cum) + 1))
        g_cum = root_k * cr.gaussian_var
        e_cum = root_k * cr.evt_var
        ax.plot(days, g_cum, "--", color=NEGATIVE, linewidth=1, alpha=0.7)
        ax.plot(days, e_cum, "-", color=POSITIVE, linewidth=1, alpha=0.7)
        # A cumulative return cannot fall below -100%: when an envelope runs past
        # that, the axis stops at -105% so the path stays readable.
        bottom = None
        if min(g_cum.min(), e_cum.min()) < -1.0:
            bottom = min(-1.05, float(cum.min()) * 1.1)
            ax.set_ylim(bottom, max(float(cum.max()), 0.0) * 1.15 + 0.03)
        lo, hi = ax.get_ylim()
        span = hi - lo
        envelopes = [("Gaussian VaR x sqrt(days)", g_cum, NEGATIVE),
                     ("EVT VaR x sqrt(days)", e_cum, POSITIVE)]
        ends = [env[-1] for _, env, _ in envelopes]
        close = abs(ends[0] - ends[1]) < 0.12 * span
        lower = int(np.argmin(ends))
        off_scale = 0
        for k, (label, env, colour) in enumerate(envelopes):
            if bottom is not None and env[-1] < bottom:
                # label from the day the envelope passes -100%, one tier up for each such line
                leaves = int(np.argmax(env < -1.0))
                ax.text(days[leaves] + 0.02 * len(env), bottom + 0.09 * span * off_scale,
                        f"  {label}, below -100% from day {leaves + 1}",
                        fontsize=8, color=colour, va="bottom", ha="left")
                off_scale += 1
                continue
            va = "center" if not close else ("top" if k == lower else "bottom")
            ax.text(days[-1], env[-1], f"  {label}", fontsize=8, color=colour, va=va)

        ax.set_title(f"{cr.crisis_name} ({cr.year})",
                     fontsize=10, color=TEXT_GREY, fontweight="bold", loc="left")
        ax.set_ylabel("Cumulative Return", fontsize=8, color=TEXT_GREY)

    axes[-1].set_xlabel("Trading Day", fontsize=10, color=TEXT_GREY)
    level = _pct(1 - results[0].alpha)
    fig.suptitle(f"Crisis Timelines: Cumulative Losses with {level} VaR Envelopes "
                 "(daily VaR x sqrt of days)",
                 fontsize=13, color=TEXT_GREY, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Speed charts
# ---------------------------------------------------------------------------

def plot_scaling(
    results: list[SpeedResult],
    figsize: tuple[float, float] = (12, 6),
) -> Figure:
    """Log-log chart of computation time vs data size.

    Args:
        results: Speed benchmark results.
        figsize: Figure size.

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    _apply_theme(ax)

    # Group by operation
    ops: dict[str, tuple[list[int], list[float]]] = {}
    for r in results:
        ops.setdefault(r.operation, ([], []))
        ops[r.operation][0].append(r.data_size)
        ops[r.operation][1].append(r.quantlite_time)

    for i, (op, (sizes, times)) in enumerate(ops.items()):
        order = np.argsort(sizes, kind="stable")
        sizes = [sizes[j] for j in order]
        times = [times[j] for j in order]
        colour = _PALETTE[i % len(_PALETTE)]
        ax.plot(sizes, times, "o-", color=colour, linewidth=1.5,
                markersize=5, label=op.split("(")[0].strip())

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of Observations", fontsize=10, color=TEXT_GREY)
    ax.set_ylabel("Time (seconds)", fontsize=10, color=TEXT_GREY)
    ax.set_title("Computational Scaling: Time vs Data Size",
                 fontsize=13, color=TEXT_GREY, fontweight="bold", pad=15)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    fig.tight_layout()
    return fig


def plot_speed_comparison(
    results: list[SpeedResult],
    target_size: int = 10_000,
    figsize: tuple[float, float] = (12, 6),
) -> Figure:
    """Horizontal bar chart: QuantLite vs naive speed at a given data size.

    Args:
        results: Speed benchmark results.
        target_size: Data size to show.
        figsize: Figure size.

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    _apply_theme(ax)

    filtered = [r for r in results if r.data_size == target_size]
    if not filtered:
        # Fall back to closest available size
        available = set(r.data_size for r in results)
        if available:
            closest = min(available, key=lambda s: abs(s - target_size))
            filtered = [r for r in results if r.data_size == closest]

    ops = [r.operation.split("(")[0].strip() for r in filtered]
    ql_times = [r.quantlite_time * 1000 for r in filtered]  # ms
    bl_times = [r.baseline_time * 1000 for r in filtered]

    y = np.arange(len(ops))
    h = 0.35

    ax.barh(y - h / 2, ql_times, h, color=PRIMARY, label="QuantLite", edgecolor="none")
    ax.barh(y + h / 2, bl_times, h, color=SECONDARY, label="Baseline", edgecolor="none")

    # Speedup labels, offset in proportion to the data so they stay inside
    # the axes whether the bars are microseconds or seconds long.
    x_max = max(ql_times + bl_times) if filtered else 1.0
    for i, r in enumerate(filtered):
        factor = r.speedup
        x_pos = max(ql_times[i], bl_times[i]) + 0.02 * x_max
        ax.text(x_pos, i, f"{factor:.1f}x",
                va="center", fontsize=9, color=TEXT_GREY, fontweight="bold")
    ax.set_xlim(0, x_max * 1.15)

    ax.set_yticks(y)
    ax.set_yticklabels(ops, fontsize=9)
    ax.set_xlabel("Time (ms)", fontsize=10, color=TEXT_GREY)
    ax.set_title(f"Speed Comparison at {filtered[0].data_size if filtered else target_size:,} Observations",
        fontsize=13, color=TEXT_GREY, fontweight="bold", pad=15)
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Summary dashboard
# ---------------------------------------------------------------------------

def plot_benchmark_summary(
    comparison_results: list[ComparisonResult],
    crisis_results: list[CrisisResult],
    speed_results: list[SpeedResult],
    alpha: float | None = None,
    figsize: tuple[float, float] = (16, 10),
) -> Figure:
    """2x2 dashboard: VaR accuracy, Sharpe, crisis performance, speed.

    The VaR accuracy panel shows each method's breach ratio (breaches over the
    stated rate, averaged over the datasets) at the highest confidence level
    in the coverage rows, with a reference line at 1. Results without coverage
    rows fall back to bars of the mean violation rate with a reference line at
    ``alpha``. The crisis panel shows the pooled violation rates of the
    Gaussian and EVT models at each result's ``alpha``.

    Args:
        comparison_results: Head-to-head results.
        crisis_results: Tail event results.
        speed_results: Speed benchmark results.
        alpha: Expected violation rate for the fallback bars. Defaults to
            0.05. Ignored when the results have coverage rows.
        figsize: Figure size.

    Returns:
        Matplotlib Figure.

    Notes:
        Before QuantLite 1.13 the VaR panel showed one violation rate per
        method at one level (the Gaussian S&P 500 rate was 0.9% at the 5%
        level); it now shows the 99.9% breach ratio (6.0x for the Gaussian
        method, 1.2x for EVT, averaged over the datasets).
    """
    if alpha is None:
        alpha = 0.05
    fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=150)

    # (1) VaR accuracy: top left
    ax = axes[0, 0]
    _apply_theme(ax)
    covered = [r for r in comparison_results if r.coverage]
    if covered:
        far = min(c["alpha"] for r in covered for c in r.coverage)
        by_method: dict[str, list[float]] = {}
        for r in covered:
            for c in r.coverage:
                if c["alpha"] == far:
                    by_method.setdefault(c["method"], []).append(c["breach_ratio"])
        methods = list(by_method)
        ratios = [float(np.mean(v)) for v in by_method.values()]
        # One colour per model, the same as in plot_var_accuracy; the height says how
        # far each is from the stated rate.
        colours = [_method_colour(m) for m in methods]
        ax.bar(range(len(methods)), ratios, color=colours, edgecolor="none")
        ax.axhline(y=1.0, color=PRIMARY, linewidth=1, linestyle="--", alpha=0.7)
        for i, v in enumerate(ratios):
            _direct_label(ax, i, v + 0.05, _fmt_ratio(v), colour=colours[i], fontsize=8)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([_short_method(m) for m in methods], fontsize=8)
        ax.set_title(f"VaR Accuracy at {_pct(1 - far)} (breaches / stated rate)",
                     fontsize=10, color=TEXT_GREY, fontweight="bold")
    else:
        all_methods: dict[str, list[float]] = {}
        for r in comparison_results:
            for method, rate in r.var_violations.items():
                all_methods.setdefault(method, []).append(rate)
        if all_methods:
            methods = list(all_methods.keys())
            avg_rates = [float(np.mean(v)) for v in all_methods.values()]
            short_names = [m.split("(")[0].strip()[:20] for m in methods]
            colours = [POSITIVE if abs(r - alpha) < alpha * 0.3 else NEGATIVE
                       for r in avg_rates]
            ax.bar(range(len(methods)), avg_rates, color=colours, edgecolor="none")
            ax.axhline(y=alpha, color=PRIMARY, linewidth=1, linestyle="--", alpha=0.7)
            ax.set_xticks(range(len(methods)))
            ax.set_xticklabels(short_names, rotation=30, ha="right", fontsize=7)
        ax.set_title("VaR Accuracy", fontsize=10, color=TEXT_GREY, fontweight="bold")

    # (2) Sharpe comparison: top right
    ax = axes[0, 1]
    _apply_theme(ax)
    sharpe_data: dict[str, float] = {}
    for r in comparison_results:
        for m, s in r.sharpe_ratios.items():
            sharpe_data[m] = s
    if sharpe_data:
        methods = list(sharpe_data.keys())
        values = list(sharpe_data.values())
        short_names = [m.split("(")[0].strip() for m in methods]
        colours = [POSITIVE if "QuantLite" in m else SECONDARY for m in methods]
        ax.bar(range(len(methods)), values, color=colours, edgecolor="none")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(short_names, rotation=30, ha="right", fontsize=7)
    ax.set_title("Sharpe Ratios", fontsize=10, color=TEXT_GREY, fontweight="bold")

    # (3) Crisis performance: bottom left
    ax = axes[1, 0]
    _apply_theme(ax)
    if crisis_results:
        _SHORT_NAMES = {
            "Global Financial Crisis": "GFC",
            "Taper Tantrum": "Taper",
            "COVID Crash": "COVID",
            "Crypto Winter": "Crypto",
            "SVB Collapse": "SVB",
        }
        names = [
            f"{_SHORT_NAMES.get(r.crisis_name, r.crisis_name[:8])}\n{r.year}"
            for r in crisis_results
        ]
        g_rates = [r.gaussian_violation_rate for r in crisis_results]
        e_rates = [r.evt_violation_rate for r in crisis_results]
        x = np.arange(len(names))
        w = 0.35
        ax.bar(x - w / 2, g_rates, w, color=NEGATIVE, edgecolor="none")
        ax.bar(x + w / 2, e_rates, w, color=POSITIVE, edgecolor="none")
        # Name the two series once, on the tallest pair, in place of a legend.
        tallest = int(np.argmax(g_rates))
        ax.text(x[tallest] - w / 2, g_rates[tallest], "Gaussian", ha="center", va="bottom",
                fontsize=7, color=NEGATIVE)
        ax.text(x[tallest] + w / 2, e_rates[tallest], "EVT", ha="center", va="bottom",
                fontsize=7, color=POSITIVE)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _pos: f"{v:.0%}"))
        ax.set_ylabel("Share of Crisis Days Breached", fontsize=8, color=TEXT_GREY)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=7)
    crisis_level = f" at {_pct(1 - crisis_results[0].alpha)}" if crisis_results else ""
    ax.set_title(f"Crisis VaR Violations{crisis_level}", fontsize=10, color=TEXT_GREY,
                 fontweight="bold")

    # (4) Speed: bottom right
    ax = axes[1, 1]
    _apply_theme(ax)
    filtered = [r for r in speed_results if r.data_size == 10_000]
    if not filtered:
        available = set(r.data_size for r in speed_results)
        if available:
            closest = min(available, key=lambda s: abs(s - 10_000))
            filtered = [r for r in speed_results if r.data_size == closest]
    if filtered:
        ops = [r.operation.split("(")[0].strip()[:18] for r in filtered]
        speedups = [r.speedup for r in filtered]
        colours = [POSITIVE if s >= 1 else NEGATIVE for s in speedups]
        y = np.arange(len(ops))
        ax.barh(y, speedups, color=colours, edgecolor="none")
        ax.set_yticks(y)
        ax.set_yticklabels(ops, fontsize=7)
        ax.axvline(x=1.0, color=NEUTRAL, linewidth=1, linestyle="--", alpha=0.5)
    ax.set_title("Speed (QuantLite vs Baseline)", fontsize=10,
                 color=TEXT_GREY, fontweight="bold")

    fig.suptitle("QuantLite Benchmark Summary",
                 fontsize=15, color=TEXT_GREY, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig
