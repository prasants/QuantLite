"""Risk visualisation charts using the Stephen Few theme.

All charts follow Few's principles: high data-ink ratio, muted palette,
direct labels, horizontal gridlines only, and no chartjunk.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy import stats

from ..core.types import GPDFit
from ..risk.evt import fit_gpd
from ..risk.metrics import cvar, max_drawdown_duration, return_moments, value_at_risk
from .theme import FEW_PALETTE, apply_few_theme, bullet_graph, direct_label, require_matplotlib

__all__ = [
    "plot_tail_distribution",
    "plot_return_levels",
    "plot_drawdown",
    "plot_risk_dashboard",
    "plot_var_comparison",
    "plot_qq",
    "plot_gpd_fit",
    "plot_hill",
    "plot_risk_bullet",
]


def plot_tail_distribution(
    returns: np.ndarray | Any,
    gpd_fit: GPDFit | None = None,
    bins: int = 80,
    figsize: tuple[float, float] = (10, 5),
    backend: str = "matplotlib",
) -> tuple[Figure, Axes]:
    """Plot return distribution with normal overlay and tail analysis.

    Shows a histogram of returns, a fitted normal curve (grey),
    the GPD tail fit (blue), and VaR/CVaR reference lines.

    Args:
        returns: Simple periodic returns.
        gpd_fit: Optional fitted GPD. If ``None``, only the histogram
            and normal overlay are shown.
        bins: Number of histogram bins.
        figsize: Figure size.

    Returns:
        Tuple of (Figure, Axes).
    """
    require_matplotlib(backend)

    apply_few_theme()
    arr = np.asarray(returns, dtype=float)
    arr = arr[~np.isnan(arr)]

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # Histogram
    ax.hist(
        arr, bins=bins, density=True, alpha=0.5,
        color=FEW_PALETTE["grey_light"], edgecolor=FEW_PALETTE["grey_mid"],
        label="_nolegend_",
    )

    # Normal overlay
    x_range = np.linspace(arr.min(), arr.max(), 300)
    mu, sigma = float(np.mean(arr)), float(np.std(arr, ddof=1))
    normal_pdf = stats.norm.pdf(x_range, mu, sigma)
    ax.plot(x_range, normal_pdf, color=FEW_PALETTE["grey_mid"], linewidth=1.5, linestyle="--")
    direct_label(ax, x_range[-1], normal_pdf[-1], "Normal", colour=FEW_PALETTE["grey_mid"])

    # GPD tail overlay
    if gpd_fit is not None:
        threshold = -gpd_fit.threshold  # convert back to return space
        tail_x = x_range[x_range < threshold]
        if len(tail_x) > 0:
            losses = -tail_x - gpd_fit.threshold
            tail_pdf = stats.genpareto.pdf(losses, gpd_fit.shape, scale=gpd_fit.scale)
            # Scale by exceedance probability
            zeta = gpd_fit.n_exceedances / gpd_fit.n_total
            ax.plot(tail_x, tail_pdf * zeta, color=FEW_PALETTE["primary"], linewidth=2)
            direct_label(ax, tail_x[0], tail_pdf[0] * zeta, "GPD tail",
                         colour=FEW_PALETTE["primary"])

    # VaR and CVaR lines
    if len(arr) >= 2:
        var_95 = value_at_risk(arr, alpha=0.05)
        cvar_95 = cvar(arr, alpha=0.05)
        ax.axvline(var_95, color=FEW_PALETTE["secondary"], linewidth=1.5, linestyle="-")
        direct_label(ax, var_95, ax.get_ylim()[1] * 0.9, f"VaR 95%: {var_95:.4f}",
                     colour=FEW_PALETTE["secondary"], ha="right")

        ax.axvline(cvar_95, color=FEW_PALETTE["negative"], linewidth=1.5, linestyle="-")
        direct_label(ax, cvar_95, ax.get_ylim()[1] * 0.8, f"CVaR 95%: {cvar_95:.4f}",
                     colour=FEW_PALETTE["negative"], ha="right")

    ax.set_xlabel("Return")
    ax.set_ylabel("Density")
    ax.set_title("Return Distribution with Tail Analysis")
    fig.tight_layout()
    return fig, ax


def plot_return_levels(
    gpd_fit: GPDFit,
    max_period: int = 10000,
    n_points: int = 50,
    figsize: tuple[float, float] = (8, 5),
    backend: str = "matplotlib",
) -> tuple[Figure, Axes]:
    """Plot return levels against return periods with confidence bands.

    Args:
        gpd_fit: Fitted GPD from ``fit_gpd``.
        max_period: Maximum return period to plot.
        n_points: Number of points on the curve.
        figsize: Figure size.

    Returns:
        Tuple of (Figure, Axes).
    """
    require_matplotlib(backend)

    from ..risk.evt import return_level as calc_return_level

    apply_few_theme()
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    periods = np.logspace(1, np.log10(max_period), n_points)
    levels = [calc_return_level(gpd_fit, rp) for rp in periods]

    ax.plot(periods, levels, color=FEW_PALETTE["primary"], linewidth=2)

    # Approximate confidence band using delta method
    _xi, sigma = gpd_fit.shape, gpd_fit.scale
    se_factor = sigma / np.sqrt(gpd_fit.n_exceedances)
    upper = [lv + 1.96 * se_factor for lv in levels]
    lower = [lv - 1.96 * se_factor for lv in levels]
    ax.fill_between(periods, lower, upper, alpha=0.15, color=FEW_PALETTE["primary"])

    ax.set_xscale("log")
    ax.set_xlabel("Return period (observations)")
    ax.set_ylabel("Estimated loss")
    ax.set_title("Return Level Plot")

    # Annotate key return levels
    for rp_label in [100, 1000, 5000]:
        if rp_label <= max_period:
            rl = calc_return_level(gpd_fit, rp_label)
            ax.plot(rp_label, rl, "o", color=FEW_PALETTE["negative"], markersize=5)
            direct_label(ax, rp_label * 1.1, rl, f"1-in-{rp_label}: {rl:.4f}",
                         colour=FEW_PALETTE["negative"], fontsize=9)

    fig.tight_layout()
    return fig, ax


def plot_drawdown(
    returns: np.ndarray | Any,
    figsize: tuple[float, float] = (10, 4),
    backend: str = "matplotlib",
) -> tuple[Figure, Axes]:
    """Plot an underwater (drawdown) chart with duration annotations.

    Args:
        returns: Simple periodic returns.
        figsize: Figure size.

    Returns:
        Tuple of (Figure, Axes).
    """
    require_matplotlib(backend)

    apply_few_theme()
    arr = np.asarray(returns, dtype=float)
    arr = arr[~np.isnan(arr)]

    cum = np.cumprod(1 + arr)
    roll_max = np.maximum(np.maximum.accumulate(cum), 1.0)
    drawdowns = (cum - roll_max) / roll_max

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.fill_between(range(len(drawdowns)), drawdowns, 0,
                    color=FEW_PALETTE["negative"], alpha=0.35)
    ax.plot(drawdowns, color=FEW_PALETTE["negative"], linewidth=1.0)

    # Annotate the maximum drawdown
    dd_info = max_drawdown_duration(arr)
    ax.annotate(
        f"Max DD: {dd_info.max_drawdown:.2%}\nDuration: {dd_info.duration} periods",
        xy=(dd_info.end_idx, dd_info.max_drawdown),
        xytext=(dd_info.end_idx + len(arr) * 0.05, dd_info.max_drawdown * 0.7),
        fontsize=9,
        color=FEW_PALETTE["grey_dark"],
        arrowprops={"arrowstyle": "->", "color": FEW_PALETTE["grey_mid"]},
    )

    ax.set_xlabel("Period")
    ax.set_ylabel("Drawdown")
    ax.set_title("Underwater Chart")
    ax.set_xlim(0, len(drawdowns) - 1)
    fig.tight_layout()
    return fig, ax


def plot_risk_dashboard(
    returns: np.ndarray | Any,
    figsize: tuple[float, float] = (12, 8),
) -> tuple[Figure, Any]:
    """Render a single-page risk dashboard.

    Layout (2x2):
    - Top-left: return distribution histogram
    - Top-right: drawdown chart
    - Bottom-left: bullet graphs for key metrics
    - Bottom-right: rolling volatility sparkline

    Args:
        returns: Simple periodic returns.
        figsize: Figure size.

    Returns:
        Tuple of (Figure, array of Axes).
    """
    apply_few_theme()
    arr = np.asarray(returns, dtype=float)
    arr = arr[~np.isnan(arr)]

    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # Top-left: distribution
    ax_dist = axes[0, 0]
    ax_dist.hist(arr, bins=50, density=True, alpha=0.5,
                 color=FEW_PALETTE["grey_light"], edgecolor=FEW_PALETTE["grey_mid"])
    x_range = np.linspace(arr.min(), arr.max(), 200)
    ax_dist.plot(x_range, stats.norm.pdf(x_range, np.mean(arr), np.std(arr, ddof=1)),
                 color=FEW_PALETTE["grey_mid"], linewidth=1.2, linestyle="--")
    ax_dist.set_title("Return Distribution")
    ax_dist.set_xlabel("Return")

    # Top-right: drawdown
    ax_dd = axes[0, 1]
    cum = np.cumprod(1 + arr)
    roll_max = np.maximum(np.maximum.accumulate(cum), 1.0)
    dd = (cum - roll_max) / roll_max
    ax_dd.fill_between(range(len(dd)), dd, 0, color=FEW_PALETTE["negative"], alpha=0.35)
    ax_dd.set_title("Drawdown")
    ax_dd.set_xlabel("Period")

    # Bottom-left: key metrics as text (cleaner than bullet graphs for small space)
    ax_metrics = axes[1, 0]
    ax_metrics.axis("off")
    moments = return_moments(arr) if len(arr) >= 4 else None
    var95 = value_at_risk(arr, 0.05) if len(arr) >= 2 else float("nan")
    cvar95 = cvar(arr, 0.05) if len(arr) >= 2 else float("nan")
    dd_info = max_drawdown_duration(arr)

    lines = [
        f"VaR (95%):      {var95:.4f}",
        f"CVaR (95%):     {cvar95:.4f}",
        f"Max Drawdown:   {dd_info.max_drawdown:.4f}",
        f"DD Duration:    {dd_info.duration} periods",
    ]
    if moments:
        lines += [
            f"Skewness:       {moments.skewness:.4f}",
            f"Excess Kurt:    {moments.kurtosis:.4f}",
        ]
    ax_metrics.text(
        0.05, 0.95, "\n".join(lines),
        transform=ax_metrics.transAxes,
        fontsize=11, fontfamily="monospace",
        verticalalignment="top",
        color=FEW_PALETTE["grey_dark"],
    )
    ax_metrics.set_title("Key Risk Metrics")

    # Bottom-right: rolling volatility sparkline
    ax_vol = axes[1, 1]
    window = min(21, len(arr) // 3) if len(arr) > 6 else max(len(arr) // 2, 1)
    if window >= 2:
        rolling_vol = [
            np.std(arr[max(0, i - window + 1): i + 1], ddof=1) if i >= window - 1 else np.nan
            for i in range(len(arr))
        ]
        ax_vol.plot(rolling_vol, color=FEW_PALETTE["primary"], linewidth=1.2)
    ax_vol.set_title("Rolling Volatility")
    ax_vol.set_xlabel("Period")

    fig.suptitle("Risk Dashboard", fontsize=14, color=FEW_PALETTE["grey_dark"], y=1.01)
    fig.tight_layout()
    return fig, axes


def _clean(returns: np.ndarray | Any) -> np.ndarray:
    arr = np.asarray(returns, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def plot_var_comparison(
    returns: np.ndarray | Any,
    alpha: float = 0.05,
    methods: list[str] | None = None,
    figsize: tuple[float, float] = (9, 4.5),
) -> tuple[Figure, Axes]:
    """Compare the loss threshold each VaR method gives on the same data.

    One bar per method, labelled directly. The parametric (normal) bar
    is grey: it is the convenient assumption the others are measured
    against. The historical CVaR, which does not depend on the VaR
    method, is drawn once as a reference line rather than repeated.

    Args:
        returns: Simple periodic returns.
        alpha: Tail probability (0.05 for 95% VaR).
        methods: VaR methods to compare. Defaults to historical,
            parametric, Cornish-Fisher, and EVT.
        figsize: Figure size in inches.

    Returns:
        Tuple of (Figure, Axes).
    """
    apply_few_theme()
    arr = _clean(returns)
    if methods is None:
        methods = ["historical", "parametric", "cornish-fisher", "evt"]
    losses = [abs(value_at_risk(arr, alpha=alpha, method=m)) for m in methods]
    tail = abs(cvar(arr, alpha=alpha))

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    y = np.arange(len(methods))[::-1]
    colours = [FEW_PALETTE["grey_mid"] if m == "parametric" else FEW_PALETTE["primary"] for m in methods]
    ax.barh(y, losses, height=0.55, color=colours)
    for yi, loss in zip(y, losses):
        direct_label(ax, loss, yi, f"  {loss:.2%}", colour=FEW_PALETTE["grey_dark"])
    ax.set_yticks(y)
    ax.set_yticklabels(["parametric (normal)" if m == "parametric" else m for m in methods])
    ax.axvline(tail, color=FEW_PALETTE["negative"], linewidth=1.2, linestyle="--")
    ax.set_ylim(-0.6, len(methods) - 0.1)
    direct_label(ax, tail, len(methods) - 0.35, f" historical CVaR {tail:.2%}",
                 colour=FEW_PALETTE["negative"], ha="left")
    ax.set_xlim(0, max(max(losses), tail) * 1.3)
    # Horizontal bars take vertical gridlines, or none; a horizontal
    # gridline would run through the middle of every bar.
    ax.yaxis.grid(False)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}" if v >= 0.01 else f"{v:.1%}"))
    ax.set_xlabel("loss threshold per period")
    ax.set_title(f"{1 - alpha:.0%} VaR by method", loc="left")
    fig.tight_layout()
    return fig, ax


def plot_qq(
    returns: np.ndarray | Any,
    dist: str = "norm",
    sparams: tuple[float, ...] = (),
    figsize: tuple[float, float] = (6, 6),
) -> tuple[Figure, Axes]:
    """Quantile-quantile plot against a reference distribution.

    Points on the dashed line behave as the reference distribution
    predicts. Points that bend away at the ends are the fat tails; they
    are coloured so the eye goes there first.

    Args:
        returns: Simple periodic returns.
        dist: A ``scipy.stats`` distribution name (default ``"norm"``).
        sparams: Shape parameters for ``dist``, if it needs any (for
            example ``(4,)`` for a Student-t with 4 degrees of freedom).
        figsize: Figure size in inches.

    Returns:
        Tuple of (Figure, Axes).
    """
    apply_few_theme()
    arr = _clean(returns)
    if len(arr) < 3:
        raise ValueError("A Q-Q plot needs at least 3 observations.")
    (theoretical, sample), (slope, intercept, _) = stats.probplot(arr, dist=dist, sparams=sparams)
    fitted = slope * theoretical + intercept
    spread = float(np.std(sample - fitted)) or 1.0
    outer = np.abs(sample - fitted) > 3 * spread

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.scatter(theoretical[~outer], sample[~outer], s=8, color=FEW_PALETTE["grey_mid"], alpha=0.6, linewidths=0)
    ax.scatter(theoretical[outer], sample[outer], s=14, color=FEW_PALETTE["negative"], linewidths=0)
    x_line = np.array([theoretical.min(), theoretical.max()])
    ax.plot(x_line, slope * x_line + intercept, color=FEW_PALETTE["grey_dark"], linewidth=1.0, linestyle="--")
    direct_label(ax, x_line[1], slope * x_line[1] + intercept, f"  where {dist} would put them",
                 colour=FEW_PALETTE["grey_dark"])
    if outer.any():
        direct_label(ax, float(theoretical[outer][0]), float(sample[outer][0]),
                     f"  {int(outer.sum())} points far from the line",
                     colour=FEW_PALETTE["negative"])
    ax.set_xlabel(f"theoretical quantiles ({dist})")
    ax.set_ylabel("sample quantiles")
    ax.set_title("Q-Q plot", loc="left")
    fig.tight_layout()
    return fig, ax


def plot_gpd_fit(
    returns: np.ndarray | Any,
    gpd_fit: GPDFit | None = None,
    figsize: tuple[float, float] = (8, 5),
) -> tuple[Figure, Axes]:
    """How well a Generalised Pareto fit describes the loss tail.

    Empirical survival probabilities of the exceedances are grey points;
    the fitted GPD is the line. On a log scale a good fit follows the
    points all the way out; a fit that peels away early is understating
    or overstating the extreme losses.

    Args:
        returns: Simple periodic returns.
        gpd_fit: A fit from :func:`quantlite.risk.evt.fit_gpd`. Fitted
            here if not given.
        figsize: Figure size in inches.

    Returns:
        Tuple of (Figure, Axes).
    """
    apply_few_theme()
    arr = _clean(returns)
    fit = gpd_fit if gpd_fit is not None else fit_gpd(arr)
    losses = -arr
    excess = np.sort(losses[losses > fit.threshold] - fit.threshold)
    if len(excess) < 2:
        raise ValueError("Fewer than two losses exceed the GPD threshold; nothing to compare.")
    empirical = np.arange(len(excess), 0, -1) / len(excess)
    fitted = stats.genpareto.sf(excess, fit.shape, scale=fit.scale)

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.scatter(excess, empirical, s=12, color=FEW_PALETTE["grey_mid"], linewidths=0)
    ax.plot(excess, fitted, color=FEW_PALETTE["primary"], linewidth=1.8)
    ax.set_yscale("log")
    direct_label(ax, float(excess[-1]), float(fitted[-1]), f"  GPD fit, shape {fit.shape:.2f}",
                 colour=FEW_PALETTE["primary"])
    direct_label(ax, float(excess[0]), float(empirical[0]), "  observed",
                 colour=FEW_PALETTE["grey_mid"], va="bottom")
    ax.set_xlabel(f"loss beyond the threshold ({fit.threshold:.2%})")
    ax.set_ylabel("probability of a larger loss")
    ax.set_title(f"GPD tail fit ({len(excess)} exceedances)", loc="left")
    fig.tight_layout()
    return fig, ax


def plot_hill(
    returns: np.ndarray | Any,
    max_k: int | None = None,
    figsize: tuple[float, float] = (8, 4.5),
) -> tuple[Figure, Axes]:
    """Hill plot: the tail estimate as a function of how much tail is used.

    The Hill estimator needs a choice of k, the number of largest losses
    it uses. Too few and the estimate is noise; too many and it is
    contaminated by the body of the distribution. The honest reading is
    a region where the line is flat; if there is none, the tail index is
    not well determined by this sample.

    Args:
        returns: Simple periodic returns.
        max_k: Largest k to show. Defaults to a quarter of the losses.
        figsize: Figure size in inches.

    Returns:
        Tuple of (Figure, Axes).
    """
    apply_few_theme()
    arr = _clean(returns)
    losses = np.sort(-arr[arr < 0])[::-1]
    n = len(losses)
    if n < 12:
        raise ValueError(f"Only {n} losses in the sample; a Hill plot needs at least 12.")
    top = min(max_k if max_k is not None else max(n // 4, 10), n - 1)
    ks = np.arange(2, top + 1)
    logs = np.log(losses)
    xi = np.array([np.mean(logs[:k]) - logs[k] for k in ks])

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.plot(ks, xi, color=FEW_PALETTE["primary"], linewidth=1.4)
    direct_label(ax, float(ks[-1]), float(xi[-1]), f"  xi = {xi[-1]:.2f} at k = {ks[-1]}",
                 colour=FEW_PALETTE["primary"])
    ax.set_xlabel("k, number of largest losses used")
    ax.set_ylabel("xi (tail index is 1/xi)")
    ax.set_title("Hill plot", loc="left")
    fig.tight_layout()
    return fig, ax


def plot_risk_bullet(
    metrics: dict[str, dict[str, Any]],
    figsize: tuple[float, float] | None = None,
) -> tuple[Figure, Any]:
    """Stephen Few's bullet graphs, one per risk metric.

    Each row shows the value as a dark bar, the target as a tick, and
    qualitative ranges as grey bands, which is the densest honest way to
    put a number beside its context.

    Args:
        metrics: Mapping of metric name to a dict with ``value``,
            ``target``, and ``ranges`` (three increasing thresholds for
            poor, satisfactory, and good).
        figsize: Figure size in inches. Defaults to one row per metric.

    Returns:
        Tuple of (Figure, array of Axes).
    """
    if not metrics:
        raise ValueError("metrics is empty; nothing to draw.")
    for name, m in metrics.items():
        missing = {"value", "target", "ranges"} - set(m)
        if missing:
            raise ValueError(f"metric {name!r} is missing {sorted(missing)}")
        if len(m["ranges"]) != 3:
            raise ValueError(f"metric {name!r} needs exactly three ranges")
    apply_few_theme()
    n = len(metrics)
    fig, axes = plt.subplots(n, 1, figsize=figsize or (8, 0.9 * n + 0.6), squeeze=False)
    for ax, (name, m) in zip(axes[:, 0], metrics.items()):
        bullet_graph(ax, float(m["value"]), float(m["target"]), [float(r) for r in m["ranges"]], label=name)
        direct_label(ax, float(m["value"]), 0.0, f"  {m['value']:.2f}", colour=FEW_PALETTE["grey_dark"])
    fig.tight_layout()
    return fig, axes[:, 0]

