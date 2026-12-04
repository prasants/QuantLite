"""Benchmark runner: unified entry point for all benchmarks.

Provides ``run_benchmarks()`` which executes comparison, tail event,
and speed benchmarks and produces a consolidated report.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .compare import ComparisonResult, run_comparison
from .speed import SpeedResult, run_speed_benchmarks
from .tail_events import CrisisResult, run_tail_event_analysis


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles NumPy types."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


@dataclass
class BenchmarkReport:
    """Consolidated benchmark report.

    Attributes:
        comparison_results: Head-to-head comparison results.
        crisis_results: Tail event analysis results.
        speed_results: Speed benchmark results.
        summary: Summary table as list of dicts.
        elapsed_seconds: Total time to run all benchmarks.
    """
    comparison_results: list[ComparisonResult] = field(default_factory=list)
    crisis_results: list[CrisisResult] = field(default_factory=list)
    speed_results: list[SpeedResult] = field(default_factory=list)
    summary: list[dict[str, Any]] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    def to_json(self, path: str | None = None) -> str:
        """Serialise the report to JSON.

        Args:
            path: If provided, write to this file path.

        Returns:
            JSON string.
        """
        data = {
            "elapsed_seconds": self.elapsed_seconds,
            "comparison": [
                {
                    "dataset": r.dataset,
                    "methods": r.methods,
                    "var_violations": r.var_violations,
                    "sharpe_ratios": r.sharpe_ratios,
                    "computation_times": r.computation_times,
                    "coverage": r.coverage,
                    "n_trials": r.n_trials,
                }
                for r in self.comparison_results
            ],
            "crisis": [
                {
                    "crisis_name": r.crisis_name,
                    "crisis_key": r.crisis_key,
                    "year": r.year,
                    "actual_worst_loss": r.actual_worst_loss,
                    "gaussian_var": r.gaussian_var,
                    "evt_var": r.evt_var,
                    "gaussian_violation_rate": r.gaussian_violation_rate,
                    "evt_violation_rate": r.evt_violation_rate,
                    "gaussian_pass": r.gaussian_pass,
                    "evt_pass": r.evt_pass,
                    "alpha": r.alpha,
                    "n_trials": r.n_trials,
                    "historical_var": r.historical_var,
                    "historical_violation_rate": r.historical_violation_rate,
                    "coverage": r.coverage,
                }
                for r in self.crisis_results
            ],
            "speed": [
                {
                    "operation": r.operation,
                    "data_size": r.data_size,
                    "quantlite_time": r.quantlite_time,
                    "baseline_time": r.baseline_time,
                    "speedup": r.speedup,
                }
                for r in self.speed_results
            ],
            "summary": self.summary,
        }

        text = json.dumps(data, indent=2, cls=_NumpyEncoder)
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text)
        return text


def _build_summary(report: BenchmarkReport) -> list[dict[str, Any]]:
    """Build a summary table from benchmark results.

    Args:
        report: The partially-filled report.

    Returns:
        List of summary row dicts.
    """
    rows = []

    # VaR accuracy summary: one row per dataset, method and level, from the coverage rows
    for cr in report.comparison_results:
        for cov in cr.coverage:
            ratio = cov["breach_ratio"]
            rows.append({
                "category": "VaR Accuracy",
                "dataset": cr.dataset,
                "method": cov["method"],
                "metric": "breach_ratio",
                "value": ratio,
                "baseline": 1.0,
                "alpha": cov["alpha"],
                "improvement_pct": (1.0 - abs(ratio - 1.0)) * 100,
            })

    # Crisis performance summary: one row per crisis at the result's alpha
    for crisis in report.crisis_results:
        rows.append({
            "category": "Crisis Performance",
            "dataset": crisis.crisis_key,
            "method": "QuantLite EVT VaR",
            "metric": "violation_rate",
            "value": crisis.evt_violation_rate,
            "baseline": crisis.gaussian_violation_rate,
            "alpha": crisis.alpha,
            "improvement_pct": (
                (crisis.gaussian_violation_rate - crisis.evt_violation_rate)
                / max(crisis.gaussian_violation_rate, 1e-10) * 100
            ),
        })

    # Speed summary (at 10K)
    for sr in report.speed_results:
        if sr.data_size == 10_000:
            rows.append({
                "category": "Speed",
                "dataset": "10K observations",
                "method": sr.operation,
                "metric": "speedup",
                "value": sr.speedup,
                "baseline": 1.0,
                "improvement_pct": (sr.speedup - 1.0) * 100,
            })

    return rows


def run_benchmarks(
    include: Sequence[str] | None = None,
    sizes: Sequence[int] | None = None,
    output_path: str | None = None,
    seed: int = 42,
    *,
    n_trials: int = 200,
) -> BenchmarkReport:
    """Run all benchmarks and produce a consolidated report.

    Args:
        include: Which benchmark suites to run. Options:
            ``"comparison"``, ``"tail_events"``, ``"speed"``.
            Defaults to all.
        sizes: Data sizes for speed benchmarks.
        output_path: If provided, save JSON report to this path.
        seed: Random seed for reproducibility.
        n_trials: Independent simulations per dataset and per crisis in the
            comparison and tail event suites.

    Returns:
        A ``BenchmarkReport`` with all results.

    Raises:
        ValueError: If ``include`` holds a name that is not one of the options.

    Notes:
        Before QuantLite 1.13 the VaR accuracy ``improvement_pct`` was 0.0
        when the violation rate was exactly the expected 5%, the best
        possible case; it is now 100.0. In the crisis rows ``value`` held the
        Gaussian violation rate and ``baseline`` the EVT rate under the
        method name "Gaussian VaR". The row is now the QuantLite EVT VaR
        (``value``) against the Gaussian VaR (``baseline``), and
        ``improvement_pct`` is unchanged.

        Before QuantLite 1.13 the "VaR Accuracy" rows had ``metric``
        "violation_rate", one row per method (including the multi-asset
        methods) at one level, with ``baseline`` 0.05. They are now one row
        per dataset, method and level from the coverage rows, with ``metric``
        "breach_ratio", ``value`` the violation rate over alpha, ``baseline``
        1.0 and a new key ``alpha``. ``improvement_pct`` is
        ``(1 - abs(ratio - 1)) * 100``, the same score in ratio terms (100
        when the rate is exactly the stated one). A 6% violation rate at a
        5% level was ``value`` 0.06 and is now ``value`` 1.2. The multi-asset
        methods have no coverage rows and so no VaR Accuracy rows. Crisis
        rows gain the key ``alpha``, and the default crisis level is now
        0.001 (see ``run_tail_event_analysis``).
    """
    valid = ("comparison", "tail_events", "speed")
    if include is None:
        include = list(valid)
    unknown = [name for name in include if name not in valid]
    if unknown:
        raise ValueError(f"Unknown benchmark suite(s) {unknown}. Choose from {list(valid)}.")

    report = BenchmarkReport()
    t0 = time.perf_counter()

    if "comparison" in include:
        report.comparison_results = run_comparison(seed=seed, n_trials=n_trials)

    if "tail_events" in include:
        report.crisis_results = run_tail_event_analysis(seed=seed, n_trials=n_trials)

    if "speed" in include:
        report.speed_results = run_speed_benchmarks(sizes=sizes, seed=seed)

    report.elapsed_seconds = time.perf_counter() - t0
    report.summary = _build_summary(report)

    if output_path is not None:
        report.to_json(output_path)

    return report
