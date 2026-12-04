#!/usr/bin/env python3
"""Generate all benchmark charts and save to docs/images/.

Runs the three suites with their defaults (200 trials per dataset and per
crisis), writes ``docs/images/benchmark_results.json`` and the charts, and
prints the coverage tables that ``docs/benchmarks.md`` and
``docs/tail_event_analysis.md`` quote.

Usage:
    python examples/run_benchmarks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the src directory is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib

matplotlib.use("Agg")

from quantlite.benchmark.runner import BenchmarkReport, run_benchmarks
from quantlite.viz.benchmark import (
    plot_benchmark_summary,
    plot_crisis_timeline,
    plot_crisis_var_comparison,
    plot_method_comparison,
    plot_risk_estimate_scatter,
    plot_scaling,
    plot_speed_comparison,
    plot_var_accuracy,
    plot_var_violations,
)

OUTPUT = Path(__file__).resolve().parent.parent / "docs" / "images"
OUTPUT.mkdir(parents=True, exist_ok=True)


def print_coverage_tables(report: BenchmarkReport) -> None:
    """Print the coverage tables: breaches as a multiple of the stated rate."""
    for cr in report.comparison_results:
        if not cr.coverage:
            continue
        print(f"\n{cr.dataset} ({cr.n_trials} simulations, breaches / stated rate)")
        levels = sorted({c["alpha"] for c in cr.coverage}, reverse=True)
        print("  {:<34}".format("method") + "".join(f"{1 - a:>10.1%}" for a in levels))
        for m in dict.fromkeys(c["method"] for c in cr.coverage):
            ratios = [next(c["breach_ratio"] for c in cr.coverage
                           if c["method"] == m and c["alpha"] == a) for a in levels]
            print(f"  {m:<34}" + "".join(f"{x:>10.2f}" for x in ratios))
    for r in report.crisis_results:
        print(f"\n{r.crisis_name} ({r.n_trials} trials, breaches / stated rate; "
              "worst day / VaR)")
        for c in r.coverage:
            print(f"  {c['method']:<11}{1 - c['alpha']:>7.1%}  VaR {c['var']:>8.4f}  "
                  f"breaches {c['breaches']:>6}/{c['n_days']:<6}  "
                  f"ratio {c['breach_ratio']:>8.2f}  worst/VaR {c['worst_over_var']:>5.2f}")


def main() -> None:
    """Run all benchmarks and generate charts."""
    print("Running benchmarks...")
    report = run_benchmarks(output_path=str(OUTPUT / "benchmark_results.json"))
    print(f"Benchmarks complete in {report.elapsed_seconds:.1f}s")
    print_coverage_tables(report)

    # Head-to-head charts
    print("Generating head-to-head charts...")
    fig = plot_var_accuracy(report.comparison_results)
    fig.savefig(str(OUTPUT / "var_accuracy.png"), bbox_inches="tight", dpi=150)

    fig = plot_method_comparison(report.comparison_results)
    fig.savefig(str(OUTPUT / "method_comparison.png"), bbox_inches="tight", dpi=150)

    fig = plot_risk_estimate_scatter(report.comparison_results)
    fig.savefig(str(OUTPUT / "risk_estimate_scatter.png"), bbox_inches="tight", dpi=150)

    # Tail event charts
    print("Generating tail event charts...")
    fig = plot_crisis_var_comparison(report.crisis_results)
    fig.savefig(str(OUTPUT / "crisis_var_comparison.png"), bbox_inches="tight", dpi=150)

    # Use the first crisis with enough data for the violations chart
    for cr in report.crisis_results:
        fig = plot_var_violations(cr)
        fig.savefig(str(OUTPUT / f"var_violations_{cr.crisis_key}.png"),
                    bbox_inches="tight", dpi=150)

    fig = plot_crisis_timeline(report.crisis_results)
    fig.savefig(str(OUTPUT / "crisis_timeline.png"), bbox_inches="tight", dpi=150)

    # Speed charts
    print("Generating speed charts...")
    fig = plot_scaling(report.speed_results)
    fig.savefig(str(OUTPUT / "scaling.png"), bbox_inches="tight", dpi=150)

    fig = plot_speed_comparison(report.speed_results)
    fig.savefig(str(OUTPUT / "speed_comparison.png"), bbox_inches="tight", dpi=150)

    # Summary dashboard
    print("Generating summary dashboard...")
    fig = plot_benchmark_summary(
        report.comparison_results,
        report.crisis_results,
        report.speed_results,
    )
    fig.savefig(str(OUTPUT / "benchmark_summary.png"), bbox_inches="tight", dpi=150)

    print(f"All charts saved to {OUTPUT}")
    print("JSON report saved to {}".format(OUTPUT / "benchmark_results.json"))


if __name__ == "__main__":
    main()
