"""Tests for the benchmarking suite.

The definition-level checks (coverage rows recomputed from first principles, exact crisis
paths, summary rows) are in ``test_definitions_factors_explain_benchmark.py``. These tests
cover the shape of the results and how the suites fit together, with few trials so they run
quickly.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from quantlite.benchmark.compare import (
    ComparisonResult,
    _simulate_emerging_market,
    _simulate_multi_asset,
    _simulate_sp500,
    run_comparison,
)
from quantlite.benchmark.runner import BenchmarkReport, run_benchmarks
from quantlite.benchmark.speed import SpeedResult, run_speed_benchmarks
from quantlite.benchmark.tail_events import (
    CRISES,
    CrisisResult,
    _simulate_crisis,
    run_tail_event_analysis,
)


class TestComparison:
    """Tests for the head-to-head comparison framework."""

    def test_run_comparison_returns_results(self):
        results = run_comparison(datasets=["sp500"], seed=42, n_trials=3)
        assert len(results) == 1
        assert isinstance(results[0], ComparisonResult)
        assert results[0].dataset == "sp500"
        assert results[0].n_trials == 3

    def test_comparison_has_var_violations(self):
        r = run_comparison(datasets=["sp500"], seed=42, n_trials=3)[0]
        assert len(r.var_violations) == 3
        for rate in r.var_violations.values():
            assert 0.0 <= rate <= 1.0

    def test_coverage_has_three_methods_at_three_levels(self):
        r = run_comparison(datasets=["emerging_market"], seed=42, n_trials=3)[0]
        assert len(r.coverage) == 9
        assert {row["alpha"] for row in r.coverage} == {0.05, 0.01, 0.001}
        for row in r.coverage:
            assert row["n_test"] == 3 * 2520
            assert row["breach_ratio"] == pytest.approx(row["violation_rate"] / row["alpha"])

    def test_multi_asset_has_sharpe_ratios(self):
        results = run_comparison(datasets=["multi_asset"], seed=42)
        r = results[0]
        assert len(r.sharpe_ratios) > 0
        assert r.coverage == []

    def test_all_datasets_run(self):
        results = run_comparison(seed=42, n_trials=2)
        assert len(results) == 3

    def test_simulated_data_shapes(self):
        sp = _simulate_sp500(n=100)
        assert sp.shape == (100,)
        ma = _simulate_multi_asset(n=100)
        assert ma.shape == (100, 4)
        em = _simulate_emerging_market(n=100)
        assert em.shape == (100,)


class TestTailEvents:
    """Tests for tail event backtesting."""

    def test_run_all_crises(self):
        results = run_tail_event_analysis(seed=42, n_trials=3)
        assert len(results) == len(CRISES)
        for r in results:
            assert isinstance(r, CrisisResult)
            assert r.n_trials == 3

    def test_single_crisis(self):
        results = run_tail_event_analysis(crises=["gfc_2008"], seed=42, n_trials=3)
        assert len(results) == 1
        assert results[0].crisis_key == "gfc_2008"

    def test_unknown_crisis_is_an_error(self):
        with pytest.raises(KeyError):
            run_tail_event_analysis(crises=["gfc_2009"], n_trials=1)

    def test_violation_rates_bounded(self):
        for r in run_tail_event_analysis(seed=42, n_trials=3):
            assert 0.0 <= r.gaussian_violation_rate <= 1.0
            assert 0.0 <= r.evt_violation_rate <= 1.0
            assert 0.0 <= r.historical_violation_rate <= 1.0

    def test_crisis_path_has_the_named_worst_day(self):
        for spec in CRISES:
            data = _simulate_crisis(spec, seed=42)
            assert len(data) == spec.duration_days
            assert np.min(data) == pytest.approx(spec.worst_daily_loss, abs=1e-12)

    def test_actual_worst_loss_is_the_named_worst_day(self):
        for r, spec in zip(run_tail_event_analysis(seed=42, n_trials=2), CRISES):
            assert r.actual_worst_loss == pytest.approx(spec.worst_daily_loss, abs=1e-12)


class TestSpeed:
    """Tests for speed benchmarks."""

    def test_run_produces_results(self):
        results = run_speed_benchmarks(sizes=[100, 1000], seed=42)
        assert len(results) > 0
        for r in results:
            assert isinstance(r, SpeedResult)

    def test_timing_data_positive(self):
        results = run_speed_benchmarks(sizes=[100], seed=42)
        for r in results:
            assert r.quantlite_time > 0
            assert r.baseline_time > 0
            assert r.speedup > 0

    def test_all_operations_benchmarked(self):
        results = run_speed_benchmarks(sizes=[1000], seed=42)
        ops = set(r.operation for r in results)
        assert len(ops) >= 3  # At least var, cvar, evt


class TestRunner:
    """Tests for the benchmark runner."""

    def test_run_all_benchmarks(self):
        report = run_benchmarks(sizes=[100, 1000], seed=42, n_trials=2)
        assert isinstance(report, BenchmarkReport)
        assert report.elapsed_seconds > 0
        assert len(report.comparison_results) > 0
        assert len(report.crisis_results) > 0
        assert len(report.speed_results) > 0

    def test_json_serialisation(self):
        report = run_benchmarks(
            include=["comparison"],
            seed=42,
            n_trials=2,
        )
        text = report.to_json()
        data = json.loads(text)
        assert "comparison" in data
        assert "elapsed_seconds" in data
        assert len(data["comparison"][0]["coverage"]) == 9

    def test_summary_table(self):
        report = run_benchmarks(sizes=[100], seed=42, n_trials=2)
        assert len(report.summary) > 0
        for row in report.summary:
            assert "category" in row
            assert "method" in row
            assert "value" in row

    def test_selective_benchmarks(self):
        report = run_benchmarks(include=["speed"], sizes=[100], seed=42)
        assert len(report.speed_results) > 0
        assert len(report.comparison_results) == 0
        assert len(report.crisis_results) == 0
