"""Tests for quantlite.reference and the corrected Sharpe-ratio statistics."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from quantlite.forensics import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    min_track_record_length,
    probabilistic_sharpe_ratio,
)
from quantlite.reference import ReferenceReport, ReferenceResult, reference_check


class TestReferenceCheck:
    def test_every_published_result_reproduces(self):
        report = reference_check(echo=False)
        assert report.all_passed, report.table()
        assert len(report.results) == 19

    @pytest.mark.parametrize("result", reference_check(echo=False).results, ids=lambda r: r.name)
    def test_each_check_individually(self, result):
        assert result.ok, f"{result.name}: published {result.published}, computed {result.computed}"
        assert math.isfinite(result.computed)

    def test_echo_prints_summary_and_table(self, capsys):
        reference_check()
        out = capsys.readouterr().out
        assert out.startswith("All 19 published results reproduced")
        assert "DSR example: N=100" in out

    def test_silent_when_asked(self, capsys):
        reference_check(echo=False)
        assert capsys.readouterr().out == ""

    def test_a_broken_check_is_a_failed_row_not_a_crash(self, monkeypatch):
        import quantlite.reference as ref

        original = ref._checks

        def with_a_broken_one():
            rows = original()
            rows.append(("deliberately broken", "test", 1.0, None, lambda: 1 / 0))
            return rows

        monkeypatch.setattr(ref, "_checks", with_a_broken_one)
        report = ref.reference_check(echo=False)
        assert not report.all_passed
        assert [r.name for r in report.failures] == ["deliberately broken"]
        assert any("ZeroDivisionError" in n for n in report.notes)
        assert "NOT reproduced: deliberately broken" in report.summary()

    def test_tolerance_is_one_unit_of_the_last_printed_digit(self):
        close = ReferenceResult("x", "s", 2.73, 2.739, 0.01)
        far = ReferenceResult("x", "s", 2.73, 2.745, 0.01)
        assert close.ok and not far.ok

    def test_html_rendering(self):
        html = reference_check(echo=False)._repr_html_()
        assert "<table" in html and "Bailey and Lopez de Prado" in html

    def test_command_line_exit_code(self):
        proc = subprocess.run([sys.executable, "-m", "quantlite.reference"], capture_output=True, text=True)
        assert proc.returncode == 0
        assert "reproduced" in proc.stdout

    def test_root_export(self):
        import quantlite

        assert quantlite.reference_check is reference_check
        assert isinstance(reference_check(echo=False), ReferenceReport)


class TestCorrectedStatistics:
    def test_normal_returns_include_mertens_term(self):
        # For normal returns the variance of the Sharpe estimate is
        # (1 + SR^2 / 2) / (n - 1). The old formula gave 1 / n.
        from quantlite.forensics import _sharpe_ratio_std

        sr, n = 0.3, 60
        assert _sharpe_ratio_std(n, 0.0, 3.0, sr) == pytest.approx(math.sqrt((1 + sr**2 / 2) / (n - 1)), rel=1e-12)

    def test_standard_error_needs_two_observations(self):
        from quantlite.forensics import _sharpe_ratio_std

        with pytest.raises(ValueError, match="at least 2"):
            _sharpe_ratio_std(1)

    def test_min_track_record_depends_on_frequency(self):
        # The same annualised Sharpe needs more years at lower frequency;
        # the old formula returned the same years for every frequency.
        years = [min_track_record_length(2 / math.sqrt(f), 1 / math.sqrt(f)) / f for f in (252, 52, 12)]
        assert years[0] < years[1] < years[2]

    def test_min_track_record_is_at_least_one_observation(self):
        assert min_track_record_length(5.0, 0.0) >= 1.0

    @pytest.mark.parametrize("bad", [0.0, 1.0, 1.5])
    def test_min_track_record_bad_confidence(self, bad):
        with pytest.raises(ValueError, match="confidence"):
            min_track_record_length(0.2, 0.0, confidence=bad)

    def test_sharpe_variance_changes_the_luck_benchmark(self):
        theory = expected_max_sharpe(100, 1250)
        wider = expected_max_sharpe(100, 1250, sharpe_variance=0.5 / 250)
        assert wider > theory > 0

    @pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
    def test_bad_sharpe_variance(self, bad):
        with pytest.raises(ValueError, match="sharpe_variance"):
            expected_max_sharpe(10, 500, sharpe_variance=bad)

    def test_zero_variance_means_no_luck(self):
        sr = 0.1
        assert deflated_sharpe_ratio(sr, 50, 1000, sharpe_variance=0.0) == pytest.approx(
            probabilistic_sharpe_ratio(sr, 0.0, 1000), rel=1e-12
        )


class TestScoreIsFrozen:
    """QLS-1.0 keeps its published arithmetic so issued scores still verify."""

    @pytest.mark.parametrize(("asset", "n_trials", "score", "dsr", "min_trl"), [
        ("equity", 20, 25.872388, 0.070136, 37579.026212),
        ("crypto", 1, 49.942858, 0.853394, 6168.691421),
    ])
    def test_scores_unchanged(self, asset, n_trials, score, dsr, min_trl):
        from quantlite.datasets import load
        from quantlite.score import compute_score

        s = compute_score(load("four_assets", returns=True)[asset].to_numpy(), n_trials=n_trials)
        assert s.score == pytest.approx(score, abs=1e-6)
        assert s.metrics["deflated_sharpe_ratio"] == pytest.approx(dsr, abs=1e-6)
        assert s.metrics["min_track_record_length"] == pytest.approx(min_trl, abs=1e-6)

    def test_noise_score_unchanged(self):
        from quantlite.score import compute_score

        s = compute_score(np.random.default_rng(3).normal(0.0005, 0.01, 800), n_trials=20)
        assert s.score == pytest.approx(71.949185, abs=1e-6)


class TestPeriodsPerYear:
    def test_annualised_and_per_period_forms_agree(self):
        a = deflated_sharpe_ratio(2.5, 100, 1250, -3, 10, sharpe_variance=0.5, periods_per_year=250)
        b = deflated_sharpe_ratio(2.5 / math.sqrt(250), 100, 1250, -3, 10, sharpe_variance=0.5 / 250)
        assert a == pytest.approx(b, rel=1e-12) == pytest.approx(0.9004, abs=1e-4)

    def test_psr_and_mintrl_accept_annualised_inputs(self):
        assert probabilistic_sharpe_ratio(1.2, 0.5, 504, periods_per_year=252) == pytest.approx(
            probabilistic_sharpe_ratio(1.2 / math.sqrt(252), 0.5 / math.sqrt(252), 504), rel=1e-12
        )
        assert min_track_record_length(2, 1, periods_per_year=252) / 252 == pytest.approx(2.73, abs=0.01)

    def test_expected_max_is_annualised_when_asked(self):
        per_period = expected_max_sharpe(100, 1250, sharpe_variance=0.5 / 250)
        annual = expected_max_sharpe(100, 1250, sharpe_variance=0.5, periods_per_year=250)
        assert annual == pytest.approx(per_period * math.sqrt(250), rel=1e-12)

    @pytest.mark.parametrize("bad", [0, 0.5, -12, float("nan")])
    def test_bad_frequency(self, bad):
        with pytest.raises(ValueError, match="periods_per_year"):
            probabilistic_sharpe_ratio(1.0, 0.0, 500, periods_per_year=bad)


class TestAnnualisedByMistakeWarning:
    def test_warns_on_the_classic_mistake(self):
        with pytest.warns(UserWarning, match="pass periods_per_year"):
            deflated_sharpe_ratio(1.8, 50, 252)

    def test_warns_once_per_call(self):
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            deflated_sharpe_ratio(1.8, 50, 252)
        assert len([w for w in caught if "periods_per_year" in str(w.message)]) == 1

    @pytest.mark.parametrize(("sr", "n", "ppy"), [
        (1.8, 252, 252),   # frequency given: converted, no warning
        (0.11, 252, None), # a genuine daily per-period Sharpe
        (1.5, 40, None),   # annual data: per-period can exceed 1 legitimately
    ])
    def test_quiet_when_legitimate(self, sr, n, ppy):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            probabilistic_sharpe_ratio(sr, 0.0, n, periods_per_year=ppy)
