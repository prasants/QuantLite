"""Tests for the .ql pandas accessor."""

from __future__ import annotations

import numpy as np
import pytest

import quantlite.accessor  # noqa: F401  (registers .ql)
from quantlite.datasets import load


@pytest.fixture
def returns():
    return load("four_assets", returns=True)


class TestSeriesAccessor:
    def test_cvar_matches_function(self, returns):
        from quantlite.risk.metrics import cvar

        s = returns["equity"]
        assert s.ql.cvar(0.01) == cvar(s.to_numpy(), alpha=0.01)

    def test_var_matches_function(self, returns):
        from quantlite.risk.metrics import value_at_risk

        s = returns["equity"]
        assert s.ql.var(0.05, method="parametric") == value_at_risk(
            s.to_numpy(), alpha=0.05, method="parametric"
        )

    def test_sharpe_matches_function(self, returns):
        from quantlite.metrics import sharpe_ratio

        s = returns["equity"]
        assert s.ql.sharpe() == sharpe_ratio(s.to_numpy())

    def test_versus_gaussian(self, returns):
        from quantlite.risk.gaussian import VersusGaussian

        r = returns["crypto"].ql.versus_gaussian(alpha=0.01)
        assert isinstance(r, VersusGaussian)
        assert r.ratio > 1.0

    def test_honesty_check(self, returns):
        from quantlite.honesty import HonestyReport

        r = returns["equity"].ql.honesty_check(with_ci=False)
        assert isinstance(r, HonestyReport)

    def test_garch(self, returns):
        from quantlite.volatility import GARCHFit

        fit = returns["crypto"].iloc[-600:].ql.garch()
        assert isinstance(fit, GARCHFit)


class TestFrameAccessor:
    def test_hrp_weights_sum_to_one(self, returns):
        w = returns.ql.hrp()
        assert abs(sum(w.weights.values()) - 1.0) < 1e-9

    def test_versus_gaussian_per_column(self, returns):
        out = returns.ql.versus_gaussian()
        assert set(out) == {"equity", "gold", "bonds", "crypto"}

    def test_honesty_per_column(self, returns):
        out = returns.iloc[-500:].ql.honesty_check(with_ci=False)
        assert set(out) == {"equity", "gold", "bonds", "crypto"}

    def test_regimes_delegates(self, returns):
        pytest.importorskip("hmmlearn")
        labels = returns.iloc[-500:].ql.regimes(n_regimes=2, rng_seed=1)
        assert isinstance(labels, np.ndarray)
        assert len(labels) == 500


def test_root_does_not_import_pandas_for_the_accessor():
    # The accessor is opt-in by import; the root package must stay light.
    import subprocess
    import sys

    code = "import sys, quantlite; sys.exit(1 if 'pandas' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
