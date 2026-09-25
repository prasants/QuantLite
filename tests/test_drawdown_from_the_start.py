"""A loss in the first period counts: drawdowns are measured from the starting value."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

FIRST_DAY_LOSS = [-0.10, -0.10, 0.05]  # never regains the start: worst fall 19%


def test_core_max_drawdown():
    from quantlite.metrics import max_drawdown

    assert max_drawdown(FIRST_DAY_LOSS) == pytest.approx(0.81 - 1)
    assert max_drawdown([0.01, 0.02]) == 0.0


def test_duration_counts_the_first_period():
    from quantlite.risk.metrics import max_drawdown_duration

    info = max_drawdown_duration(FIRST_DAY_LOSS)
    assert info.max_drawdown == pytest.approx(-0.19)
    assert (info.duration, info.start_idx, info.end_idx) == (2, 0, 1)
    later = max_drawdown_duration([0.1, -0.2, 0.05, -0.1])  # peak after inception: unchanged
    assert (later.duration, later.start_idx, later.end_idx) == (3, 0, 3)
    assert later.max_drawdown == pytest.approx(0.8316 / 1.1 - 1)


def test_pipeline_backtest():
    from quantlite.pipeline import backtest

    df = pd.DataFrame({"x": FIRST_DAY_LOSS}, index=pd.bdate_range("2024-01-01", periods=3))
    assert backtest(df, {"x": 1.0})["max_drawdown"] == pytest.approx(-0.19)


def test_bootstrap_drawdown_metric():
    from quantlite.resample import _max_drawdown

    assert _max_drawdown(np.array(FIRST_DAY_LOSS)) == pytest.approx(0.19)


def test_simulated_paths():
    from quantlite.simulation.regime_mc import simulation_summary

    paths = np.array([FIRST_DAY_LOSS, [0.05, 0.05, 0.05]])
    dd = simulation_summary(paths)["max_drawdown"]
    assert dd["worst"] == pytest.approx(-0.19)
    assert dd["best"] == 0.0


def test_the_frozen_score_is_untouched():
    # QLS-1.0 keeps its published arithmetic so issued scores still verify.
    import inspect

    from quantlite.score import engine

    assert "np.maximum.accumulate(cum)" in inspect.getsource(engine)
