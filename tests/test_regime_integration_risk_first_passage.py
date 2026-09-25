"""First-passage regime transition risk: 'within k steps' means entered at any point."""

from __future__ import annotations

import numpy as np
import pytest

from quantlite.regime_integration.risk import regime_transition_risk


def simulate_first_passage(tm, start, worse, horizons, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    hits = np.zeros(len(horizons))
    for _ in range(n):
        s, first = start, None
        for k in range(1, max(horizons) + 1):
            s = rng.choice(len(tm), p=tm[s])
            if s in worse:
                first = k
                break
        if first is not None:
            hits += [first <= h for h in horizons]
    return hits / n


def test_matches_simulation():
    tm = np.array([[0.90, 0.10, 0.0], [0.05, 0.90, 0.05], [0.0, 0.02, 0.98]])
    r = regime_transition_risk(tm, 2)
    sim = simulate_first_passage(tm, 2, {0, 1}, (1, 5, 21))
    assert [r["1_step"], r["5_step"], r["21_step"]] == pytest.approx(list(sim), abs=0.01)


def test_entering_and_leaving_still_counts():
    # A crisis that is entered and left at once: being in it at step 21 is
    # rare, having entered it within 21 steps is likely.
    tm = np.array([[0.0, 1.0], [0.2, 0.8]])
    r = regime_transition_risk(tm, 1)
    at_step_21 = np.linalg.matrix_power(tm, 21)[1, 0]
    assert r["21_step"] == pytest.approx(1 - 0.8**21)
    assert r["21_step"] > 5 * at_step_21 > 0
    assert "within 21" in r.explain()


def test_edge_cases():
    tm = np.eye(3)
    assert regime_transition_risk(tm, 0)["21_step"] == 0.0
    assert "nothing to enter" in regime_transition_risk(tm, 0).explain()
    assert regime_transition_risk(tm, 1, worse_regimes=[1])["1_step"] == 1.0


def test_regime_backtest_has_no_look_ahead():
    import pandas as pd

    from quantlite.regime_integration.portfolio import regime_filtered_backtest

    rng = np.random.default_rng(0)
    r = pd.DataFrame({"x": rng.normal(0.0002, 0.01, 1000)}, index=pd.bdate_range("2020-01-01", periods=1000))
    labels = (r["x"] < 0).astype(int).to_numpy()  # a label that only knows today's return
    w = {0: {"x": 1.0}, 1: {"x": 0.0}}
    honest = regime_filtered_backtest(r, w, labels, rebalance="daily")
    peeking = regime_filtered_backtest(r, w, labels, rebalance="daily", lag=0)
    buy_and_hold = (np.prod(1 + r["x"]) - 1) * 100
    assert peeking["total_return"] > 1000  # the old behaviour: sidesteps every down day
    assert abs(honest["total_return"]) < abs(buy_and_hold) + 5
    assert "known at the end of the period before" in honest.explain()
    with pytest.raises(ValueError, match="lag"):
        regime_filtered_backtest(r, w, labels, lag=2)
