"""Checks of quantlite.scenarios, quantlite.scenarios.historical and quantlite.simulation.

Each test compares a public function with its definition: a closed form, an identity, numpy or
scipy applied directly, a hand computation written out in the test, or a simulation whose true
answer is known by construction. Where the library disagrees with the definition the test keeps
the correct expected value and is marked xfail(strict=True) with a FINDING reason.
"""

from __future__ import annotations

import datetime as dt
import warnings

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from quantlite.scenarios import (  # noqa: E402
    Scenario,
    fragility_heatmap,
    shock_propagation,
    stress_test,
)
from quantlite.scenarios import historical as hist  # noqa: E402
from quantlite.simulation import copula_mc as cmc  # noqa: E402
from quantlite.simulation import evt_simulation as evt  # noqa: E402
from quantlite.simulation import regime_mc as rmc  # noqa: E402

H = "quantlite.scenarios.historical"
S = "quantlite.scenarios"
EV = "quantlite.simulation.evt_simulation"
CO = "quantlite.simulation.copula_mc"
RG = "quantlite.simulation.regime_mc"


# ---------------------------------------------------------------------------------------------
# quantlite.scenarios: hand-written scenarios and stress tests
# ---------------------------------------------------------------------------------------------


@pytest.mark.checks(f"{S}.Scenario.shock")
@pytest.mark.checks(f"{S}.Scenario.correlations")
@pytest.mark.checks(f"{S}.Scenario.duration")
def test_scenario_builder_stores_what_it_is_given():
    """The fluent builder records shocks, correlation spike and duration and returns itself.

    Definition as stated in the docstrings: shock(asset, magnitude) adds a shock, a second
    shock on the same asset replaces the first, correlations(spike_to) and duration(days) set
    one value each, and every method returns the scenario so calls chain.
    """
    sc = Scenario("crisis")
    chained = sc.shock("A", -0.4).shock("B", -0.1).correlations(spike_to=0.85).duration(days=30)
    assert chained is sc
    assert sc.shocks == {"A": -0.4, "B": -0.1}
    assert sc.correlation_spike == 0.85
    assert sc.duration_days == 30
    sc.shock("A", -0.5)
    assert sc.shocks["A"] == -0.5 and len(sc.shocks) == 2
    fresh = Scenario("empty")
    assert fresh.shocks == {} and fresh.correlation_spike is None and fresh.duration_days is None


@pytest.mark.checks(f"{S}.stress_test")
def test_stress_test_weighted_sum_by_hand():
    """Portfolio impact is the sum of weight times shock; unnamed assets are unchanged.

    Definition as stated in the docstring: 'portfolio_impact' is the weighted shock,
    'asset_impacts' is per asset, survival means 1 + impact > 0.
    By hand: 0.5*(-0.4) = -0.20, 0.3*(-0.1) = -0.03, 0.2*0 = 0, total -0.23.
    """
    sc = Scenario("s").shock("A", -0.4).shock("B", -0.1)
    res = stress_test({"A": 0.5, "B": 0.3, "C": 0.2}, sc)
    assert res["scenario_name"] == "s"
    assert res["asset_impacts"]["A"] == pytest.approx(-0.20, abs=1e-12)
    assert res["asset_impacts"]["B"] == pytest.approx(-0.03, abs=1e-12)
    assert res["asset_impacts"]["C"] == 0.0
    assert res["portfolio_impact"] == pytest.approx(-0.23, abs=1e-12)
    assert res["worst_asset"] == "A" and res["best_asset"] == "C"
    assert res["survival"] is True or res["survival"] == True  # noqa: E712
    assert res["unshocked"] == ["C"]


@pytest.mark.checks(f"{S}.stress_test")
def test_stress_test_leverage_survival_and_edges():
    """Survival is 1 + impact > 0: 3 times leverage on a -40% shock gives -120% and ruin.

    Edge cases: empty weights give impact 0 and no worst asset; a zero-weight unnamed asset is
    not reported as unshocked; passing `returns` is ignored with a FutureWarning, as documented.
    """
    sc = Scenario("s").shock("A", -0.4)
    res = stress_test({"A": 3.0}, sc)
    assert res["portfolio_impact"] == pytest.approx(-1.2, abs=1e-12)
    assert not res["survival"]
    # exactly -100% leaves nothing: 1 + (-1) = 0 is not > 0
    assert not stress_test({"A": 2.5}, sc)["survival"]
    empty = stress_test({}, sc)
    assert empty["portfolio_impact"] == 0 and empty["worst_asset"] is None
    assert stress_test({"A": 0.5, "Z": 0.0}, sc)["unshocked"] == []
    with pytest.warns(FutureWarning):
        stress_test({"A": 0.5}, sc, returns={"A": [0.01, -0.01]})


@pytest.mark.checks(f"{S}.StressTestResult.summary")
def test_stress_test_summary_text():
    """The summary states the impact, the largest contribution and any unnamed holding.

    Definition as stated in the code of summary(): impact with sign and one decimal, the worst
    asset when it is negative, and a note on holdings the scenario does not name.
    """
    sc = Scenario("s").shock("A", -0.4).shock("B", -0.1)
    text = stress_test({"A": 0.5, "B": 0.3, "C": 0.2}, sc).summary()
    assert text == (
        "Under 's', this portfolio moves -23.0%. The largest contribution is A's, -20.0% of the "
        "portfolio. The scenario does not name C, so it is assumed unchanged; check the names "
        "match (SPY is not SPX)."
    )
    ruin = stress_test({"A": 3.0}, sc).summary()
    assert ruin.startswith("Under 's', this portfolio moves -120.0%, and does not survive.")


@pytest.mark.checks(f"{S}.fragility_heatmap")
def test_fragility_heatmap_is_weight_times_shock_per_scenario():
    """For each scenario the heatmap holds each asset's weight times its shock.

    Definition as stated in the docstring Returns section: nested dict, scenario name to asset
    to impact value. By hand: 0.6*(-0.5) = -0.3, 0.4*0.2 = 0.08.
    """
    s1 = Scenario("one").shock("A", -0.5).shock("B", 0.2)
    s2 = Scenario("two").shock("B", -0.1)
    heat = fragility_heatmap({"A": 0.6, "B": 0.4}, [s1, s2])
    assert set(heat) == {"one", "two"}
    assert heat["one"]["A"] == pytest.approx(-0.30, abs=1e-12)
    assert heat["one"]["B"] == pytest.approx(0.08, abs=1e-12)
    assert heat["two"]["A"] == 0.0
    assert heat["two"]["B"] == pytest.approx(-0.04, abs=1e-12)
    assert fragility_heatmap({"A": 1.0}, []) == {}
    with pytest.warns(FutureWarning):
        fragility_heatmap({"A": 1.0}, [s1], returns={"A": [0.1]})


def _unit_vol_returns(names: str, n: int = 50) -> dict[str, np.ndarray]:
    """Return series with sample standard deviation exactly 1, so a correlation matrix passed
    to shock_propagation is also the covariance it works with."""
    rng = np.random.default_rng(11)
    out = {}
    for k in names:
        x = rng.standard_normal(n)
        out[k] = (x - x.mean()) / x.std(ddof=1)
    return out


@pytest.mark.checks(f"{S}.shock_propagation")
def test_shock_propagation_three_assets_by_hand():
    """Unshocked assets receive the conditional mean given the shocks; shocked keep theirs.

    Definition: E[r_C | r_S = s] = Cov_CS Cov_SS^-1 s (Kupiec 1998). By hand with unit
    volatilities, Cov_SS = [[1, .5], [.5, 1]] and Cov_CS = [-.2, .3]: the inverse of Cov_SS
    is (1/0.75) [[1, -.5], [-.5, 1]], so beta = (-.2 - .15, .1 + .3)/.75 = (-0.4667, 0.5333)
    and C = (-0.4667)(-0.10) + (0.5333)(-0.20) = 0.04667 - 0.10667 = -0.06.
    """
    m = np.array([[1.0, 0.5, -0.2], [0.5, 1.0, 0.3], [-0.2, 0.3, 1.0]])
    rets = _unit_vol_returns("ABC")
    out = shock_propagation(rets, {"A": -0.10, "B": -0.20}, correlation_matrix=m)
    assert out["A"] == pytest.approx(-0.10, abs=1e-12)
    assert out["B"] == pytest.approx(-0.20, abs=1e-12)
    assert out["C"] == pytest.approx(-0.06, abs=1e-12)
    # one shocked asset: the others get correlation times shock
    one = shock_propagation(rets, {"A": -0.10}, correlation_matrix=m)
    assert one["B"] == pytest.approx(-0.05, abs=1e-12)
    assert one["C"] == pytest.approx(0.02, abs=1e-12)


@pytest.mark.checks(f"{S}.shock_propagation")
def test_shock_propagation_estimates_correlation_from_returns():
    """With no matrix given, the covariance is that of the supplied returns (numpy cov).

    By hand: B equals A (correlation 1) and C is orthogonal to A (correlation 0), so a -0.10
    shock to A gives B = -0.10 and C = 0. Edge cases: a single asset returns its own shock;
    series of unequal length raise.
    """
    a = np.array([1.0, -1.0, 1.0, -1.0])
    rets = {"A": a, "B": a.copy(), "C": np.array([1.0, 1.0, -1.0, -1.0])}
    out = shock_propagation(rets, {"A": -0.10})
    assert out["A"] == pytest.approx(-0.10)
    assert out["B"] == pytest.approx(-0.10)
    assert out["C"] == pytest.approx(0.0, abs=1e-12)
    assert shock_propagation({"A": a}, {"A": -0.3}) == {"A": -0.3}
    assert shock_propagation({"A": a}, {}) == {"A": 0.0}
    longer = {"A": np.append(a, 5.0), "B": a.copy()}
    with pytest.raises(ValueError, match="same length"):
        shock_propagation(longer, {"A": -0.2})


@pytest.mark.checks(f"{S}.shock_propagation")
def test_shock_propagation_does_not_double_count_correlated_shocks():
    """Propagated shock equals the Gaussian conditional mean of the unshocked asset.

    Definition: for standardised, jointly normal returns, E[C | A=a, B=b] = S_CS S_SS^-1 (a, b)
    (any text on the multivariate normal, for example Johnson and Wichern). With the matrix
    [[1,.8,.9],[.8,1,.9],[.9,.9,1]] the regression coefficients are 0.5 and 0.5.
    """
    m = np.array([[1.0, 0.8, 0.9], [0.8, 1.0, 0.9], [0.9, 0.9, 1.0]])
    rets = _unit_vol_returns("ABC")
    out = shock_propagation(rets, {"A": -0.10, "B": -0.10}, correlation_matrix=m)
    s_ss = m[:2, :2]
    s_cs = m[2, :2]
    expected = float(s_cs @ np.linalg.solve(s_ss, np.array([-0.10, -0.10])))
    assert expected == pytest.approx(-0.10, abs=1e-12)
    assert out["C"] == pytest.approx(expected, abs=1e-9)


# ---------------------------------------------------------------------------------------------
# quantlite.scenarios.historical: catalogue
# ---------------------------------------------------------------------------------------------


@pytest.mark.checks(f"{H}.HistoricalScenario.start_date")
@pytest.mark.checks(f"{H}.HistoricalScenario.end_date")
@pytest.mark.checks(f"{H}.HistoricalScenario.calendar_days")
def test_every_catalogue_window_starts_before_it_ends():
    """Each catalogue window runs forward in time, and calendar_days is end minus start in days.

    Definition as stated in the module docstring (a window runs from the start close to the end
    close). Expected days come from the standard library date arithmetic. Dates are not checked
    against market data.
    """
    assert len(hist.HISTORICAL_SCENARIOS) == 12
    for key, sc in hist.HISTORICAL_SCENARIOS.items():
        assert key == sc.key
        s = dt.date.fromisoformat(sc.start)
        e = dt.date.fromisoformat(sc.end)
        assert s < e, key
        assert sc.start_date == pd.Timestamp(s) and sc.end_date == pd.Timestamp(e)
        assert sc.calendar_days == (e - s).days > 0, key
    covid = hist.HISTORICAL_SCENARIOS["covid_2020"]
    # 19 Feb to 29 Feb 2020 (a leap year) is 10 days, plus 23 days of March, makes 33
    assert covid.calendar_days == 33
    assert (dt.date(2020, 3, 23) - dt.date(2020, 2, 19)).days == 33


@pytest.mark.checks(f"{H}.HistoricalScenario.year")
def test_historical_scenario_year_is_key_suffix_else_start_year():
    """The year is the key's four-digit suffix, otherwise the start date's year.

    Definition as stated in the property docstring.
    """
    assert hist.HISTORICAL_SCENARIOS["covid_2020"].year == 2020
    assert hist.HISTORICAL_SCENARIOS["terra_luna_2022"].year == 2022
    assert hist.HISTORICAL_SCENARIOS["us_downgrade_2011"].year == 2011
    custom = hist.HistoricalScenario("custom", "x", "2013-05-01", "2013-06-01", "s", "a", 0.0, "")
    assert custom.year == 2013
    odd = hist.HistoricalScenario("crisis_99", "x", "2005-05-01", "2005-06-01", "s", "a", 0.0, "")
    assert odd.year == 2005


@pytest.mark.checks(f"{H}.HistoricalScenario.describe")
def test_historical_scenario_describe_text():
    """describe() gives the name, the long-form dates, the summary and the anchor move.

    Definition as stated in the docstring ('the crisis in plain English, with its dates and
    defining move'). Expected text assembled by hand from the catalogue entry for covid_2020.
    """
    sc = hist.HISTORICAL_SCENARIOS["covid_2020"]
    text = sc.describe()
    assert text.startswith("COVID crash (19 February 2020 to 23 March 2020). ")
    assert sc.summary in text
    assert text.endswith("S&P 500: -33.9% over the window.")
    assert str(sc) == text


@pytest.mark.checks(f"{H}.historical_scenarios")
def test_historical_scenarios_table_matches_catalogue():
    """The table has one row per crisis, indexed by key, oldest first, with day counts.

    Definition as stated in the docstring: columns name, start, end, calendar days, anchor,
    anchor move, summary; indexed by key. 'Oldest first' is tested as non-decreasing start.
    """
    df = hist.historical_scenarios()
    assert df.index.name == "key" and len(df) == 12
    assert list(df.index) == list(hist.HISTORICAL_SCENARIOS)
    for col in ("name", "start", "end", "calendar_days", "anchor", "anchor_move", "summary"):
        assert col in df.columns
    assert df["start"].is_monotonic_increasing
    assert (df["end"] > df["start"]).all()
    expected = [(dt.date.fromisoformat(s.end) - dt.date.fromisoformat(s.start)).days
                for s in hist.HISTORICAL_SCENARIOS.values()]
    assert list(df["calendar_days"]) == expected
    assert df.loc["covid_2020", "name"] == "COVID crash"


# ---------------------------------------------------------------------------------------------
# quantlite.scenarios.historical: replay
# ---------------------------------------------------------------------------------------------

START = pd.Timestamp("2020-02-03")
END = pd.Timestamp("2020-02-07")
WINDOW = (START, END)


def _hand_frame():
    """Two assets on business days; the window is 4 to 7 February 2020 (4 periods).

    A returns in the window: -10%, -10%, 0%, +5%. B returns: +2% each day. A +50% return is
    placed on the start date and a 0.1% return on every earlier day, so the start-date return
    must be excluded and the end-date return included.
    """
    idx = pd.bdate_range("2020-01-01", "2020-03-31")
    df = pd.DataFrame(0.0, index=idx, columns=["A", "B"])
    df.loc[idx < START, :] = 0.001
    df.loc[START, :] = 0.5
    win = (idx > START) & (idx <= END)
    df.loc[win, "A"] = [-0.10, -0.10, 0.0, 0.05]
    df.loc[win, "B"] = 0.02
    return df


@pytest.mark.checks(f"{H}.replay")
def test_replay_buy_and_hold_with_drifting_weights_by_hand():
    """The portfolio is bought at the start close and held: value = sum of w_i * growth_i.

    Definition as stated in the replay docstring: bought at the close on the start date, held
    without rebalancing, so weights drift. Hand growth: A = .9, .81, .81, .8505; B = 1.02,
    1.0404, 1.061208, 1.08243216. Value at 60/40 = .948, .90216, .9104832, .943272864.
    The start-date return (+50%) is excluded and the end-date return (+5% on A) is included.
    """
    ga = np.cumprod(1 + np.array([-0.10, -0.10, 0.0, 0.05]))
    gb = np.cumprod(1 + np.array([0.02, 0.02, 0.02, 0.02]))
    value = 0.6 * ga + 0.4 * gb
    assert value[0] == pytest.approx(0.948, abs=1e-12)
    assert value[-1] == pytest.approx(0.943272864, abs=1e-12)
    r = hist.replay(_hand_frame(), WINDOW, {"A": 0.6, "B": 0.4})
    assert r.n_periods == 4
    assert r.first_date == pd.Timestamp("2020-02-04") and r.last_date == END
    assert r.portfolio_return == pytest.approx(value[-1] - 1.0, rel=1e-12)
    # not the constant-weight (daily rebalanced) answer
    rebalanced = np.prod(1 + 0.6 * np.array([-0.10, -0.10, 0.0, 0.05]) + 0.4 * 0.02) - 1
    assert abs(r.portfolio_return - rebalanced) > 1e-3
    path = np.concatenate([[1.0], value])
    assert r.max_drawdown == pytest.approx((path / np.maximum.accumulate(path) - 1).min(), 1e-12)
    assert r.max_drawdown == pytest.approx(0.90216 - 1.0, abs=1e-12)
    period = path[1:] / path[:-1] - 1
    assert r.worst_period == pytest.approx(period.min(), abs=1e-12)
    assert r.worst_period == pytest.approx(-0.052, abs=1e-12)
    assert r.worst_date == pd.Timestamp("2020-02-04")
    assert r.asset_returns["A"] == pytest.approx(0.8505 - 1, abs=1e-12)
    assert r.asset_returns["B"] == pytest.approx(1.02**4 - 1, abs=1e-12)
    assert r.asset_drawdowns["A"] == pytest.approx(0.81 - 1, abs=1e-12)
    assert r.asset_drawdowns["B"] == 0.0
    assert r.weights == {"A": 0.6, "B": 0.4} and r.excluded == ()


@pytest.mark.checks(f"{H}.replay")
def test_replay_cash_when_weights_sum_below_one_and_leverage_above():
    """Weights summing below one leave the rest in cash earning nothing; above one is borrowed.

    Definition as stated in the ScenarioReplay docstring. By hand with weights .3/.2 the value
    is .3*.8505 + .2*1.08243216 + .5 = 0.971636432 at the end. With weights .8/.7 it is
    .8*.8505 + .7*1.08243216 - .5 = 0.938... (borrowing at no cost).
    """
    ga, gb = 0.8505, 1.02**4
    low = hist.replay(_hand_frame(), WINDOW, {"A": 0.3, "B": 0.2})
    assert low.portfolio_return == pytest.approx(0.3 * ga + 0.2 * gb + 0.5 - 1, abs=1e-12)
    assert any("Weights sum to 0.50" in n and "cash" in n for n in low.notes)
    high = hist.replay(_hand_frame(), WINDOW, {"A": 0.8, "B": 0.7})
    assert high.portfolio_return == pytest.approx(0.8 * ga + 0.7 * gb - 0.5 - 1, abs=1e-12)
    assert any("borrowed" in n for n in high.notes)


@pytest.mark.checks(f"{H}.replay")
def test_replay_default_weights_are_equal_and_validation():
    """Default weights are 1/n each; bad weights and unknown options raise.

    Definition as stated in the docstring ('Default: equal weights') and the Raises section.
    """
    r = hist.replay(_hand_frame(), WINDOW)
    expected = 0.5 * 0.8505 + 0.5 * 1.02**4 - 1
    assert r.portfolio_return == pytest.approx(expected, abs=1e-12)
    seq = hist.replay(_hand_frame(), WINDOW, [0.5, 0.5])
    assert seq.portfolio_return == pytest.approx(expected, abs=1e-12)
    with pytest.raises(ValueError):
        hist.replay(_hand_frame(), WINDOW, [1.0])
    with pytest.raises(KeyError):
        hist.replay(_hand_frame(), WINDOW, {"Z": 1.0})
    with pytest.raises(ValueError):
        hist.replay(_hand_frame(), WINDOW, {"A": 0.0, "B": 0.0})
    with pytest.raises(ValueError):
        hist.replay(_hand_frame(), WINDOW, missing="ignore")
    with pytest.raises(ValueError):
        hist.replay(_hand_frame(), (END, START))
    with pytest.raises(KeyError):
        hist.replay(_hand_frame(), "no_such_crisis")
    with pytest.raises(TypeError):
        hist.replay(np.zeros(50), WINDOW)
    # data that stops before the end of the window
    with pytest.raises(ValueError):
        hist.replay(_hand_frame().loc[:"2020-02-05"], WINDOW)


def _frame_with_late_asset():
    """A and B as in _hand_frame; C has no data until the window starts and returns +3% daily."""
    df = _hand_frame()
    df["C"] = np.nan
    win = (df.index > START)
    df.loc[win, "C"] = 0.03
    return df


@pytest.mark.checks(f"{H}.replay")
def test_replay_asset_with_no_data_before_window_rescale_cash_raise():
    """An asset with no data before the window is left out, never replayed.

    Definition as stated in the docstring. 'rescale' scales the others up to the same total
    (A .5, B .3, C .2 becomes A .625, B .375); 'cash' keeps the others' weights and holds the
    rest as cash; 'raise' refuses. C's +3% days must not enter the result.
    """
    ga, gb = 0.8505, 1.02**4
    w = {"A": 0.5, "B": 0.3, "C": 0.2}
    resc = hist.replay(_frame_with_late_asset(), WINDOW, w)
    assert resc.excluded == ("C",)
    assert resc.weights == pytest.approx({"A": 0.625, "B": 0.375})
    assert resc.portfolio_return == pytest.approx(0.625 * ga + 0.375 * gb - 1, abs=1e-12)
    assert "C" not in resc.asset_returns
    cash = hist.replay(_frame_with_late_asset(), WINDOW, w, missing="cash")
    assert cash.excluded == ("C",)
    assert cash.weights == pytest.approx({"A": 0.5, "B": 0.3})
    assert cash.portfolio_return == pytest.approx(0.5 * ga + 0.3 * gb + 0.2 - 1, abs=1e-12)
    with pytest.raises(ValueError, match="no data before"):
        hist.replay(_frame_with_late_asset(), WINDOW, w, missing="raise")
    # a late asset with zero weight is not a problem
    zero = hist.replay(_frame_with_late_asset(), WINDOW, {"A": 0.6, "B": 0.4, "C": 0.0})
    assert zero.excluded == ()
    # every holding missing: nothing to replay
    only_late = _frame_with_late_asset()
    with pytest.raises(ValueError, match="none of the holdings"):
        hist.replay(only_late, WINDOW, {"A": 0.0, "B": 0.0, "C": 1.0})


def _recovery_frame(post):
    """One asset, window 3 to 5 March 2020 (Mon start, Thu end), then the given post returns."""
    idx = pd.bdate_range("2020-02-03", "2020-03-31")
    s = pd.Series(0.001, index=idx)
    s.loc["2020-03-02"] = 0.0
    s.loc["2020-03-03"] = -0.05
    s.loc["2020-03-04"] = -0.03
    s.loc["2020-03-05"] = -0.02
    post_idx = idx[idx > "2020-03-05"]
    s.loc[post_idx] = 0.0
    for d, v in post.items():
        s.loc[d] = v
    return s


@pytest.mark.checks(f"{H}.replay")
def test_replay_recovery_is_measured_in_calendar_days():
    """Recovery days are calendar days from the window's end to the first close back at 1.

    Definition as stated in the ScenarioReplay docstring ('Calendar days from the window's end
    until the portfolio regained its starting value; None if it had not, 0 if it ended the
    window above water'). By hand: value .95*.97*.98 = .903070 at the end (Thu 5 March), then
    +5% on Fri 6 March = .9482235, +6% on Mon 9 March = 1.00511: recovered on 9 March, which is
    4 calendar days (2 trading days) after the end.
    """
    win = ("2020-03-02", "2020-03-05")
    s = _recovery_frame({"2020-03-06": 0.05, "2020-03-09": 0.06})
    r = hist.replay(s, win)
    assert r.portfolio_return == pytest.approx(0.95 * 0.97 * 0.98 - 1, abs=1e-12)
    assert r.recovery_date == pd.Timestamp("2020-03-09")
    assert r.recovery_days == 4
    # never recovers: None
    none = hist.replay(_recovery_frame({}), win)
    assert none.recovery_days is None and none.recovery_date is None
    # ended above water: 0
    up = pd.Series(0.01, index=pd.bdate_range("2020-02-03", "2020-03-31"))
    ok = hist.replay(up, win)
    assert ok.recovery_days == 0 and ok.recovery_date is None


@pytest.mark.checks(f"{H}.replay")
@pytest.mark.checks(f"{H}.ScenarioReplay.path")
def test_replay_max_drawdown_counts_the_starting_value_and_path():
    """Max drawdown is measured from a start value of 1, so a first-period loss counts.

    Definition as stated in the docstring ('worst peak-to-trough fall of a value path that
    starts at 1'). Window returns -10%, +5%: path 1, .9, .945: drawdown -10%. Window +10%,
    -20%, +5%: path 1, 1.1, .88, .924: drawdown .88/1.1 - 1 = -20%. path() starts at 1 on the
    last date at or before the start and runs on through the end of the data.
    """
    idx = pd.bdate_range("2020-02-03", "2020-03-31")
    win = ("2020-03-02", "2020-03-05")
    s = pd.Series(0.0, index=idx)
    s.loc["2020-03-03"], s.loc["2020-03-04"], s.loc["2020-03-05"] = -0.10, 0.05, 0.0
    r = hist.replay(s, win)
    assert r.max_drawdown == pytest.approx(-0.10, abs=1e-12)
    s.loc["2020-03-03"], s.loc["2020-03-04"], s.loc["2020-03-05"] = 0.10, -0.20, 0.05
    s.loc["2020-03-06"] = 0.10
    r2 = hist.replay(s, win)
    assert r2.max_drawdown == pytest.approx(0.88 / 1.1 - 1, abs=1e-12)
    path = r2.path
    assert path.index[0] == pd.Timestamp("2020-03-02") and path.iloc[0] == 1.0
    assert path.loc["2020-03-03":"2020-03-05"].to_numpy() == pytest.approx([1.1, 0.88, 0.924])
    assert path.loc["2020-03-06"] == pytest.approx(0.924 * 1.1, abs=1e-12)
    assert path.index[-1] == idx[-1]


@pytest.mark.checks(f"{H}.replay")
def test_replay_volatility_ratio_and_correlations_against_numpy():
    """Volatility ratio is the window's standard deviation over the prior year's; correlation
    is the mean pairwise correlation before and during.

    Definition as stated in the ScenarioReplay docstring (annualisation cancels in the ratio).
    The prior lookback is `freq` periods. Expected values come from numpy directly: ddof=1
    standard deviations of the portfolio's period returns and np.corrcoef.
    """
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2019-01-01", "2020-06-30")
    base = rng.normal(0, 0.01, len(idx))
    df = pd.DataFrame({
        "A": base + rng.normal(0, 0.005, len(idx)),
        "B": base + rng.normal(0, 0.01, len(idx)),
        "C": rng.normal(0, 0.01, len(idx)),
    }, index=idx)
    start, end = pd.Timestamp("2020-02-18"), pd.Timestamp("2020-03-27")
    inside = (idx > start) & (idx <= end)
    df.loc[inside] *= 3.0
    r = hist.replay(df, (start, end), {"A": 1.0}, freq=100)
    before = df.loc[idx <= start, "A"].to_numpy()[-100:]
    during = df.loc[inside, "A"].to_numpy()
    assert r.volatility_ratio == pytest.approx(np.std(during, ddof=1) / np.std(before, ddof=1))
    assert np.isnan(r.correlation_before)  # a single asset has no pairwise correlation
    three = hist.replay(df, (start, end), freq=100)
    pre = df.loc[idx <= start].iloc[-100:].to_numpy()
    c_before = np.corrcoef(pre, rowvar=False)
    c_during = np.corrcoef(df.loc[inside].to_numpy(), rowvar=False)
    assert three.correlation_before == pytest.approx(np.mean(c_before[np.triu_indices(3, 1)]))
    assert three.correlation_during == pytest.approx(np.mean(c_during[np.triu_indices(3, 1)]))


@pytest.mark.checks(f"{H}.replay")
def test_replay_prices_keep_each_assets_own_dates():
    """With prices=True each asset's returns come from its own dates, so weekends are not lost.

    Definition as stated in the docstring. Equity (business days) goes 100 to 90 between the
    Friday 6 March start and the Friday 13 March end: -10%. Bitcoin (every day) goes 200 to
    220: +10%. At 50/50 the buy-and-hold portfolio is .5*.9 + .5*1.1 = 1.0.
    """
    eq_idx = pd.bdate_range("2020-02-03", "2020-03-31")
    btc_idx = pd.date_range("2020-02-03", "2020-03-31")
    eq = pd.Series(100.0, index=eq_idx)
    btc = pd.Series(200.0, index=btc_idx)
    eq.loc["2020-03-06":"2020-03-12"] = 100.0
    eq.loc["2020-03-09":"2020-03-12"] = 95.0
    eq.loc["2020-03-13":] = 90.0
    btc.loc["2020-03-07":"2020-03-12"] = 210.0
    btc.loc["2020-03-13":] = 220.0
    r = hist.replay({"EQ": eq, "BTC": btc}, ("2020-03-06", "2020-03-13"),
                    {"EQ": 0.5, "BTC": 0.5}, prices=True)
    assert r.asset_returns["EQ"] == pytest.approx(-0.10, abs=1e-12)
    assert r.asset_returns["BTC"] == pytest.approx(0.10, abs=1e-12)
    assert r.portfolio_return == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="prices"):
        hist.replay(eq.to_frame("EQ"), ("2020-03-06", "2020-03-13"))  # prices passed as returns


@pytest.mark.checks(f"{H}.replay")
def test_replay_catalogue_key_counts_business_days_after_start():
    """A catalogue window counts returns dated after the start up to and including the end.

    Definition as stated in the module docstring. A constant 0.1% daily return over the COVID
    window (20 February to 23 March 2020) has 23 business days, counted here with the standard
    library, so the return is 1.001^23 - 1.
    """
    idx = pd.bdate_range("2019-06-03", "2020-12-31")
    s = pd.Series(0.001, index=idx)
    r = hist.replay(s, "covid_2020")
    days = [dt.date(2020, 2, 19) + dt.timedelta(d) for d in range(1, 34)]
    n = sum(1 for d in days if d.weekday() < 5)
    assert n == 23 and r.n_periods == 23
    assert r.portfolio_return == pytest.approx(1.001**23 - 1, abs=1e-12)
    same = hist.replay(s, hist.HISTORICAL_SCENARIOS["covid_2020"])
    assert same.portfolio_return == r.portfolio_return
    assert r.first_date == pd.Timestamp("2020-02-20") and r.last_date == pd.Timestamp("2020-03-23")


@pytest.mark.checks(f"{H}.ScenarioReplay.summary")
def test_scenario_replay_summary_reports_the_computed_numbers():
    """The summary states return, worst fall, worst period and date, and the worst holding.

    Definition as stated in the code of summary(). Numbers come from the hand case: return
    .943272864 - 1 = -5.7%, worst fall 9.8%, worst day -5.2% on 4 February 2020, worst holding
    A at -15.0% (0.8505 - 1 = -14.95% to one decimal is -14.9% or -15.0%, so only the sign and
    the better holding B at +8.2% are checked).
    """
    r = hist.replay(_hand_frame(), WINDOW, {"A": 0.6, "B": 0.4})
    text = r.summary()
    assert f"returned {0.943272864 - 1:+.1%}" in text
    assert f"worst fall of {1 - 0.90216:.1%}" in text
    assert "Its worst day was -5.2%, on 4 February 2020." in text
    assert "The worst holding was A" in text and "B (+8.2%)" in text
    assert "had not regained its starting value by the end of the data" in text


@pytest.mark.checks(f"{H}.ScenarioReplay.table")
def test_scenario_replay_table_lists_each_asset():
    """table() has weight, return and max_drawdown for each asset.

    Definition as stated in the docstring ('Per-asset figures: weight, return and worst fall
    in the window'). Values from the hand case.
    """
    t = hist.replay(_hand_frame(), WINDOW, {"A": 0.6, "B": 0.4}).table()
    assert list(t.columns) == ["weight", "return", "max_drawdown"]
    assert t.loc["A", "weight"] == 0.6 and t.loc["B", "weight"] == 0.4
    assert t.loc["A", "return"] == pytest.approx(-0.1495, abs=1e-12)
    assert t.loc["A", "max_drawdown"] == pytest.approx(-0.19, abs=1e-12)
    assert t.loc["B", "return"] == pytest.approx(1.02**4 - 1, abs=1e-12)


def _long_frame():
    """Two assets over 2019-2020 only: covers the COVID window and nothing else."""
    idx = pd.bdate_range("2019-01-01", "2020-12-31")
    return pd.DataFrame(0.0005, index=idx, columns=["A", "B"])


@pytest.mark.checks(f"{H}.replay_all")
@pytest.mark.checks(f"{H}.ReplaySummary.table")
def test_replay_all_replays_only_windows_the_data_covers():
    """replay_all replays every catalogue crisis inside the data and skips the others.

    Definition as stated in the docstring. Data from 2019 to 2020 cover only the COVID window
    (and the Q4 2018 window starts before the data), so one replay and eleven skips, each with
    the reason. The COVID return is 1.0005^23 - 1 for any weights.
    """
    out = hist.replay_all(_long_frame())
    assert len(out) == 1 and list(out.skipped) != []
    assert len(out.skipped) == 11 and "covid_2020" not in out.skipped
    assert all("needs the whole window" in why for why in out.skipped.values())
    assert out["covid_2020"].portfolio_return == pytest.approx(1.0005**23 - 1, abs=1e-12)
    with pytest.raises(KeyError):
        out["gfc_2008"]
    t = out.table()
    assert list(t.index) == ["covid_2020"]
    assert t.loc["covid_2020", "portfolio_return"] == pytest.approx(1.0005**23 - 1, abs=1e-12)
    assert t.loc["covid_2020", "start"] == pd.Timestamp("2020-02-19")
    with pytest.raises(ValueError):
        hist.replay_all(_long_frame(), missing="ignore")


@pytest.mark.checks(f"{H}.replay_all")
@pytest.mark.checks(f"{H}.ReplaySummary.summary")
def test_replay_all_missing_assets_skip_rescale_cash():
    """A crisis in which a holding has no data yet is skipped by default, or replayed without it.

    Definition as stated in the docstring: 'skip' leaves that crisis out, 'rescale' and 'cash'
    replay it as replay() would. B starts on 2020-03-01, after the COVID start.
    """
    df = _long_frame()
    df.loc[df.index < "2020-03-01", "B"] = np.nan
    skip = hist.replay_all(df, {"A": 0.5, "B": 0.5})
    assert len(skip) == 0
    why = skip.skipped["covid_2020"]
    assert "no data before" in why and "missing=" in why
    assert skip.summary().startswith("None of the catalogued crises falls inside your data")
    resc = hist.replay_all(df, {"A": 0.5, "B": 0.5}, missing="rescale")
    assert len(resc) == 1 and resc["covid_2020"].excluded == ("B",)
    assert resc["covid_2020"].portfolio_return == pytest.approx(1.0005**23 - 1, abs=1e-12)
    cash = hist.replay_all(df, {"A": 0.5, "B": 0.5}, missing="cash")
    assert cash["covid_2020"].portfolio_return == pytest.approx(0.5 * 1.0005**23 + 0.5 - 1)
    text = resc.summary()
    assert text.startswith("Replayed 1 of 12 historical crises.")
    assert "Replayed without some holdings, which had no data yet: COVID crash (without B)." in text
    assert "Outside your data: 11 of 12." in text
    assert repr(resc) == "ReplaySummary(replayed=1, skipped=11)"


@pytest.mark.checks(f"{H}.replay_all")
def test_replay_all_raises_on_invalid_weights():
    """Invalid weights are an error, as they are in replay().

    Definition as stated in the replay docstring Raises section and weights handling: weights
    need one entry per asset.
    """
    with pytest.raises(ValueError):
        hist.replay_all(_long_frame(), [1.0])


# ---------------------------------------------------------------------------------------------
# quantlite.simulation.evt_simulation
# ---------------------------------------------------------------------------------------------

QS_BODY = [0.1, 0.25, 0.5, 0.75, 0.9]


@pytest.fixture(scope="module")
def normal_returns():
    return np.random.default_rng(1).standard_normal(20000)


@pytest.fixture(scope="module")
def evt_sim(normal_returns):
    return evt.evt_tail_simulation(normal_returns, n_scenarios=200000, seed=3)


@pytest.fixture(scope="module")
def boot_sim(normal_returns):
    return evt.historical_bootstrap_evt(normal_returns, n_scenarios=200000, seed=3)


def _ecdf_at(sample, x):
    return np.searchsorted(np.sort(sample), x, side="right") / len(sample)


@pytest.mark.checks(f"{EV}.evt_tail_simulation")
def test_evt_tail_simulation_body_quantiles_and_tail_mass(normal_returns, evt_sim):
    """The body of the simulation reproduces the input's quantiles; each tail carries `alpha`.

    Definition as stated in the docstring: body from the empirical distribution, tails below
    the alpha and above the 1-alpha quantiles. Tolerance 0.02 in the quantile: five standard
    errors of a sample quantile at 200,000 draws (at most 0.004) plus the resampling error.
    """
    for q in QS_BODY:
        assert np.quantile(evt_sim, q) == pytest.approx(np.quantile(normal_returns, q), abs=0.02)
    lo, hi = np.percentile(normal_returns, [5, 95])
    # tolerance: four binomial standard errors at 200,000 draws, 4 * sqrt(.05*.95/2e5) = 0.002
    assert np.mean(evt_sim < lo) == pytest.approx(0.05, abs=0.002)
    assert np.mean(evt_sim > hi) == pytest.approx(0.05, abs=0.002)


@pytest.mark.checks(f"{EV}.evt_tail_simulation")
def test_evt_tail_simulation_reproduces_tail_quantiles(normal_returns, evt_sim):
    """Tail quantiles of the simulation equal those of the distribution that was fitted.

    Definition: peaks over threshold (Balkema and de Haan 1974, Pickands 1975; McNeil and Frey
    2000): exceedances over the threshold u follow a GPD, so a draw is u minus a GPD excess.
    Input N(0,1): true quantiles are norm.ppf. Tolerance 0.1 is about four times the standard
    error of the input's own 1% sample quantile (0.026).
    """
    for q in (0.01, 0.99):
        assert np.quantile(evt_sim, q) == pytest.approx(stats.norm.ppf(q), abs=0.1)
    lo = np.percentile(normal_returns, 5)
    for d in (0.1, 0.3, 0.5):
        got = np.mean((evt_sim < lo) & (evt_sim >= lo - d))
        want = np.mean((normal_returns < lo) & (normal_returns >= lo - d))
        assert got == pytest.approx(want, abs=0.004)


@pytest.mark.checks(f"{EV}.evt_tail_simulation")
def test_evt_tail_simulation_has_no_atom_at_the_splice(normal_returns, evt_sim):
    """No probability mass piles up at the thresholds where body and tail join.

    Definition: a continuous input should give a distribution function with no jump at the
    splice. Mass within 1e-9 of either threshold must be at most the one body atom.
    """
    lo, hi = np.percentile(normal_returns, [5, 95])
    for t in (lo, hi):
        assert np.mean(np.abs(evt_sim - t) < 1e-9) < 0.001


@pytest.mark.checks(f"{EV}.evt_tail_simulation")
def test_evt_tail_simulation_constant_series_raises():
    """A constant input has no tail to fit, so it raises instead of inventing one.

    Decided fix: a constant series raises ValueError, and so does a tail with fewer than five
    observations beyond its threshold, naming how many there were and how many are needed.
    """
    with pytest.raises(ValueError, match="constant"):
        evt.evt_tail_simulation(np.full(500, 0.01), n_scenarios=1000, seed=1)
    with pytest.raises(ValueError, match=r"has 2 observations .* needs at least 5"):
        evt.evt_tail_simulation(np.arange(40.0), n_scenarios=1000, alpha=0.05, seed=1)


def test_evt_tail_simulation_has_no_gap_at_the_thresholds(normal_returns, evt_sim):
    """The distribution function has no gap or jump around either tail threshold.

    Definition: the share of draws within a small band just inside and just outside each
    threshold matches the share of the input in the same bands (tolerance 0.3 percentage
    points, about four standard errors at 200,000 draws), and the 0.1% and 99.9% quantiles
    are those of the normal within 0.3.
    """
    lo, hi = np.percentile(normal_returns, [5, 95])
    for d in (0.05, 0.15):
        for a, b in ((lo - d, lo), (lo, lo + d), (hi - d, hi), (hi, hi + d)):
            got = np.mean((evt_sim >= a) & (evt_sim < b))
            want = np.mean((normal_returns >= a) & (normal_returns < b))
            assert got == pytest.approx(want, abs=0.003)
    assert np.quantile(evt_sim, 0.001) == pytest.approx(stats.norm.ppf(0.001), abs=0.3)
    assert np.quantile(evt_sim, 0.999) == pytest.approx(stats.norm.ppf(0.999), abs=0.3)


@pytest.mark.checks(f"{EV}.evt_tail_simulation")
@pytest.mark.checks(f"{EV}.historical_bootstrap_evt")
@pytest.mark.checks(f"{EV}.parametric_tail_simulation")
def test_evt_simulators_seed_shape_and_nan_handling(normal_returns):
    """Same seed gives the same draws, the output has n_scenarios entries, NaNs are dropped.

    Behaviour as stated in the docstrings ('Random seed for reproducibility', 'Array of
    n_scenarios simulated returns', 'dropping NaNs').
    """
    x = normal_returns[:2000]
    with_nan = np.append(x, [np.nan, np.nan])
    for f in (evt.evt_tail_simulation, evt.historical_bootstrap_evt):
        a, b = f(x, n_scenarios=500, seed=9), f(x, n_scenarios=500, seed=9)
        assert a.shape == (500,) and np.array_equal(a, b)
        assert np.array_equal(f(with_nan, n_scenarios=500, seed=9), a)
        assert not np.array_equal(f(x, n_scenarios=500, seed=10), a)
    p = evt.parametric_tail_simulation(0.2, 0.01, 0.03, 100, 0.0, 0.015, 500, seed=2)
    q = evt.parametric_tail_simulation(0.2, 0.01, 0.03, 100, 0.0, 0.015, 500, seed=2)
    assert p.shape == (500,) and np.array_equal(p, q) and np.isfinite(p).all()


@pytest.mark.checks(f"{EV}.historical_bootstrap_evt")
def test_historical_bootstrap_evt_matches_body_and_tail_quantiles(normal_returns, boot_sim):
    """The hybrid bootstrap reproduces body and tail quantiles and the splice's distribution.

    Definition as stated in the docstring: empirical body, GPD tails; peaks over threshold as
    in McNeil and Frey (2000). Body tolerance 0.02 as for evt_tail_simulation. Tail quantiles
    of N(0,1) via norm.ppf with tolerance 0.1 (0.15 at 0.1%/99.9%, where the input's own sample
    quantile has a standard error of 0.07). The simulated distribution function just below the
    threshold matches the input's within 0.004 (four standard errors).
    """
    for q in QS_BODY:
        assert np.quantile(boot_sim, q) == pytest.approx(np.quantile(normal_returns, q), abs=0.02)
    for q in (0.01, 0.99):
        assert np.quantile(boot_sim, q) == pytest.approx(stats.norm.ppf(q), abs=0.1)
    for q in (0.001, 0.999):
        assert np.quantile(boot_sim, q) == pytest.approx(stats.norm.ppf(q), abs=0.15)
    lo, hi = np.percentile(normal_returns, [5, 95])
    for d in (0.1, 0.3, 0.5):
        got = np.mean((boot_sim < lo) & (boot_sim >= lo - d))
        want = np.mean((normal_returns < lo) & (normal_returns >= lo - d))
        assert got == pytest.approx(want, abs=0.004)
        got_r = np.mean((boot_sim > hi) & (boot_sim <= hi + d))
        want_r = np.mean((normal_returns > hi) & (normal_returns <= hi + d))
        assert got_r == pytest.approx(want_r, abs=0.004)
    assert np.mean(np.abs(boot_sim - lo) < 1e-9) < 0.001


XI, SIGMA, THRESH, BODY_SD = 0.2, 0.01, 0.03, 0.015


@pytest.fixture(scope="module")
def param_sim():
    return evt.parametric_tail_simulation(XI, SIGMA, THRESH, 1000, 0.0, BODY_SD,
                                          n_scenarios=400000, seed=5)


@pytest.mark.checks(f"{EV}.parametric_tail_simulation")
def test_parametric_tail_simulation_matches_gpd_closed_form(param_sim):
    """Beyond the threshold the draws follow the GPD: P(X < -u - x) = p_t * (1 - G(x)).

    Definition as stated in the docstring (tails from a GPD). GPD survival function
    (1 + xi x / sigma)^(-1/xi) (Pickands 1975). The tail mass p_t is the body normal's
    P(N > u) = 0.02275. Compared on the probability scale with tolerance of four binomial
    standard errors at 400,000 draws.
    """
    p_t = stats.norm.sf(THRESH, 0.0, BODY_SD)
    n = len(param_sim)
    for x in (0.005, 0.02, 0.04, 0.08):
        p = p_t * (1 + XI * x / SIGMA) ** (-1 / XI)
        se = np.sqrt(p * (1 - p) / n)
        assert np.mean(param_sim < -THRESH - x) == pytest.approx(p, abs=4 * se)
        assert np.mean(param_sim > THRESH + x) == pytest.approx(p, abs=4 * se)


@pytest.mark.checks(f"{EV}.parametric_tail_simulation")
def test_parametric_tail_simulation_var_and_cvar_match_closed_forms(param_sim):
    """Parametric VaR and CVaR from the draws equal the GPD closed forms.

    Definition: loss L = u + Y, Y ~ GPD(xi, sigma), tail probability p_t. VaR_p = u + (sigma/xi)
    ((p_t/p)^xi - 1); ES_p = VaR_p/(1-xi) + (sigma - xi u)/(1-xi) (McNeil, Frey and Embrechts
    2005, chapter 7). At p = 0.005 there are about 2,000 tail draws: VaR tolerance 0.0005 (four
    standard errors of the quantile via the tail density) and ES tolerance 0.0015 (four
    standard errors, using a conditional standard deviation of about 0.016).
    """
    p_t = stats.norm.sf(THRESH, 0.0, BODY_SD)
    p = 0.005
    var_cf = THRESH + (SIGMA / XI) * ((p_t / p) ** XI - 1)
    es_cf = var_cf / (1 - XI) + (SIGMA - XI * THRESH) / (1 - XI)
    loss = -param_sim
    var_sim = np.quantile(loss, 1 - p)
    es_sim = loss[loss >= var_sim].mean()
    assert var_sim == pytest.approx(var_cf, abs=0.0005)
    assert es_sim == pytest.approx(es_cf, abs=0.0015)


@pytest.mark.checks(f"{EV}.parametric_tail_simulation")
def test_parametric_tail_simulation_has_no_jump_at_the_threshold(param_sim):
    """The splice of body and tail must not create a jump in the distribution function.

    Definition: for a continuous body and a continuous GPD tail, P(X = +/-u) = 0.
    """
    assert np.mean(param_sim == THRESH) < 0.001
    assert np.mean(param_sim == -THRESH) < 0.001


@pytest.mark.checks(f"{EV}.parametric_tail_simulation")
def test_parametric_tail_simulation_has_no_hidden_floor_and_n_body_is_deprecated():
    """The tail probability is the body normal's own, with no floor; n_body does nothing.

    Decided fix: each tail has the body normal's probability beyond its threshold (left from
    the left, right from the right), and n_body has no effect and raises a FutureWarning.
    """
    with pytest.warns(FutureWarning, match="n_body"):
        a = evt.parametric_tail_simulation(XI, SIGMA, THRESH, 10, 0.0, BODY_SD, 1000, seed=5)
    with pytest.warns(FutureWarning, match="n_body"):
        b = evt.parametric_tail_simulation(XI, SIGMA, THRESH, 100000, 0.0, BODY_SD, 1000, seed=5)
    assert np.array_equal(a, b)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        evt.parametric_tail_simulation(XI, SIGMA, THRESH, None, 0.0, BODY_SD, 100, seed=5)
    far = evt.parametric_tail_simulation(XI, SIGMA, 0.06, None, 0.0, BODY_SD, 400000, seed=5)
    assert np.mean(far < -0.06) == pytest.approx(stats.norm.sf(4.0), abs=0.0002)
    assert np.mean(far > 0.06) == pytest.approx(stats.norm.sf(4.0), abs=0.0002)


def test_parametric_tail_simulation_handles_a_body_mean_off_zero():
    """With a body mean of 0.01, the left tail is P(N < -u) and the right P(N > u).

    Definition: the probability of each tail is the normal's own beyond that threshold.
    Standard error at 400,000 draws is below 0.0003, so the tolerance is 0.001.
    """
    sim = evt.parametric_tail_simulation(XI, SIGMA, THRESH, None, 0.01, BODY_SD, 400000, seed=4)
    assert np.mean(sim < -THRESH) == pytest.approx(stats.norm.cdf(-THRESH, 0.01, BODY_SD), abs=0.001)
    assert np.mean(sim > THRESH) == pytest.approx(stats.norm.sf(THRESH, 0.01, BODY_SD), abs=0.001)


def test_parametric_tail_simulation_rejects_non_positive_inputs():
    """A threshold, scale or body standard deviation that is not positive raises."""
    for kw in ({"threshold": 0.0}, {"scale": -1.0}, {"body_std": 0.0}):
        args = {"shape": XI, "scale": SIGMA, "threshold": THRESH, "n_body": None,
                "body_mean": 0.0, "body_std": BODY_SD, **kw}
        with pytest.raises(ValueError, match="positive"):
            evt.parametric_tail_simulation(**args)


@pytest.mark.checks(f"{EV}.scenario_fan")
def test_scenario_fan_percentiles_and_structure():
    """Fan percentile bands equal numpy percentiles of the stored cumulative returns.

    Definition as stated in the docstring: keys horizons, percentiles [5, 25, 50, 75, 95],
    fans (per horizon, per percentile) and scenarios (full arrays). Percentiles by numpy;
    scenarios hold n_scenarios compounded returns, so each is at least -1.
    """
    x = np.random.default_rng(2).normal(0.0005, 0.01, 3000)
    fan = evt.scenario_fan(x, np.array([1, 4, 16]), n_scenarios=3000, seed=3)
    assert fan["horizons"] == [1, 4, 16] and fan["percentiles"] == [5, 25, 50, 75, 95]
    for h in (1, 4, 16):
        sc = fan["scenarios"][h]
        assert sc.shape == (3000,) and (sc > -1).all()
        for p in (5, 25, 50, 75, 95):
            assert fan["fans"][h][str(p)] == pytest.approx(np.percentile(sc, p), abs=1e-14)
        bands = [fan["fans"][h][str(p)] for p in (5, 25, 50, 75, 95)]
        assert bands == sorted(bands)


@pytest.mark.checks(f"{EV}.scenario_fan")
def test_scenario_fan_horizon_scaling():
    """Log growth over h periods has h times the one-period variance, and a one-period median
    close to the input's.

    Definition: the simulation draws returns independently, so log(1 + R_h) is a sum of h
    independent log(1 + r). Variance ratios for h = 4 and 16 within 10% of h: with fat tails
    (excess kurtosis about 10) the standard error of a variance at 20,000 scenarios is about
    3%, so 10% is more than three standard errors. Median tolerance 0.0006 (about three
    standard errors of two sample medians).
    """
    x = np.random.default_rng(2).normal(0.0005, 0.01, 3000)
    fan = evt.scenario_fan(x, [1, 4, 16], n_scenarios=20000, seed=3)
    v1 = np.var(np.log1p(fan["scenarios"][1]))
    assert np.var(np.log1p(fan["scenarios"][4])) / v1 == pytest.approx(4.0, rel=0.10)
    assert np.var(np.log1p(fan["scenarios"][16])) / v1 == pytest.approx(16.0, rel=0.10)
    assert fan["fans"][1]["50"] == pytest.approx(np.median(x), abs=0.0006)
    wid = [fan["fans"][h]["95"] - fan["fans"][h]["5"] for h in (1, 4, 16)]
    assert wid[0] < wid[1] < wid[2]


@pytest.mark.checks(f"{EV}.ScenarioFan.summary")
def test_scenario_fan_summary_text():
    """The summary quotes the median and 5th to 95th percentile band for each horizon.

    Definition as stated in the code of summary(); expected sentence built by hand from the
    fan values.
    """
    x = np.random.default_rng(2).normal(0.0005, 0.01, 1000)
    fan = evt.scenario_fan(x, [1, 5], n_scenarios=500, seed=3)
    parts = [
        f"over {h} periods, a median of {fan['fans'][h]['50']:+.1%}, with 90% of scenarios "
        f"between {fan['fans'][h]['5']:+.1%} and {fan['fans'][h]['95']:+.1%}"
        for h in (1, 5)
    ]
    head = "Cumulative returns from the fat-tailed simulation: "
    assert fan.summary() == head + "; ".join(parts) + "."


# ---------------------------------------------------------------------------------------------
# quantlite.simulation.copula_mc
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def two_marginals():
    rng = np.random.default_rng(1)
    return [rng.standard_t(4, 5000) * 0.01, rng.normal(0, 0.02, 4000)]


def _corr2(rho):
    return np.array([[1.0, rho], [rho, 1.0]])


@pytest.mark.checks(f"{CO}.gaussian_copula_mc")
def test_gaussian_copula_marginals_match_inputs(two_marginals):
    """Simulated columns have the input marginal distributions (empirical distribution functions).

    Definition as stated in the docstring: uniforms from the copula are mapped back through each
    asset's empirical quantile function. Supremum distance between the simulated and the input
    distribution functions below 0.008: at 40,000 draws the standard error is 0.0025 and the
    expected supremum about 0.002 to 0.003.
    """
    sim = cmc.gaussian_copula_mc(two_marginals, _corr2(0.5), n_scenarios=40000, seed=2)
    assert sim.shape == (40000, 2)
    for j, data in enumerate(two_marginals):
        xs = np.sort(data)
        dist = np.max(np.abs(_ecdf_at(sim[:, j], xs) - np.arange(1, len(xs) + 1) / len(xs)))
        assert dist < 0.008
        assert set(np.unique(sim[:, j])) <= set(xs)


@pytest.mark.checks(f"{CO}.gaussian_copula_mc")
def test_gaussian_copula_spearman_matches_closed_form(two_marginals):
    """Spearman's rho of a Gaussian copula is 6/pi * asin(rho/2).

    Definition: Kruskal (1958); McNeil, Frey and Embrechts (2005) eq. 5.? for the Gaussian
    copula. Tolerance 0.02: four standard errors of a rank correlation at 40,000 draws
    (about 0.005), because the input marginals are discrete (ties) rather than continuous.
    """
    for rho in (0.3, -0.5, 0.8):
        sim = cmc.gaussian_copula_mc(two_marginals, _corr2(rho), n_scenarios=40000, seed=2)
        got = stats.spearmanr(sim[:, 0], sim[:, 1])[0]
        assert got == pytest.approx(6 / np.pi * np.arcsin(rho / 2), abs=0.02)


@pytest.mark.checks(f"{CO}.gaussian_copula_mc")
def test_gaussian_copula_three_assets_ndarray_and_edges(two_marginals):
    """A 3x3 matrix is recovered in rank terms; a singular matrix is repaired; NaNs are dropped.

    Definition as for the two-asset test, applied to every pair; marginals may be given as a
    2-D array; a perfectly correlated (singular) matrix is repaired by eigenvalue clipping
    ('Ensure a correlation matrix is positive semi-definite'), giving rank correlation near 1.
    """
    c = np.array([[1, 0.6, -0.3], [0.6, 1, 0.2], [-0.3, 0.2, 1]])
    rng = np.random.default_rng(4)
    arr = rng.normal(size=(3, 3000))
    sim = cmc.gaussian_copula_mc(arr, c, n_scenarios=30000, seed=2)
    sp = stats.spearmanr(sim).statistic
    for i in range(3):
        for j in range(i + 1, 3):
            assert sp[i, j] == pytest.approx(6 / np.pi * np.arcsin(c[i, j] / 2), abs=0.02)
    singular = cmc.gaussian_copula_mc(two_marginals, _corr2(1.0), n_scenarios=5000, seed=2)
    assert stats.spearmanr(singular[:, 0], singular[:, 1])[0] > 0.99
    with_nan = [np.append(two_marginals[0], np.nan), two_marginals[1]]
    assert np.isfinite(cmc.gaussian_copula_mc(with_nan, _corr2(0.2), 1000, seed=1)).all()
    assert np.array_equal(cmc.gaussian_copula_mc(two_marginals, _corr2(0.2), 100, seed=1),
                          cmc.gaussian_copula_mc(two_marginals, _corr2(0.2), 100, seed=1))


@pytest.mark.checks(f"{CO}.t_copula_mc")
def test_t_copula_kendall_tau_and_marginals(two_marginals):
    """Kendall's tau of an elliptical copula (t included) is 2/pi * asin(rho).

    Definition: Lindskog, McNeil and Schmock (2003). Tolerance 0.015: four standard errors of
    tau at 30,000 draws (about 0.0035). Marginals still match the inputs within the same
    supremum distance as for the Gaussian copula.
    """
    for rho in (0.6, -0.4):
        sim = cmc.t_copula_mc(two_marginals, _corr2(rho), df=4, n_scenarios=30000, seed=2)
        tau = stats.kendalltau(sim[:, 0], sim[:, 1])[0]
        assert tau == pytest.approx(2 / np.pi * np.arcsin(rho), abs=0.015)
    xs = np.sort(two_marginals[1])
    dist = np.max(np.abs(_ecdf_at(sim[:, 1], xs) - np.arange(1, len(xs) + 1) / len(xs)))
    assert dist < 0.01


@pytest.mark.checks(f"{CO}.t_copula_mc")
def test_t_copula_joint_lower_tail_matches_bivariate_t():
    """The t copula's joint lower-tail probability C(q, q) equals the bivariate t distribution
    function at the marginal t quantiles.

    Definition: C(u, v) = t_{nu,R}(t_nu^-1(u), t_nu^-1(v)) (McNeil, Frey and Embrechts 2005,
    section 5.3). Uniform marginals on a grid make the thresholds exact. At q = 0.05, rho = 0.5,
    nu = 4 the probability is about 0.02; tolerance four binomial standard errors at 200,000
    draws plus 0.0005 for the numerical integration in scipy's multivariate t.
    """
    grid = (np.arange(1000) + 0.5) / 1000
    corr = _corr2(0.5)
    sim = cmc.t_copula_mc([grid, grid], corr, df=4, n_scenarios=200000, seed=2)
    q = 0.05
    got = np.mean((sim[:, 0] < q) & (sim[:, 1] < q))
    a = stats.t.ppf(q, 4)
    want = stats.multivariate_t(loc=[0, 0], shape=corr, df=4).cdf([a, a], maxpts=2_000_000)
    se = np.sqrt(want * (1 - want) / 200000)
    assert got == pytest.approx(want, abs=4 * se + 0.0005)
    gauss = cmc.gaussian_copula_mc([grid, grid], corr, n_scenarios=200000, seed=2)
    g_got = np.mean((gauss[:, 0] < q) & (gauss[:, 1] < q))
    g_want = stats.multivariate_normal(mean=[0, 0], cov=corr).cdf([stats.norm.ppf(q)] * 2)
    assert g_got == pytest.approx(g_want, abs=4 * np.sqrt(g_want * (1 - g_want) / 200000) + 0.0005)
    assert want > g_want  # t copula has the heavier joint tail


@pytest.mark.checks(f"{CO}.stress_correlation_mc")
def test_stress_correlation_produces_the_stressed_correlation(two_marginals):
    """Off-diagonal correlations are multiplied by the factor, capped at 1, then simulated.

    Definition as stated in the docstring. 0.4 * 1.5 = 0.6 gives Spearman 6/pi asin(0.3);
    -0.4 * 1.5 = -0.6 (scaling, not moving towards 1); 0.8 * 1.5 is capped at 1 and the
    resulting singular matrix gives rank correlation near 1; factor 1 changes nothing.
    Tolerance 0.02 as for the Gaussian copula.
    """
    def sp(rho, factor):
        s = cmc.stress_correlation_mc(two_marginals, _corr2(rho), factor, 40000, seed=2)
        return stats.spearmanr(s[:, 0], s[:, 1])[0]

    assert sp(0.4, 1.5) == pytest.approx(6 / np.pi * np.arcsin(0.6 / 2), abs=0.02)
    assert sp(-0.4, 1.5) == pytest.approx(6 / np.pi * np.arcsin(-0.6 / 2), abs=0.02)
    assert sp(0.4, 1.0) == pytest.approx(6 / np.pi * np.arcsin(0.4 / 2), abs=0.02)
    assert sp(0.8, 1.5) > 0.99
    c3 = np.full((3, 3), 0.5)
    np.fill_diagonal(c3, 1.0)
    m = [two_marginals[0], two_marginals[1], two_marginals[0]]
    s3 = stats.spearmanr(cmc.stress_correlation_mc(m, c3, 1.5, 30000, seed=2)).statistic
    assert s3[0, 1] == pytest.approx(6 / np.pi * np.arcsin(0.75 / 2), abs=0.02)
    assert s3[1, 2] == pytest.approx(6 / np.pi * np.arcsin(0.75 / 2), abs=0.02)


@pytest.mark.checks(f"{CO}.joint_tail_probability")
def test_joint_tail_probability_by_hand():
    """Joint probability is the share of rows in which every asset is below its threshold.

    Definition as stated in the docstring (strictly below). Rows: asset 0 breaches -0.05 in
    rows 0, 1, 3 (3/5); asset 1 breaches -0.03 in rows 0, 2, 3 (3/5); both in rows 0 and 3
    (2/5); given one breaches, both do with probability 2/3; independence gives .6*.6 = .36.
    """
    sim = np.array([[-0.06, -0.04], [-0.06, -0.01], [-0.01, -0.04], [-0.07, -0.05], [0.0, 0.0]])
    res = cmc.joint_tail_probability(sim, [-0.05, -0.03])
    assert res["joint_probability"] == pytest.approx(0.4)
    assert res["marginal_probabilities"] == pytest.approx([0.6, 0.6])
    assert res["conditional_probabilities"] == pytest.approx([2 / 3, 2 / 3])
    assert res["n_joint_breaches"] == 2 and res["n_scenarios"] == 5
    assert res["independent_probability"] == pytest.approx(0.36)
    # a value exactly at the threshold is not below it
    edge = cmc.joint_tail_probability(np.array([[-0.05, -0.03]]), [-0.05, -0.03])
    assert edge["joint_probability"] == 0.0 and edge["conditional_probabilities"] == [0.0, 0.0]
    with pytest.raises(ValueError):
        cmc.joint_tail_probability(sim, [-0.05])
    with pytest.raises(ValueError):
        cmc.joint_tail_probability(sim[:, 0], [-0.05])


@pytest.mark.checks(f"{CO}.JointTailResult.summary")
def test_joint_tail_summary_text():
    """The summary gives the joint share, the independent share and the ratio.

    Definition as stated in the code of summary(); numbers by hand from the 5-row example:
    40.00% (2 of 5), independent 0.360%, ratio .4/.36 = 1.1, conditional 67%. With no joint
    breach it says so.
    """
    sim = np.array([[-0.06, -0.04], [-0.06, -0.01], [-0.01, -0.04], [-0.07, -0.05], [0.0, 0.0]])
    text = cmc.joint_tail_probability(sim, [-0.05, -0.03]).summary()
    assert text == (
        "All 2 assets breach their thresholds together in 40.00% of scenarios (2 of 5). "
        "Independent assets would do so in 36.000%: a joint breach is 1.1 times as likely. "
        "Given that any one breaches, the chance all do is 67%."
    )
    none = cmc.joint_tail_probability(sim, [-0.5, -0.5]).summary()
    assert "None did, so the probability is below what this many scenarios can measure." in none


# ---------------------------------------------------------------------------------------------
# quantlite.simulation.regime_mc
# ---------------------------------------------------------------------------------------------

P3 = np.array([[0.80, 0.15, 0.05], [0.10, 0.80, 0.10], [0.20, 0.30, 0.50]])
PARAMS3 = [{"mu": 0.001, "sigma": 0.01}, {"mu": -0.002, "sigma": 0.03},
           {"mu": -0.01, "sigma": 0.05}]


def _stationary_by_solve(p):
    """Solve pi P = pi with sum(pi) = 1 as a linear system (independent of the library)."""
    n = len(p)
    a = np.vstack([p.T - np.eye(n), np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    return np.linalg.lstsq(a, b, rcond=None)[0]


@pytest.fixture(scope="module")
def regime_sim():
    return rmc.regime_switching_simulation(PARAMS3, P3, n_steps=100, n_scenarios=2000,
                                           seed=3, start_regime="stationary")


@pytest.mark.checks(f"{RG}.regime_switching_simulation")
def test_regime_simulation_time_in_regime_matches_stationary_distribution(regime_sim):
    """Started from the stationary distribution, the time in each regime is that distribution.

    Definition: pi solves pi P = pi (the stationary distribution of a Markov chain), solved
    here as a linear system. Pooled share over 200,000 steps: tolerance 0.015, about five
    standard errors given autocorrelation (effective sample about 20,000). At step 0 the share
    must already be pi (tolerance 0.045, four standard errors at 2,000 paths).
    """
    pi = _stationary_by_solve(P3)
    assert regime_sim["stationary_distribution"] == pytest.approx(pi, abs=1e-9)
    reg = regime_sim["regimes"]
    assert reg.shape == (2000, 100)
    for k in range(3):
        assert np.mean(reg == k) == pytest.approx(pi[k], abs=0.015)
        assert np.mean(reg[:, 0] == k) == pytest.approx(pi[k], abs=0.045)
        assert np.mean(reg[:, 99] == k) == pytest.approx(pi[k], abs=0.045)


@pytest.mark.checks(f"{RG}.regime_switching_simulation")
def test_regime_simulation_per_regime_mean_and_volatility(regime_sim):
    """Within each regime the returns are normal with that regime's mu and sigma.

    Definition as stated in the docstring (each regime has its own mean and volatility).
    Tolerances: five standard errors, 5*sigma/sqrt(n_k) for the mean and 5*sigma/sqrt(2 n_k)
    for the standard deviation, with n_k the number of steps spent in the regime.
    """
    r, reg = regime_sim["returns"], regime_sim["regimes"]
    for k, par in enumerate(PARAMS3):
        x = r[reg == k]
        n = len(x)
        assert x.mean() == pytest.approx(par["mu"], abs=5 * par["sigma"] / np.sqrt(n))
        assert x.std() == pytest.approx(par["sigma"], abs=5 * par["sigma"] / np.sqrt(2 * n))


@pytest.mark.checks(f"{RG}.regime_switching_simulation")
def test_regime_simulation_transition_frequencies_and_cumulative(regime_sim):
    """One-step transition frequencies equal the matrix; cumulative returns compound the returns.

    Definition as stated in the docstring (entry [i][j] is the probability of moving from i to
    j) and cumulative = prod(1 + r) - 1. Tolerance five binomial standard errors per entry.
    """
    reg = regime_sim["regimes"]
    a, b = reg[:, :-1].ravel(), reg[:, 1:].ravel()
    for i in range(3):
        n_i = np.sum(a == i)
        for j in range(3):
            p = P3[i, j]
            assert np.mean(b[a == i] == j) == pytest.approx(p, abs=5 * np.sqrt(p * (1 - p) / n_i))
    want = np.cumprod(1 + regime_sim["returns"], axis=1) - 1
    assert np.allclose(regime_sim["cumulative_returns"], want, atol=1e-14)
    assert regime_sim["regime_params"] == PARAMS3


@pytest.mark.checks(f"{RG}.regime_switching_simulation")
def test_regime_simulation_start_regime_and_validation():
    """start_regime fixes every path's first regime, or draws it from the stationary law.

    Definition as stated in the docstring. The default is regime 0. A start index out of range,
    an unknown string, or a transition matrix whose rows do not sum to one raises ValueError.
    """
    d = rmc.regime_switching_simulation(PARAMS3, P3, n_steps=5, n_scenarios=50, seed=1)
    assert (d["regimes"][:, 0] == 0).all() and d["start_regime"] == 0
    two = rmc.regime_switching_simulation(PARAMS3, P3, n_steps=5, n_scenarios=50, seed=1,
                                          start_regime=2)
    assert (two["regimes"][:, 0] == 2).all()
    with pytest.raises(ValueError):
        rmc.regime_switching_simulation(PARAMS3, P3, 5, 10, start_regime=3)
    with pytest.raises(ValueError):
        rmc.regime_switching_simulation(PARAMS3, P3, 5, 10, start_regime="long run")
    with pytest.raises(ValueError):
        rmc.regime_switching_simulation(PARAMS3, P3 * 0.9, 5, 10)
    same = rmc.regime_switching_simulation(PARAMS3, P3, n_steps=5, n_scenarios=50, seed=1)
    assert np.array_equal(same["returns"], d["returns"])


@pytest.mark.checks(f"{RG}.RegimeSimulation.summary")
def test_regime_simulation_summary_text(regime_sim):
    """The summary reports the path count, the start rule and the time spent in regime 0.

    Definition as stated in the code of summary(). Regime 0's share of steps is computed with
    numpy from the regimes array; for a fixed start it quotes the long-run share (60% here).
    """
    text = regime_sim.summary()
    share0 = np.mean(regime_sim["regimes"] == 0)
    assert text.startswith("2,000 paths of 100 steps across 3 regimes, each starting in a regime")
    assert f"Regime 0 takes {share0:.0%} of all steps." in text
    fixed = rmc.regime_switching_simulation(PARAMS3, P3, n_steps=5, n_scenarios=50, seed=1)
    pi = _stationary_by_solve(P3)
    want = f"all starting in regime 0 (it holds {pi[0]:.0%} of the time in the long run)"
    assert want in fixed.summary()


@pytest.mark.checks(f"{RG}.stress_test_scenario")
def test_stress_test_scenario_validation_and_max_drawdown():
    """Max drawdown of the stressed path is the worst fall from a peak that includes the start.

    Definition as stated in the docstring ('worst peak-to-trough within the scenario'); expected
    value from numpy on the returned path, with the starting value 1 as the first peak.
    An unknown shock type raises ValueError; the echoed inputs are returned.
    """
    x = np.random.default_rng(1).normal(0.0004, 0.01, 2000)
    res = rmc.stress_test_scenario(x, "vol_spike", 3.0, horizon=60)
    path = np.concatenate([[1.0], np.cumprod(1 + res["stressed_returns"])])
    want = (path / np.maximum.accumulate(path) - 1).min()
    assert res["max_drawdown"] == pytest.approx(want, abs=1e-12)
    assert res["cumulative_impact"] == pytest.approx(path[-1] - 1, abs=1e-12)
    assert (res["shock_type"], res["magnitude"], res["horizon"]) == ("vol_spike", 3.0, 60)
    assert len(res["stressed_returns"]) == 60
    with pytest.raises(ValueError):
        rmc.stress_test_scenario(x, "meltdown", 0.2)


@pytest.mark.checks(f"{RG}.stress_test_scenario")
def test_stress_test_scenario_market_crash_is_front_loaded_and_sums_to_magnitude():
    """A crash is spread over the horizon with weights falling as exp(-2 i/(h-1)).

    Decided fix: the split is in log space. On a constant series (zero noise) the period
    returns are exp(w_i ln(1 - m)) - 1 with w_i proportional to exp(-2 i/(h-1)); they compound
    to exactly -m, and the largest fall is on day one.
    """
    res = rmc.stress_test_scenario(np.full(100, 0.001), "market_crash", 0.2, horizon=21)
    w = np.exp(-2 * np.arange(21) / 20)
    w /= w.sum()
    assert res["stressed_returns"] == pytest.approx(np.exp(w * np.log(0.8)) - 1, abs=1e-12)
    assert np.prod(1 + res["stressed_returns"]) - 1 == pytest.approx(-0.2, abs=1e-12)
    assert np.argmin(res["stressed_returns"]) == 0


def test_stress_test_scenario_market_crash_rejects_a_total_loss_or_more():
    """A crash magnitude of 1 or more cannot be a loss fraction, so it raises."""
    with pytest.raises(ValueError, match="below 1"):
        rmc.stress_test_scenario(np.full(100, 0.001), "market_crash", 1.0)


@pytest.mark.checks(f"{RG}.stress_test_scenario")
def test_stress_test_scenario_market_crash_cumulative_equals_magnitude():
    """The crash path's cumulative return is the magnitude asked for.

    Definition as stated in the docstring of `magnitude`: for a crash, the total loss fraction.
    """
    for m in (0.1, 0.2, 0.4):
        res = rmc.stress_test_scenario(np.full(100, 0.001), "market_crash", m, horizon=21)
        assert res["cumulative_impact"] == pytest.approx(-m, abs=1e-9)


@pytest.mark.checks(f"{RG}.stress_test_scenario")
def test_stress_test_scenario_vol_spike_and_correlation_breakdown_scale_volatility():
    """vol_spike multiplies the historical volatility by magnitude; correlation_breakdown by
    1 + magnitude/2, with a negative mean.

    Definition as stated in the docstring ('volatility multiplied by magnitude') and the code
    for correlation_breakdown (more negative returns with higher variance). A horizon of
    200,000 makes the standard error of a standard deviation 0.16%, so the tolerance is 1%.
    """
    x = np.random.default_rng(1).normal(0.0004, 0.01, 2000)
    sd = float(np.std(x))
    vs = rmc.stress_test_scenario(x, "vol_spike", 3.0, horizon=200000)["stressed_returns"]
    assert np.std(vs) == pytest.approx(3.0 * sd, rel=0.01)
    cb = rmc.stress_test_scenario(x, "correlation_breakdown", 2.0, horizon=200000)
    cb = cb["stressed_returns"]
    assert np.std(cb) == pytest.approx(sd * (1 + 2.0 * 0.5), rel=0.01)
    se = np.std(cb) / np.sqrt(200000)
    assert np.mean(cb) == pytest.approx(-abs(np.mean(x)) * 2.0, abs=5 * se)


@pytest.mark.checks(f"{RG}.stress_test_scenario")
def test_stress_test_scenario_vol_spike_mean_is_as_documented():
    """A volatility spike multiplies the volatility and halves the mean, as its docstring says.

    The halving is a modelling choice of the library, not a published rule; this test
    holds the function to what it documents. Tolerance five standard errors of the mean
    of 200,000 draws with sd 0.03 (0.0003).
    """
    x = np.random.default_rng(1).normal(0.002, 0.01, 2000)
    vs = rmc.stress_test_scenario(x, "vol_spike", 3.0, horizon=200000)["stressed_returns"]
    assert np.mean(vs) == pytest.approx(0.5 * np.mean(x), abs=5 * 0.03 / np.sqrt(200000))


@pytest.mark.checks(f"{RG}.stress_test_scenario")
def test_stress_test_scenario_liquidity_freeze_zeros_and_drops():
    """Liquidity freeze gives zero returns with max(1, int(15% of horizon)) negative drops.

    Definition as stated in the docstring ('mostly zero returns with occasional large drops').
    Each drop is -m/n times a uniform on [0.5, 1.5]; a horizon of 5 still gets one drop.
    """
    res = rmc.stress_test_scenario(np.full(50, 0.001), "liquidity_freeze", 0.3, horizon=100)
    sr = res["stressed_returns"]
    drops = sr[sr != 0]
    assert len(drops) == 15 and (drops < 0).all()
    assert (drops >= -0.3 / 15 * 1.5).all() and (drops <= -0.3 / 15 * 0.5).all()
    assert (sr == 0).sum() == 85
    short = rmc.stress_test_scenario(np.full(50, 0.001), "liquidity_freeze", 0.3, horizon=5)
    assert (short["stressed_returns"] != 0).sum() == 1


@pytest.mark.checks(f"{RG}.StressScenarioResult.summary")
def test_stress_scenario_summary_text():
    """The summary quotes the shock, its size, the horizon, the return and the worst fall.

    Definition as stated in the code of summary(); expected text built from the result's own
    cumulative return and drawdown, which the previous tests check independently.
    """
    res = rmc.stress_test_scenario(np.full(100, 0.001), "market_crash", 0.2, horizon=21)
    text = res.summary()
    assert "A stylised 'market crash' of magnitude 0.2 over 21 periods" in text
    assert f"the path returns {res['cumulative_impact']:+.1%}" in text
    assert f"worst fall of {-res['max_drawdown']:.1%}" in text


def _two_point_returns():
    return np.tile(np.array([0.01, -0.03]), 50)


@pytest.mark.checks(f"{RG}.reverse_stress_test")
def test_reverse_stress_test_probability_against_binomial():
    """The reported probability is P(21-period cumulative return <= target).

    Definition as stated in the docstring ('share of simulated paths ending with a loss at
    least as large as the target'). Returns are +1% or -3% with equal chance, so with k down
    days of 21, R = 0.97^k * 1.01^(21-k) - 1 <= -0.2 exactly when k >= 11, and P = P(Bin(21,
    .5) >= 11) = 0.5. Tolerance four binomial standard errors at 20,000 paths (0.014).
    """
    res = rmc.reverse_stress_test(_two_point_returns(), -0.2, n_scenarios=20000, seed=4)
    k = np.arange(22)
    r = 0.97**k * 1.01 ** (21 - k) - 1
    kmin = int(k[r <= -0.2].min())
    assert kmin == 11
    p = stats.binom.sf(kmin - 1, 21, 0.5)
    assert p == pytest.approx(0.5)
    assert res["probability"] == pytest.approx(p, abs=4 * np.sqrt(p * (1 - p) / 20000))
    assert res["horizon"] == 21 and res["n_scenarios_searched"] == 20000
    assert res["target_loss"] == -0.2


@pytest.mark.checks(f"{RG}.reverse_stress_test")
def test_reverse_stress_test_closest_paths_are_the_nearest_achievable():
    """The closest scenarios are those whose compounded return is nearest the target.

    Definition as stated in the docstring. The achievable returns are 0.97^k 1.01^(21-k) - 1;
    the nearest to -0.20 is k = 11 (-0.2099, distance 0.0099, against 0.0227 for k = 10), so
    all 50 closest paths have exactly 11 down days. The reported cumulative returns, mean
    path and mean worst day follow from the stored paths.
    """
    res = rmc.reverse_stress_test(_two_point_returns(), -0.2, n_scenarios=20000, seed=4)
    paths = res["closest_scenarios"]
    assert paths.shape == (50, 21)
    assert ((paths < 0).sum(axis=1) == 11).all()
    assert res["closest_cumulative"] == pytest.approx(np.prod(1 + paths, axis=1) - 1, abs=1e-12)
    assert res["closest_cumulative"] == pytest.approx(0.97**11 * 1.01**10 - 1, abs=1e-12)
    assert res["mean_path"] == pytest.approx(paths.mean(axis=0), abs=1e-14)
    assert res["worst_day_mean"] == pytest.approx(-0.03, abs=1e-14)


@pytest.mark.checks(f"{RG}.reverse_stress_test")
def test_reverse_stress_test_validation_and_edge_cases():
    """Fewer than 100 scenarios, or a target that is not a loss between 0 and -100%, raises.

    Definition as stated in the Raises section. A target outside the range of the data's
    possible losses gives probability 0 (all returns are +1% here, nothing falls 5%).
    """
    x = _two_point_returns()
    with pytest.raises(ValueError):
        rmc.reverse_stress_test(x, -0.2, n_scenarios=99)
    for bad in (0.1, 0.0, -1.0, -1.5):
        with pytest.raises(ValueError):
            rmc.reverse_stress_test(x, bad, n_scenarios=1000)
    up = rmc.reverse_stress_test(np.full(30, 0.01), -0.05, n_scenarios=1000, seed=1)
    assert up["probability"] == 0.0
    assert len(up["closest_cumulative"]) == 10  # min(50, n_scenarios // 100)


@pytest.mark.checks(f"{RG}.ReverseStressResult.summary")
def test_reverse_stress_summary_text():
    """The summary quotes the probability, the path count and the horizon.

    Definition as stated in the code of summary(); the probability shown equals the result's.
    """
    res = rmc.reverse_stress_test(_two_point_returns(), -0.2, n_scenarios=20000, seed=4)
    text = res.summary()
    assert text.startswith(
        f"Bootstrapping 21-period paths from the history, {res['probability']:.2%} of 20,000 "
        "end with a loss at least as large as 20%."
    )
    assert "closest to exactly -20%" in text


def _hand_paths():
    """Four 3-step paths whose first-passage and terminal outcomes differ (worked by hand).

    A: prices .9, .765, .9945   terminal -0.0055  lowest -0.235  max drawdown -0.235
    B: prices 1.05, .735, 1.029 terminal +0.029   lowest -0.265  max drawdown -0.30
    C: prices 1.1, 1.21, 1.331  terminal +0.331   lowest +0.10   max drawdown 0
    D: prices .4, .44, .484     terminal -0.516   lowest -0.60   max drawdown -0.60
    """
    return np.array([[-0.10, -0.15, 0.30], [0.05, -0.30, 0.40],
                     [0.10, 0.10, 0.10], [-0.60, 0.10, 0.10]])


@pytest.mark.checks(f"{RG}.simulation_summary")
def test_simulation_summary_ruin_is_first_passage_and_terminal_is_end_value():
    """Probability of ruin counts paths that touch the loss level; terminal loss counts the end.

    Definition as stated in the docstring: 'probability that a path falls 10%, 20% or 50% below
    its start at any point' versus 'the loss at the end of the path only'. By hand (see
    _hand_paths): lowest points -.235, -.265, +.10, -.60 and terminal returns -.0055, +.029,
    +.331, -.516. Ruin at 10% and 20%: 3 of 4 (A, B, D); terminal loss: 1 of 4 (D). At 50%:
    ruin 1 of 4 (D), terminal 1 of 4 (D).
    """
    res = rmc.simulation_summary(_hand_paths())
    assert res["probability_of_ruin"] == {"10%": 0.75, "20%": 0.75, "50%": 0.25}
    assert res["probability_of_terminal_loss"] == {"10%": 0.25, "20%": 0.25, "50%": 0.25}
    assert res["n_steps"] == 3


@pytest.mark.checks(f"{RG}.simulation_summary")
def test_simulation_summary_drawdown_and_moments_against_numpy():
    """Drawdown, VaR, CVaR and moments of terminal returns match numpy and scipy directly.

    Definition as stated in the docstring. Max drawdown per path measured from a peak that
    includes the starting value: -.235, -.30, 0, -.60 (by hand). VaR is minus the alpha
    percentile of terminal returns, CVaR minus the mean of terminal returns at or below it
    (Rockafellar and Uryasev 2000, empirical form). Skewness and excess kurtosis as scipy.
    """
    res = rmc.simulation_summary(_hand_paths())
    dds = np.array([-0.235, -0.30, 0.0, -0.60])
    assert res["max_drawdown"] == pytest.approx(
        {"mean": dds.mean(), "median": np.median(dds), "worst": -0.60, "best": 0.0}, abs=1e-12)
    terminal = np.array([0.9945 - 1, 1.029 - 1, 1.331 - 1, 0.484 - 1])
    assert terminal == pytest.approx(np.prod(1 + _hand_paths(), axis=1) - 1, abs=1e-12)
    for label, a in (("90%", 10), ("95%", 5), ("99%", 1)):
        q = np.percentile(terminal, a)
        assert res["var"][label] == pytest.approx(-q, abs=1e-12)
        assert res["cvar"][label] == pytest.approx(-terminal[terminal <= q].mean(), abs=1e-12)
    assert res["mean_return"] == pytest.approx(terminal.mean(), abs=1e-12)
    assert res["median_return"] == pytest.approx(np.median(terminal), abs=1e-12)
    assert res["std_return"] == pytest.approx(terminal.std(), abs=1e-12)
    assert res["skewness"] == pytest.approx(stats.skew(terminal), abs=1e-12)
    assert res["kurtosis"] == pytest.approx(stats.kurtosis(terminal), abs=1e-12)


@pytest.mark.checks(f"{RG}.simulation_summary")
def test_simulation_summary_var_cvar_match_normal_closed_forms():
    """For normal single-period returns, VaR = z sigma and CVaR = sigma phi(z)/alpha.

    Definition: VaR_alpha = -(mu + sigma z_alpha) and ES_alpha = -mu + sigma phi(z_alpha)/alpha
    for a normal (McNeil, Frey and Embrechts 2005, example 2.14). 200,000 draws with mu = 0,
    sigma = 0.01. Tolerances four standard errors: VaR 0.0002 at 95% and 0.0003 at 99%, CVaR
    0.0003 at 95% and 0.0005 at 99%.
    """
    x = np.random.default_rng(11).normal(0.0, 0.01, 200000)
    res = rmc.simulation_summary(x)
    for label, a, tv, tc in (("95%", 0.05, 0.0002, 0.0003), ("99%", 0.01, 0.0003, 0.0005)):
        z = stats.norm.ppf(a)
        assert res["var"][label] == pytest.approx(-0.01 * z, abs=tv)
        assert res["cvar"][label] == pytest.approx(0.01 * stats.norm.pdf(z) / a, abs=tc)
    assert res["n_steps"] == 1
    # one-period input: ruin and terminal loss are the same event
    assert res["probability_of_ruin"]["10%"] == res["probability_of_terminal_loss"]["10%"] == 0.0


@pytest.mark.checks(f"{RG}.simulation_summary")
def test_simulation_summary_one_dimensional_and_edge_cases():
    """1-D input is a set of single-period outcomes: drawdown is the loss, ruin is the loss.

    Definition as stated in the docstring ('for 1-D input, that the single period loses that
    much'). Hand case [-0.3, 0.1, -0.1, 0.2]: drawdowns -.3, 0, -.1, 0; ruin at 10%: -.3 and
    -.1 touch (<=), so 2 of 4; at 20%: 1 of 4. A constant series gives zero spread; a single
    path is accepted.
    """
    res = rmc.simulation_summary(np.array([-0.3, 0.1, -0.1, 0.2]))
    assert res["max_drawdown"]["worst"] == pytest.approx(-0.3)
    assert res["max_drawdown"]["mean"] == pytest.approx(-0.1)
    assert res["probability_of_ruin"]["10%"] == 0.5
    assert res["probability_of_ruin"]["20%"] == 0.25
    const = rmc.simulation_summary(np.full(10, 0.01))
    assert const["std_return"] == pytest.approx(0.0, abs=1e-15)
    assert const["var"]["95%"] == pytest.approx(-0.01)
    single = rmc.simulation_summary(np.array([[0.1, -0.2]]))
    assert single["mean_return"] == pytest.approx(1.1 * 0.8 - 1)
    assert single["max_drawdown"]["worst"] == pytest.approx(-0.2)


@pytest.mark.checks(f"{RG}.SimulationSummary.summary")
def test_simulation_summary_text_by_hand():
    """The summary states median, mean, tail losses and first-passage against terminal ruin.

    Definition as stated in the code of summary(). Terminal returns -.0055, .029, .331, -.516:
    median .01175 (+1.2%), mean -.040375 (-4.0%), 95% VaR is the loss at the 5th percentile
    (here .516 less 0.15 of the gap to the next). The ruin sentence is by hand: 75% fall 20%
    below their start at some point, 25% end there, 25.0% touch a 50% loss.
    """
    text = rmc.simulation_summary(_hand_paths()).summary()
    assert text.startswith("Across the simulated scenarios the median return is +1.2% and the "
                           "mean -4.0%.")
    # the median drawdown is exactly 26.75%, a rounding tie, so either neighbour is accepted
    assert ("The median path's worst fall is 26.7%." in text
            or "The median path's worst fall is 26.8%." in text)
    assert text.endswith("75% of paths fall 20% below their start at some point, though only "
                         "25% end there; 25.0% touch a 50% loss.")


@pytest.mark.checks(f"{RG}.reverse_stress_test")
def test_reverse_stress_test_horizon_is_an_option():
    """The path length follows the horizon argument, 21 by default."""
    x = np.random.default_rng(5).normal(0.0, 0.01, 1000)
    default = rmc.reverse_stress_test(x, -0.05, n_scenarios=2000)
    assert default["horizon"] == 21 and default["closest_scenarios"].shape[1] == 21
    short = rmc.reverse_stress_test(x, -0.05, n_scenarios=2000, horizon=5)
    assert short["horizon"] == 5 and short["closest_scenarios"].shape[1] == 5
    with pytest.raises(ValueError, match="horizon"):
        rmc.reverse_stress_test(x, -0.05, n_scenarios=2000, horizon=0)


@pytest.mark.checks(f"{RG}.simulation_summary")
def test_simulation_summary_ruin_and_terminal_loss_both_count_the_threshold():
    """A path ending exactly on a loss level counts in both probabilities, for 1-D and 2-D input."""
    one = rmc.simulation_summary(np.array([-0.20, 0.10, 0.05, 0.02]))
    assert one["probability_of_ruin"]["20%"] == pytest.approx(0.25)
    assert one["probability_of_terminal_loss"]["20%"] == pytest.approx(0.25)
    two = rmc.simulation_summary(np.array([[-0.5, 0.0], [0.1, 0.1]]))
    assert two["probability_of_ruin"]["50%"] == pytest.approx(0.5)
    assert two["probability_of_terminal_loss"]["50%"] == pytest.approx(0.5)


@pytest.mark.checks(f"{S}.shock_propagation")
def test_shock_propagation_volatility_and_degenerate_inputs():
    """A calm asset takes a small share of a volatile asset's shock; bad input raises.

    Definition: beta = Cov(U, S) / Var(S). With returns U = 0.1 S + noise orthogonal to S,
    a -0.20 shock to S gives U = -0.02, not -0.20 times the correlation. Identical shocked
    series make the covariance singular.
    """
    rng = np.random.default_rng(3)
    s_ = rng.standard_normal(400)
    noise = rng.standard_normal(400)
    noise -= np.polyfit(s_, noise, 1)[0] * s_
    u = 0.1 * s_ + 0.05 * noise
    out = shock_propagation({"S": s_, "U": u}, {"S": -0.20})
    assert out["U"] == pytest.approx(-0.02, abs=1e-9)
    with pytest.raises(ValueError, match="singular"):
        shock_propagation({"A": s_, "B": s_.copy(), "C": u}, {"A": -0.1, "B": -0.1})
    with pytest.raises(ValueError, match="3 by 3|must be"):
        shock_propagation({"A": s_, "B": u}, {"A": -0.1}, correlation_matrix=np.eye(3))


@pytest.mark.checks(f"{H}.replay")
def test_replay_with_prices_counts_an_asset_priced_on_the_start_date():
    """An asset whose first price is the window's start date was held from the start.

    The COVID window starts 2020-02-19. Prices for A begin 2019-06-03 and for B on 2020-02-19
    itself, so B's first return is dated 2020-02-20. B counts as present: nothing excluded,
    and B's return is the compounded 2020-02-20 to 2020-03-23 move in its prices.
    """
    start = pd.Timestamp("2020-02-19")
    idx_a = pd.bdate_range("2019-06-03", "2020-06-30")
    idx_b = pd.bdate_range(start, "2020-06-30")
    px_a = pd.Series(100.0 * 1.0003 ** np.arange(len(idx_a)), index=idx_a)
    px_b = pd.Series(50.0 * 1.001 ** np.arange(len(idx_b)), index=idx_b)
    res = hist.replay({"A": px_a, "B": px_b}, "covid_2020", prices=True)
    assert res.excluded == ()
    assert set(res.weights) == {"A", "B"}
    end = pd.Timestamp(res.scenario.end_date)
    expected_b = px_b.loc[end] / px_b.loc[start] - 1
    assert res.asset_returns["B"] == pytest.approx(expected_b, abs=1e-9)
    # replay_all passes the same rule through
    summary = hist.replay_all({"A": px_a, "B": px_b}, prices=True)
    assert "covid_2020" in [r.scenario.key for r in summary.replays]
    assert summary["covid_2020"].excluded == ()
