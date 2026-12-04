"""Tests for quantlite.scenarios.historical and the replay charts."""

from __future__ import annotations

import math
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quantlite.scenarios import (
    HISTORICAL_SCENARIOS,
    HistoricalScenario,
    ReplaySummary,
    Scenario,
    ScenarioReplay,
    fragility_heatmap,
    historical_scenarios,
    replay,
    replay_all,
    stress_test,
)

DAYS = pd.bdate_range("2019-01-01", "2021-12-31")


def flat(columns=("A", "B"), index=DAYS):
    return pd.DataFrame(0.0, index=index, columns=list(columns))


def covid_frame():
    """A falls 10% twice inside the COVID window, recovers after; B gains 5%."""
    df = flat()
    df.loc["2020-03-09", "A"] = -0.10
    df.loc["2020-03-16", "A"] = -0.10
    df.loc["2020-03-02", "B"] = 0.05
    df.loc["2020-06-01", "A"] = 0.30
    return df


class TestCatalogue:
    def test_entries_are_well_formed(self):
        assert len(HISTORICAL_SCENARIOS) == 12
        for key, sc in HISTORICAL_SCENARIOS.items():
            assert key == sc.key
            assert sc.start_date < sc.end_date
            assert sc.anchor_move < 0
            assert chr(0x2014) not in sc.summary
            assert sc.anchor_source

    def test_equity_windows_are_trading_days(self):
        for sc in HISTORICAL_SCENARIOS.values():
            if sc.anchor in ("S&P 500", "Nikkei 225"):
                assert sc.start_date.dayofweek < 5 and sc.end_date.dayofweek < 5, sc.key

    def test_table(self):
        t = historical_scenarios()
        assert list(t.index)[:2] == ["dotcom_2000", "gfc_2008"]
        assert {"name", "start", "end", "calendar_days", "anchor_move", "summary"} <= set(t.columns)
        assert t.loc["covid_2020", "calendar_days"] == 33

    def test_describe_and_year(self):
        sc = HISTORICAL_SCENARIOS["gfc_2008"]
        assert sc.year == 2008 and sc.start_date.year == 2007
        text = str(sc)
        assert text.startswith("Global financial crisis (9 October 2007 to 9 March 2009)")
        assert "S&P 500: -56.8%" in text

    def test_real_dollar_data_through_the_crisis(self):
        # The broad dollar index shipped with the library is real Federal
        # Reserve data; in the financial crisis the dollar rallied.
        from quantlite.datasets import load

        dollar = load("dtwexbgs").to_frame("dollar")
        r = replay(dollar, "gfc_2008", prices=True)
        levels = dollar["dollar"].dropna()
        expected = levels[:"2009-03-09"].iloc[-1] / levels[:"2007-10-09"].iloc[-1] - 1
        assert r.portfolio_return == pytest.approx(expected, rel=1e-12)
        assert r.portfolio_return > 0.15


class TestMechanics:
    def test_buy_and_hold_arithmetic(self):
        r = replay(covid_frame(), "covid_2020", {"A": 0.6, "B": 0.4})
        assert r.asset_returns == pytest.approx({"A": 0.81 - 1, "B": 0.05})
        assert r.portfolio_return == pytest.approx(0.6 * 0.81 + 0.4 * 1.05 - 1, rel=1e-12)
        assert r.worst_date == pd.Timestamp("2020-03-09")
        assert r.first_date == pd.Timestamp("2020-02-20")
        assert r.last_date == pd.Timestamp("2020-03-23")
        assert r.n_periods == 23

    def test_holdings_drift_rather_than_rebalance(self):
        r = replay(covid_frame(), "covid_2020", {"A": 0.6, "B": 0.4})
        # The second fall hits a smaller A: value after the first fall and B's gain.
        before_second = 0.6 * 0.9 + 0.4 * 1.05
        second = r.path.loc["2020-03-16"] / r.path.loc["2020-03-13"] - 1
        assert second == pytest.approx(-0.10 * 0.6 * 0.9 / before_second, rel=1e-12)
        assert r.worst_period == pytest.approx(-0.06 / 1.02, rel=1e-12)
        assert r.max_drawdown == pytest.approx((0.6 * 0.81 + 0.42) / (0.6 + 0.42) - 1, rel=1e-12)

    def test_window_edges(self):
        df = flat()
        df.loc["2020-02-19", "A"] = -0.5  # on the start date: before the window
        df.loc["2020-03-23", "A"] = -0.2  # on the end date: inside it
        r = replay(df, "covid_2020", {"A": 1.0, "B": 0.0})
        assert r.portfolio_return == pytest.approx(-0.2)

    def test_recovery_in_calendar_days(self):
        r = replay(covid_frame(), "covid_2020", {"A": 0.6, "B": 0.4})
        assert r.recovery_date == pd.Timestamp("2020-06-01")
        assert r.recovery_days == (pd.Timestamp("2020-06-01") - pd.Timestamp("2020-03-23")).days
        assert "regained its starting value on 1 June 2020" in r.summary()

    def test_not_recovered(self):
        df = flat()
        df.loc["2020-03-09", "A"] = -0.3
        r = replay(df, "covid_2020", {"A": 1.0})
        assert r.recovery_date is None and r.recovery_days is None
        assert "had not regained its starting value" in r.summary()

    def test_a_gain_needs_no_recovery(self):
        df = flat()
        df.loc["2020-03-09", "A"] = 0.1
        r = replay(df, "covid_2020")
        assert r.recovery_days == 0 and r.recovery_date is None

    def test_path_starts_at_one_and_runs_to_the_end_of_data(self):
        r = replay(covid_frame(), "covid_2020")
        assert r.path.iloc[0] == 1.0
        assert r.path.index[0] == pd.Timestamp("2020-02-19")
        assert r.path.index[-1] == DAYS[-1]

    def test_only_held_assets_are_reported(self):
        df = covid_frame()
        df["ZED"] = 0.0
        df.loc["2020-03-10", "ZED"] = -0.9
        r = replay(df, "covid_2020", {"A": 0.5, "B": 0.5})
        assert set(r.asset_returns) == {"A", "B"}
        assert "ZED" not in r.summary()

    def test_worst_and_least_bad(self):
        df = flat()
        df.loc["2020-03-09", ["A", "B"]] = [-0.3, -0.1]
        text = replay(df, "covid_2020").summary()
        assert "The worst holding was A (-30.0%); the least bad, B (-10.0%)." in text
        df.loc["2020-03-09", "B"] = 0.1
        assert "the best, B (+10.0%)" in replay(df, "covid_2020").summary()

    def test_correlation_and_volatility(self):
        rng = np.random.default_rng(0)
        idx = pd.bdate_range("2019-01-01", "2020-12-31")
        common = rng.normal(0, 0.01, len(idx))
        calm = idx < "2020-02-20"
        mix = np.where(calm, 0.1, 0.9)
        scale = np.where(calm, 1.0, 3.0)
        df = pd.DataFrame({
            "A": (mix * common + (1 - mix) * rng.normal(0, 0.01, len(idx))) * scale,
            "B": (mix * common + (1 - mix) * rng.normal(0, 0.01, len(idx))) * scale,
        }, index=idx)
        r = replay(df, "covid_2020")
        assert r.correlation_during > r.correlation_before + 0.4
        assert r.volatility_ratio > 2.5
        assert "Average correlation between the holdings went from" in r.summary()

    def test_short_window_has_no_correlation(self):
        idx = pd.date_range("2022-01-01", "2022-12-31")
        df = pd.DataFrame(np.random.default_rng(1).normal(0, 0.02, (len(idx), 2)), index=idx, columns=["BTC", "ETH"])
        r = replay(df, "terra_luna_2022")
        assert r.n_periods == 6
        assert math.isnan(r.correlation_during)
        assert any("too few to measure correlation" in n for n in r.notes)

    def test_single_asset_series(self):
        s = covid_frame()["A"].rename("equity")
        r = replay(s, "covid_2020")
        assert list(r.asset_returns) == ["equity"]
        assert math.isnan(r.correlation_during)
        assert not any("correlation" in n for n in r.notes)


class TestWeights:
    def test_cash_when_weights_sum_below_one(self):
        r = replay(covid_frame(), "covid_2020", {"A": 0.5})
        assert r.portfolio_return == pytest.approx(0.5 * (0.81 - 1))
        assert any("rest was held as cash" in n for n in r.notes)

    def test_leverage_wipeout_is_noted(self):
        r = replay(covid_frame(), "covid_2020", {"A": 6.0, "B": -5.0})
        assert any("lost everything" in n for n in r.notes)

    def test_sequence_weights(self):
        a = replay(covid_frame(), "covid_2020", [0.6, 0.4])
        b = replay(covid_frame(), "covid_2020", {"A": 0.6, "B": 0.4})
        assert a.portfolio_return == b.portfolio_return

    @pytest.mark.parametrize(("weights", "error", "match"), [
        ({"Z": 1.0}, KeyError, "not in the data"),
        ([1.0], ValueError, "one entry per asset"),
        ({"A": 0.0, "B": 0.0}, ValueError, "every weight is zero"),
        ({"A": float("nan")}, ValueError, "finite"),
    ])
    def test_bad_weights(self, weights, error, match):
        with pytest.raises(error, match=match):
            replay(covid_frame(), "covid_2020", weights)


class TestMissingHistory:
    def frame(self):
        df = covid_frame()
        df["NEW"] = np.nan
        df.loc["2020-03-01":, "NEW"] = -0.01
        return df

    def test_rescale(self):
        r = replay(self.frame(), "covid_2020", {"A": 0.3, "B": 0.2, "NEW": 0.5})
        assert r.excluded == ("NEW",)
        assert r.weights == pytest.approx({"A": 0.6, "B": 0.4})
        assert any("scaled up to replace 50% of capital" in n for n in r.notes)

    def test_cash(self):
        r = replay(self.frame(), "covid_2020", {"A": 0.3, "B": 0.2, "NEW": 0.5}, missing="cash")
        assert r.portfolio_return == pytest.approx(0.3 * 0.81 + 0.2 * 1.05 + 0.5 - 1)
        assert any("treated as cash" in n for n in r.notes)

    def test_raise(self):
        with pytest.raises(ValueError, match="no data before"):
            replay(self.frame(), "covid_2020", {"A": 0.5, "NEW": 0.5}, missing="raise")

    def test_nothing_left(self):
        with pytest.raises(ValueError, match="none of the holdings"):
            replay(self.frame(), "covid_2020", {"NEW": 1.0})

    def test_bad_option(self):
        with pytest.raises(ValueError, match="missing must be"):
            replay(covid_frame(), "covid_2020", missing="ignore")

    def test_data_ending_inside_the_window(self):
        df = covid_frame()
        df.loc["2020-03-10":, "B"] = np.nan
        r = replay(df, "covid_2020")
        assert any("B has no data after 2020-03-09" in n and "flatter" in n for n in r.notes)


class TestDataPreparation:
    def prices(self):
        idx = pd.date_range("2019-06-01", "2020-06-30")
        btc = pd.Series(np.linspace(8000, 9000, len(idx)), index=idx)
        spy_idx = pd.bdate_range("2019-06-03", "2020-06-30")
        spy = pd.Series(300.0 * np.cumprod(np.full(len(spy_idx), 1.001)), index=spy_idx)
        return pd.concat({"BTC": btc, "SPY": spy}, axis=1, sort=True)

    def test_prices_keep_monday_returns(self):
        px = self.prices()
        r = replay(px, "covid_2020", {"SPY": 1.0}, prices=True)
        n = len(pd.bdate_range("2020-02-20", "2020-03-23"))
        assert r.portfolio_return == pytest.approx(1.001**n - 1, rel=1e-12)
        assert not any("weekdays" in note for note in r.notes)

    def test_lost_mondays_are_detected(self):
        px = self.prices()
        returns = px.pct_change(fill_method=None)
        r = replay(returns, "covid_2020", {"SPY": 1.0})
        assert any("SPY is missing on" in note and "compute each asset's returns" in note for note in r.notes)

    def test_prices_passed_as_returns(self):
        with pytest.raises(ValueError, match="look like prices.*prices=True"):
            replay(self.prices(), "covid_2020")

    def test_non_positive_prices(self):
        px = self.prices()
        px.iloc[5, 1] = -1.0
        with pytest.raises(ValueError, match="prices must be positive"):
            replay(px, "covid_2020", prices=True)

    def test_string_dates_unsorted_and_timezones(self):
        df = covid_frame()
        shuffled = df.sample(frac=1.0, random_state=0)
        shuffled.index = shuffled.index.strftime("%Y-%m-%d")
        base = replay(df, "covid_2020")
        assert replay(shuffled, "covid_2020").portfolio_return == pytest.approx(base.portfolio_return)
        aware = df.copy()
        aware.index = aware.index.tz_localize("UTC")
        assert replay(aware, "covid_2020").portfolio_return == pytest.approx(base.portfolio_return)

    def test_markets_in_their_own_time_zones(self):
        # Yahoo stamps US equities at New York midnight, bitcoin at UTC
        # midnight and the Nikkei at Tokyo midnight. Each keeps its own date.
        ny = pd.bdate_range("2019-06-03", "2020-06-30", tz="America/New_York")
        tokyo = pd.bdate_range("2019-06-03", "2020-06-30", tz="Asia/Tokyo")
        utc = pd.date_range("2019-06-01", "2020-06-30", tz="UTC")
        spy = pd.DataFrame({"open": 1.0, "close": np.cumprod(np.full(len(ny), 1.001)) * 300}, index=ny)
        nikkei = pd.Series(np.cumprod(np.full(len(tokyo), 0.999)) * 20000, index=tokyo)
        btc = pd.Series(np.cumprod(np.full(len(utc), 1.002)) * 9000, index=utc)
        r = replay({"SPY": spy, "N225": nikkei, "BTC": btc}, "covid_2020", prices=True)
        n_bdays = len(pd.bdate_range("2020-02-20", "2020-03-23"))
        n_days = len(pd.date_range("2020-02-20", "2020-03-23"))
        assert r.asset_returns["SPY"] == pytest.approx(1.001**n_bdays - 1, rel=1e-12)
        assert r.asset_returns["N225"] == pytest.approx(0.999**n_bdays - 1, rel=1e-12)
        assert r.asset_returns["BTC"] == pytest.approx(1.002**n_days - 1, rel=1e-12)
        assert not any("weekdays" in note for note in r.notes)

    def test_daily_rows_at_different_times_collapse_to_dates(self):
        df = covid_frame()
        df.index = df.index + pd.Timedelta(hours=16)
        assert replay(df, "covid_2020").portfolio_return == pytest.approx(replay(covid_frame(), "covid_2020").portfolio_return)

    @pytest.mark.parametrize(("data", "error", "match"), [
        ({}, ValueError, "no assets"),
        ({"X": [0.1, 0.2]}, TypeError, "pass a pandas Series"),
        ({"X": pd.DataFrame({"a": [1.0], "b": [2.0]}, index=pd.to_datetime(["2020-01-01"]))}, ValueError, "close column"),
    ])
    def test_dict_refusals(self, data, error, match):
        with pytest.raises(error, match=match):
            replay(data, "covid_2020")

    @pytest.mark.parametrize(("mutate", "error", "match"), [
        (lambda d: d.to_numpy(), TypeError, "needs dates"),
        (lambda d: d.reset_index(drop=True).set_axis(["x"] * len(d)), TypeError, "DatetimeIndex"),
        (lambda d: pd.concat([d, d.iloc[:1]]), ValueError, "repeated dates"),
        (lambda d: d.assign(A=d["A"].where(d.index != "2020-01-06", np.inf)), ValueError, "infinite"),
        (lambda d: d.assign(A=d["A"].where(d.index != "2020-01-06", -1.0)), ValueError, "total loss"),
        (lambda d: d.loc["2020-03-01":], ValueError, "needs the whole window"),
        (lambda d: d.loc[:"2020-03-01"], ValueError, "needs the whole window"),
    ])
    def test_refusals(self, mutate, error, match):
        with pytest.raises(error, match=match):
            replay(mutate(covid_frame()), "covid_2020")

    def test_monthly_data_too_coarse_for_a_week(self):
        idx = pd.date_range("2021-01-31", "2022-12-31", freq="ME")
        df = pd.DataFrame({"BTC": 0.01}, index=idx)
        with pytest.raises(ValueError, match="too coarse"):
            replay(df, "terra_luna_2022")

    def test_monthly_data_says_period(self):
        idx = pd.date_range("2007-01-31", "2010-12-31", freq="ME")
        df = pd.DataFrame({"X": -0.02}, index=idx)
        assert "Its worst period was" in replay(df, "gfc_2008").summary()


class TestScenarioArgument:
    def test_unknown_key_suggests(self):
        with pytest.raises(KeyError, match="Did you mean 'covid_2020'"):
            replay(covid_frame(), "covid")

    def test_bitcoin_takes_no_article(self):
        idx = pd.date_range("2022-01-01", "2022-12-31")
        df = pd.DataFrame({"BTC": 0.0}, index=idx)
        text = replay(df, "ftx_2022").summary()
        assert "For reference, Bitcoin moved -26.0%." in text

    def test_custom_window(self):
        r = replay(covid_frame(), ("2020-03-01", "2020-03-20"), name="my window")
        assert r.scenario.name == "my window"
        assert math.isnan(r.scenario.anchor_move)
        assert "For reference" not in r.summary()

    def test_custom_window_needs_two_dates(self):
        with pytest.raises(ValueError, match="two dates"):
            replay(covid_frame(), (None, "2020-03-20"))

    def test_custom_window_order(self):
        with pytest.raises(ValueError, match="start before end"):
            replay(covid_frame(), ("2020-03-20", "2020-03-01"))

    def test_scenario_object_and_bad_type(self):
        sc = HISTORICAL_SCENARIOS["covid_2020"]
        assert replay(covid_frame(), sc).scenario is sc
        with pytest.raises(TypeError, match="catalogue key"):
            replay(covid_frame(), Scenario("x"))


class TestReplayAll:
    def test_covers_what_the_data_covers(self):
        s = replay_all(covid_frame())
        assert isinstance(s, ReplaySummary)
        assert [r.scenario.key for r in s.replays] == ["covid_2020"]
        assert "gfc_2008" in s.skipped and "needs the whole window" in s.skipped["gfc_2008"]
        assert s["covid_2020"].portfolio_return < 0
        with pytest.raises(KeyError, match="was not replayed"):
            s["gfc_2008"]

    def test_table_and_summary(self):
        s = replay_all(covid_frame(), {"A": 1.0})
        t = s.table()
        assert list(t.index) == ["covid_2020"]
        assert {"portfolio_return", "max_drawdown", "recovery_days", "anchor_move"} <= set(t.columns)
        assert s.summary().startswith("Replayed 1 of 12 historical crises. The worst for this portfolio was the COVID crash")

    def test_nothing_covered(self):
        df = flat(index=pd.bdate_range("2026-01-01", "2026-06-30"))
        s = replay_all(df)
        assert len(s) == 0
        assert "The most recent, the Tariff shock, needs data from 19 February 2025" in s.summary()

    def partial_frame(self):
        df = flat(index=pd.bdate_range("2019-01-01", "2023-12-29"))
        df.loc["2020-03-09", "A"] = -0.2
        df.loc["2022-06-13", ["A", "B"]] = [-0.1, -0.1]
        df.loc[:"2021-12-31", "B"] = np.nan
        return df

    def test_crises_missing_a_holding_are_skipped_by_default(self):
        s = replay_all(self.partial_frame(), {"A": 0.6, "B": 0.4})
        assert "covid_2020" in s.skipped
        assert "missing='rescale'" in s.skipped["covid_2020"]
        assert "inflation_2022" in [r.scenario.key for r in s.replays]
        assert "Skipped because a holding had no data yet: COVID crash." in s.summary()
        assert "Outside your data: 8 of 12." in s.summary()

    def test_rescale_says_what_was_missing(self):
        from quantlite.viz.scenarios import plot_replay_summary

        s = replay_all(self.partial_frame(), {"A": 0.6, "B": 0.4}, missing="rescale")
        assert s["covid_2020"].excluded == ("B",)
        assert s.table().loc["covid_2020", "excluded"] == "B"
        assert "COVID crash (without B)" in s.summary()
        fig, ax = plot_replay_summary(s)
        assert "COVID crash, 2020 (without B)" in [x.get_text() for x in ax.get_yticklabels()]
        plt.close(fig)

    def test_bad_missing_option(self):
        with pytest.raises(ValueError, match="'skip', 'rescale' or 'cash'"):
            replay_all(covid_frame(), missing="raise")

    def test_unrecovered_are_listed(self):
        df = flat()
        df.loc["2020-03-09", "A"] = -0.3
        assert "had not yet recovered from COVID crash" in replay_all(df, {"A": 1.0}).summary()


class TestResult:
    def test_explain_carries_notes(self):
        r = replay(covid_frame(), "covid_2020", {"A": 0.5})
        assert "held as cash" in r.explain()

    def test_frozen_and_repr(self):
        r = replay(covid_frame(), "covid_2020")
        with pytest.raises(AttributeError):
            r.portfolio_return = 0.0
        assert repr(r).startswith("ScenarioReplay('covid_2020'")
        assert isinstance(r, ScenarioReplay)

    def test_notebook_rendering_hides_the_path(self):
        html = replay(covid_frame(), "covid_2020")._repr_html_()
        assert "ScenarioReplay" in html and "_path" not in html

    def test_per_asset_table(self):
        t = replay(covid_frame(), "covid_2020", {"A": 0.6, "B": 0.4}).table()
        assert list(t.columns) == ["weight", "return", "max_drawdown"]
        assert t.loc["A", "max_drawdown"] == pytest.approx(-0.19)


class TestStressTestFix:
    def test_returns_no_longer_scale_the_shock(self):
        rng = np.random.default_rng(42)
        scenario = Scenario("test").shock("A", -0.4)
        returns = {"A": rng.normal(0, 0.05, 100)}
        with pytest.warns(FutureWarning, match="no longer scales shocks"):
            result = stress_test({"A": 1.0}, scenario, returns)
        assert result["portfolio_impact"] == pytest.approx(-0.4)

    def test_quiet_without_returns(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            stress_test({"A": 1.0}, Scenario("x").shock("A", -0.1))

    def test_heatmap_warns_once(self):
        with pytest.warns(FutureWarning, match="fragility_heatmap ignores"):
            fragility_heatmap({"A": 1.0}, [Scenario("x").shock("A", -0.1)], {"A": [0.01, 0.02]})


class TestCharts:
    def test_summary_chart(self):
        from quantlite.viz.scenarios import plot_replay_summary

        df = flat(index=pd.bdate_range("2017-01-01", "2021-12-31"))
        df.loc["2020-03-09", "A"] = -0.3
        df.loc["2018-12-03", "A"] = -0.1
        fig, ax = plot_replay_summary(replay_all(df, {"A": 1.0}))
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert labels == ["Volatility shock, 2018", "Q4 2018 sell-off, 2018", "COVID crash, 2020"]
        assert ax.get_legend() is None
        assert len(ax.patches) == 3
        worst = max(ax.patches, key=lambda p: p.get_width())
        assert matplotlib.colors.to_hex(worst.get_facecolor()).upper() == "#E15759"
        plt.close(fig)

    def test_summary_chart_needs_something(self):
        from quantlite.viz.scenarios import plot_replay_summary

        with pytest.raises(ValueError, match="nothing was replayed"):
            plot_replay_summary(replay_all(flat(index=pd.bdate_range("2026-01-01", "2026-03-31"))))

    def test_path_chart(self):
        from quantlite.viz.scenarios import plot_replay

        fig, ax = plot_replay(replay(covid_frame(), "covid_2020", {"A": 0.6, "B": 0.4}))
        texts = " ".join(t.get_text() for t in ax.texts)
        assert "starting value" in texts and "lowest" in texts and "recovered 1 Jun 2020" in texts
        plt.close(fig)

    def test_path_chart_without_recovery(self):
        from quantlite.viz.scenarios import plot_replay

        df = flat()
        df.loc["2020-03-09", "A"] = -0.3
        fig, ax = plot_replay(replay(df, "covid_2020", {"A": 1.0}))
        assert "recovered" not in " ".join(t.get_text() for t in ax.texts)
        plt.close(fig)


def test_historical_scenario_is_importable_from_the_package():
    assert HistoricalScenario is HISTORICAL_SCENARIOS["covid_2020"].__class__
