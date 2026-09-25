# Historical Crises

A stress scenario written by hand is a guess about the next crisis. A
historical one is a fact about a past crisis, and the most useful
question it answers is plain: what would these holdings have done then?
`replay` answers it, for twelve named crises with exact dates, on your
own data.

```python
from quantlite.data import fetch
from quantlite.scenarios import replay, replay_all

data = fetch(["SPY", "TLT"], source="yahoo", period="max")
summary = replay_all(data, {"SPY": 0.6, "TLT": 0.4}, prices=True)
print(summary.explain())
```

For the classic 60/40 portfolio of US stocks and long Treasuries, with
prices through September 2026:

> Replayed 11 of 12 historical crises. The worst for this portfolio was
> the Inflation and rate shock: a fall of 26.4% at its deepest and
> -26.4% over the window. It made money in 2: US downgrade and euro debt
> crisis, FTX collapse. Skipped because a holding had no data yet:
> Dot-com bust.

![Worst fall in each crisis](images/replay_summary.png)

Of the eleven crises this data covers, the worst for a 60/40 portfolio
was not 2008. It was 2022. In 2008 the bonds did their job:

> In the Global financial crisis (9 October 2007 to 9 March 2009), this
> portfolio returned -23.1%, with a worst fall of 23.4% along the way.
> ... The worst holding was SPY (-55.2%); the best, TLT (+25.1%). Average
> correlation between the holdings went from -0.21 in the year before to
> -0.47 during the crisis.

In 2022 they did not:

> In the Inflation and rate shock (3 January 2022 to 12 October 2022),
> this portfolio returned -26.4%, with a worst fall of 26.4% along the
> way. ... The worst holding was TLT (-29.3%); the least bad, SPY
> (-24.5%). Average correlation between the holdings went from -0.25 in
> the year before to 0.03 during the crisis. It regained its starting
> value on 5 July 2024, 632 days after the window ended.

![The 2022 path](images/replay_inflation_2022.png)

A hedge is a correlation, and a correlation is a habit, not a law. The
S&P 500 fell less in 2022 than in 2008; the portfolio fell more, and
took longer to come back, because the part that was supposed to cushion
the fall fell further than the part it was cushioning.

## The catalogue

```python
from quantlite.scenarios import historical_scenarios

historical_scenarios()   # a DataFrame, indexed by key
```

| Key | Crisis | Window | Defining move |
|---|---|---|---|
| `dotcom_2000` | Dot-com bust | 24 Mar 2000 to 9 Oct 2002 | S&P 500 -49.1% |
| `gfc_2008` | Global financial crisis | 9 Oct 2007 to 9 Mar 2009 | S&P 500 -56.8% |
| `us_downgrade_2011` | US downgrade and euro debt crisis | 29 Apr 2011 to 3 Oct 2011 | S&P 500 -19.4% |
| `china_2015` | China devaluation | 21 May 2015 to 25 Aug 2015 | S&P 500 -12.4% |
| `volatility_2018` | Volatility shock | 26 Jan 2018 to 8 Feb 2018 | S&P 500 -10.2% |
| `q4_2018` | Q4 2018 sell-off | 20 Sep 2018 to 24 Dec 2018 | S&P 500 -19.8% |
| `covid_2020` | COVID crash | 19 Feb 2020 to 23 Mar 2020 | S&P 500 -33.9% |
| `inflation_2022` | Inflation and rate shock | 3 Jan 2022 to 12 Oct 2022 | S&P 500 -25.4% |
| `terra_luna_2022` | Terra-Luna collapse | 6 May 2022 to 12 May 2022 | Bitcoin -19.6% |
| `ftx_2022` | FTX collapse | 5 Nov 2022 to 21 Nov 2022 | Bitcoin -26.0% |
| `yen_carry_2024` | Yen carry unwind | 11 Jul 2024 to 5 Aug 2024 | Nikkei 225 -25.5% |
| `tariffs_2025` | Tariff shock | 19 Feb 2025 to 8 Apr 2025 | S&P 500 -18.9% |

Each window runs from one market's closing peak to its closing trough:
the S&P 500 for the broad sell-offs, bitcoin for the crypto collapses,
and the Nikkei 225 for the yen carry unwind, whose peak and crash day
were in Tokyo. Every date and every defining move was checked against
closing levels before it went in; the bitcoin figures are Coinbase
closes and the Nikkei's are Nikkei Inc. closes, both retrieved from
FRED. The Terra-Luna window is the one exception to peak and trough: it
runs from the last close before TerraUSD lost its peg to the day the
Terra chain was halted.

`HISTORICAL_SCENARIOS["covid_2020"].describe()` gives the story of each
in two or three sentences.

## What a replay does

The portfolio is bought at the close on the window's start date and held
without rebalancing, so the weights drift as prices move. The returns
that count are those dated after the start, up to and including the end.
Weights are fractions of capital: if they sum to less than one, the rest
is cash earning nothing; if more, the excess is borrowed at no cost, and
a portfolio levered enough to lose everything is told so.

The numbers come from your data, not from an index, so they describe
your holdings. The defining move is quoted beside them for orientation.

| On the result | What it gives |
|---|---|
| `portfolio_return`, `max_drawdown` | Over the window, and the worst fall within it |
| `worst_period`, `worst_date` | The worst single day (or week, or month) |
| `recovery_date`, `recovery_days` | When the starting value came back, in calendar days after the window; None if not yet |
| `asset_returns`, `asset_drawdowns`, `table()` | Each holding's part |
| `correlation_before`, `correlation_during` | Average pairwise correlation over the year before, and in the window (20 periods or more) |
| `volatility_ratio` | Volatility in the window over that of the year before |
| `path` | The portfolio's value from the start of the window to the end of your data |
| `excluded`, `notes` | What was left out, and anything else worth knowing |

`replay_all` returns every covered crisis at once; index it by key
(`summary["covid_2020"]`), or call `table()` for one row per crisis.
`plot_replay_summary` and `plot_replay` in `quantlite.viz.scenarios`
draw the two charts above.

## Getting the data right

Prices from different markets arrive on different calendars and in
different time zones. Two things can go quietly wrong, and replay
handles both.

**Weekends.** Compute returns after putting a stock and bitcoin in one
table, and every Monday return for the stock disappears: the row before
it is a Saturday with no stock price. Pass prices with `prices=True` and
each asset's returns are computed on its own dates first. If returns
arrive with the damage already done, the replay notices that a holding
is missing on far more weekdays than holidays explain, and says so.

**Time zones.** Yahoo stamps US equities at New York midnight, bitcoin at
UTC midnight and the Nikkei at Tokyo midnight. Converted to UTC, a Tokyo
close lands on the previous day. Pass a dict with one entry per asset,
as `fetch` returns it, and each keeps its own local date.

```python
data = fetch(["SPY", "TLT", "GLD", "BTC-USD"], source="yahoo", period="max")
r = replay(data, "covid_2020", {"SPY": 0.5, "TLT": 0.3, "GLD": 0.1, "BTC-USD": 0.1}, prices=True)
```

> In the COVID crash (19 February 2020 to 23 March 2020), this portfolio
> returned -16.3%, with a worst fall of 20.3% along the way. Its worst
> day was -7.8%, on 12 March 2020. ...

The dict can hold Series or DataFrames; a DataFrame contributes its close
column.

## Holdings that did not exist yet

Bitcoin has no 2008. When a holding has no data before a crisis,
`replay` leaves it out and scales the other weights up to the same total
(`missing="rescale"`), says so in its notes, and lists it in `excluded`.
`missing="cash"` treats its weight as cash instead; `missing="raise"`
refuses.

`replay_all` is stricter by default. A 60/40 portfolio replayed without
its bonds is a different portfolio, and should not be ranked beside the
real one, so a crisis with a missing holding is skipped and the summary
names it. That is why the dot-com bust is missing above: TLT began
trading in 2002. Pass `missing="rescale"` to include such crises anyway;
the summary, the table's `excluded` column and the chart's labels then
say what was left out.

A holding whose data stops inside a window, like a token delisted
mid-collapse, would otherwise be held flat from its last price, which
flatters the result. The replay says so.

## Your own crises

A window of your own is a pair of dates:

```python
replay(returns, ("2023-03-08", "2023-03-13"), name="Silicon Valley Bank")
```

## What it refuses

A bare array, which has no dates; data that does not cover the whole
window, with both date ranges in the message; data too coarse for the
window, such as monthly data for a six-day collapse; repeated dates;
infinite values; a return of -100% or worse; and prices passed as
returns, with a pointer to `prices=True`.

## In the tearsheet

The HTML tearsheet's stress section now replays the backtest through
every crisis its dates cover, with the chart and a table. It used to be
a placeholder.

## A note on `stress_test`

The hand-written scenarios in `SCENARIO_LIBRARY` and `stress_test` are
unchanged, with one exception. When given `returns`, `stress_test` used
to scale each shock up by the asset's volatility, by as much as one and a
half times: a specified -40% could become -60%. A shock is now the move
you specify, and `returns` is ignored with a warning. For what a real
crisis did to assets you hold, use `replay`.

## What history cannot tell you

A replay says what these holdings did in a crisis that happened. The
next one will be different, and it will usually find the exposure that
the last one did not test. The 60/40 investor of 2021, looking back at
2008, 2011 and 2020, saw bonds rescue stocks three times. Read the
catalogue as a range of ways things have gone wrong, not a list of the
ways they can.
