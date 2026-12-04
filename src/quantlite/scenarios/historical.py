"""Named historical crises, replayed on your own data.

A stress scenario written by hand is a guess about the next crisis. A
historical one is a fact about a past crisis, and the most useful
question it answers is simple: what would these holdings have done
then? This module keeps a catalogue of named crises, each defined by
exact dates and checked against market data, and replays any of them
on the returns you supply.

    from quantlite.scenarios import historical_scenarios, replay, replay_all

    historical_scenarios()                          # the catalogue, as a table
    r = replay(returns, "covid_2020", weights={"SPY": 0.6, "TLT": 0.4})
    print(r.explain())
    replay_all(returns, weights)                    # every crisis your data covers

Each window runs from the close on its ``start`` date (the last close
before the stress, usually the peak) to the close on its ``end`` date
(the trough). The returns that count are those dated after ``start``,
up to and including ``end``.

Only the crisis dates and a few quoted moves are stored here. The
numbers a replay reports come from your data, so they describe your
holdings rather than an index; the quoted moves are for orientation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.types import Explainable

__all__ = [
    "HISTORICAL_SCENARIOS",
    "HistoricalScenario",
    "ScenarioReplay",
    "ReplaySummary",
    "historical_scenarios",
    "replay",
    "replay_all",
]

_SPX = "S&P 500 closing peak to closing trough (S&P Dow Jones Indices)"


@dataclass(frozen=True)
class HistoricalScenario:
    """One named crisis: its dates, what happened, and its defining move.

    Attributes:
        key: Short identifier, for example ``"covid_2020"``.
        name: Plain name, for example ``"COVID crash"``.
        start: The last close before the stress, as ``YYYY-MM-DD``.
        end: The close at the trough, as ``YYYY-MM-DD``.
        summary: What happened, in two or three sentences.
        anchor: The market whose peak and trough define the window.
        anchor_move: That market's move over the window, as a fraction.
        anchor_source: Where the anchor's levels come from.
    """

    key: str
    name: str
    start: str
    end: str
    summary: str
    anchor: str
    anchor_move: float
    anchor_source: str

    @property
    def start_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.start)

    @property
    def end_date(self) -> pd.Timestamp:
        return pd.Timestamp(self.end)

    @property
    def year(self) -> int:
        """The year the crisis is known by: the key's suffix, else the start year."""
        suffix = self.key.rsplit("_", 1)[-1]
        return int(suffix) if suffix.isdigit() and len(suffix) == 4 else self.start_date.year

    @property
    def calendar_days(self) -> int:
        return int((self.end_date - self.start_date).days)

    def describe(self) -> str:
        """The crisis in plain English, with its dates and defining move."""
        return (
            f"{self.name} ({_fmt_date(self.start_date)} to {_fmt_date(self.end_date)}). "
            f"{self.summary} {self.anchor}: {self.anchor_move:+.1%} over the window."
        )

    def __str__(self) -> str:
        return self.describe()


def _fmt_date(ts: pd.Timestamp) -> str:
    return f"{ts.day} {ts.strftime('%B %Y')}"


_NO_ARTICLE = frozenset({"Bitcoin"})


def _the(anchor: str) -> str:
    return anchor if anchor in _NO_ARTICLE else f"the {anchor}"


_CATALOGUE: tuple[HistoricalScenario, ...] = (
    HistoricalScenario(
        "dotcom_2000", "Dot-com bust", "2000-03-24", "2002-10-09",
        "The technology bubble deflated over two and a half years, through the "
        "2001 recession and the Enron and WorldCom scandals. The Nasdaq Composite "
        "lost 78% from its March 2000 peak.",
        "S&P 500", -0.491, _SPX,
    ),
    HistoricalScenario(
        "gfc_2008", "Global financial crisis", "2007-10-09", "2009-03-09",
        "Losses on US mortgages spread through the banking system. Bear Stearns "
        "was rescued in March 2008, Lehman Brothers failed on 15 September, and "
        "credit markets froze.",
        "S&P 500", -0.568, _SPX,
    ),
    HistoricalScenario(
        "us_downgrade_2011", "US downgrade and euro debt crisis", "2011-04-29", "2011-10-03",
        "Standard & Poor's cut the US credit rating on 5 August 2011 while the euro "
        "area's debt crisis spread to Italy and Spain. Treasuries rallied despite "
        "the downgrade.",
        "S&P 500", -0.194, _SPX,
    ),
    HistoricalScenario(
        "china_2015", "China devaluation", "2015-05-21", "2015-08-25",
        "China devalued the yuan on 11 August 2015. Two weeks of falling Chinese "
        "stocks ended in a global sell-off on 24 August.",
        "S&P 500", -0.124, _SPX,
    ),
    HistoricalScenario(
        "volatility_2018", "Volatility shock", "2018-01-26", "2018-02-08",
        "On 5 February 2018 the VIX more than doubled in a day, from 17 to 37, and "
        "exchange-traded products that were short volatility were wiped out. "
        "Bond yields rose as stocks fell.",
        "S&P 500", -0.102, _SPX,
    ),
    HistoricalScenario(
        "q4_2018", "Q4 2018 sell-off", "2018-09-20", "2018-12-24",
        "Rising interest rates, the Federal Reserve's shrinking balance sheet and "
        "trade tensions took the S&P 500 down almost 20% into Christmas Eve.",
        "S&P 500", -0.198, _SPX,
    ),
    HistoricalScenario(
        "covid_2020", "COVID crash", "2020-02-19", "2020-03-23",
        "The fastest fall into a bear market in the S&P 500's history, 16 trading "
        "days, as the pandemic shut economies. In the dash for cash in mid-March "
        "even gold fell 12%.",
        "S&P 500", -0.339, _SPX,
    ),
    HistoricalScenario(
        "inflation_2022", "Inflation and rate shock", "2022-01-03", "2022-10-12",
        "The Federal Reserve raised rates from near zero to over 3% to fight the "
        "highest inflation in forty years. Stocks and bonds fell together, so the "
        "usual hedge failed.",
        "S&P 500", -0.254, _SPX,
    ),
    HistoricalScenario(
        "terra_luna_2022", "Terra-Luna collapse", "2022-05-06", "2022-05-12",
        "TerraUSD, an algorithmic stablecoin, lost its dollar peg on 7 May 2022 and "
        "collapsed within days, taking its sister token LUNA to almost nothing. "
        "The Terra chain was halted on 12 May.",
        "Bitcoin", -0.196, "Coinbase daily close, retrieved from FRED (CBBTCUSD)",
    ),
    HistoricalScenario(
        "ftx_2022", "FTX collapse", "2022-11-05", "2022-11-21",
        "FTX, then one of the largest crypto exchanges, halted withdrawals on "
        "8 November 2022 and filed for bankruptcy on 11 November; lenders exposed "
        "to it followed. Bitcoin made its lowest close of the cycle.",
        "Bitcoin", -0.260, "Coinbase daily close, retrieved from FRED (CBBTCUSD)",
    ),
    HistoricalScenario(
        "yen_carry_2024", "Yen carry unwind", "2024-07-11", "2024-08-05",
        "The Bank of Japan raised rates on 31 July 2024 and weak US jobs data "
        "followed on 2 August. Trades funded in cheap yen unwound at once: the "
        "Nikkei 225 fell 12.4% on 5 August, its worst day since 1987.",
        "Nikkei 225", -0.255, "Nikkei 225 closing levels (Nikkei Inc.), retrieved from FRED",
    ),
    HistoricalScenario(
        "tariffs_2025", "Tariff shock", "2025-02-19", "2025-04-08",
        "The United States announced sweeping tariffs on 2 April 2025, and the "
        "S&P 500 fell 12% in four sessions. A 90-day pause on 9 April brought a "
        "9.5% gain in a day.",
        "S&P 500", -0.189, _SPX,
    ),
)

HISTORICAL_SCENARIOS: dict[str, HistoricalScenario] = {s.key: s for s in _CATALOGUE}


def historical_scenarios() -> pd.DataFrame:
    """The catalogue as a table, oldest first.

    Columns: name, start, end, calendar days, anchor, anchor move, summary.
    Indexed by key, which is what :func:`replay` accepts.
    """
    rows = [
        {
            "key": s.key, "name": s.name, "start": s.start_date, "end": s.end_date,
            "calendar_days": s.calendar_days, "anchor": s.anchor,
            "anchor_move": s.anchor_move, "summary": s.summary,
        }
        for s in _CATALOGUE
    ]
    return pd.DataFrame(rows).set_index("key")


def _resolve(scenario: Any, name: str | None) -> HistoricalScenario:
    if isinstance(scenario, HistoricalScenario):
        return scenario
    if isinstance(scenario, str):
        if scenario in HISTORICAL_SCENARIOS:
            return HISTORICAL_SCENARIOS[scenario]
        lowered = scenario.lower().replace("-", "_").replace(" ", "_")
        matches = [k for k in HISTORICAL_SCENARIOS if lowered in k]
        hint = f" Did you mean {matches[0]!r}?" if len(matches) == 1 else ""
        raise KeyError(f"no historical scenario {scenario!r}.{hint} Known: {sorted(HISTORICAL_SCENARIOS)}")
    if isinstance(scenario, (tuple, list)) and len(scenario) == 2:
        first, last = (pd.Timestamp(x) for x in scenario)
        if pd.isna(first) or pd.isna(last):
            raise ValueError(f"a custom window needs two dates, got {scenario!r}.")
        start, end = pd.Timestamp(first), pd.Timestamp(last)
        if not start < end:
            raise ValueError(f"a custom window needs start before end, got {start.date()} and {end.date()}.")
        label = name or f"{start.date()} to {end.date()}"
        return HistoricalScenario(
            key="custom", name=label, start=str(start.date()), end=str(end.date()),
            summary="A custom window.", anchor="(none)", anchor_move=float("nan"), anchor_source="",
        )
    raise TypeError(
        "scenario must be a catalogue key such as 'covid_2020', a HistoricalScenario, "
        "or a (start, end) pair of dates."
    )


def _returns_from_prices(frame: pd.DataFrame) -> pd.DataFrame:
    """Each asset's returns on its own dates, then aligned.

    Differencing after alignment would lose the return after every gap:
    an equity next to bitcoin would lose every Monday.
    """
    values = frame.to_numpy(dtype=float)
    if (values[np.isfinite(values)] <= 0).any():
        raise ValueError("prices must be positive.")
    cols = {c: frame[c].dropna().pct_change().iloc[1:] for c in frame.columns}
    return pd.concat(cols, axis=1, sort=True)


def _dated(obj: Any, label: str) -> Any:
    """A Series or DataFrame on a sorted, tz-naive DatetimeIndex, one row per date.

    A time zone is dropped keeping local wall time, so each market keeps
    its own trading dates: Tokyo's close stays on its Tokyo date rather
    than moving to the previous day in UTC. Daily data stamped at
    different times of day is collapsed to dates.
    """
    idx = obj.index
    if not isinstance(idx, pd.DatetimeIndex):
        try:
            idx = pd.DatetimeIndex(pd.to_datetime(idx))
        except (TypeError, ValueError):
            raise TypeError(f"{label} needs a DatetimeIndex (or an index that converts to one).") from None
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    obj = obj.set_axis(idx).sort_index()
    if obj.index.has_duplicates:
        first = obj.index[obj.index.duplicated()][0]
        raise ValueError(f"{label} has repeated dates, first {first.date()}; one row per period is needed.")
    day = obj.index.normalize()
    if day.has_duplicates and (np.asarray(obj.notna().groupby(day).sum()) <= 1).all():
        obj = obj.groupby(day).first()
    return obj


def _pick_series(name: str, value: Any) -> pd.Series:
    if isinstance(value, pd.Series):
        return value.rename(name)
    if isinstance(value, pd.DataFrame):
        if value.shape[1] == 1:
            return value.iloc[:, 0].rename(name)
        close = [c for c in value.columns if str(c).lower() in ("close", "adj close", "adj_close")]
        if close:
            return value[close[0]].rename(name)
        raise ValueError(f"for {name!r}, pass a Series or a DataFrame with one column or a close column.")
    raise TypeError(f"for {name!r}, pass a pandas Series or DataFrame with dates, not {type(value).__name__}.")


def _prepare(returns: Any, prices: bool = False) -> pd.DataFrame:
    """Returns as a sorted, tz-naive, date-indexed DataFrame of floats.

    Accepts a Series, a DataFrame, or a dict of either (one entry per
    asset, each on its own dates and time zone, as data fetched from
    different markets arrives).
    """
    if isinstance(returns, dict):
        if not returns:
            raise ValueError("no assets given.")
        parts = {}
        for name, value in returns.items():
            s = _dated(_pick_series(str(name), value), repr(str(name)))
            try:
                s = s.astype(float)
            except (TypeError, ValueError):
                raise TypeError(f"{str(name)!r} must be numeric.") from None
            parts[str(name)] = _returns_from_prices(s.to_frame())[str(name)] if prices else s
        frame = pd.concat(parts, axis=1, sort=True)
    elif isinstance(returns, (pd.Series, pd.DataFrame)):
        frame = returns.to_frame(name=str(returns.name) if returns.name is not None else "portfolio") \
            if isinstance(returns, pd.Series) else returns.copy()
        frame.columns = [str(c) for c in frame.columns]
        if len(set(frame.columns)) != len(frame.columns):
            raise ValueError("asset names must be unique.")
        frame = _dated(frame, "the data")
        try:
            frame = frame.astype(float)
        except (TypeError, ValueError):
            raise TypeError("returns must be numeric.") from None
        if prices:
            frame = _returns_from_prices(frame)
    else:
        raise TypeError(
            "replay needs dates: pass a pandas Series or DataFrame (or a dict of them) with a "
            "DatetimeIndex, not a bare array."
        )
    values = frame.to_numpy()
    if np.isinf(values).any():
        raise ValueError("returns contain infinite values.")
    finite = values[np.isfinite(values)]
    if finite.size and (finite <= -1.0).any():
        raise ValueError("a return of -100% or worse is a total loss; check the data (are these log returns or prices?).")
    if finite.size and finite.min() > 0 and np.median(np.abs(finite)) > 1.0:
        raise ValueError(
            "these look like prices, not returns: every value is positive and the typical "
            "value is above 1. Pass prices=True, which computes each asset's returns on its "
            "own dates before aligning them."
        )
    return frame


def _first_price_dates(returns: Any) -> dict[str, pd.Timestamp]:
    """The date of each asset's first price, for data given as prices.

    The first return of an asset is dated after its first price, so an
    asset priced on a window's start date has no return on or before it.
    """
    if isinstance(returns, dict):
        series = {
            str(k): _dated(_pick_series(str(k), v), repr(str(k))) for k, v in returns.items()
        }
        frame = pd.concat(series, axis=1, sort=True)
    elif isinstance(returns, pd.Series):
        name = str(returns.name) if returns.name is not None else "portfolio"
        frame = _dated(returns.to_frame(name=name), "the data")
    elif isinstance(returns, pd.DataFrame):
        frame = returns.copy()
        frame.columns = [str(c) for c in frame.columns]
        frame = _dated(frame, "the data")
    else:
        return {}
    out: dict[str, pd.Timestamp] = {}
    for c in frame.columns:
        first = frame[c].first_valid_index()
        if first is not None:
            out[str(c)] = pd.Timestamp(str(first)).normalize()
    return out


def _weights(frame: pd.DataFrame, weights: Any) -> pd.Series:
    names = list(frame.columns)
    if weights is None:
        return pd.Series(1.0 / len(names), index=names)
    if isinstance(weights, dict):
        unknown = sorted(set(map(str, weights)) - set(names))
        if unknown:
            raise KeyError(f"weights name assets not in the data: {unknown}; the data has {names}.")
        w = pd.Series({n: float(weights.get(n, 0.0)) for n in names})
    else:
        arr = np.asarray(weights, dtype=float).ravel()
        if arr.shape != (len(names),):
            raise ValueError(f"weights need one entry per asset ({len(names)}), got {arr.shape[0]}.")
        w = pd.Series(arr, index=names)
    if not np.isfinite(w.to_numpy()).all():
        raise ValueError("weights must be finite.")
    if (w == 0).all():
        raise ValueError("every weight is zero; there is no portfolio to replay.")
    return w


def _max_drawdown(value: np.ndarray) -> float:
    """Worst peak-to-trough fall of a value path that starts at 1."""
    path = np.concatenate([[1.0], value])
    peaks = np.maximum.accumulate(path)
    return float((path / peaks - 1.0).min())


@dataclass(frozen=True)
class ScenarioReplay(Explainable):
    """What a portfolio did in one historical crisis, from your data.

    The portfolio is bought at the close on the window's start date and
    held without rebalancing, so weights drift as prices move. Weights
    are fractions of capital: if they sum to less than one, the rest is
    cash earning nothing; if more, the excess is borrowed at no cost.

    Attributes:
        scenario: The crisis replayed.
        first_date, last_date: The first and last periods of your data
            inside the window.
        n_periods: Periods of your data inside the window.
        portfolio_return: The portfolio's total return over the window.
        max_drawdown: Its worst peak-to-trough fall within the window.
        worst_period: Its worst single-period return, and ``worst_date``.
        recovery_days: Calendar days from the window's end until the
            portfolio regained its starting value; None if it had not by
            the end of your data, 0 if it ended the window above water.
        recovery_date: The date it recovered, or None.
        asset_returns: Each asset's total return over the window.
        asset_drawdowns: Each asset's worst fall within the window.
        weights: The weights used, after any rescaling for missing assets.
        excluded: Assets with no data before the window, left out.
        volatility_ratio: Annualised volatility in the window over that
            of the year before, for the portfolio; NaN when either is too
            short to measure.
        correlation_before, correlation_during: Average pairwise
            correlation over the year before and within the window; NaN
            with fewer than two assets or fewer than 20 periods.
        notes: Caveats in plain English.
    """

    scenario: HistoricalScenario
    first_date: pd.Timestamp
    last_date: pd.Timestamp
    n_periods: int
    portfolio_return: float
    max_drawdown: float
    worst_period: float
    worst_date: pd.Timestamp
    recovery_days: int | None
    recovery_date: pd.Timestamp | None
    asset_returns: dict[str, float]
    asset_drawdowns: dict[str, float]
    weights: dict[str, float]
    excluded: tuple[str, ...]
    volatility_ratio: float
    correlation_before: float
    correlation_during: float
    notes: tuple[str, ...] = ()
    _path: pd.Series = field(default_factory=lambda: pd.Series(dtype=float), repr=False, compare=False)

    def __repr__(self) -> str:
        return (
            f"ScenarioReplay({self.scenario.key!r}, portfolio_return={self.portfolio_return:+.2%}, "
            f"max_drawdown={self.max_drawdown:.2%})"
        )

    @property
    def path(self) -> pd.Series:
        """Portfolio value, starting at 1 on the window's start, through the end of your data."""
        return self._path

    def summary(self) -> str:
        s = self.scenario
        unit = "day" if self._daily() else "period"
        text = (
            f"In the {s.name} ({_fmt_date(s.start_date)} to {_fmt_date(s.end_date)}), this "
            f"portfolio returned {self.portfolio_return:+.1%}, with a worst fall of "
            f"{-self.max_drawdown:.1%} along the way. Its worst {unit} was "
            f"{self.worst_period:+.1%}, on {_fmt_date(self.worst_date)}."
        )
        if len(self.asset_returns) > 1:
            worst = min(self.asset_returns, key=self.asset_returns.__getitem__)
            best = max(self.asset_returns, key=self.asset_returns.__getitem__)
            label = "the best" if self.asset_returns[best] >= 0 else "the least bad"
            text += (
                f" The worst holding was {worst} ({self.asset_returns[worst]:+.1%}); {label}, "
                f"{best} ({self.asset_returns[best]:+.1%})."
            )
        if not math.isnan(self.correlation_during) and not math.isnan(self.correlation_before):
            text += (
                f" Average correlation between the holdings went from {self.correlation_before:.2f} "
                f"in the year before to {self.correlation_during:.2f} during the crisis."
            )
        if self.portfolio_return < 0:
            if self.recovery_date is None:
                text += " It had not regained its starting value by the end of the data."
            else:
                text += (
                    f" It regained its starting value on {_fmt_date(self.recovery_date)}, "
                    f"{self.recovery_days} days after the window ended."
                )
        if not math.isnan(s.anchor_move):
            text += f" For reference, {_the(s.anchor)} moved {s.anchor_move:+.1%}."
        return text

    def _daily(self) -> bool:
        idx = self._path.index
        if len(idx) < 3:
            return True
        return bool(np.median(np.diff(idx.to_numpy()).astype("timedelta64[h]").astype(float)) <= 72)

    def table(self) -> pd.DataFrame:
        """Per-asset figures: weight, return and worst fall in the window."""
        return pd.DataFrame(
            {
                "weight": pd.Series(self.weights),
                "return": pd.Series(self.asset_returns),
                "max_drawdown": pd.Series(self.asset_drawdowns),
            }
        )


def _avg_corr(block: pd.DataFrame) -> float:
    block = block.dropna(axis=1, how="all")
    if block.shape[1] < 2 or len(block) < 20:
        return float("nan")
    c = block.corr().to_numpy()
    off = c[~np.eye(len(c), dtype=bool)]
    off = off[np.isfinite(off)]
    return float(off.mean()) if off.size else float("nan")


def replay(
    returns: Any,
    scenario: Any,
    weights: Any = None,
    *,
    missing: str = "rescale",
    name: str | None = None,
    prices: bool = False,
    freq: int = 252,
) -> ScenarioReplay:
    """Replay a historical crisis on your own returns.

    Args:
        returns: Periodic simple returns with dates: a pandas Series (one
            asset or a portfolio), a DataFrame (one column per asset), or
            a dict of Series or DataFrames, one per asset, each on its
            own dates and time zone. With ``prices=True``, prices in any
            of those forms; a DataFrame in a dict contributes its close
            column.
        scenario: A catalogue key such as ``"covid_2020"`` (see
            :func:`historical_scenarios`), a :class:`HistoricalScenario`,
            or a ``(start, end)`` pair of dates for a custom window.
        weights: Fractions of capital per asset, as a dict or a sequence
            in column order. Default: equal weights.
        missing: What to do with an asset that has no data before the
            window starts (it did not exist yet, or your history is
            shorter): ``"rescale"`` leaves it out and scales the other
            weights up to the same total, ``"cash"`` treats its weight as
            cash, ``"raise"`` refuses. Missing days inside the window
            (weekends for equities next to crypto, holidays) count as no
            change either way.
        name: A label for a custom window.
        prices: The data are prices, not returns. Each asset's returns
            are then computed on its own dates before alignment, so an
            equity held next to bitcoin keeps its Monday returns.
        freq: Periods per year, for the volatility ratio.

    Returns:
        ScenarioReplay

    Raises:
        ValueError: If the data does not cover the whole window (with
            ``prices=True``, an asset priced on the start date counts as
            present), if the values look like prices, on repeated dates, or when every
            asset is missing.
    """
    sc = _resolve(scenario, name)
    if missing not in ("rescale", "cash", "raise"):
        raise ValueError(f"missing must be 'rescale', 'cash' or 'raise', got {missing!r}.")
    frame = _prepare(returns, prices)
    first_price = _first_price_dates(returns) if prices else {}
    start, end = sc.start_date, sc.end_date
    dates = pd.DatetimeIndex(frame.index).normalize()
    data_start = min([dates[0], *first_price.values()]) if len(frame) else None
    if len(frame) == 0 or data_start is None or data_start > start or dates[-1] < end:
        have = (
            "no data" if len(frame) == 0 or data_start is None
            else f"data from {data_start.date()} to {dates[-1].date()}"
        )
        raise ValueError(
            f"the {sc.name} runs from {start.date()} to {end.date()}, and you have {have}. "
            "A replay needs the whole window."
        )
    inside = (dates > start) & (dates <= end)
    if inside.sum() < 1:
        raise ValueError(f"your data has no periods inside the {sc.name} window; its spacing is too coarse.")
    before = dates <= start

    w = _weights(frame, weights)
    notes: list[str] = []
    has_history = frame.loc[before].notna().any()
    # With prices, an asset priced on or before the start date was held from the start,
    # although its first return is dated after it.
    priced = {c for c, d in first_price.items() if d <= start}
    absent = [
        c for c in frame.columns if not bool(has_history[c]) and c not in priced and w[c] != 0
    ]
    if absent:
        if missing == "raise":
            raise ValueError(f"no data before the {sc.name} for {absent}.")
        if len(absent) == int((w != 0).sum()):
            raise ValueError(f"none of the holdings has data before the {sc.name}; there is nothing to replay.")
        dropped = float(w[absent].sum())
        kept = w.drop(absent)
        if missing == "rescale" and kept.sum() != 0:
            kept = kept * (w.sum() / kept.sum())
            notes.append(
                f"{', '.join(absent)} had no data before this crisis and {'was' if len(absent) == 1 else 'were'} "
                f"left out; the other weights were scaled up to replace {dropped:.0%} of capital."
            )
        else:
            notes.append(
                f"{', '.join(absent)} had no data before this crisis; {'its' if len(absent) == 1 else 'their'} "
                f"{dropped:.0%} of capital was treated as cash."
            )
        w = kept
    w = w[w != 0]
    frame = frame[list(w.index)]

    in_window = frame.loc[inside]
    weekdays = pd.DatetimeIndex(in_window.index).dayofweek < 5
    if weekdays.sum() >= 10 and (pd.DatetimeIndex(in_window.index).dayofweek >= 5).any():
        gaps = in_window.loc[weekdays].isna().mean()
        suspect = [c for c in frame.columns if gaps[c] > 0.10 and not bool(in_window[c].isna().all())]
        if suspect:
            notes.append(
                f"{', '.join(suspect)} {'is' if len(suspect) == 1 else 'are'} missing on "
                f"{gaps[suspect].max():.0%} of weekdays inside the window, more than holidays explain. "
                "If the returns were computed after aligning with a seven-day asset such as bitcoin, "
                "the return after each weekend was lost: compute each asset's returns on its own "
                "dates first, then align."
            )
    for c in frame.columns:
        last_valid = frame[c].last_valid_index()
        if last_valid is not None and pd.Timestamp(str(last_valid)).normalize() < end:
            notes.append(
                f"{c} has no data after {pd.Timestamp(str(last_valid)).date()}, inside the window; it was "
                "held flat from then, which may flatter the result."
            )
    window = frame.loc[inside].fillna(0.0)
    growth = (1.0 + window).cumprod()
    cash = 1.0 - float(w.sum())
    value = growth.to_numpy() @ w.to_numpy() + cash
    port = pd.Series(value, index=window.index)
    if (value <= 0).any():
        gone = pd.Timestamp(window.index[int(np.argmax(value <= 0))]).date()
        notes.append(f"With this leverage the portfolio lost everything on {gone}; later figures are not meaningful.")
    period_returns = port.pct_change()
    period_returns.iloc[0] = port.iloc[0] - 1.0

    asset_returns = {c: float(growth[c].iloc[-1] - 1.0) for c in window.columns}
    asset_drawdowns = {c: _max_drawdown(growth[c].to_numpy()) for c in window.columns}

    after = frame.loc[dates > end]
    after_growth = (1.0 + after.fillna(0.0)).cumprod() * growth.iloc[-1]
    after_value = pd.Series(after_growth.to_numpy() @ w.to_numpy() + cash, index=after.index)
    anchor = frame.index[before][-1] if before.any() else start
    full_path = pd.concat([pd.Series([1.0], index=[anchor]), port, after_value])

    recovery_days: int | None
    recovery_date: pd.Timestamp | None
    if port.iloc[-1] >= 1.0:
        recovery_days, recovery_date = 0, None
    else:
        above = np.flatnonzero(after_value.to_numpy() >= 1.0)
        if above.size:
            recovery_date = pd.Timestamp(after_value.index[above[0]])
            recovery_days = int((recovery_date.normalize() - end).days)
        else:
            recovery_days, recovery_date = None, None

    prior = frame.loc[before].iloc[-freq:]
    prior_port = prior.fillna(0.0).to_numpy() @ w.to_numpy()
    during_port = period_returns.to_numpy()
    vol_ratio = float("nan")
    if len(prior_port) >= 20 and len(during_port) >= 5:
        sd_before = float(np.std(prior_port, ddof=1))
        if sd_before > 0:
            vol_ratio = float(np.std(during_port, ddof=1)) / sd_before
    corr_before = _avg_corr(prior)
    corr_during = _avg_corr(frame.loc[inside])
    if frame.shape[1] > 1 and inside.sum() < 20:
        notes.append(
            f"The window has {int(inside.sum())} periods, too few to measure correlation; "
            "it is reported as not available."
        )
    total = float(w.sum())
    if not math.isclose(total, 1.0, abs_tol=1e-9) and not absent:
        notes.append(
            f"Weights sum to {total:.2f}: "
            + ("the rest was held as cash." if total < 1 else "the excess was borrowed at no cost.")
        )

    worst_i = int(np.argmin(during_port))
    return ScenarioReplay(
        scenario=sc,
        first_date=pd.Timestamp(window.index[0]),
        last_date=pd.Timestamp(window.index[-1]),
        n_periods=int(len(window)),
        portfolio_return=float(port.iloc[-1] - 1.0),
        max_drawdown=_max_drawdown(value),
        worst_period=float(during_port[worst_i]),
        worst_date=pd.Timestamp(window.index[worst_i]),
        recovery_days=recovery_days,
        recovery_date=recovery_date,
        asset_returns=asset_returns,
        asset_drawdowns=asset_drawdowns,
        weights={str(k): float(v) for k, v in w.items()},
        excluded=tuple(absent),
        volatility_ratio=vol_ratio,
        correlation_before=corr_before,
        correlation_during=corr_during,
        notes=tuple(notes),
        _path=full_path,
    )


@dataclass(frozen=True)
class ReplaySummary(Explainable):
    """Every catalogued crisis your data covers, replayed with one portfolio.

    Attributes:
        replays: The individual replays, oldest crisis first.
        skipped: Crises your data does not cover, with the reason.
    """

    replays: tuple[ScenarioReplay, ...]
    skipped: dict[str, str]
    notes: tuple[str, ...] = ()

    def __repr__(self) -> str:
        return f"ReplaySummary(replayed={len(self.replays)}, skipped={len(self.skipped)})"

    def __len__(self) -> int:
        return len(self.replays)

    def __getitem__(self, key: str) -> ScenarioReplay:
        for r in self.replays:
            if r.scenario.key == key:
                return r
        raise KeyError(f"{key!r} was not replayed; replayed: {[r.scenario.key for r in self.replays]}")

    def table(self) -> pd.DataFrame:
        """One row per crisis: dates, return, worst fall, worst period, days to recover."""
        rows = [
            {
                "key": r.scenario.key, "name": r.scenario.name,
                "start": r.scenario.start_date, "end": r.scenario.end_date,
                "portfolio_return": r.portfolio_return, "max_drawdown": r.max_drawdown,
                "worst_period": r.worst_period, "recovery_days": r.recovery_days,
                "anchor": r.scenario.anchor, "anchor_move": r.scenario.anchor_move,
                "excluded": ", ".join(r.excluded),
            }
            for r in self.replays
        ]
        cols = ["key", "name", "start", "end", "portfolio_return", "max_drawdown",
                "worst_period", "recovery_days", "anchor", "anchor_move", "excluded"]
        return pd.DataFrame(rows, columns=cols).set_index("key")

    def summary(self) -> str:
        if not self.replays:
            latest = _CATALOGUE[-1]
            return (
                "None of the catalogued crises falls inside your data, so nothing was replayed. "
                f"The most recent, the {latest.name}, needs data from {_fmt_date(latest.start_date)} "
                f"to {_fmt_date(latest.end_date)}."
            )
        worst = min(self.replays, key=lambda r: r.max_drawdown)
        text = (
            f"Replayed {len(self.replays)} of {len(_CATALOGUE)} historical crises. The worst for "
            f"this portfolio was the {worst.scenario.name}: a fall of {-worst.max_drawdown:.1%} "
            f"at its deepest and {worst.portfolio_return:+.1%} over the window."
        )
        gainers = [r for r in self.replays if r.portfolio_return > 0]
        if gainers:
            text += f" It made money in {len(gainers)}: {', '.join(r.scenario.name for r in gainers)}."
        unrecovered = [r for r in self.replays if r.portfolio_return < 0 and r.recovery_date is None]
        if unrecovered:
            text += (
                " It had not yet recovered from "
                f"{', '.join(r.scenario.name for r in unrecovered)} by the end of the data."
            )
        partial = [r for r in self.replays if r.excluded]
        if partial:
            text += " Replayed without some holdings, which had no data yet: " + "; ".join(
                f"{r.scenario.name} (without {', '.join(r.excluded)})" for r in partial
            ) + "."
        outside = [k for k, why in self.skipped.items() if "needs the whole window" in why]
        missing = [HISTORICAL_SCENARIOS[k].name for k in self.skipped if k not in outside]
        if missing:
            text += f" Skipped because a holding had no data yet: {', '.join(missing)}."
        if outside:
            text += f" Outside your data: {len(outside)} of {len(_CATALOGUE)}."
        return text


def replay_all(
    returns: Any,
    weights: Any = None,
    *,
    missing: str = "skip",
    prices: bool = False,
    freq: int = 252,
) -> ReplaySummary:
    """Replay every catalogued crisis that your data covers.

    Crises outside your data are skipped and listed with the reason; the
    rest are replayed as :func:`replay` would.

    Args:
        returns: As for :func:`replay`.
        weights: As for :func:`replay`.
        missing: What to do with a crisis in which a holding has no data
            yet. ``"skip"`` (the default) leaves that crisis out, since a
            60/40 portfolio replayed without its bonds is not the same
            portfolio and should not be ranked beside it. ``"rescale"``
            or ``"cash"`` replay it as :func:`replay` would, and the
            summary, table and chart say which holdings were missing.
        prices: As for :func:`replay`.
        freq: As for :func:`replay`.

    Returns:
        ReplaySummary

    Raises:
        ValueError: If the weights do not fit the data (wrong length,
            non-finite, or all zero).
        KeyError: If the weights name an asset that is not in the data.
    """
    if missing not in ("skip", "rescale", "cash"):
        raise ValueError(f"missing must be 'skip', 'rescale' or 'cash', got {missing!r}.")
    frame = _prepare(returns, prices)
    _weights(frame, weights)  # invalid weights are an error, not a reason to skip every crisis
    out: list[ScenarioReplay] = []
    skipped: dict[str, str] = {}
    for sc in _CATALOGUE:
        try:
            out.append(
                replay(
                    returns, sc, weights, prices=prices,
                    missing="raise" if missing == "skip" else missing, freq=freq,
                )
            )
        except ValueError as exc:
            reason = str(exc)
            if missing == "skip" and reason.startswith("no data before"):
                reason += " Pass missing='rescale' or 'cash' to replay it without them."
            skipped[sc.key] = reason
    return ReplaySummary(replays=tuple(out), skipped=skipped)
