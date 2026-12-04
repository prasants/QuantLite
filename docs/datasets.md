# The First Five Minutes

The first five minutes decide whether there is a sixth. Four things make
them short: a check that says what is installed, data that is already
there, methods where your DataFrames already live, and results that read
like a briefing when they land in a notebook cell.

## `doctor()`: what is installed, what it unlocks

```python
import quantlite as ql

ql.doctor()
```

```text
QuantLite 1.13.0 on Python 3.12.12 (darwin)

  yahoo   installed  Yahoo Finance connector: fetch(..., source='yahoo')
  crypto  installed  Exchange OHLCV, order books, funding history: ...
  fred    installed  FRED macro series by API key: fetch(..., source='fred')
  pdf     missing    PDF tearsheets (also needs the pango and cairo system libraries)
                     pip install quantlite[pdf]   (needs weasyprint)
  all     installed  Every optional package above plus hmmlearn (HMM regimes: ...)

Bundled datasets need no extra: quantlite.datasets.available()
```

Detection checks importability without importing, so a package whose
native libraries are broken is reported rather than crashing the check.
`doctor(echo=False)` returns the same information as a dict.

## Bundled datasets: every example runs offline

```python
from quantlite.datasets import available, describe, load

available()
# ['dff', 'dgs10', 'dgs2', 'dtwexbgs', 'four_assets']

yields = load("dgs10")                     # pd.Series, percent per year
prices = load("four_assets")               # pd.DataFrame, four columns
returns = load("four_assets", returns=True)
```

Two kinds, labelled so nobody mistakes one for the other:

**Real, public-domain series** produced by the Federal Reserve and
retrieved through FRED, trimmed to 2000 onward: the 10-year and 2-year
Treasury yields (`dgs10`, `dgs2`), the effective federal funds rate
(`dff`), and the broad dollar index (`dtwexbgs`). These are levels, not
prices; asking for returns on them raises rather than silently computing
percentage changes of a yield. `describe(name)` carries the citation
FRED asks for.

**A synthetic panel** (`four_assets`): ten years of daily prices for
four assets, equity-like, gold-like, bond-like, and crypto-like, generated
by this library's own simulators with fixed seeds. The crypto-like
asset carries Poisson jumps, so its tail is fat (excess kurtosis above
9) rather than merely volatile. It is realistic in shape and has no
history behind it. It exists so the Dream API can be run end to end
without a network, not to be mistaken for a market.

Exchange price and funding data are deliberately not bundled: venue
terms restrict redistribution, and a dataset the library cannot legally
ship is a liability, not a feature.

### The Dream API, offline

The bundled data is also a data source, so the whole pipeline runs
without a network or an API key:

```python
import quantlite as ql

data = ql.fetch(["equity", "gold", "bonds", "crypto"], source="datasets", period="5y")
weights = ql.construct_portfolio(data, regime_aware=False)
result = ql.backtest(data, weights)
ql.tearsheet(result)
```

The `datasets` source loads on first use, so `import quantlite as ql` is all
the setup it needs. It accepts `period` (such as `"5y"`), `start` and `end`
(inclusive dates) and `interval` (only `"1d"`, which is what the data is).
Any other option raises `TypeError`.

The tearsheet now carries a "versus Gaussian" line and the honesty
verdict by default.

## The `.ql` accessor: QuantLite where the data lives

```python
import quantlite.accessor      # registers .ql on Series and DataFrame

returns["crypto"].ql.cvar(0.01)
returns["crypto"].ql.versus_gaussian().explain()
returns["equity"].ql.honesty_check(n_trials=8).verdict
returns["crypto"].ql.garch(model="gjr").summary()

returns.ql.hrp().weights
returns.ql.versus_gaussian()   # one result per column
returns.ql.regimes(n_regimes=3)
```

Every method calls the public function of the same name with the same
keyword arguments; nothing is computed in the accessor, so it can never
disagree with the function. The accessor is registered by importing
`quantlite.accessor`; the root package does not import it, because
pandas must not be pulled onto the score path.

## Results that read like a briefing

Every result that mixes in `Explainable` (`VersusGaussian`,
`HonestyReport`, `GARCHFit`, `HedgeCarryResult`, `HedgeCostResult`)
renders itself in a notebook: a quiet table of its fields, then the
`explain()` paragraph underneath. No borders to speak of, muted labels,
numbers right-aligned, arrays summarised by shape rather than dumped.
Put the result on its own on the last line of a cell and read it.
