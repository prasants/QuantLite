# Funding Analytics

Perpetual futures never expire. What keeps their price tied to the spot
market is funding: a payment between longs and shorts, exchanged every
settlement interval, at a rate the venue publishes. Anyone holding a
hedged perp position pays or receives funding on both legs. When the
two venues' rates diverge, the hedge bleeds a recurring cost that naive
hedge P/L arithmetic omits, and that most operators discover by
eyeballing a position screen rather than computing. `quantlite.crypto.funding`
computes it.

## The sign convention

One convention, stated once, used everywhere. It is the convention of
BitMEX, Binance, Bybit, and every major venue.

| Rate | Long position | Short position |
|------|---------------|----------------|
| Positive | pays | receives |
| Negative | receives | pays |

Cashflows are reported from your point of view: positive means you pay,
negative means you receive. Direction always comes from the explicit
`side` argument, never from the sign of the notional.

## The trap worth naming

A funding rate is quoted per settlement interval, not per day. Most
venues settle every 8 hours, which means three settlements a day, not
one. The arithmetic, verified bit for bit in the test suite:

A $100,000 long position, funding at 0.01% per 8-hour settlement, held
for 3 days. Each settlement costs $100,000 x 0.0001 = $10. Three
settlements per day for three days is nine settlements: **$90 paid**.
Treating the 8-hour rate as a daily rate gives $30 and understates the
cost by a factor of three. That error is common, silent, and always
flattering.

## Quick start

```python
from quantlite.crypto.funding import (
    annualise_rate, funding_leg_cost, funding_differential, hedge_carry,
)
from quantlite.data.funding import fetch_funding_history

binance = fetch_funding_history("BTC/USDT:USDT", exchange="binance")
bybit = fetch_funding_history("BTC/USDT:USDT", exchange="bybit")

# What one leg cost
costs = funding_leg_cost(binance["rate"], notional=100_000, side="long")

# The normalised gap between the venues, per hour
gap = funding_differential(binance["rate"], bybit["rate"])

# 0.01% per 8h is 10.95% per year
annualise_rate(0.0001, interval_hours=8)
```

## The hedged book

The case this module exists for: a venue or desk internalises customer
flow on one book and hedges it on another. Users net long on the house
venue means the house is effectively short its own book, and long on
the hedge venue, so it receives house funding and pays hedge funding
when both rates are positive. `hedge_carry` nets the two:

```python
from quantlite.crypto.funding import hedge_carry

result = hedge_carry(
    house_rates=binance["rate"],
    hedge_rates=bybit["rate"],
    notional=1_000_000,
    house_side="short",   # the house's net exposure on its own venue
)
result.net_carry             # positive: the pair earned; negative: it bled
result.annualised_net_carry  # the bleed as a yearly figure
result.daily_std             # a mean without dispersion is a half-truth
result.house_leg             # per-settlement cashflows, auditable by hand
```

The two legs settle on their own schedules; no timestamp alignment is
performed, because none is needed for P/L. Each leg accrues at its own
cadence over the shared window and the totals are netted.

A fencepost detail that earns its keep: a settlement at time t pays for
the interval that ends at t, so n settlements at an 8-hour cadence
cover n x 8 hours, not (n - 1) x 8. Spans and annualisations here use
the accrual window. With a constant rate, the annualised all-in cost
agrees exactly with `annualise_rate`; on short windows, stamp-based
spans would overstate the annualised figure by several percent.

## The all-in number

Funding is the recurring cost; fees and slippage are the one-off costs.
Short holding periods are fee-dominated, long ones funding-dominated,
and the comparison against the edge the hedge protects needs all of it:

```python
from quantlite.crypto.funding import cumulative_hedge_cost

cost = cumulative_hedge_cost(
    bybit["rate"], notional=1_000_000, hedge_side="long",
    taker_fee_bps=5.0,       # charged on entry and exit
    slippage_cost=250.0,     # e.g. from crypto.exchange.slippage_estimate
)
cost.all_in_total            # funding + fees + slippage, in money
cost.all_in_annualised_bps   # the same, as yearly basis points of notional
```

## What the functions refuse

Honesty policy, enforced in code rather than documentation:

- NaN raises with positions; dropping is an explicit `dropna=True`.
- Duplicate, unsorted, or non-finite input raises.
- A median rate above 0.5% per settlement raises: settled funding that
  large does not exist on mainstream venues, so the input is almost
  certainly percentages where decimals belong (0.0001 means 0.01%).
- A single print beyond every venue's clamp passes through as data,
  with a warning.
- Cross-venue comparisons with less than half the shorter series
  overlapping raise: three common points are an anecdote, not a
  differential.
- Coin-margined inverse perps are refused by the fetch layer. They
  settle funding in the base currency, and quote-currency numbers for
  them would be quietly wrong. Linear contracts only.

## Fetching

`quantlite.data.funding` wraps CCXT (`pip install quantlite[crypto]`).
Settled history and the predicted next rate are separate functions, and
the prediction is marked `predicted=True`, because mixing forecasts
into history is how funding analytics go quietly wrong. Timestamps are
rounded to the second: venue APIs stamp settlements with millisecond
jitter, which silently breaks cross-venue joins.

## The chart

```python
from quantlite.viz.funding import plot_funding_carry

fig, axes = plot_funding_carry(
    binance["rate"], bybit["rate"], notional=1_000_000,
    house_side="short", house_label="binance", hedge_label="bybit",
)
```

![Funding carry](images/funding_carry.png)

Two panels: both venues' funding in annualised terms, direct-labelled,
and the cumulative net carry of the hedged pair in money beneath. The
chart calls `hedge_carry` for its arithmetic, so it cannot disagree
with the numbers.

## References

- BitMEX, "Perpetual Contracts Guide": the canonical description of the
  funding mechanism.
- Venue funding specifications: Binance USDT-margined futures funding
  documentation; Bybit funding rate documentation. Settlement cadence
  and clamps vary by venue and by pair; the analytics take the rates as
  data and take no cadence for granted.
