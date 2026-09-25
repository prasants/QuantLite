"""Funding carry, end to end: fetch two venues, net the hedged book.

Requires the crypto extra: pip install quantlite[crypto]
"""

from quantlite.crypto.funding import annualise_rate, cumulative_hedge_cost, hedge_carry
from quantlite.data.funding import fetch_funding_history
from quantlite.viz.funding import plot_funding_carry

NOTIONAL = 1_000_000.0

binance = fetch_funding_history("BTC/USDT:USDT", exchange="binance", limit=90)
bybit = fetch_funding_history("BTC/USDT:USDT", exchange="bybit", limit=90)

print(f"binance funding, annualised, latest: "
      f"{annualise_rate(binance['rate'].iloc[-1], binance['interval_hours'].iloc[-1]):.2%}")
print(f"bybit funding, annualised, latest:   "
      f"{annualise_rate(bybit['rate'].iloc[-1], bybit['interval_hours'].iloc[-1]):.2%}")

# Users net long on the house venue: the house is short its own book
# and long the hedge. Positive carry earns, negative bleeds.
result = hedge_carry(binance["rate"], bybit["rate"], NOTIONAL, house_side="short")
print(f"net carry over {result.span_days:.0f} days: ${result.net_carry:,.2f}")
print(f"annualised: ${result.annualised_net_carry:,.2f}")
print(f"worst day: ${result.worst_day:,.2f}, best day: ${result.best_day:,.2f}")

cost = cumulative_hedge_cost(
    bybit["rate"], NOTIONAL, hedge_side="long", taker_fee_bps=5.0
)
print(f"all-in hedge cost: ${cost.all_in_total:,.2f} "
      f"({cost.all_in_annualised_bps:,.0f} bps/yr of notional)")

fig, _ = plot_funding_carry(
    binance["rate"], bybit["rate"], NOTIONAL, "short",
    house_label="binance", hedge_label="bybit",
)
fig.savefig("funding_carry.png", dpi=150)
print("wrote funding_carry.png")
