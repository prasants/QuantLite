"""Crypto-native risk analysis tools.

Provides stablecoin depeg analysis, exchange risk assessment,
on-chain risk metrics, and perpetual-futures funding analytics
for crypto-native portfolios.
"""

from .exchange import (
    concentration_score,
    liquidity_risk,
    proof_of_reserves_check,
    slippage_estimate,
    wallet_risk_assessment,
)
from .funding import (
    HedgeCarryResult,
    HedgeCostResult,
    annualise_rate,
    cumulative_hedge_cost,
    funding_differential,
    funding_leg_cost,
    hedge_carry,
)
from .onchain import (
    defi_dependency_graph,
    smart_contract_risk_score,
    tvl_tracker,
    wallet_exposure,
)
from .stablecoin import (
    HISTORICAL_DEPEGS,
    depeg_probability,
    depeg_recovery_time,
    peg_deviation_tracker,
    reserve_risk_score,
)

__all__ = [
    "HISTORICAL_DEPEGS",
    "HedgeCarryResult",
    "HedgeCostResult",
    "annualise_rate",
    "concentration_score",
    "cumulative_hedge_cost",
    "defi_dependency_graph",
    "depeg_probability",
    "depeg_recovery_time",
    "funding_differential",
    "funding_leg_cost",
    "hedge_carry",
    "liquidity_risk",
    "peg_deviation_tracker",
    "proof_of_reserves_check",
    "reserve_risk_score",
    "slippage_estimate",
    "smart_contract_risk_score",
    "tvl_tracker",
    "wallet_exposure",
    "wallet_risk_assessment",
]
