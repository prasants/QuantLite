"""Conditional and realised volatility.

Two families live here. The realised estimators
(:mod:`~quantlite.volatility.realised`) measure what volatility *was*,
extracting more information from each OHLC bar than close-to-close
returns can offer. The GARCH family (:mod:`~quantlite.volatility.garch`)
models what volatility *is becoming*: conditional variance with
Student-t innovations by default, because return shocks are fat-tailed
and a model that assumes otherwise will be surprised on schedule.

    from quantlite.volatility import realised_volatility, fit_garch

    vol = realised_volatility(ohlc_df)                 # what it was
    fit = fit_garch(returns)                           # what it is becoming
    forecast = fit.forecast(horizon=10)
"""

from .dcc import DCCFit, fit_dcc
from .garch import (
    GARCHFit,
    arch_lm_test,
    fit_garch,
    ljung_box_test,
)
from .realised import (
    close_to_close,
    garman_klass,
    parkinson,
    realised_volatility,
    rogers_satchell,
    yang_zhang,
)

__all__ = [
    "close_to_close",
    "parkinson",
    "garman_klass",
    "rogers_satchell",
    "yang_zhang",
    "realised_volatility",
    "GARCHFit",
    "fit_garch",
    "arch_lm_test",
    "ljung_box_test",
    "DCCFit",
    "fit_dcc",
]
