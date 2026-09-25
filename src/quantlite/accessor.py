"""A ``.ql`` accessor on pandas objects: QuantLite where the data already lives.

Researchers live in Series and DataFrames. Meeting them there costs
nothing and removes a step from every call::

    import quantlite.accessor            # registers .ql once

    returns.ql.cvar(0.01)                # a float, from risk.metrics.cvar
    returns.ql.versus_gaussian()         # VersusGaussian, with explain()
    returns.ql.honesty_check(n_trials=8) # HonestyReport
    returns.ql.ruin_check(leverage=2)    # RuinReport
    returns.ql.garch(model="gjr")        # GARCHFit

    frame.ql.hrp()                       # PortfolioWeights
    frame.ql.regimes(n_regimes=3)        # regime labels
    frame.ql.dcc()                       # DCCFit: correlations over time
    frame.ql.versus_gaussian()           # one VersusGaussian per column

Thin delegation only. Every method calls the public function of the
same name with the same keyword arguments; nothing is computed here,
so the accessor can never disagree with the function. Importing this
module registers the accessors; the root package does not import it,
because pandas must not be pulled onto the score path.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

__all__ = ["FrameAccessor", "SeriesAccessor"]


@pd.api.extensions.register_series_accessor("ql")
class SeriesAccessor:
    """QuantLite methods on a return Series."""

    def __init__(self, series: pd.Series) -> None:
        self._s = series

    def _values(self) -> np.ndarray:
        return self._s.to_numpy(dtype=float)

    def var(self, alpha: float = 0.05, method: str = "historical") -> float:
        """Value at risk; see :func:`quantlite.risk.metrics.value_at_risk`."""
        from .risk.metrics import value_at_risk

        return value_at_risk(self._values(), alpha=alpha, method=method)

    def cvar(self, alpha: float = 0.05) -> float:
        """Expected shortfall; see :func:`quantlite.risk.metrics.cvar`."""
        from .risk.metrics import cvar

        return cvar(self._values(), alpha=alpha)

    def sharpe(self, risk_free_rate: float = 0.0, freq: int = 252) -> float:
        """Annualised Sharpe ratio; see :func:`quantlite.metrics.sharpe_ratio`."""
        from .metrics import sharpe_ratio

        return sharpe_ratio(self._values(), risk_free_rate=risk_free_rate, freq=freq)

    def versus_gaussian(self, **kwargs: Any) -> Any:
        """See :func:`quantlite.risk.gaussian.versus_gaussian`."""
        from .risk.gaussian import versus_gaussian

        return versus_gaussian(self._values(), **kwargs)

    def honesty_check(self, **kwargs: Any) -> Any:
        """See :func:`quantlite.honesty.honesty_check`."""
        from .honesty import honesty_check

        return honesty_check(self._values(), **kwargs)

    def ruin_check(self, **kwargs: Any) -> Any:
        """See :func:`quantlite.ergodicity.ruin.ruin_check`."""
        from .ergodicity.ruin import ruin_check

        return ruin_check(self._values(), **kwargs)

    def garch(self, **kwargs: Any) -> Any:
        """See :func:`quantlite.volatility.fit_garch`."""
        from .volatility import fit_garch

        return fit_garch(self._values(), **kwargs)


@pd.api.extensions.register_dataframe_accessor("ql")
class FrameAccessor:
    """QuantLite methods on a DataFrame of asset returns (assets as columns)."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self._df = frame

    def regimes(self, **kwargs: Any) -> np.ndarray:
        """See :func:`quantlite.pipeline.detect_regimes`."""
        from .pipeline import detect_regimes

        return detect_regimes(self._df, **kwargs)

    def hrp(self, **kwargs: Any) -> Any:
        """Hierarchical risk parity; see :func:`quantlite.portfolio.optimisation.hrp_weights`."""
        from .portfolio.optimisation import hrp_weights

        return hrp_weights(self._df, **kwargs)

    def versus_gaussian(self, **kwargs: Any) -> dict[str, Any]:
        """One :class:`VersusGaussian` per column."""
        from .risk.gaussian import versus_gaussian

        return {
            str(col): versus_gaussian(self._df[col].to_numpy(dtype=float), **kwargs)
            for col in self._df.columns
        }

    def dcc(self, **kwargs: Any) -> Any:
        """Dynamic conditional correlation; see :func:`quantlite.volatility.fit_dcc`."""
        from .volatility import fit_dcc

        return fit_dcc(self._df, **kwargs)

    def honesty_check(self, **kwargs: Any) -> dict[str, Any]:
        """One :class:`HonestyReport` per column."""
        from .honesty import honesty_check

        return {
            str(col): honesty_check(self._df[col].to_numpy(dtype=float), **kwargs)
            for col in self._df.columns
        }
