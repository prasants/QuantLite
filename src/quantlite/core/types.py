"""Dataclass return types used across QuantLite.

All structured results are returned as frozen dataclasses for
immutability, dot-access, and clear ``repr`` output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "Explainable",
    "ResultDict",
    "BacktestResult",
    "GreeksResult",
    "ReturnMoments",
    "DrawdownInfo",
    "GPDFit",
    "GEVFit",
    "HillEstimate",
    "TailRiskSummary",
]


class Explainable:
    """Mixin for results that can explain themselves in plain English.

    A number without its meaning is a trap for the next reader. Results
    that mix this in implement :meth:`summary`, the sentences a careful
    reader needs to understand what the number says and what it does
    not. :meth:`explain` appends the result's ``notes`` (the caveats the
    computation itself raised, such as a short sample or a boundary
    parameter) so the number and its caveats always travel together.
    Nothing is recomputed; the result describes what it already knows.
    """

    def summary(self) -> str:
        """The core sentences. Subclasses implement this."""
        raise NotImplementedError(f"{type(self).__name__} does not implement summary()")

    def explain(self) -> str:
        """The summary followed by the computation's own caveats.

        ``notes`` may be a sequence of strings or one string; a single
        string is one note.

        Notes:
            Before QuantLite 1.13 a single-string ``notes`` was split into
            characters, so ``"Short sample."`` was printed as
            ``S h o r t   s a m p l e .``.
        """
        parts = [self.summary()]
        raw_notes = getattr(self, "notes", ()) or ()
        notes = (raw_notes,) if isinstance(raw_notes, str) else tuple(raw_notes)
        if notes:
            parts.append("Caveats: " + " ".join(notes))
        return "\n".join(parts)

    def _repr_html_(self) -> str:
        """A notebook rendering: the fields as a quiet table, then the explanation.

        Stephen Few on a results object: no borders to speak of, muted
        labels, numbers right-aligned, the prose underneath. Long
        arrays and series are summarised by shape rather than dumped.
        """
        import dataclasses
        import html

        rows: list[tuple[str, str]] = []
        if dataclasses.is_dataclass(self):
            for f in dataclasses.fields(self):
                if f.name == "notes" or f.name.startswith("_"):
                    continue
                value = getattr(self, f.name)
                rows.append((f.name, _format_cell(value)))
        elif isinstance(self, dict):
            rows = [
                (str(k), _format_cell(v))
                for k, v in self.items()
                if str(k) != "notes" and not str(k).startswith("_")
            ]
        cells = "".join(
            f'<tr><td style="color:#767676;padding:2px 14px 2px 0;white-space:nowrap">{html.escape(k)}</td>'
            f'<td style="text-align:right;padding:2px 0;font-variant-numeric:tabular-nums">{html.escape(v)}</td></tr>'
            for k, v in rows
        )
        text = html.escape(self.explain()).replace("\n", "<br>")
        return (
            '<div style="font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;font-size:13px;'
            'color:#4e4e4e;max-width:52em">'
            f'<div style="font-weight:600;margin-bottom:6px">{html.escape(type(self).__name__)}</div>'
            f'<table style="border-collapse:collapse;border-top:1px solid #e8e8e8;'
            f'border-bottom:1px solid #e8e8e8">{cells}</table>'
            f'<p style="margin:10px 0 0 0;line-height:1.45">{text}</p></div>'
        )


class ResultDict(dict, Explainable):  # type: ignore[type-arg]
    """A result that is still a dict, and also reads and explains itself.

    Functions that used to return plain dicts return these. Everything
    that worked on the dict still works: indexing, ``in``, iteration,
    ``json.dumps``, equality with a dict, mutation and
    ``isinstance(result, dict)``. Added: attribute access
    (``result.pbo`` as well as ``result["pbo"]``), :meth:`summary` and
    :meth:`explain` in plain English, :meth:`to_dict`, and a notebook
    table. Subclasses write the sentences; the fallback lists the
    scalar fields.

    Keys that start with an underscore are hidden from :meth:`summary`
    and the notebook table, as they are for dataclass results.

    A key whose name is also a ``dict`` method (``values``, ``items``,
    ``keys``, ``get``, ``update``, ``pop``, ``copy``, and so on) cannot be
    reached as an attribute, because the method wins and dict behaviour
    must not break. Use ``result["values"]`` for those keys.

    Notes:
        Before QuantLite 1.13 a private key such as ``_cache`` appeared as
        a row in the notebook table and in :meth:`summary`.
    """

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError:
            raise AttributeError(
                f"{type(self).__name__} has no field {name!r}; its fields are {list(self)}"
            ) from None

    def __dir__(self) -> list[str]:
        keys = {k for k in self if isinstance(k, str) and k.isidentifier()}
        return sorted(set(super().__dir__()) | keys)

    def to_dict(self) -> dict[str, Any]:
        """A plain dict with the same contents."""
        return dict(self)

    def summary(self) -> str:
        """The result in plain English; the fallback lists scalar fields."""
        parts = [
            f"{str(k).replace('_', ' ')} {_format_cell(v)}"
            for k, v in self.items()
            if isinstance(v, (bool, int, float, str))
            and str(k) != "notes"
            and not str(k).startswith("_")
        ]
        return f"{type(self).__name__}: " + "; ".join(parts) + "." if parts else type(self).__name__


def _format_cell(value: object) -> str:
    """Compact, honest rendering of one field for the HTML table."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if value != value:  # NaN
            return "n/a"
        if value in (float("inf"), float("-inf")):
            return "infinite" if value > 0 else "-infinite"
        return f"{value:,.4f}" if abs(value) < 1e6 else f"{value:,.0f}"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return ", ".join(f"{k}={_format_cell(v)}" for k, v in value.items())
    shape = getattr(value, "shape", None)
    if shape is not None:
        return f"{type(value).__name__} of shape {tuple(shape)}"
    length = getattr(value, "__len__", None)
    if length is not None:
        return f"{type(value).__name__} of length {len(value)}"  # type: ignore[arg-type]
    return str(value)


@dataclass(frozen=True)
class BacktestResult:
    """Result container for a single-asset backtest."""

    portfolio_value: pd.Series
    positions: pd.Series
    trades: list[tuple[object, str, int, float, float]]
    final_value: float

    def __repr__(self) -> str:
        n_trades = len(self.trades)
        return (
            f"BacktestResult(final_value={self.final_value:,.2f}, "
            f"trades={n_trades}, bars={len(self.portfolio_value)})"
        )


@dataclass(frozen=True)
class GreeksResult:
    """Black-Scholes Greeks for a European option."""

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float

    def __repr__(self) -> str:
        return (
            f"Greeks(delta={self.delta:.4f}, gamma={self.gamma:.4f}, "
            f"vega={self.vega:.4f}, theta={self.theta:.4f}, rho={self.rho:.4f})"
        )


@dataclass(frozen=True)
class ReturnMoments:
    """Descriptive statistics for a return series."""

    mean: float
    volatility: float
    skewness: float
    kurtosis: float

    def __repr__(self) -> str:
        return (
            f"ReturnMoments(mean={self.mean:.6f}, vol={self.volatility:.6f}, "
            f"skew={self.skewness:.4f}, kurt={self.kurtosis:.4f})"
        )


@dataclass(frozen=True)
class DrawdownInfo:
    """Maximum drawdown with duration information."""

    max_drawdown: float
    duration: int
    start_idx: int
    end_idx: int

    def __repr__(self) -> str:
        return f"DrawdownInfo(max_dd={self.max_drawdown:.4f}, duration={self.duration} periods)"


@dataclass(frozen=True)
class GPDFit:
    """Fitted Generalised Pareto Distribution parameters."""

    shape: float  # xi (tail index)
    scale: float  # sigma
    threshold: float
    n_exceedances: int
    n_total: int

    def __repr__(self) -> str:
        return (
            f"GPDFit(shape={self.shape:.4f}, scale={self.scale:.4f}, "
            f"threshold={self.threshold:.4f}, exceedances={self.n_exceedances})"
        )


@dataclass(frozen=True)
class GEVFit:
    """Fitted Generalised Extreme Value Distribution parameters."""

    shape: float  # xi
    loc: float  # mu
    scale: float  # sigma

    def __repr__(self) -> str:
        return f"GEVFit(shape={self.shape:.4f}, loc={self.loc:.4f}, scale={self.scale:.4f})"


@dataclass(frozen=True)
class HillEstimate:
    """Hill estimator result for tail index."""

    tail_index: float  # alpha
    k: int  # number of order statistics used

    def __repr__(self) -> str:
        return f"HillEstimate(alpha={self.tail_index:.4f}, k={self.k})"


@dataclass(frozen=True)
class TailRiskSummary:
    """Comprehensive tail risk analysis."""

    gpd_fit: GPDFit
    hill_estimate: HillEstimate
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    return_level_100: float  # 1-in-100 period loss
    excess_kurtosis: float

    def __repr__(self) -> str:
        return (
            f"TailRiskSummary(VaR95={self.var_95:.4f}, VaR99={self.var_99:.4f}, "
            f"CVaR99={self.cvar_99:.4f}, tail_idx={self.hill_estimate.tail_index:.4f})"
        )
