"""Don't take our word for it: reproduce the literature.

``reference_check()`` recomputes numbers published in the papers
QuantLite implements, using the same public functions you call, and
shows the published value, QuantLite's value, and the difference. It
runs offline in about a second. From a shell, ``python -m
quantlite.reference`` exits non-zero if any check fails, so it can sit
in your own CI.

A published number is rounded to the digits the authors printed, and
the inputs behind it often are too, so each check passes when QuantLite
agrees to within one unit of the last printed digit. Exact closed forms
are held to a millionth. The differences are shown, not hidden.

    import quantlite as ql
    ql.reference_check()

This page of checks exists because the first version of it found a bug:
QuantLite's standard error of the Sharpe ratio had dropped Mertens'
SR^2/2 term, which made probabilistic and deflated Sharpe ratios slightly
too generous and minimum track records too short (for monthly data, by
about a sixth). The corrected formulas reproduce every number below.
"""

from __future__ import annotations

import html
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .core.types import Explainable

__all__ = ["ReferenceReport", "ReferenceResult", "reference_check"]

_DSR_PAPER = "Bailey and Lopez de Prado (2014), The Deflated Sharpe Ratio, J. Portfolio Management 40(5)"
_PSR_PAPER = "Bailey and Lopez de Prado (2012), The Sharpe Ratio Efficient Frontier, J. of Risk 15(2)"


@dataclass(frozen=True)
class ReferenceResult:
    """One published number, and what QuantLite computes for it."""

    name: str
    source: str
    published: float
    computed: float
    tolerance: float

    @property
    def difference(self) -> float:
        return self.computed - self.published

    @property
    def ok(self) -> bool:
        return abs(self.difference) <= self.tolerance * (1 + 1e-9)


@dataclass(frozen=True)
class ReferenceReport(Explainable):
    """Every reference check, and whether QuantLite reproduces it."""

    results: tuple[ReferenceResult, ...]
    notes: tuple[str, ...] = ()

    @property
    def all_passed(self) -> bool:
        return all(r.ok for r in self.results)

    @property
    def failures(self) -> tuple[ReferenceResult, ...]:
        return tuple(r for r in self.results if not r.ok)

    def summary(self) -> str:
        n = len(self.results)
        if self.all_passed:
            return (
                f"All {n} published results reproduced, each to within one unit of the "
                "last digit the authors printed."
            )
        bad = ", ".join(r.name for r in self.failures)
        return f"{len(self.failures)} of {n} published results NOT reproduced: {bad}."

    def table(self) -> str:
        """A plain-text table, one row per check."""
        width = max(len(r.name) for r in self.results)
        lines = [f"  {'check':<{width}}  {'published':>10}  {'QuantLite':>10}  {'difference':>11}"]
        for r in self.results:
            mark = " " if r.ok else "!"
            lines.append(
                f"{mark} {r.name:<{width}}  {r.published:>10.6g}  {r.computed:>10.6g}  {r.difference:>+11.2e}"
            )
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        rows = "".join(
            "<tr>"
            f'<td style="padding:2px 14px 2px 0">{html.escape(r.name)}</td>'
            f'<td style="text-align:right;padding:2px 10px">{r.published:.6g}</td>'
            f'<td style="text-align:right;padding:2px 10px">{r.computed:.6g}</td>'
            f'<td style="text-align:right;padding:2px 10px;color:{"#767676" if r.ok else "#c0392b"}">'
            f"{r.difference:+.1e}</td>"
            f'<td style="color:#767676;padding:2px 0 2px 10px;font-size:11px">{html.escape(r.source)}</td>'
            "</tr>"
            for r in self.results
        )
        head = "".join(
            f'<th style="text-align:{a};font-weight:400;color:#767676;padding:2px 10px 4px 0">{h}</th>'
            for h, a in (("check", "left"), ("published", "right"), ("QuantLite", "right"),
                         ("difference", "right"), ("source", "left"))
        )
        return (
            '<div style="font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;font-size:13px;color:#4e4e4e">'
            f'<p style="margin:0 0 8px 0">{html.escape(self.summary())}</p>'
            '<table style="border-collapse:collapse;border-top:1px solid #e8e8e8;border-bottom:1px solid #e8e8e8;'
            f'font-variant-numeric:tabular-nums"><tr>{head}</tr>{rows}</table></div>'
        )


def _checks() -> list[tuple[str, str, float, int | None, Callable[[], float]]]:
    """(name, source, published value, printed decimals or None for exact, computation)."""
    from .forensics import (
        deflated_sharpe_ratio,
        expected_max_sharpe,
        min_track_record_length,
        probabilistic_sharpe_ratio,
    )

    sr = 2.5 / math.sqrt(250)          # annualised 2.5, 250 observations a year
    v = 0.5 / 250                      # variance of the trials' Sharpe ratios, per period

    def mintrl_years(freq: int, skew: float = 0.0, kurt: float = 3.0) -> float:
        return min_track_record_length(2 / math.sqrt(freq), 1 / math.sqrt(freq), 0.95, skew, kurt) / freq

    def standardised(n: int = 4001) -> np.ndarray:
        x = np.random.default_rng(0).normal(size=n)
        return (x - x.mean()) / x.std(ddof=1)

    def gaussian_side(alpha: float, metric: str) -> float:
        from .risk.gaussian import versus_gaussian

        return -versus_gaussian(standardised(), alpha=alpha, metric=metric).gaussian

    def expected_max(n: int) -> float:
        from .risk.gaussian import _expected_max_of_normals

        return _expected_max_of_normals(n)

    def kelly(field: str) -> float:
        from .ergodicity.ruin import ruin_check

        bets = np.array([1.0] * 60 + [-1.0] * 40)
        report = ruin_check(bets, leverage=0.2, freq=1, n_paths=100, seed=0)
        if field == "fraction":
            return report.growth_optimal_leverage
        return math.log1p(report.time_average_growth)

    def parkinson_vol() -> float:
        from .volatility.realised import parkinson

        low = np.full(30, 100.0)
        return parkinson(low * math.exp(0.02), low, freq=1)

    def ratio(which: str) -> float:
        from .metrics import sharpe_ratio
        from .risk.metrics import sortino_ratio

        r = [0.02, -0.01, 0.02, -0.01]
        return sharpe_ratio(r, freq=1) if which == "sharpe" else sortino_ratio(r, freq=1)

    def kelly_coin() -> float:
        from .portfolio.optimisation import kelly_criterion

        return kelly_criterion([0.20, -0.10])

    def first_period_drawdown() -> float:
        from .metrics import max_drawdown

        return -max_drawdown([-0.10, 0.05])

    def black_scholes(kind: str) -> float:
        from .instruments.option_pricing import black_scholes_call, black_scholes_put

        price = black_scholes_call if kind == "call" else black_scholes_put
        return price(42.0, 40.0, 0.5, 0.10, 0.20)

    def par_yield() -> float:
        from .instruments.bond_pricing import bond_yield_to_maturity

        return bond_yield_to_maturity(100.0, 0.05, 100.0, 10, tol=1e-12)

    def equal_bets() -> float:
        from .diversification import effective_number_of_bets

        return float(effective_number_of_bets(np.full(4, 0.25), np.eye(4)))

    def gumbel_tail() -> float:
        from .dependency.copulas import GumbelCopula

        copula = GumbelCopula()
        copula.theta = 2.0
        return copula.upper_tail_dependence()

    def star_hub() -> float:
        from .network import eigenvector_centrality

        star = np.zeros((5, 5))
        star[0, 1:] = 1.0
        star[1:, 0] = 1.0
        return float(eigenvector_centrality(star)[0])

    return [
        ("DSR example: luck threshold SR0", _DSR_PAPER, 0.1132, 4,
         lambda: expected_max_sharpe(100, 1250, sharpe_variance=v)),
        ("DSR example: N=100, skew -3, kurtosis 10", _DSR_PAPER, 0.9004, 4,
         lambda: deflated_sharpe_ratio(sr, 100, 1250, -3, 10, sharpe_variance=v)),
        ("DSR example: N=46", _DSR_PAPER, 0.9505, 4,
         lambda: deflated_sharpe_ratio(sr, 46, 1250, -3, 10, sharpe_variance=v)),
        ("DSR example: N=88, normal returns", _DSR_PAPER, 0.9505, 4,
         lambda: deflated_sharpe_ratio(sr, 88, 1250, 0, 3, sharpe_variance=v)),
        ("PSR: monthly SR 0.458, 2 years, normal", _PSR_PAPER, 0.982, 3,
         lambda: probabilistic_sharpe_ratio(0.458, 0.0, 24)),
        ("PSR: 2 years, skew -2.448, kurtosis 10.164", _PSR_PAPER, 0.913, 3,
         lambda: probabilistic_sharpe_ratio(0.458, 0.0, 24, -2.448, 10.164)),
        ("PSR: 3 years, same moments", _PSR_PAPER, 0.953, 3,
         lambda: probabilistic_sharpe_ratio(0.458, 0.0, 36, -2.448, 10.164)),
        ("MinTRL years, SR 2 vs 1, daily", _PSR_PAPER, 2.73, 2, lambda: mintrl_years(252)),
        ("MinTRL years, weekly", _PSR_PAPER, 2.83, 2, lambda: mintrl_years(52)),
        ("MinTRL years, monthly", _PSR_PAPER, 3.24, 2, lambda: mintrl_years(12)),
        ("MinTRL years, monthly hedge fund index", _PSR_PAPER, 4.99, 2, lambda: mintrl_years(12, -0.72, 5.78)),
        ("E[max of 2 normals] = 1/sqrt(pi)", "Exact; David and Nagaraja (2003), Order Statistics",
         1 / math.sqrt(math.pi), None, lambda: expected_max(2)),
        ("E[max of 3 normals] = 3/(2 sqrt(pi))", "Exact; David and Nagaraja (2003), Order Statistics",
         3 / (2 * math.sqrt(math.pi)), None, lambda: expected_max(3)),
        ("Normal 99% VaR, in standard deviations", "Standard normal quantile", 2.326348, 6,
         lambda: gaussian_side(0.01, "var")),
        ("Normal 99% expected shortfall", "phi(z) / alpha; McNeil, Frey and Embrechts (2015)", 2.665214, 6,
         lambda: gaussian_side(0.01, "cvar")),
        ("Normal 97.5% expected shortfall", "Basel FRTB: close to 99% VaR under normality", 2.337803, 6,
         lambda: gaussian_side(0.025, "cvar")),
        ("Kelly fraction, even-money bet, p = 0.6", "Kelly (1956): f* = 2p - 1", 0.2, None,
         lambda: kelly("fraction")),
        ("Kelly growth per bet at f*", "Kelly (1956): log 2 + p log p + q log q",
         math.log(2) + 0.6 * math.log(0.6) + 0.4 * math.log(0.4), None,
         lambda: kelly("growth")),
        ("Parkinson vol, ln(H/L) = 0.02", "Parkinson (1980): sigma = x / (2 sqrt(ln 2))",
         0.02 / (2 * math.sqrt(math.log(2))), None, parkinson_vol),
        ("Sharpe ratio of +2%, -1%, +2%, -1%", "Sharpe (1994): mean over standard deviation = 1/sqrt(12)",
         1 / math.sqrt(12), None, lambda: ratio("sharpe")),
        ("Sortino ratio of the same returns", "Sortino and Price (1994): mean over downside deviation = 1/sqrt(2)",
         1 / math.sqrt(2), None, lambda: ratio("sortino")),
        ("Kelly fraction, coin paying +20% or -10%", "Thorp (2006): f* = (pa - qb) / (ab)", 2.5, None,
         kelly_coin),
        ("Drawdown of -10% then +5%", "Measured from the starting value", 0.10, None, first_period_drawdown),
        ("Black-Scholes call: S 42, K 40, r 10%, vol 20%, 6 months",
         "Hull, Options, Futures, and Other Derivatives, Black-Scholes-Merton example", 4.76, 2,
         lambda: black_scholes("call")),
        ("Black-Scholes put, same inputs",
         "Hull, Options, Futures, and Other Derivatives, Black-Scholes-Merton example", 0.81, 2,
         lambda: black_scholes("put")),
        ("Yield of a 10-year 5% bond priced at par", "A par bond yields its coupon", 0.05, None, par_yield),
        ("Effective number of bets, 4 equal uncorrelated bets", "Meucci (2009), Managing Diversification",
         4.0, None, equal_bets),
        ("Gumbel copula upper tail dependence, theta = 2", "Nelsen (2006): 2 - 2^(1/theta)",
         2 - math.sqrt(2), None, gumbel_tail),
        ("Eigenvector centrality of the hub of a 5-node star", "Leading eigenvector, shares summing to 1: 1/3",
         1 / 3, None, star_hub),
    ]


def reference_check(*, echo: bool = True) -> ReferenceReport:
    """Recompute published results with QuantLite and compare.

    Parameters
    ----------
    echo : bool
        Print the summary and table (default True). The report is
        returned either way; ``report.all_passed`` is the one-line answer.

    Returns
    -------
    ReferenceReport
        One row per published number: source, published value, computed
        value, difference, and whether it agrees to printed precision.
    """
    results = []
    notes = [
        "Published inputs are themselves rounded (for example a monthly Sharpe of 0.458), "
        "which is why agreement is judged to one unit of the last printed digit.",
    ]
    for name, source, published, decimals, compute in _checks():
        tolerance = 1e-6 if decimals is None else 10.0 ** (-decimals)
        try:
            computed = float(compute())
        except Exception as exc:  # a broken check is a failed check, not a crash
            computed = math.nan
            notes.append(f"{name}: raised {type(exc).__name__}: {exc}")
        results.append(ReferenceResult(name, source, float(published), computed, tolerance))
    report = ReferenceReport(results=tuple(results), notes=tuple(notes))
    if echo:
        print(report.summary())
        print(report.table())
    return report


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(0 if reference_check().all_passed else 1)
