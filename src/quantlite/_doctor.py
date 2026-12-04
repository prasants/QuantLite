"""Which optional extras are installed, and what each one unlocks.

Lives in ``_doctor`` so that ``quantlite.doctor`` resolves to the function
through the lazy import table rather than to this module.

The first hour with a library should not be spent decoding ImportError
messages one at a time. ``doctor()`` prints the whole picture at once:
each optional extra, whether its packages are importable, what it
unlocks, and the one line that installs it.

Detection uses ``importlib.util.find_spec`` rather than importing, so a
broken native install (weasyprint without pango, say) is reported as
present-but-untested instead of crashing the check.
"""

from __future__ import annotations

import importlib.util
import platform
import sys

__all__ = ["doctor"]

# The packages of the [all] extra, as listed under ``all`` in pyproject.toml
# ([project.optional-dependencies]). Keep the two in step.
_ALL_EXTRA: tuple[str, ...] = ("yfinance", "ccxt", "fredapi", "weasyprint", "hmmlearn")

# extra name -> (packages that must be importable, what it unlocks)
_EXTRAS: dict[str, tuple[tuple[str, ...], str]] = {
    "yahoo": (("yfinance",), "Yahoo Finance connector: fetch(..., source='yahoo')"),
    "crypto": (("ccxt",), "Exchange OHLCV, order books, funding history: fetch(..., source='ccxt'), data.funding"),
    "fred": (("fredapi",), "FRED macro series by API key: fetch(..., source='fred')"),
    "pdf": (("weasyprint",), "PDF tearsheets (also needs the pango and cairo system libraries)"),
    "all": (
        _ALL_EXTRA,
        "Every optional package above plus hmmlearn (HMM regimes: detect_regimes(method='hmm'))",
    ),
}

_CORE = ("numpy", "scipy", "pandas", "matplotlib")


def _present(package: str) -> bool:
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def doctor(*, echo: bool = True) -> dict[str, bool]:
    """Report which optional extras are installed and what they unlock.

    Parameters
    ----------
    echo : bool
        Print the table (default True). The mapping is returned either way.

    Returns
    -------
    dict
        Extra name to installed flag. Bundled datasets and everything in
        the core need no extra and are not listed. ``"all"`` is true only
        when every package of the ``[all]`` extra is findable.

    Notes
    -----
    Before QuantLite 1.13 ``"all"`` tested hmmlearn alone, so a machine
    with hmmlearn and none of yfinance, ccxt, fredapi or weasyprint was
    reported as ``all: installed``.
    """
    from . import __version__

    status = {name: all(_present(p) for p in packages) for name, (packages, _) in _EXTRAS.items()}
    if not echo:
        return status

    core_missing = [p for p in _CORE if not _present(p)]
    lines = [
        f"QuantLite {__version__} on Python {platform.python_version()} ({sys.platform})",
        "",
    ]
    if core_missing:
        lines.append(f"Core packages missing: {', '.join(core_missing)}. Nothing works without them.")
        lines.append("")
    width = max(len(n) for n in _EXTRAS)
    for name, (packages, unlocks) in _EXTRAS.items():
        mark = "installed" if status[name] else "missing  "
        lines.append(f"  {name:<{width}}  {mark}  {unlocks}")
        if not status[name]:
            absent = [p for p in packages if not _present(p)]
            lines.append(
                f"  {'':<{width}}             pip install quantlite[{name}]"
                f"   (needs {', '.join(absent)})"
            )
    lines.append("")
    lines.append("Bundled datasets need no extra: quantlite.datasets.available()")
    print("\n".join(lines))
    return status
