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

# extra name -> (packages that must be importable, what it unlocks)
_EXTRAS: dict[str, tuple[tuple[str, ...], str]] = {
    "yahoo": (("yfinance",), "Yahoo Finance connector: fetch(..., source='yahoo')"),
    "crypto": (("ccxt",), "Exchange OHLCV, order books, funding history: fetch(..., source='ccxt'), data.funding"),
    "fred": (("fredapi",), "FRED macro series by API key: fetch(..., source='fred')"),
    "plotly": (("plotly", "kaleido"), "Interactive charts: backend='plotly' on viz functions"),
    "pdf": (("weasyprint",), "PDF tearsheets (also needs the pango and cairo system libraries)"),
    "all": (("hmmlearn",), "HMM regime detection: detect_regimes(method='hmm'); part of the [all] extra"),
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
        the core need no extra and are not listed.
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
            lines.append(f"  {'':<{width}}             pip install quantlite[{name}]   (needs {', '.join(packages)})")
    lines.append("")
    lines.append("Bundled datasets need no extra: quantlite.datasets.available()")
    print("\n".join(lines))
    return status
