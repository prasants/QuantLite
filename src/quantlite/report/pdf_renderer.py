"""PDF renderer for tearsheet reports.

Converts HTML tearsheet output to PDF using weasyprint when available.
Without it, writes a one-page placeholder PDF and warns that the file is
not the report.
"""

from __future__ import annotations

import importlib
import textwrap
import warnings

__all__ = ["render_pdf"]


def _weasyprint_available() -> bool:
    """Check whether weasyprint is installed.

    Returns:
        True if weasyprint can be imported.
    """
    try:
        importlib.import_module("weasyprint")
        return True
    except (ImportError, OSError):
        # OSError: weasyprint is installed but its native libraries
        # (pango, cairo) are not; treat that as unavailable rather than
        # crashing, so the matplotlib fallback engages as documented.
        return False


def render_pdf(
    html_content: str,
    output_path: str,
) -> None:
    """Render an HTML tearsheet to PDF.

    Uses weasyprint if available. Otherwise it writes a one-page
    placeholder PDF, so the call does not crash, and emits a
    ``UserWarning`` saying that the file is a placeholder and not the
    report.

    Args:
        html_content: Complete HTML document string.
        output_path: File path for the output PDF.

    Warns:
        UserWarning: If weasyprint or its system library is missing, so
            the PDF written is a placeholder.

    Notes:
        Before QuantLite 1.13 a missing weasyprint library wrote the
        placeholder and returned without a message, so
        ``tearsheet(save="x.pdf")`` looked as if it had worked.
    """
    if _weasyprint_available():
        import weasyprint  # type: ignore[import-untyped]

        doc = weasyprint.HTML(string=html_content)
        doc.write_pdf(output_path)
        return

    _fallback_pdf(output_path)
    warnings.warn(_PLACEHOLDER_SENTENCE, UserWarning, stacklevel=2)


_PLACEHOLDER_SENTENCE = (
    "This PDF is a placeholder and not the report, because weasyprint or its system "
    "library (pango) is not installed; save with an .html file name to get the full report."
)


def _fallback_pdf(output_path: str) -> None:
    """Create a one-page placeholder PDF using matplotlib.

    Args:
        output_path: File path for the output PDF.
    """
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(output_path) as pdf:
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis("off")
        ax.text(
            0.5, 0.6,
            "QuantLite Tearsheet",
            transform=ax.transAxes,
            ha="center", va="center",
            fontsize=20, fontweight="bold",
        )
        ax.text(
            0.5, 0.45,
            textwrap.fill(_PLACEHOLDER_SENTENCE, 60)
            + "\n\nFor PDF rendering install weasyprint:\npip install quantlite[pdf]",
            transform=ax.transAxes,
            ha="center", va="center",
            fontsize=12, color="#666",
        )
        pdf.savefig(fig)
        plt.close(fig)
