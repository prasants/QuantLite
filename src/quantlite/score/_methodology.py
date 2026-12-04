"""Methodology versions of the QuantLite Score.

A methodology version fixes every formula, weight and threshold that
decides a score, so that a score issued under it can be recomputed and
checked by any later release of the library. A correction to any of them
is a new version; the old one stays computable so that scores already
issued under it still verify.

``QLS-1.0``
    The methodology the Score was published with.

``QLS-1.1``
    QLS-1.0 with two corrections, and no other change:

    - The drawdown is measured from the starting value of the record.
      QLS-1.0 started its running peak at the value after the first
      period, so a record that opened with a 20% loss reported a
      drawdown of 0.9%.
    - The ``start_date_sensitivity`` flag also requires the opening
      stretch to have outperformed the rest of the record by more than
      chance explains. QLS-1.0 flagged about 8% of records that were
      plain noise, and each flag caps the score at 70.

    The score is the same under both versions unless the record's
    deepest drawdown begins at its very start (2.5% of three-year
    records of noise) or it carried that flag.
"""

from __future__ import annotations

__all__ = ["QLS_1_0", "QLS_1_1", "CURRENT_METHODOLOGY", "SUPPORTED_METHODOLOGIES",
           "check_methodology"]

QLS_1_0 = "QLS-1.0"
QLS_1_1 = "QLS-1.1"

CURRENT_METHODOLOGY = QLS_1_1
SUPPORTED_METHODOLOGIES: tuple[str, ...] = (QLS_1_0, QLS_1_1)


def check_methodology(methodology: str) -> str:
    """Return ``methodology`` if this library can compute it.

    Raises
    ------
    ValueError
        If the version is not one this release of the library computes.
    """
    if methodology not in SUPPORTED_METHODOLOGIES:
        raise ValueError(
            f"Methodology {methodology!r} is not one this version of QuantLite computes. "
            f"It computes {', '.join(SUPPORTED_METHODOLOGIES)}. A newer methodology needs a "
            "newer QuantLite."
        )
    return methodology
