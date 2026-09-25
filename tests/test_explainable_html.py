"""Tests for the notebook rendering of Explainable results."""

from __future__ import annotations

import numpy as np

from quantlite.core.types import _format_cell
from quantlite.risk.gaussian import versus_gaussian


def test_repr_html_has_table_fields_and_explanation():
    r = versus_gaussian(np.random.RandomState(0).standard_t(3, 2000) * 0.01)
    html = r._repr_html_()
    assert html.startswith("<div")
    assert "<table" in html
    assert "VersusGaussian" in html
    assert "fat_tail" in html and "ratio" in html
    assert "normal model" in html
    assert "notes" not in html.split("<table")[1].split("</table>")[0]


def test_nan_and_infinity_render_honestly():
    assert _format_cell(float("nan")) == "n/a"
    assert _format_cell(float("inf")) == "infinite"
    assert _format_cell(True) == "yes"
    assert _format_cell(1234567) == "1,234,567"


def test_arrays_are_summarised_not_dumped():
    assert _format_cell(np.zeros((3, 4))) == "ndarray of shape (3, 4)"
    assert _format_cell([1, 2, 3]) == "list of length 3"


def test_html_is_escaped():
    from quantlite.core.types import Explainable

    class Odd(Explainable):
        notes = ("<script>alert(1)</script>",)

        def summary(self):
            return "a < b"

    html = Odd()._repr_html_()
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
