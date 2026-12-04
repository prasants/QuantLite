"""Chart and report checks, second group (group charts_b).

A chart is correct when the numbers it draws and prints are the numbers of
the data it was given. Each test builds a small input, computes the
statistics independently with numpy, scipy or pandas, reads back what the
figure drew (line data, bar geometry, annotation strings, tick labels) and
compares. Report sections are parsed from their HTML tables.

Where a chart or section uses a legend rather than direct labels, the test
records it in LEGENDS (see the last test) without failing.
"""

from __future__ import annotations

import math
import re
import types

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

LEGENDS: dict[str, bool] = {}


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def texts(ax):
    """Every text string on an axes: text objects and annotations."""
    return [t.get_text() for t in ax.texts]


def bar_heights(ax):
    return np.array([p.get_height() for p in ax.patches])


def bar_widths(ax):
    return np.array([p.get_width() for p in ax.patches])


def pv_series(seed=1, n=300, start="2021-03-15", mu=0.0004, sd=0.01):
    rng = np.random.default_rng(seed)
    r = rng.normal(mu, sd, n)
    idx = pd.bdate_range(start, periods=n + 1)
    pv = pd.Series(100 * np.concatenate([[1.0], np.cumprod(1 + r)]), index=idx)
    return pv, pv.to_numpy()[1:] / pv.to_numpy()[:-1] - 1


@pytest.fixture()
def captured(monkeypatch):
    """Capture the figure a report section would embed as an image."""
    from quantlite.report import sections as S

    figs: list = []

    def fake(fig):
        figs.append(fig)
        return "<img/>"

    monkeypatch.setattr(S, "_make_chart_img", fake)
    return figs


def table_cells(html):
    return re.findall(r"<td>(.*?)</td>", html)


def summary_rows(html):
    return dict(re.findall(r"<tr><td>(.*?)</td><td>(.*?)</td></tr>", html))


def pct(x):
    return f"{x * 100:.2f}%"


# --------------------------------------------------------------------------
# quantlite.report.sections
# --------------------------------------------------------------------------

@pytest.mark.checks("quantlite.report.sections.executive_summary_section")
def test_summary_total_return_vol_drawdown_var_cvar():
    """Total return = V_T/V_0 - 1; vol = sd(ddof=1)*sqrt(252); max drawdown
    from the first value; historical VaR/CVaR at 5% (percentile, tail mean).
    Definitions as in Jorion, Value at Risk, 3rd ed."""
    from quantlite.report.sections import executive_summary_section

    pv, r = pv_series()
    rows = summary_rows(executive_summary_section(pv))
    v = pv.to_numpy()
    assert rows["Total Return"] == pct(v[-1] / v[0] - 1)
    assert rows["Annualised Volatility"] == pct(r.std(ddof=1) * math.sqrt(252))
    assert rows["Maximum Drawdown"] == pct((v / np.maximum.accumulate(v) - 1).min())
    q = np.percentile(r, 5)
    assert rows["VaR (95%)"] == pct(q)
    assert rows["CVaR (95%)"] == pct(r[r <= q].mean())
    assert rows["Annualised Return"] == pct((v[-1] / v[0]) ** (252 / len(r)) - 1)


@pytest.mark.checks("quantlite.report.sections.executive_summary_section")
def test_summary_sharpe_is_mean_over_sd():
    """Sharpe ratio (zero risk-free) = mean(r)/sd(r) * sqrt(freq), Sharpe 1994."""
    from quantlite.report.sections import executive_summary_section

    pv, r = pv_series()
    rows = summary_rows(executive_summary_section(pv))
    expected = r.mean() / r.std(ddof=1) * math.sqrt(252)
    assert float(rows["Sharpe Ratio"]) == pytest.approx(expected, abs=0.005)


@pytest.mark.checks("quantlite.report.sections.executive_summary_section")
def test_summary_sortino():
    """Sortino = mean(r)*252 / (sqrt(mean(min(r,0)^2)) * sqrt(252))."""
    from quantlite.report.sections import executive_summary_section

    pv, r = pv_series()
    rows = summary_rows(executive_summary_section(pv))
    dd = math.sqrt(np.mean(np.minimum(r, 0.0) ** 2)) * math.sqrt(252)
    assert float(rows["Sortino Ratio"]) == pytest.approx(r.mean() * 252 / dd, abs=0.005)


@pytest.mark.checks("quantlite.report.sections.executive_summary_section")
def test_summary_calmar_uses_the_tables_own_annual_return():
    """Calmar = annualised return / |max drawdown| (Young 1991). The ratio
    must be reproducible from the two rows printed in the same table."""
    from quantlite.report.sections import executive_summary_section

    pv, _ = pv_series()
    rows = summary_rows(executive_summary_section(pv))
    ann = float(rows["Annualised Return"].rstrip("%")) / 100
    mdd = float(rows["Maximum Drawdown"].rstrip("%")) / 100
    assert float(rows["Calmar Ratio"]) == pytest.approx(ann / abs(mdd), abs=0.01)


@pytest.mark.checks("quantlite.report.sections.executive_summary_section")
def test_summary_annualisation_follows_the_data_frequency():
    """For monthly values, with freq=12, the annualised volatility is sd * sqrt(12)."""
    from quantlite.report.sections import executive_summary_section

    rng = np.random.default_rng(5)
    r = rng.normal(0.005, 0.04, 60)
    idx = pd.date_range("2016-01-31", periods=61, freq="ME")
    pv = pd.Series(100 * np.concatenate([[1.0], np.cumprod(1 + r)]), index=idx)
    html = executive_summary_section(pv, freq=12)
    rows = summary_rows(html)
    assert rows["Annualised Volatility"] == pct(r.std(ddof=1) * math.sqrt(12))
    assert "12 periods per year" in html
    with pytest.raises(ValueError, match="freq"):
        executive_summary_section(pv, freq=0)


@pytest.mark.checks("quantlite.report.sections.executive_summary_section")
def test_summary_first_period_loss_counts_in_drawdown_and_edge_cases():
    """A fall in the first period is a drawdown from the starting value;
    fewer than two values gives the documented placeholder."""
    from quantlite.report.sections import executive_summary_section

    pv = pd.Series([100.0, 80.0, 82.0, 90.0])
    rows = summary_rows(executive_summary_section(pv))
    assert rows["Maximum Drawdown"] == "-20.00%"
    assert "Insufficient data" in executive_summary_section(pd.Series([100.0]))


@pytest.mark.checks("quantlite.report.sections.risk_section")
def test_risk_section_table_and_chart_lines(captured):
    """Historical VaR(alpha) = alpha-percentile of returns; CVaR = mean of
    returns at or below it. The dashed lines on the histogram sit at the
    table's 95% figures and the histogram is a density (area 1)."""
    from quantlite.report.sections import risk_section

    pv, r = pv_series(seed=2)
    html = risk_section(pv)
    cells = table_cells(html)
    q5, q1 = np.percentile(r, 5), np.percentile(r, 1)
    assert cells == ["95%", pct(q5), pct(r[r <= q5].mean()),
                     "99%", pct(q1), pct(r[r <= q1].mean())]
    ax = captured[0].axes[0]
    xs = sorted(float(ln.get_xdata()[0]) for ln in ax.lines)
    assert xs == pytest.approx(sorted([q5, r[r <= q5].mean()]), abs=1e-12)
    assert float((bar_heights(ax) * bar_widths(ax)).sum()) == pytest.approx(1.0, abs=1e-9)
    LEGENDS["report.risk_section"] = ax.get_legend() is not None
    assert "Insufficient" in risk_section(pd.Series([1.0]))


@pytest.mark.checks("quantlite.report.sections.drawdown_section")
def test_drawdown_section_underwater_line_and_table(captured):
    """Drawdown_t = V_t / max_{s<=t} V_s - 1. The table lists episodes by
    depth: here two episodes of -20% (3 periods under water, 1 to recover)
    and -13.64% (still open)."""
    from quantlite.report.sections import drawdown_section

    v = np.array([100, 90, 95, 80, 100, 110, 99, 99.5, 95, 105.0])
    html = drawdown_section(pd.Series(v))
    ax = captured[0].axes[0]
    assert np.allclose(ax.lines[0].get_ydata(), v / np.maximum.accumulate(v) - 1)
    cells = table_cells(html)
    assert cells[:4] == ["1", "-20.00%", "3 periods", "1 periods"]
    # 95/110 - 1 = -13.636%; the series ends at 105 < 110, so it is open
    assert cells[4:8] == ["2", "-13.64%", "4 periods", "Ongoing"]
    assert "Insufficient" in drawdown_section(pd.Series([1.0]))


@pytest.mark.checks("quantlite.report.sections.drawdown_section")
def test_drawdown_section_first_period_loss(captured):
    """The first value is the first peak, so a first-period loss is plotted
    as a drawdown, and the series has no recovery."""
    from quantlite.report.sections import drawdown_section

    v = np.array([100.0, 90.0, 92.0, 95.0])
    html = drawdown_section(pd.Series(v))
    assert np.allclose(captured[0].axes[0].lines[0].get_ydata(), [0, -0.1, -0.08, -0.05])
    assert "-10.00%" in html and "Ongoing" in html


@pytest.mark.checks("quantlite.report.sections.monthly_returns_section")
def test_monthly_returns_cells_are_month_end_ratios(captured):
    """A monthly return is V(month end)/V(previous month end) - 1, and for the
    first month V(month end)/V(first value) - 1. The heat map cell for each
    month must carry that number in the right column."""
    from quantlite.report.sections import monthly_returns_section

    pv, _ = pv_series(start="2021-03-15", n=300)
    monthly_returns_section(pv)
    ax = captured[0].axes[0]
    me = pv.resample("ME").last()
    # the first month counts from the first value, so it has a cell too
    exp = (me / me.shift(1).fillna(pv.iloc[0]) - 1) * 100
    assert texts(ax) == [f"{x:.1f}%" for x in exp.to_numpy()]
    assert [t.get_text() for t in ax.get_xticklabels()][:12] == [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["2021", "2022"]


@pytest.mark.checks("quantlite.report.sections.monthly_returns_section")
def test_monthly_returns_month_labels_follow_the_calendar(captured):
    """The column for a calendar month must be headed with that month."""
    from quantlite.report.sections import monthly_returns_section

    idx = pd.date_range("2021-03-31", periods=6, freq="ME")
    pv = pd.Series([100, 110, 121, 100, 100, 105.0], index=idx)
    monthly_returns_section(pv)
    ax = captured[0].axes[0]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Apr", "May", "Jun", "Jul", "Aug"]


@pytest.mark.checks("quantlite.report.sections.monthly_returns_section")
def test_monthly_returns_cells_compound_to_the_total(captured):
    """Compounding every monthly cell must give the total return V_T/V_0 - 1
    (the first month counts from the first value, not from month end)."""
    from quantlite.report.sections import monthly_returns_section

    idx = pd.to_datetime(["2021-01-15", "2021-01-29", "2021-02-26", "2021-03-31"])
    pv = pd.Series([100.0, 110.0, 121.0, 133.1], index=idx)
    monthly_returns_section(pv)
    cells = [float(t.rstrip("%")) / 100 for t in texts(captured[0].axes[0])]
    assert np.prod([1 + c for c in cells]) - 1 == pytest.approx(133.1 / 100 - 1, abs=1e-3)


@pytest.mark.checks("quantlite.report.sections.monthly_returns_section")
def test_monthly_returns_needs_dates_and_enough_data():
    """Without a DatetimeIndex, or with a single month, a message is shown."""
    from quantlite.report.sections import monthly_returns_section

    assert "DatetimeIndex required" in monthly_returns_section(pd.Series([1.0, 2.0, 3.0]))
    idx = pd.date_range("2021-01-04", periods=5, freq="B")
    assert "Insufficient data" in monthly_returns_section(pd.Series(np.arange(5.0) + 1, index=idx))


@pytest.mark.checks("quantlite.report.sections.rolling_section")
def test_rolling_section_sharpe_and_vol_lines(captured):
    """Rolling vol = rolling sd(ddof=1) * sqrt(252); rolling Sharpe =
    rolling mean * 252 / rolling vol, over the stated window of returns."""
    from quantlite.report.sections import rolling_section

    pv, r = pv_series(seed=4, n=200)
    rolling_section(pv, window=40)
    axes = captured[0].axes
    roll = pd.Series(r).rolling(40)
    vol = roll.std() * math.sqrt(252)
    sharpe = roll.mean() * 252 / vol
    assert np.allclose(axes[1].lines[0].get_ydata(), vol.to_numpy(), equal_nan=True)
    assert np.allclose(axes[0].lines[0].get_ydata(), sharpe.to_numpy(), equal_nan=True)
    assert "40-Period" in axes[0].get_title()
    assert axes[1].get_ylabel() == "Volatility (ann.)"


@pytest.mark.checks("quantlite.report.sections.rolling_section")
def test_rolling_section_annualisation_follows_the_data_frequency(captured):
    """Annualised rolling volatility on monthly data, with freq=12, is sd * sqrt(12)."""
    from quantlite.report.sections import rolling_section

    rng = np.random.default_rng(5)
    r = rng.normal(0.005, 0.04, 40)
    idx = pd.date_range("2016-01-31", periods=41, freq="ME")
    pv = pd.Series(100 * np.concatenate([[1.0], np.cumprod(1 + r)]), index=idx)
    html = rolling_section(pv, window=12, freq=12)
    vol = pd.Series(r).rolling(12).std() * math.sqrt(12)
    assert np.allclose(captured[0].axes[1].lines[0].get_ydata(), vol.to_numpy(), equal_nan=True)
    assert "12 periods per year" in html


@pytest.mark.checks("quantlite.report.sections.rolling_section")
def test_rolling_section_short_series_message():
    """Fewer returns than the window gives the documented message."""
    from quantlite.report.sections import rolling_section

    pv, _ = pv_series(n=30)
    assert "Insufficient data for rolling window of 63" in rolling_section(pv)


@pytest.mark.checks("quantlite.report.sections.regime_section")
def test_regime_section_table_per_regime():
    """Per regime: count, mean*252, sd(ddof=1)*sqrt(252), and the ratio of
    the two. Labels pair with returns by position."""
    from quantlite.report.sections import regime_section

    pv, r = pv_series(seed=7)
    lab = np.tile([0, 1, 1], 100)
    cells = table_cells(regime_section(pv, regime_labels=lab))
    exp = []
    for k in (0, 1):
        x = r[lab == k]
        m, s = x.mean(), x.std(ddof=1)
        exp += [f"Regime {k}", str(len(x)), pct(m * 252), pct(s * math.sqrt(252)),
                f"{m / s * math.sqrt(252):.2f}"]
    assert cells == exp


@pytest.mark.checks("quantlite.report.sections.regime_section")
def test_regime_section_no_labels_prompt():
    """Without labels the section says how to enable itself."""
    from quantlite.report.sections import regime_section

    pv, _ = pv_series(seed=7)
    assert "No regime labels provided" in regime_section(pv)


@pytest.mark.checks("quantlite.report.sections.regime_section")
def test_regime_section_rejects_labels_of_the_wrong_length():
    """A label array that does not match the returns is an input error."""
    from quantlite.report.sections import regime_section

    pv, _ = pv_series(seed=7)
    with pytest.raises(ValueError):
        regime_section(pv, regime_labels=np.zeros(100, dtype=int))
    with pytest.raises(ValueError, match="one per portfolio value"):
        regime_section(pv, regime_labels=np.zeros(302, dtype=int))


@pytest.mark.checks("quantlite.report.sections.regime_section")
@pytest.mark.checks("quantlite.report.tearsheet.tearsheet")
def test_tearsheet_regime_labels_pair_with_same_dated_returns(tmp_path):
    """Label[t] = 1 on the dates whose own return is negative. The regime-1
    row must then show a negative annual return (same-date pairing). The other
    convention, the label as the information set for the next return, would
    give the opposite and is the one the code applies."""
    from quantlite.report.tearsheet import tearsheet

    pv, r = pv_series(seed=11, n=400, start="2020-01-02")
    lab = np.r_[0, (r < 0).astype(int)]
    res = types.SimpleNamespace(portfolio_value=pv, regime_labels=lab)
    html = tearsheet(res, save=str(tmp_path / "t.html"), sections=["regimes"])
    cells = table_cells(html)
    i = cells.index("Regime 1")
    assert float(cells[i + 2].rstrip("%")) < 0


@pytest.mark.checks("quantlite.report.sections.regime_section")
@pytest.mark.checks("quantlite.report.sections.executive_summary_section")
def test_regime_return_column_says_it_is_the_arithmetic_mean():
    """The regime table prints the arithmetic mean return times freq, the
    summary prints the compound annual return. They are different
    quantities, so the column is headed to say which it is, and with one
    regime spanning the sample it equals mean * 252 of the returns."""
    from quantlite.report.sections import regime_section

    pv, r = pv_series(seed=1)
    html = regime_section(pv, regime_labels=np.zeros(300, dtype=int))
    assert "Mean Return (Arithmetic, Annualised)" in html
    assert table_cells(html)[2] == pct(r.mean() * 252)
    assert "252 periods per year" in html


@pytest.mark.checks("quantlite.report.sections.factor_section")
def test_factor_section_is_a_placeholder():
    """The factor section carries no numbers: it says what is needed."""
    from quantlite.report.sections import factor_section

    html = factor_section(title="Factor Exposure")
    assert "<h2>Factor Exposure</h2>" in html and "placeholder" in html
    assert not re.search(r"\d+\.\d+%", html)


@pytest.mark.checks("quantlite.report.sections.stress_section")
def test_stress_section_covid_window(captured):
    """A portfolio replayed through the COVID window (2020-02-19 close to
    2020-03-23): return = prod(1+r) - 1 over the dates after the start up to
    the end; worst fall = min of V/max(V) - 1 on the path that starts at 1."""
    from quantlite.report.sections import stress_section

    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2019-06-03", "2021-06-30")
    pv = pd.Series(100 * np.cumprod(1 + rng.normal(0.0003, 0.012, len(idx))), index=idx)
    html = stress_section(portfolio_value=pv)
    ret = pv.pct_change().iloc[1:]
    w = ret[(ret.index > "2020-02-19") & (ret.index <= "2020-03-23")]
    g = np.concatenate([[1.0], (1 + w).cumprod().to_numpy()])
    fall = (g / np.maximum.accumulate(g) - 1).min()
    cells = table_cells(html)
    assert cells[0] == "COVID crash"
    assert cells[1] == "2020-02-19 to 2020-03-23"
    assert cells[2] == pct(g[-1] - 1)
    assert cells[3] == pct(fall)
    assert texts(captured[0].axes[0]) == [f"  {-fall:.1%}"]


@pytest.mark.checks("quantlite.report.sections.stress_section")
def test_stress_section_messages():
    """No value series, no dates, or no crisis in range each get a message."""
    from quantlite.report.sections import stress_section

    assert "Pass the portfolio's value series" in stress_section()
    assert "no dates" in stress_section(portfolio_value=pd.Series([1.0, 1.1, 1.2]))
    idx = pd.bdate_range("2012-01-02", periods=50)
    html = stress_section(portfolio_value=pd.Series(np.linspace(100, 110, 50), index=idx))
    assert "<table" not in html and "None of the catalogued crises" in html


# --------------------------------------------------------------------------
# quantlite.report.html_renderer, pdf_renderer, tearsheet
# --------------------------------------------------------------------------

@pytest.mark.checks("quantlite.report.html_renderer.render_html")
def test_render_html_assembles_title_commentary_and_sections_in_order():
    """The document carries the title twice (head and h1), the commentary
    block only when given, and the fragments in the order supplied."""
    from quantlite.report.html_renderer import render_html

    html = render_html(["<p>first</p>", "<p>second</p>"], title="Quarterly Book",
                       commentary="Held up well.")
    assert html.startswith("<!DOCTYPE html>")
    assert "<title>Quarterly Book</title>" in html and "<h1>Quarterly Book</h1>" in html
    assert '<div class="commentary">Held up well.</div>' in html
    assert html.index("<p>first</p>") < html.index("<p>second</p>")
    assert 'class="commentary"' in html.split("</style>")[1]
    bare = render_html([])
    assert "<title>Portfolio Tearsheet</title>" in bare
    assert 'class="commentary"' not in bare.split("</style>")[1]


@pytest.mark.checks("quantlite.report.html_renderer.render_html")
def test_render_html_escapes_title_and_commentary():
    """Title and commentary are text, not markup."""
    from quantlite.report.html_renderer import render_html

    html = render_html([], title="A & B <i>", commentary="<script>x</script>")
    assert "<title>A &amp; B &lt;i&gt;</title>" in html
    assert "<script>x</script>" not in html and "&lt;script&gt;x&lt;/script&gt;" in html


@pytest.mark.checks("quantlite.report.pdf_renderer.render_pdf")
def test_render_pdf_without_weasyprint_writes_a_placeholder(tmp_path, monkeypatch):
    """When weasyprint (or its pango library) is missing, the function
    writes a one-page matplotlib PDF carrying an install notice and no
    report content (behaviour as stated in its docstring)."""
    from quantlite.report import pdf_renderer

    monkeypatch.setattr(pdf_renderer, "_weasyprint_available", lambda: False)
    out = tmp_path / "t.pdf"
    with pytest.warns(UserWarning, match="placeholder"):
        pdf_renderer.render_pdf("<html><body>Total Return 12.34%</body></html>", str(out))
    data = out.read_bytes()
    assert data.startswith(b"%PDF")
    assert b"12.34" not in data
    assert data.count(b"/Type /Page\n") + data.count(b"/Type /Page ") >= 1


@pytest.mark.checks("quantlite.report.pdf_renderer.render_pdf")
def test_render_pdf_without_weasyprint_tells_the_caller(tmp_path, monkeypatch):
    """A caller who asked for a PDF report must be told when the file is
    not the report: an exception or a warning is expected."""
    import warnings

    from quantlite.report import pdf_renderer

    monkeypatch.setattr(pdf_renderer, "_weasyprint_available", lambda: False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match=r"placeholder.*\.html"):
            pdf_renderer.render_pdf("<html></html>", str(tmp_path / "t.pdf"))
    # the page carries the same sentence as the warning
    assert (tmp_path / "t.pdf").read_bytes().startswith(b"%PDF")


@pytest.mark.checks("quantlite.report.pdf_renderer.render_pdf")
@pytest.mark.checks("quantlite.report.tearsheet.tearsheet")
def test_render_pdf_real_environment_tells_the_caller(tmp_path):
    """A caller asking for a PDF report must be told when the system library
    is missing: an exception or a warning is expected."""
    import warnings

    try:
        import weasyprint  # noqa: F401
        pytest.skip("weasyprint works here; the missing-library case cannot be seen")
    except (ImportError, OSError):
        pass
    from quantlite.report.pdf_renderer import render_pdf

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="placeholder"):
            render_pdf("<html></html>", str(tmp_path / "t.pdf"))


@pytest.mark.checks("quantlite.report.pdf_renderer.render_pdf")
def test_render_pdf_probe_treats_oserror_as_unavailable(monkeypatch):
    """weasyprint installed but its native libraries missing raises OSError
    on import; that must read as 'not available'."""
    import importlib

    from quantlite.report import pdf_renderer

    def boom(name):
        raise OSError("cannot load library 'libpango-1.0-0'")

    monkeypatch.setattr(importlib, "import_module", boom)
    assert pdf_renderer._weasyprint_available() is False


@pytest.fixture()
def bt_result():
    pv, _ = pv_series(seed=11, n=400, start="2020-01-02")
    labels = np.tile([0, 0, 1, 1], 101)[:401]
    return types.SimpleNamespace(portfolio_value=pv, regime_labels=labels)


@pytest.mark.checks("quantlite.report.tearsheet.tearsheet")
def test_tearsheet_end_to_end_numbers_and_file(tmp_path, bt_result):
    """The default tearsheet writes the HTML it returns, with the summary
    figures equal to an independent computation from the value series, the
    sections in the documented order, and no factor section."""
    from quantlite.report.tearsheet import tearsheet

    out = tmp_path / "t.html"
    html = tearsheet(bt_result, save=str(out), title="Test Book", commentary="Note.")
    assert out.read_text(encoding="utf-8") == html
    v = bt_result.portfolio_value.to_numpy()
    r = v[1:] / v[:-1] - 1
    rows = summary_rows(html)
    assert rows["Total Return"] == pct(v[-1] / v[0] - 1)
    assert rows["Annualised Volatility"] == pct(r.std(ddof=1) * math.sqrt(252))
    ids = re.findall(r'<div class="section" id="(\w+)"', html)
    assert ids == ["summary", "risk", "drawdown", "monthly", "rolling", "regimes", "stress"]
    assert "Test Book" in html and "Note." in html
    lab = np.asarray(bt_result.regime_labels)[1:]  # same-date pairing
    x = r[lab == 1]
    assert pct(x.mean() * 252) in html


@pytest.mark.checks("quantlite.report.tearsheet.tearsheet")
def test_tearsheet_freq_reaches_every_annualised_figure(tmp_path):
    """freq=12 gives sd * sqrt(12) and the report says 12 periods per year;
    freq below 1 is an error."""
    from quantlite.report.tearsheet import tearsheet

    rng = np.random.default_rng(5)
    r = rng.normal(0.005, 0.04, 60)
    idx = pd.date_range("2016-01-31", periods=61, freq="ME")
    pv = pd.Series(100 * np.concatenate([[1.0], np.cumprod(1 + r)]), index=idx)
    res = types.SimpleNamespace(portfolio_value=pv, regime_labels=np.tile([0, 1], 30))
    html = tearsheet(res, save=str(tmp_path / "m.html"), freq=12,
                     sections=["summary", "regimes"])
    assert summary_rows(html)["Annualised Volatility"] == pct(r.std(ddof=1) * math.sqrt(12))
    assert html.count("12 periods per year") == 2
    with pytest.raises(ValueError, match="freq"):
        tearsheet(res, save=str(tmp_path / "z.html"), freq=0)


@pytest.mark.checks("quantlite.report.tearsheet.tearsheet")
def test_tearsheet_section_selection_and_unknown_section(tmp_path, bt_result):
    """Only the named sections appear; an unknown name raises ValueError."""
    from quantlite.report.tearsheet import tearsheet

    html = tearsheet(bt_result, save=str(tmp_path / "a.html"), sections=["summary", "factors"])
    assert re.findall(r'<div class="section" id="(\w+)"', html) == ["summary", "factors"]
    with pytest.raises(ValueError, match="Unknown sections"):
        tearsheet(bt_result, save=str(tmp_path / "b.html"), sections=["summary", "nonsense"])
    assert not (tmp_path / "b.html").exists()


@pytest.mark.checks("quantlite.report.tearsheet.tearsheet")
def test_tearsheet_pdf_path_returns_html_and_writes_a_pdf(tmp_path, bt_result, monkeypatch):
    """A .pdf target writes a PDF file and still returns the HTML string."""
    from quantlite.report import pdf_renderer
    from quantlite.report.tearsheet import tearsheet

    monkeypatch.setattr(pdf_renderer, "_weasyprint_available", lambda: False)
    out = tmp_path / "t.pdf"
    html = tearsheet(bt_result, save=str(out), sections=["summary"])
    assert out.read_bytes().startswith(b"%PDF") and html.startswith("<!DOCTYPE html>")


# --------------------------------------------------------------------------
# quantlite.visualisation
# --------------------------------------------------------------------------

@pytest.fixture()
def quiet_show(monkeypatch):
    """plt.show() under Agg only warns; make it a no-op so figures stay readable."""
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)


@pytest.mark.checks("quantlite.visualisation.plot_time_series")
def test_plot_time_series_lines_are_the_data(quiet_show):
    """Each column and each indicator is drawn with its own values, the
    indicators dashed; a bare Series is named 'Main Series'."""
    from quantlite.visualisation import plot_time_series

    idx = pd.bdate_range("2021-01-04", periods=6)
    s = pd.Series([1.0, 2.0, 4.0, 3.0, 5.0, 6.0], index=idx)
    ind = pd.Series([1.5, 2.5, 3.5, 3.5, 4.5, 5.5], index=idx)
    plot_time_series(s, title="T", indicators={"avg": ind})
    ax = plt.gcf().axes[0]
    assert [ln.get_label() for ln in ax.lines] == ["Main Series", "avg"]
    assert np.allclose(ax.lines[0].get_ydata(), s.to_numpy())
    assert np.allclose(ax.lines[1].get_ydata(), ind.to_numpy())
    assert ax.lines[1].get_linestyle() == "--" and ax.get_title() == "T"
    LEGENDS["visualisation.plot_time_series"] = ax.get_legend() is not None


@pytest.mark.checks("quantlite.visualisation.plot_ohlc")
def test_plot_ohlc_hands_the_frame_to_mplfinance_and_validates(monkeypatch):
    """Behaviour only (the drawing is mplfinance's): the frame, chart type
    and title reach mpf.plot unchanged, volume is shown only when a Volume
    column exists, and missing OHLC columns raise ValueError."""
    mpf = pytest.importorskip("mplfinance")
    from quantlite.visualisation import plot_ohlc

    calls = []
    monkeypatch.setattr(mpf, "plot", lambda df, **kw: calls.append((df, kw)))
    idx = pd.bdate_range("2021-01-04", periods=3)
    df = pd.DataFrame({"Open": [1, 2, 3.0], "High": [2, 3, 4.0], "Low": [0.5, 1, 2.0],
                       "Close": [1.5, 2.5, 3.5]}, index=idx)
    plot_ohlc(df, title="C", type="ohlc", volume=True)
    assert calls[0][0] is df and calls[0][1]["type"] == "ohlc"
    assert calls[0][1]["title"] == "C" and calls[0][1]["volume"] is False
    df2 = df.assign(Volume=[10, 20, 30])
    plot_ohlc(df2)
    assert calls[1][1]["volume"] is True
    with pytest.raises(ValueError, match="Open, High, Low, Close"):
        plot_ohlc(df.drop(columns="Low"))


@pytest.mark.checks("quantlite.visualisation.plot_return_distribution")
def test_plot_return_distribution_is_a_density_and_drops_nans(quiet_show):
    """The histogram is a density (bar areas sum to 1) of the non-missing
    returns, and the KDE line integrates to about 1 (Silverman-type
    gaussian KDE, scipy)."""
    from quantlite.visualisation import plot_return_distribution

    rng = np.random.default_rng(2)
    r = rng.normal(0.0, 0.01, 400)
    r[5] = np.nan
    plot_return_distribution(r, bins=20)
    ax = plt.gcf().axes[0]
    area = float((bar_heights(ax) * bar_widths(ax)).sum())
    assert area == pytest.approx(1.0, abs=1e-9)
    clean = r[~np.isnan(r)]
    counts, _ = np.histogram(clean, bins=20, density=True)
    assert np.allclose(sorted(bar_heights(ax)), sorted(counts))
    x, y = ax.lines[0].get_data()
    assert np.trapezoid(y, x) == pytest.approx(1.0, abs=0.05)  # KDE tails are cut at the plot range
    LEGENDS["visualisation.plot_return_distribution"] = ax.get_legend() is not None


@pytest.mark.checks("quantlite.visualisation.plot_equity_curve")
def test_plot_equity_curve_line_and_drawdown_shading(quiet_show):
    """The line is the series. The red shading lies between the running
    peak (max of values so far, starting at the first value) and the value,
    on the periods where the value is below the peak."""
    from quantlite.visualisation import plot_equity_curve

    v = np.array([100, 90, 95, 80, 100, 110, 99, 120.0])
    plot_equity_curve(v, drawdowns=True)
    ax = plt.gcf().axes[0]
    assert np.allclose(ax.lines[0].get_ydata(), v)
    paths = ax.collections[0].get_paths()
    ys = [sorted(set(p.vertices[:, 1].round(6))) for p in paths]
    assert ys == [[80.0, 90.0, 95.0, 100.0], [99.0, 110.0]]
    plot_equity_curve(v, drawdowns=False)
    assert len(plt.gcf().axes[0].collections) == 0


@pytest.mark.checks("quantlite.visualisation.plot_equity_curve")
def test_plot_equity_curve_first_period_loss_is_shaded(quiet_show):
    """A loss in the first period is a drawdown from the first value."""
    from quantlite.visualisation import plot_equity_curve

    plot_equity_curve([100.0, 80.0, 85.0], drawdowns=True)
    ax = plt.gcf().axes[0]
    assert len(ax.collections[0].get_paths()) == 1
    ys = ax.collections[0].get_paths()[0].vertices[:, 1].round(6)
    assert sorted(set(ys)) == [80.0, 85.0, 100.0]


@pytest.mark.checks("quantlite.visualisation.plot_multiple_equity_curves")
def test_plot_multiple_equity_curves_rolling_sharpe_values(quiet_show):
    """Lines are the curves sorted by date; the second panel is the rolling
    mean over the rolling standard deviation (ddof=1) of simple returns over
    the window, times sqrt(freq) (annualised)."""
    from quantlite.visualisation import plot_multiple_equity_curves

    rng = np.random.default_rng(0)
    a = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 60)),
                  index=pd.bdate_range("2021-01-01", periods=60))
    plot_multiple_equity_curves({"a": a.iloc[::-1]}, rolling_sharpe=True, window=10, freq=52)
    f = plt.gcf()
    assert np.allclose(f.axes[0].lines[0].get_ydata(), a.to_numpy())
    r = a.pct_change().dropna()
    exp = (r.rolling(10).mean() / r.rolling(10).std() * math.sqrt(52)).to_numpy()
    assert np.allclose(f.axes[1].lines[0].get_ydata(), exp, atol=1e-9, equal_nan=True)
    assert f.axes[1].get_ylabel() == "rolling Sharpe (annualised)"
    LEGENDS["visualisation.plot_multiple_equity_curves"] = f.axes[0].get_legend() is not None


@pytest.mark.checks("quantlite.visualisation.plot_multiple_equity_curves")
def test_plot_multiple_equity_curves_zero_volatility_window_is_undefined(quiet_show):
    """Sharpe = mean/sd is undefined when sd = 0; no number should be drawn."""
    from quantlite.visualisation import plot_multiple_equity_curves

    const = pd.Series(100 * 1.001 ** np.arange(40), index=pd.bdate_range("2021-01-01", periods=40))
    plot_multiple_equity_curves({"c": const}, rolling_sharpe=True, window=10)
    y = plt.gcf().axes[1].lines[0].get_ydata()
    assert not np.any(np.abs(y[np.isfinite(y)]) > 1e3)
    assert np.isnan(y).all()


# --------------------------------------------------------------------------
# quantlite.viz.theme
# --------------------------------------------------------------------------

@pytest.mark.checks("quantlite.viz.theme.require_matplotlib")
def test_require_matplotlib_accepts_only_matplotlib():
    """'matplotlib' passes silently; any other backend raises ValueError
    naming the backend and the removal."""
    from quantlite.viz.theme import require_matplotlib

    assert require_matplotlib("matplotlib") is None
    with pytest.raises(ValueError, match="plotly"):
        require_matplotlib("plotly")
    with pytest.raises(ValueError):
        require_matplotlib("Matplotlib")


@pytest.mark.checks("quantlite.viz.theme.apply_few_theme")
def test_apply_few_theme_sets_the_documented_rcparams():
    """No top or right spine, horizontal grid only, no legend frame, the
    documented grey grid colour (as stated in the module docstring)."""
    import matplotlib as mpl

    from quantlite.viz.theme import FEW_PALETTE, apply_few_theme

    with mpl.rc_context():
        apply_few_theme()
        assert mpl.rcParams["axes.spines.top"] is False
        assert mpl.rcParams["axes.spines.right"] is False
        assert mpl.rcParams["axes.grid"] is True and mpl.rcParams["axes.grid.axis"] == "y"
        assert mpl.rcParams["grid.color"] == FEW_PALETTE["grey_light"]
        assert mpl.rcParams["legend.frameon"] is False


@pytest.mark.checks("quantlite.viz.theme.few_figure")
def test_few_figure_single_panel_default_size():
    """One panel returns (Figure, Axes) of the documented default size
    (4.5*ncols + 1, 3.5*nrows + 0.5) inches."""
    from matplotlib.axes import Axes

    from quantlite.viz.theme import few_figure

    fig, ax = few_figure()
    assert isinstance(ax, Axes)
    assert tuple(fig.get_size_inches()) == pytest.approx((5.5, 4.0))


@pytest.mark.checks("quantlite.viz.theme.few_figure")
def test_few_figure_grid_returns_array_and_explicit_size():
    """A grid returns an ndarray of Axes exactly as plt.subplots does; an
    explicit figsize overrides the default."""
    from quantlite.viz.theme import few_figure

    fig, axes = few_figure(nrows=2, ncols=3)
    assert isinstance(axes, np.ndarray) and axes.shape == (2, 3)
    assert tuple(fig.get_size_inches()) == pytest.approx((4.5 * 3 + 1, 3.5 * 2 + 0.5))
    fig2, ax2 = few_figure(figsize=(3, 2))
    assert tuple(fig2.get_size_inches()) == pytest.approx((3.0, 2.0))


@pytest.mark.checks("quantlite.viz.theme.few_figure")
def test_few_figure_rejects_invalid_grid():
    """Zero panels is an error from matplotlib, not a silent empty figure."""
    from quantlite.viz.theme import few_figure

    with pytest.raises(ValueError):
        few_figure(nrows=0)


@pytest.mark.checks("quantlite.viz.theme.direct_label")
def test_direct_label_places_text_at_the_point():
    """The label is an annotation at (x, y) with the given text, grey_dark by
    default, with the alignment asked for."""
    from quantlite.viz.theme import FEW_PALETTE, direct_label

    fig, ax = plt.subplots()
    direct_label(ax, 2.5, -1.25, "hello")
    direct_label(ax, 1.0, 1.0, "right", colour="#ff0000", ha="right", va="top")
    a, b = ax.texts
    assert a.get_text() == "hello" and a.xy == (2.5, -1.25)
    assert matplotlib.colors.to_hex(a.get_color()).lower() == FEW_PALETTE["grey_dark"].lower()
    assert b.get_ha() == "right" and b.get_va() == "top"
    assert matplotlib.colors.to_hex(b.get_color()) == "#ff0000"


@pytest.mark.checks("quantlite.viz.theme.sparkline")
def test_sparkline_draws_values_and_marks_the_last():
    """The line is the values; a dot sits at (n-1, last); the axes are off
    and the x range is exactly 0 to n-1."""
    from quantlite.viz.theme import sparkline

    fig, ax = plt.subplots()
    vals = [3.0, 1.0, 4.0, 1.5, 9.0]
    sparkline(ax, vals)
    assert np.allclose(ax.lines[0].get_ydata(), vals)
    assert ax.lines[1].get_xdata()[0] == 4 and ax.lines[1].get_ydata()[0] == 9.0
    assert ax.get_xlim() == (0, 4) and not ax.axison
    with pytest.raises(IndexError):
        sparkline(plt.subplots()[1], [])


@pytest.mark.checks("quantlite.viz.theme.bullet_graph")
def test_bullet_graph_bars_target_and_limits():
    """Three grey bands (widest first, drawn from 0), a value bar of exactly
    the value, a target rule at the target, and x range 0 to 1.05*max range."""
    from quantlite.viz.theme import bullet_graph

    fig, ax = plt.subplots()
    bullet_graph(ax, value=7.5, target=8.0, ranges=[6.0, 9.0, 12.0], label="Metric")
    assert list(bar_widths(ax)) == [12.0, 9.0, 6.0, 7.5]
    assert ax.lines[0].get_xdata()[0] == 8.0
    assert ax.get_xlim() == pytest.approx((0, 12.6))
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Metric"]
    fig2, ax2 = plt.subplots()
    bullet_graph(ax2, value=7.5, target=8.0, ranges=[12.0, 6.0, 9.0])  # unsorted ranges
    assert list(bar_widths(ax2))[:3] == [12.0, 9.0, 6.0]


# --------------------------------------------------------------------------
# quantlite.viz.portfolio
# --------------------------------------------------------------------------

@pytest.fixture()
def three_assets():
    rng = np.random.default_rng(42)
    n = 252
    dates = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"A": rng.normal(0.0005, 0.01, n), "B": rng.normal(0.0003, 0.015, n),
                         "C": rng.normal(0.0004, 0.008, n)}, index=dates)


@pytest.fixture()
def bt(three_assets):
    from quantlite.backtesting.engine import run_backtest

    prices = (1 + three_assets).cumprod() * 100
    labels = np.r_[np.zeros(126, dtype=int), np.ones(126, dtype=int)]
    return run_backtest(prices, lambda ctx: {"A": 0.4, "B": 0.3, "C": 0.3}, regime_labels=labels)


def _ann(w, mu, cov, freq=252):
    return (1 + w @ mu) ** freq - 1, math.sqrt(w @ cov @ w) * math.sqrt(freq)


@pytest.mark.checks("quantlite.viz.portfolio.plot_efficient_frontier")
def test_efficient_frontier_points_are_portfolio_mean_and_volatility(three_assets):
    """A portfolio with weights w has mean w'mu and variance w'Sigma w
    (Markowitz 1952). The grey cloud, the minimum-variance point and the
    maximum-Sharpe point must sit at those values, annualised by compounding
    the mean and scaling the volatility by sqrt(252). The minimum-variance
    weights are the closed form Sigma^-1 1 / (1' Sigma^-1 1) (interior here)."""
    from quantlite.viz.portfolio import plot_efficient_frontier

    mu = three_assets.mean().to_numpy()
    cov = three_assets.cov().to_numpy()
    fig, ax = plot_efficient_frontier(three_assets, n_portfolios=30)
    cloud = ax.collections[0].get_offsets()
    assert len(cloud) == 30
    rng = np.random.default_rng(42)
    for k in range(5):
        w = rng.random(3)
        w /= w.sum()
        ret, vol = _ann(w, mu, cov)
        assert np.allclose(cloud[k], [vol, ret], atol=1e-12, rtol=0)
    w_mv = np.linalg.solve(cov, np.ones(3))
    w_mv /= w_mv.sum()
    assert (w_mv > 0).all()
    ret, vol = _ann(w_mv, mu, cov)
    # SLSQP stops at a tolerance, so the optimiser's weights differ from the closed form by ~1e-7
    assert np.allclose(ax.collections[1].get_offsets()[0], [vol, ret], atol=1e-4, rtol=0)
    assert texts(ax) == ["Min Variance", texts(ax)[1]]


@pytest.mark.checks("quantlite.viz.portfolio.plot_efficient_frontier")
def test_efficient_frontier_max_sharpe_label_reads_the_point(three_assets):
    """The orange point's label prints the Sharpe ratio of the marked weights,
    (w'mu - rf/252) / sqrt(w' Sigma w) * sqrt(252), to two decimals."""
    from quantlite.portfolio.optimisation import max_sharpe_weights
    from quantlite.viz.portfolio import plot_efficient_frontier

    mu = three_assets.mean().to_numpy()
    cov = three_assets.cov().to_numpy()
    for rf in (0.0, 0.02):
        fig, ax = plot_efficient_frontier(three_assets, n_portfolios=10, risk_free_rate=rf)
        w = np.array(list(max_sharpe_weights(three_assets, risk_free_rate=rf).weights.values()))
        expected = (w @ mu - rf / 252) / math.sqrt(w @ cov @ w) * math.sqrt(252)
        shown = float(re.search(r"\(([-\d.]+)\)", texts(ax)[1]).group(1))
        assert shown == pytest.approx(expected, abs=0.0051)


@pytest.mark.checks("quantlite.viz.portfolio.plot_efficient_frontier")
def test_efficient_frontier_max_sharpe_label_is_the_best_sharpe_on_the_chart(three_assets):
    """No portfolio may beat 'Max Sharpe' on the measure the label prints, the
    Sharpe ratio of its weights; compared with 3000 portfolios from the simplex."""
    from quantlite.viz.portfolio import plot_efficient_frontier

    mu = three_assets.mean().to_numpy()
    cov = three_assets.cov().to_numpy()
    W = np.random.default_rng(0).dirichlet(np.ones(3) * 0.3, size=3000)
    fig, ax = plot_efficient_frontier(three_assets, n_portfolios=10)
    shown = float(re.search(r"\(([-\d.]+)\)", texts(ax)[1]).group(1))
    best = max((w @ mu) / math.sqrt(w @ cov @ w) * math.sqrt(252) for w in W)
    assert shown >= round(best, 2) - 0.0051


@pytest.mark.checks("quantlite.viz.portfolio.plot_efficient_frontier")
def test_efficient_frontier_label_is_the_sharpe_ratio_of_the_point(three_assets):
    """Sharpe = (annualised mean excess return)/(annualised sd), mean*252 for
    the arithmetic annualisation (Sharpe 1994). Weights are taken from the
    library's optimiser; the ratio is computed here from mu and Sigma."""
    from quantlite.portfolio.optimisation import max_sharpe_weights
    from quantlite.viz.portfolio import plot_efficient_frontier

    mu = three_assets.mean().to_numpy()
    cov = three_assets.cov().to_numpy()
    w = np.array(list(max_sharpe_weights(three_assets).weights.values()))
    expected = (w @ mu * 252) / (math.sqrt(w @ cov @ w) * math.sqrt(252))
    fig, ax = plot_efficient_frontier(three_assets, n_portfolios=10)
    shown = float(re.search(r"\(([-\d.]+)\)", texts(ax)[1]).group(1))
    assert shown == pytest.approx(expected, abs=0.005)


@pytest.mark.checks("quantlite.viz.portfolio.plot_efficient_frontier")
def test_efficient_frontier_draws_a_frontier(three_assets):
    """The efficient frontier is the upper boundary of attainable
    (volatility, return) pairs (Markowitz 1952); the chart is titled so and
    its docstring says the line is drawn."""
    from quantlite.viz.portfolio import plot_efficient_frontier

    fig, ax = plot_efficient_frontier(three_assets, n_portfolios=10)
    assert len(ax.lines) >= 1
    vols, rets = ax.lines[0].get_data()
    assert len(vols) >= 10
    # upper boundary: no random portfolio lies above the line at its volatility
    cloud = ax.collections[0].get_offsets()
    order = np.argsort(vols)
    line_at = np.interp(cloud[:, 0], vols[order], np.asarray(rets)[order])
    inside = (cloud[:, 0] >= vols.min()) & (cloud[:, 0] <= vols.max())
    assert (cloud[inside, 1] <= line_at[inside] + 2e-3).all()


@pytest.mark.checks("quantlite.viz.portfolio.plot_efficient_frontier")
def test_efficient_frontier_rejects_other_backends(three_assets):
    """Any backend but matplotlib raises ValueError."""
    from quantlite.viz.portfolio import plot_efficient_frontier

    with pytest.raises(ValueError, match="plotly"):
        plot_efficient_frontier(three_assets, backend="plotly")


@pytest.mark.checks("quantlite.viz.portfolio.plot_weights_over_time")
def test_weights_over_time_stack_is_the_cumulative_weights():
    """A stacked area's k-th upper edge is the sum of the first k weights.
    Assets above 10% at the middle date are labelled at the middle of their
    band."""
    from quantlite.viz.portfolio import plot_weights_over_time

    idx = pd.bdate_range("2021-01-04", periods=5)
    w = pd.DataFrame({"A": [0.5, 0.4, 0.3, 0.2, 0.1], "B": [0.3, 0.3, 0.3, 0.3, 0.3],
                      "C": [0.2, 0.3, 0.4, 0.5, 0.6]}, index=idx)
    fig, ax = plot_weights_over_time(types.SimpleNamespace(weights_over_time=w))
    cum = w.cumsum(axis=1).to_numpy()
    for k, poly in enumerate(ax.collections):
        v = poly.get_paths()[0].vertices
        top = pd.Series(v[:, 1]).groupby(v[:, 0].round(6)).max().to_numpy()
        assert np.allclose(top, cum[:, k])
    # middle date is index 2: weights 0.3, 0.3, 0.4 -> bands centred at 0.15, 0.45, 0.8
    ys = {t.get_text(): t.xy[1] for t in ax.texts}
    assert ys == pytest.approx({"A": 0.15, "B": 0.45, "C": 0.8})
    assert ax.get_ylim() == (0, 1)


@pytest.mark.checks("quantlite.viz.portfolio.plot_monthly_returns")
def test_viz_monthly_returns_cells(three_assets):
    """Cell (year, month) = V(month end)/V(previous month end) - 1 (for the
    first month, from the first value), printed as a percentage with one decimal."""
    from quantlite.viz.portfolio import plot_monthly_returns

    pv, _ = pv_series(start="2020-01-02", n=300)
    fig, ax = plot_monthly_returns(types.SimpleNamespace(portfolio_value=pv))
    ends = pv.resample("ME").last()
    me = ends / ends.shift(1).fillna(pv.iloc[0]) - 1  # the first month counts from the first value
    assert texts(ax) == [f"{x:.1%}" for x in me.to_numpy()]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["2020", "2021"]
    empty = types.SimpleNamespace(portfolio_value=pd.Series([], dtype=float,
                                                            index=pd.DatetimeIndex([])))
    fig2, ax2 = plot_monthly_returns(empty)
    assert texts(ax2) == ["Insufficient data"]


@pytest.mark.checks("quantlite.viz.portfolio.plot_monthly_returns")
def test_viz_monthly_returns_cells_compound_to_total():
    """Compounding the monthly cells gives the total return V_T/V_0 - 1."""
    from quantlite.viz.portfolio import plot_monthly_returns

    idx = pd.to_datetime(["2021-01-15", "2021-01-29", "2021-02-26", "2021-03-31"])
    pv = pd.Series([100.0, 110.0, 121.0, 133.1], index=idx)
    fig, ax = plot_monthly_returns(types.SimpleNamespace(portfolio_value=pv))
    cells = [float(t.rstrip("%")) / 100 for t in texts(ax)]
    assert np.prod([1 + c for c in cells]) - 1 == pytest.approx(0.331, abs=2e-3)


@pytest.mark.checks("quantlite.viz.portfolio.plot_backtest_summary")
def test_backtest_summary_prints_the_results_figures_and_curves(bt):
    """The caption prints total return, Sharpe and max drawdown from the
    result's metrics; the first panel is the portfolio value, the second the
    result's drawdown series, which must equal V/peak - 1 from the first value."""
    from quantlite.viz.portfolio import plot_backtest_summary

    fig, axes = plot_backtest_summary(bt)
    pv = bt.portfolio_value.to_numpy()
    m = bt.metrics
    # the starting capital is the first peak, so a fall in the first period counts
    peak = np.maximum.accumulate(np.r_[m["initial_capital"], pv])[1:]
    dd = pv / peak - 1
    assert texts(axes[0]) == [f"Return: {m['total_return']:.1%}  Sharpe: "
                              f"{m['sharpe_ratio']:.2f}  Max DD: {m['max_drawdown']:.1%}"]
    assert np.allclose(axes[0].lines[0].get_ydata(), pv)
    assert np.allclose(axes[1].lines[0].get_ydata()[1:], dd[1:], atol=1e-12)
    assert axes[1].lines[0].get_ydata()[0] == bt.drawdown_series.iloc[0]
    assert m["max_drawdown"] == pytest.approx(dd.min(), abs=1e-12)
    assert m["total_return"] == pytest.approx(pv[-1] / m["initial_capital"] - 1, abs=1e-9)
    assert axes[2].get_ylim() == (0, 1)


@pytest.mark.checks("quantlite.viz.portfolio.plot_backtest_summary")
def test_backtest_summary_first_period_drawdown_includes_setup_costs(bt):
    """A fall below the starting capital in the first period is a drawdown."""
    from quantlite.viz.portfolio import plot_backtest_summary

    fig, axes = plot_backtest_summary(bt)
    first_value = bt.portfolio_value.iloc[0]
    expected = first_value / bt.metrics["initial_capital"] - 1
    assert expected < 0
    assert axes[1].lines[0].get_ydata()[0] == pytest.approx(expected, abs=1e-12)


@pytest.mark.checks("quantlite.viz.portfolio.plot_backtest_summary")
def test_backtest_summary_sharpe_is_mean_over_sd(bt):
    """Sharpe = mean(r)/sd(r)*sqrt(252) of the portfolio's periodic returns."""
    from quantlite.viz.portfolio import plot_backtest_summary

    fig, axes = plot_backtest_summary(bt)
    pv = bt.portfolio_value.to_numpy()
    r = pv[1:] / pv[:-1] - 1
    # the first period runs from the initial capital, so it carries the opening costs
    r[0] = pv[1] / bt.metrics["initial_capital"] - 1
    shown = float(re.search(r"Sharpe: ([-\d.]+)", texts(axes[0])[0]).group(1))
    # both sides are closed forms on the same numbers, so only rounding error is allowed
    assert bt.metrics["sharpe_ratio"] == pytest.approx(
        r.mean() / r.std(ddof=1) * math.sqrt(252), abs=1e-9)
    assert shown == pytest.approx(bt.metrics["sharpe_ratio"], abs=0.005)


@pytest.mark.checks("quantlite.viz.portfolio.plot_regime_performance")
def test_regime_performance_share_of_time_and_segments(bt):
    """One panel per regime; each highlights only that regime's periods and
    states the share of periods spent there."""
    from quantlite.viz.portfolio import plot_regime_performance

    fig, axes = plot_regime_performance(bt)
    labels = np.asarray(bt.regime_labels)
    assert len(axes) == 2
    for k, ax in enumerate(axes):
        y = ax.lines[1].get_ydata()
        assert np.array_equal(np.isnan(y), labels != k)
        assert texts(ax) == [f"  {(labels == k).mean():.0%} of time"]
        assert ax.get_ylabel() == f"Regime {k}"
    none = types.SimpleNamespace(regime_labels=None)
    fig2, axs2 = plot_regime_performance(none)
    assert texts(axs2[0]) == ["No regime labels available"]


@pytest.mark.checks("quantlite.viz.portfolio.plot_risk_contribution")
def test_risk_contribution_bars_are_euler_components(three_assets):
    """Euler decomposition of portfolio volatility (Roncalli 2013):
    RC_i = w_i (Sigma w)_i / sigma_p, which sums to sigma_p. Bars are sorted
    ascending so the largest is at the top."""
    from quantlite.viz.portfolio import plot_risk_contribution

    w = {"A": 0.5, "B": 0.3, "C": 0.2}
    fig, ax = plot_risk_contribution(w, three_assets)
    wv = np.array([0.5, 0.3, 0.2])
    cov = three_assets.cov().to_numpy()
    sp = math.sqrt(wv @ cov @ wv)
    rc = wv * (cov @ wv) / sp
    order = np.argsort(rc)
    assert np.allclose(bar_widths(ax), rc[order])
    assert [t.get_text() for t in ax.get_yticklabels()] == [list(w)[i] for i in order]
    assert bar_widths(ax).sum() == pytest.approx(sp, abs=1e-12)


@pytest.mark.checks("quantlite.viz.portfolio.plot_risk_contribution")
def test_risk_contribution_title_matches_what_is_drawn(three_assets):
    """The bars are component contributions w_i (Sigma w)_i / sigma_p, so the
    chart is titled so and the axis says the unit; zero volatility is an error."""
    from quantlite.viz.portfolio import plot_risk_contribution

    w = {"A": 0.5, "B": 0.3, "C": 0.2}
    fig, ax = plot_risk_contribution(w, three_assets)
    assert ax.get_title() == "Component Risk Contributions"
    assert "per period" in ax.get_xlabel()
    flat = pd.DataFrame({"A": np.zeros(20), "B": np.zeros(20)})
    with pytest.raises(ValueError, match="volatility is zero"):
        plot_risk_contribution({"A": 0.5, "B": 0.5}, flat)


@pytest.mark.checks("quantlite.viz.portfolio.plot_correlation_network")
def test_correlation_network_edges_follow_threshold_and_sign():
    """An edge joins each pair with |rho| >= threshold; its opacity is |rho|
    and its colour says the sign. Nodes carry the asset names."""
    from quantlite.viz.portfolio import plot_correlation_network

    names = ["A", "B", "C", "D"]
    c = np.array([[1, 0.8, -0.6, 0.1], [0.8, 1, 0.2, 0.5],
                  [-0.6, 0.2, 1, -0.3], [0.1, 0.5, -0.3, 1]])
    fig, ax = plot_correlation_network(pd.DataFrame(c, index=names, columns=names), threshold=0.5)
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4) if abs(c[i, j]) >= 0.5]
    assert len(ax.lines) == len(pairs) == 3
    assert [ln.get_alpha() for ln in ax.lines] == pytest.approx([abs(c[i, j]) for i, j in pairs])
    colours = [matplotlib.colors.to_hex(ln.get_color()) for ln in ax.lines]
    assert colours[0] == colours[2] != colours[1]  # (A,B)+, (A,C)-, (B,D)+
    assert sorted(texts(ax)) == names
    assert "0.5" in ax.get_title()


@pytest.mark.checks("quantlite.viz.portfolio.plot_correlation_network")
def test_correlation_network_node_size_is_proportional_to_weight():
    """Proportional means size_i / size_j = w_i / w_j."""
    from quantlite.viz.portfolio import plot_correlation_network

    names = ["A", "B"]
    c = pd.DataFrame([[1, 0.9], [0.9, 1]], index=names, columns=names)
    fig, ax = plot_correlation_network(c, weights={"A": 0.5, "B": 0.1})
    s = ax.collections[0].get_sizes()
    assert s[0] / s[1] == pytest.approx(5.0, rel=1e-6)


@pytest.mark.checks("quantlite.viz.portfolio.plot_weight_comparison")
def test_weight_comparison_bars_labels_and_asset_order():
    """One panel per method; bar length = the weight (0 where an asset is
    absent); labelled as whole percentages; assets in order of first appearance."""
    from quantlite.viz.portfolio import plot_weight_comparison

    wd = {"Equal": {"X": 1 / 3, "Y": 1 / 3, "Z": 1 / 3}, "Tilt": {"Y": 0.7, "X": 0.3}}
    fig, axes = plot_weight_comparison(wd)
    assert len(axes) == 2
    assert list(bar_widths(axes[0])) == pytest.approx([1 / 3] * 3)
    assert list(bar_widths(axes[1])) == pytest.approx([0.3, 0.7, 0.0])
    assert texts(axes[1]) == [" 30%", " 70%", " 0%"]
    assert [t.get_text() for t in axes[0].get_yticklabels()] == ["X", "Y", "Z"]
    assert [a.get_title(loc="left") for a in axes] == ["Equal", "Tilt"]
    with pytest.raises(ValueError, match="empty"):
        plot_weight_comparison({})


@pytest.mark.checks("quantlite.viz.portfolio.plot_hrp_dendrogram")
def test_hrp_dendrogram_matches_single_linkage_on_correlation_distance():
    """Distance d = sqrt(0.5 (1 - rho)) (Lopez de Prado 2016) with single
    linkage: the drawn merge heights and leaf order are scipy's."""
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform

    from quantlite.viz.portfolio import plot_hrp_dendrogram

    rng = np.random.default_rng(1)
    r = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("WXYZ"))
    r["X"] += 0.8 * r["W"]
    fig, ax = plot_hrp_dendrogram(r)
    d = np.sqrt(0.5 * (1 - r.corr().to_numpy()))
    L = linkage(squareform(d, checks=False), "single")
    leaves = dendrogram(L, no_plot=True, labels=list("WXYZ"))["ivl"]
    assert [t.get_text() for t in ax.get_xticklabels()] == leaves
    heights = sorted({round(float(s[:, 1].max()), 9) for s in ax.collections[0].get_segments()})
    assert heights == pytest.approx(sorted(L[:, 2]), abs=1e-9)
    with pytest.raises(ValueError, match="at least two"):
        plot_hrp_dendrogram(r[["W"]])


# --------------------------------------------------------------------------
# quantlite.viz.risk
# --------------------------------------------------------------------------

def t_returns(seed=5, n=1500, df=4, scale=0.01):
    return stats.t.rvs(df, size=n, random_state=np.random.default_rng(seed)) * scale


def gpd_density(x, xi, sigma):
    """Generalised Pareto density (Pickands 1975; Balkema and de Haan 1974)."""
    return (1 + xi * x / sigma) ** (-1 / xi - 1) / sigma


@pytest.mark.checks("quantlite.viz.risk.plot_tail_distribution")
def test_tail_distribution_histogram_normal_var_cvar_and_gpd():
    """Histogram is a density; the grey curve is the normal density with the
    sample mean and sd (ddof=1); the vertical rules are the historical 5% VaR
    and CVaR; the blue tail is zeta * GPD density of (loss - u), where zeta is
    the exceedance fraction, drawn only beyond -u."""
    from quantlite.core.types import GPDFit
    from quantlite.viz.risk import plot_tail_distribution

    r = t_returns()
    r[3] = np.nan
    arr = r[~np.isnan(r)]
    fit = GPDFit(shape=0.2, scale=0.01, threshold=0.02, n_exceedances=50, n_total=1000)
    fig, ax = plot_tail_distribution(r, gpd_fit=fit, bins=60)
    assert float((bar_heights(ax) * bar_widths(ax)).sum()) == pytest.approx(1.0, abs=1e-9)
    x, y = ax.lines[0].get_data()
    assert np.allclose(x, np.linspace(arr.min(), arr.max(), 300))
    assert np.allclose(y, stats.norm.pdf(x, arr.mean(), arr.std(ddof=1)))
    tx, ty = ax.lines[1].get_data()
    assert tx.max() < -0.02 and np.all(tx < -0.02)
    assert np.allclose(ty, 0.05 * gpd_density(-tx - 0.02, 0.2, 0.01), rtol=1e-9)
    q = np.percentile(arr, 5)
    assert ax.lines[2].get_xdata()[0] == pytest.approx(q)
    assert ax.lines[3].get_xdata()[0] == pytest.approx(arr[arr <= q].mean())
    assert f"VaR 95%: {q:.4f}" in texts(ax)
    assert f"CVaR 95%: {arr[arr <= q].mean():.4f}" in texts(ax)


@pytest.mark.checks("quantlite.viz.risk.plot_tail_distribution")
def test_tail_distribution_without_fit_draws_no_tail():
    """With no GPD fit only the normal overlay and the two rules are drawn."""
    from quantlite.viz.risk import plot_tail_distribution

    fig, ax = plot_tail_distribution(t_returns(n=300), gpd_fit=None)
    assert len(ax.lines) == 3 and "GPD tail" not in texts(ax)
    with pytest.raises(ValueError, match="plotly"):
        plot_tail_distribution(t_returns(n=300), backend="plotly")


@pytest.mark.checks("quantlite.viz.risk.plot_return_levels")
def test_return_levels_follow_the_gpd_quantile_formula():
    """For a GPD tail above u with exceedance rate zeta, the m-observation
    return level is u + sigma/xi * ((m zeta)^xi - 1) (Coles 2001, 4.3.3), and
    u + sigma ln(m zeta) when xi = 0. The annotated points are 1-in-100,
    1-in-1000 and 1-in-5000."""
    from quantlite.core.types import GPDFit
    from quantlite.viz.risk import plot_return_levels

    for xi in (0.2, 0.0):
        fit = GPDFit(shape=xi, scale=0.01, threshold=0.02, n_exceedances=50, n_total=1000)
        fig, ax = plot_return_levels(fit, max_period=5000, n_points=7)
        m, lv = ax.lines[0].get_data()
        # the GPD supports periods of 1/zeta = 20 or more
        assert m[0] == pytest.approx(20) and m[-1] == pytest.approx(5000)
        zeta = 0.05
        exp = (0.02 + 0.01 / xi * ((m * zeta) ** xi - 1)) if xi else 0.02 + 0.01 * np.log(m * zeta)
        assert np.allclose(lv, exp, rtol=1e-9)
        def level(k, xi=xi, zeta=zeta):
            return 0.02 + (0.01 / xi * ((k * zeta) ** xi - 1) if xi else 0.01 * np.log(k * zeta))

        want = [f"1-in-{k}: {level(k):.4f}" for k in (100, 1000, 5000)]
        assert texts(ax) == want
        assert ax.get_xscale() == "log"


@pytest.mark.checks("quantlite.viz.risk.plot_return_levels")
def test_return_level_band_widens_with_the_return_period():
    """For xi > 0 the standard error of the m-period return level grows with
    m (Coles 2001, 4.3.3), so a 95% band must be wider at 5000 than at 10."""
    from quantlite.core.types import GPDFit
    from quantlite.viz.risk import plot_return_levels

    fit = GPDFit(shape=0.3, scale=0.01, threshold=0.02, n_exceedances=50, n_total=1000)
    fig, ax = plot_return_levels(fit, max_period=5000, n_points=5)
    v = ax.collections[0].get_paths()[0].vertices
    xs = np.unique(v[:, 0])
    widths = [np.ptp(v[v[:, 0] == x, 1]) for x in xs]
    assert widths[-1] > 1.5 * widths[0]


@pytest.mark.checks("quantlite.viz.risk.plot_return_levels")
@pytest.mark.parametrize("xi", [0.3, 0.0, -0.3])
def test_return_level_band_is_the_delta_method_interval(xi):
    """The half width is 1.96 * sqrt(g' V g) with g the gradient of
    x_m = u + sigma/xi ((m zeta)^xi - 1) in (zeta, sigma, xi) and V the
    covariance of Coles (2001, 4.3.3): Var(xi) = (1+xi)^2/k, Var(sigma) =
    2 sigma^2 (1+xi)/k, Cov = -sigma (1+xi)/k, Var(zeta) = zeta (1-zeta)/n.
    The gradient is taken here by central differences, not the closed form."""
    from quantlite.core.types import GPDFit
    from quantlite.viz.risk import plot_return_levels

    sigma, u, k, n = 0.01, 0.02, 50, 1000
    fit = GPDFit(shape=xi, scale=sigma, threshold=u, n_exceedances=k, n_total=n)
    fig, ax = plot_return_levels(fit, max_period=5000, n_points=5)
    v = ax.collections[0].get_paths()[0].vertices
    xs = np.unique(v[:, 0])
    m = ax.lines[0].get_xdata()

    def level(theta, mm):
        z, sg, x = theta
        if x == 0.0:
            return u + sg * np.log(mm * z)
        return u + sg / x * np.expm1(x * np.log(mm * z))

    zeta = k / n
    V = np.zeros((3, 3))
    V[0, 0] = zeta * (1 - zeta) / n
    V[1, 1] = 2 * sigma**2 * (1 + xi) / k
    V[2, 2] = (1 + xi) ** 2 / k
    V[1, 2] = V[2, 1] = -sigma * (1 + xi) / k
    theta0 = np.array([zeta, sigma, xi])
    steps = (1e-6, 1e-7, 1e-4)
    for x_m, mm in zip(xs, m):
        g = np.zeros(3)
        for i in range(3):
            h = np.zeros(3)
            h[i] = steps[i]
            g[i] = (level(theta0 + h, mm) - level(theta0 - h, mm)) / (2 * h[i])
        half = 1.96 * math.sqrt(g @ V @ g)
        ys = v[v[:, 0] == x_m, 1]
        assert np.ptp(ys) == pytest.approx(2 * half, rel=1e-4)


@pytest.mark.checks("quantlite.viz.risk.plot_return_levels")
def test_return_level_band_is_withheld_when_shape_is_at_or_below_minus_a_half():
    """For xi <= -0.5 the maximum-likelihood estimates are not asymptotically
    normal, so no band is drawn and the chart says so."""
    from quantlite.core.types import GPDFit
    from quantlite.viz.risk import plot_return_levels

    fit = GPDFit(shape=-0.6, scale=0.01, threshold=0.02, n_exceedances=50, n_total=1000)
    fig, ax = plot_return_levels(fit, max_period=5000, n_points=5)
    assert len(ax.collections) == 0
    assert any("No confidence band" in t for t in texts(ax))
    with pytest.raises(ValueError, match="shortest return period"):
        plot_return_levels(fit, max_period=15)


@pytest.mark.checks("quantlite.viz.risk.plot_drawdown")
def test_drawdown_chart_line_and_annotation_include_the_start():
    """Drawdown_t = W_t / max(1, W_1..W_t) - 1 for wealth W from compounding,
    so a loss in the first period shows at once. The note prints the deepest
    value and its peak-to-trough length and points at the trough."""
    from quantlite.viz.risk import plot_drawdown

    r = np.array([-0.10, 0.02, 0.03, -0.05, 0.04, 0.0, -0.08, 0.01])
    fig, ax = plot_drawdown(np.r_[r, np.nan])
    w = np.cumprod(1 + r)
    dd = w / np.maximum(np.maximum.accumulate(w), 1.0) - 1
    assert np.allclose(ax.lines[0].get_ydata(), dd)
    assert dd[0] == pytest.approx(-0.10)
    note = ax.texts[0]
    trough = int(np.argmin(dd))
    assert note.get_text() == f"Max DD: {dd.min():.2%}\npeak to trough: {trough + 1} periods"
    assert note.xy == (trough, pytest.approx(dd.min()))


@pytest.mark.checks("quantlite.viz.risk.plot_risk_dashboard")
def test_risk_dashboard_panels_match_independent_statistics():
    """Panels: density histogram with a normal overlay; drawdown from the
    start; the metric text (historical VaR/CVaR, max drawdown, skewness and
    excess kurtosis); and a rolling sd (ddof=1) over min(21, n/3) periods."""
    from quantlite.viz.risk import plot_risk_dashboard

    r = t_returns(seed=8, n=240)
    fig, axes = plot_risk_dashboard(r)
    ax_dist, ax_dd, ax_txt, ax_vol = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    assert float((bar_heights(ax_dist) * bar_widths(ax_dist)).sum()) == pytest.approx(1.0, abs=1e-9)
    x, y = ax_dist.lines[0].get_data()
    assert np.allclose(y, stats.norm.pdf(x, r.mean(), r.std(ddof=1)))
    w = np.cumprod(1 + r)
    dd = w / np.maximum(np.maximum.accumulate(w), 1.0) - 1
    verts = ax_dd.collections[0].get_paths()[0].vertices
    assert verts[:, 1].min() == pytest.approx(dd.min())
    q = np.percentile(r, 5)
    lines = ax_txt.texts[0].get_text().split("\n")
    assert lines[0] == f"VaR (95%):      {q:.4f}"
    assert lines[1] == f"CVaR (95%):     {r[r <= q].mean():.4f}"
    assert lines[2] == f"Max Drawdown:   {dd.min():.4f}"
    assert lines[4] == f"Skewness:       {stats.skew(r):.4f}"
    assert lines[5] == f"Excess Kurt:    {stats.kurtosis(r):.4f}"
    roll = pd.Series(r).rolling(21).std().to_numpy()
    assert np.allclose(ax_vol.lines[0].get_ydata(), roll, equal_nan=True)


@pytest.mark.checks("quantlite.viz.risk.plot_var_comparison")
def test_var_comparison_bars_for_three_methods():
    """Historical VaR = alpha percentile; parametric = mu + z sd; Cornish-
    Fisher = mu + sd (z + (z^2-1)s/6 + (z^3-3z)k/24 - (2z^3-5z)s^2/36)
    (Cornish and Fisher 1937; Zangari 1996), with s the skewness and k the
    excess kurtosis. Bars show the loss (absolute value); the dashed rule is
    the historical CVaR; the title states the confidence level."""
    from quantlite.viz.risk import plot_var_comparison

    r = t_returns(seed=9, n=800)
    for alpha in (0.05, 0.01):
        z = stats.norm.ppf(alpha)
        s, k = stats.skew(r), stats.kurtosis(r)
        zcf = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
        q = np.percentile(r, alpha * 100)
        exp = [abs(q), abs(r.mean() + r.std(ddof=1) * z), abs(r.mean() + r.std(ddof=1) * zcf)]
        fig, ax = plot_var_comparison(r, alpha=alpha,
                                      methods=["historical", "parametric", "cornish-fisher"])
        assert np.allclose(bar_widths(ax), exp)
        assert [t.get_text() for t in ax.get_yticklabels()] == [
            "historical", "parametric (normal)", "cornish-fisher"]
        assert ax.lines[0].get_xdata()[0] == pytest.approx(abs(r[r <= q].mean()))
        assert ax.get_title(loc="left") == f"{1 - alpha:.0%} VaR by method"
        assert texts(ax)[:3] == [f"  {v:.2%}" for v in exp]


@pytest.mark.checks("quantlite.viz.risk.plot_var_comparison")
def test_var_comparison_evt_bar_equals_peaks_over_threshold():
    """EVT VaR = u + sigma/xi*((n/N_u*alpha)^-xi - 1) (McNeil and Frey 2000),
    u the 90th percentile of losses, (xi, sigma) the GPD maximum-likelihood fit."""
    from quantlite.viz.risk import plot_var_comparison

    r = t_returns(seed=9, n=2000)
    fig, ax = plot_var_comparison(r, alpha=0.01, methods=["evt"])
    losses = -r
    u = np.quantile(losses, 0.90)
    ex = losses[losses > u] - u
    xi, _, sig = stats.genpareto.fit(ex, floc=0)
    pot = u + sig / xi * ((len(r) / len(ex) * 0.01) ** (-xi) - 1)
    assert bar_widths(ax)[0] == pytest.approx(pot, rel=0.005)


@pytest.mark.checks("quantlite.viz.risk.plot_qq")
def test_qq_points_are_order_statistics_against_filliben_quantiles():
    """Sample quantiles are the sorted data; theoretical quantiles are the
    reference ppf at Filliben's median order-statistic positions (Filliben
    1975), u_1 = 1-0.5^(1/n), u_n = 0.5^(1/n), else (i-0.3175)/(n+0.365).
    The dashed line is the least-squares line; the note counts points more
    than 3 residual sds from it."""
    from quantlite.viz.risk import plot_qq

    r = t_returns(seed=3, n=200)
    n = len(r)
    i = np.arange(1, n + 1)
    u = (i - 0.3175) / (n + 0.365)
    u[0] = 1 - 0.5 ** (1 / n)
    u[-1] = 0.5 ** (1 / n)
    for dist, sp in (("norm", ()), ("t", (4,))):
        th = getattr(stats, dist).ppf(u, *sp)
        fig, ax = plot_qq(r, dist=dist, sparams=sp)
        pts = np.vstack([c.get_offsets() for c in ax.collections])
        order = np.argsort(pts[:, 0])
        assert np.allclose(pts[order, 0], th) and np.allclose(pts[order, 1], np.sort(r))
        slope, icpt = np.polyfit(th, np.sort(r), 1)
        lx, ly = ax.lines[0].get_data()
        assert np.allclose(ly, slope * lx + icpt)
        res = np.sort(r) - (slope * th + icpt)
        far = int((np.abs(res) > 3 * res.std()).sum())
        assert (f"  {far} points far from the line" in texts(ax)) == (far > 0)
        assert dist in ax.get_xlabel()
    with pytest.raises(ValueError, match="at least 3"):
        plot_qq([0.1, 0.2])
    with pytest.raises(ValueError):
        plot_qq(r, dist="not_a_distribution")


@pytest.mark.checks("quantlite.viz.risk.plot_gpd_fit")
def test_gpd_fit_chart_empirical_and_fitted_survival():
    """Over the exceedances x = loss - u, the grey points are the empirical
    survival (n-i+1)/n for the i-th smallest, and the line is the GPD survival
    (1 + xi x / sigma)^(-1/xi). Both are conditional on exceeding u."""
    from quantlite.core.types import GPDFit
    from quantlite.viz.risk import plot_gpd_fit

    r = t_returns(seed=2, n=600)
    fit = GPDFit(shape=0.25, scale=0.008, threshold=0.02, n_exceedances=40, n_total=600)
    fig, ax = plot_gpd_fit(r, gpd_fit=fit)
    ex = np.sort((-r)[-r > 0.02] - 0.02)
    n = len(ex)
    pts = ax.collections[0].get_offsets()
    assert np.allclose(pts[:, 0], ex)
    assert np.allclose(pts[:, 1], np.arange(n, 0, -1) / n)
    x, y = ax.lines[0].get_data()
    assert np.allclose(y, (1 + 0.25 * ex / 0.008) ** (-1 / 0.25))
    assert ax.get_yscale() == "log"
    assert f"GPD tail fit ({n} exceedances)" == ax.get_title(loc="left")
    assert texts(ax)[0] == "  GPD fit, shape 0.25"
    with pytest.raises(ValueError, match="Fewer than two"):
        plot_gpd_fit(np.array([0.01, 0.02, -0.001, 0.005]), gpd_fit=fit)


@pytest.mark.checks("quantlite.viz.risk.plot_hill")
def test_hill_plot_is_hills_estimator_and_recovers_a_known_index():
    """Hill (1975): xi_k = (1/k) sum_{i<=k} ln X_(i) - ln X_(k+1) over the
    losses sorted descending. On Pareto losses with tail index alpha = 2 the
    true xi is 0.5; the standard error at k is xi/sqrt(k), here under 0.04."""
    from quantlite.viz.risk import plot_hill

    rng = np.random.default_rng(12)
    losses = 0.005 * rng.uniform(size=4000) ** (-1 / 2.0)  # Pareto, alpha=2
    r = np.r_[-losses, np.abs(rng.normal(0, 0.01, 4000))]
    fig, ax = plot_hill(r, max_k=300)
    ks, xi = ax.lines[0].get_data()
    d = np.sort(losses)[::-1]
    exp = np.array([np.log(d[:k]).mean() - np.log(d[k]) for k in range(2, 301)])
    assert np.allclose(xi, exp)
    assert ks[0] == 2 and ks[-1] == 300
    assert xi[199] == pytest.approx(0.5, abs=0.15)  # k=201: 4 standard errors
    assert texts(ax) == [f"  xi = {exp[-1]:.2f} at k = 300"]
    with pytest.raises(ValueError, match="at least 12"):
        plot_hill(np.array([-0.01] * 5 + [0.01] * 20))


@pytest.mark.checks("quantlite.viz.risk.plot_risk_bullet")
def test_risk_bullet_rows_values_and_validation():
    """One row per metric: bands sorted widest first, a value bar of exactly
    the value, a target rule at the target, the value printed to 2 decimals.
    Missing keys, a wrong range count or no metrics raise ValueError."""
    from quantlite.viz.risk import plot_risk_bullet

    m = {"VaR": {"value": 3.2, "target": 4.0, "ranges": [2, 4, 6]},
         "CVaR": {"value": 5.0, "target": 3.0, "ranges": [3, 6, 9]}}
    fig, axes = plot_risk_bullet(m)
    assert len(axes) == 2
    assert list(bar_widths(axes[0])) == [6, 4, 2, 3.2]
    assert list(bar_widths(axes[1])) == [9, 6, 3, 5.0]
    assert axes[0].lines[0].get_xdata()[0] == 4.0 and axes[1].lines[0].get_xdata()[0] == 3.0
    assert texts(axes[0]) == ["  3.20"] and texts(axes[1]) == ["  5.00"]
    with pytest.raises(ValueError, match="missing"):
        plot_risk_bullet({"x": {"value": 1, "target": 1}})
    with pytest.raises(ValueError, match="three ranges"):
        plot_risk_bullet({"x": {"value": 1, "target": 1, "ranges": [1, 2]}})
    with pytest.raises(ValueError, match="empty"):
        plot_risk_bullet({})


# --------------------------------------------------------------------------
# quantlite.viz.regimes
# --------------------------------------------------------------------------

def regime_data(seed=3, n=120):
    rng = np.random.default_rng(seed)
    reg = np.r_[np.zeros(40, dtype=int), np.ones(50, dtype=int), np.full(n - 90, 2, dtype=int)]
    sd = np.array([0.03, 0.01, 0.02])[reg]
    mu = np.array([-0.002, 0.001, 0.0])[reg]
    return rng.normal(mu, sd), reg


@pytest.mark.checks("quantlite.viz.regimes.plot_regime_timeline")
def test_regime_timeline_line_bands_labels_and_changepoints():
    """The black line is the growth of 1 (cumulative product of 1 + r); one
    band per period coloured by regime; each regime named at its first period;
    change points drawn as dotted vertical rules at their indices."""
    from quantlite.viz.regimes import plot_regime_timeline

    r, reg = regime_data()
    fig, ax = plot_regime_timeline(r, reg, changepoints=[40, 90])
    assert np.allclose(ax.lines[0].get_ydata(), np.cumprod(1 + r))
    assert [ln.get_xdata()[0] for ln in ax.lines[1:]] == [40, 90]
    band = fig.axes[1]
    assert len(band.patches) == len(r)
    got = [(t.get_text(), t.get_position()[0]) for t in band.texts]
    assert got == [("R0", 0), ("R1", 40), ("R2", 90)]
    assert band.get_xlim() == (-0.5, len(r) - 0.5)
    with pytest.raises(ValueError, match="plotly"):
        plot_regime_timeline(r, reg, backend="plotly")


@pytest.mark.checks("quantlite.viz.regimes.plot_regime_timeline")
def test_regime_timeline_axis_label_matches_the_units_drawn():
    """The line is the growth of 1, prod(1+r), which starts near 1, and the
    axis says so (plot_changepoints uses the same words)."""
    from quantlite.viz.regimes import plot_regime_timeline

    r, reg = regime_data()
    fig, ax = plot_regime_timeline(r, reg)
    y = ax.lines[0].get_ydata()
    assert ax.get_ylabel() == "growth of 1"
    assert abs(y[0] - 1) < 0.2


@pytest.mark.checks("quantlite.viz.regimes.plot_regime_distributions")
def test_regime_distributions_density_mean_and_vol_per_regime():
    """Per regime: a density histogram (area 1) of that regime's returns on a
    shared x range, titled with the count, and annotated with the mean and
    the sample sd (ddof=1)."""
    from quantlite.viz.regimes import plot_regime_distributions

    r, reg = regime_data()
    fig, axes = plot_regime_distributions(r, reg, bins=15)
    assert len(axes) == 3
    for k, ax in enumerate(axes):
        x = r[reg == k]
        assert float((bar_heights(ax) * bar_widths(ax)).sum()) == pytest.approx(1.0, abs=1e-9)
        assert ax.get_title() == f"Regime {k} (n={len(x)})"
        assert texts(ax) == [f"mean: {x.mean():.4f}\nvol: {x.std(ddof=1):.4f}"]
        assert ax.get_xlim() == pytest.approx((r.min(), r.max()))
    fig1, ax1 = plot_regime_distributions(r[:40], reg[:40])
    assert len(ax1) == 1


@pytest.mark.checks("quantlite.viz.regimes.plot_regime_distributions")
def test_regime_distributions_single_observation_vol_is_undefined():
    """The sample sd of one value is undefined (ddof=1), not zero."""
    from quantlite.viz.regimes import plot_regime_distributions

    r = np.r_[np.random.default_rng(1).normal(0, 0.01, 30), 0.05]
    reg = np.r_[np.zeros(30, dtype=int), [1]]
    fig, axes = plot_regime_distributions(r, reg, bins=5)
    assert texts(axes[1])[0].endswith("vol: n/a")
    from quantlite.viz.regimes import plot_regime_summary

    fig2, axs2 = plot_regime_summary(r, reg)
    table = [t for a in fig2.axes for t in a.tables][0]
    cells = {k: c.get_text().get_text() for k, c in table.get_celld().items()}
    assert cells[(2, 3)] == "n/a"


@pytest.mark.checks("quantlite.viz.regimes.plot_transition_matrix")
def test_transition_matrix_cells_and_axes():
    """Each cell prints P(next regime = j | now = i) to three decimals; rows
    are 'from', columns 'to'."""
    from quantlite.viz.regimes import plot_transition_matrix

    T = np.array([[0.95, 0.05, 0.0], [0.10, 0.80, 0.10], [0.2, 0.3, 0.5]])
    fig, ax = plot_transition_matrix(types.SimpleNamespace(transition_matrix=T, n_regimes=3))
    assert texts(ax) == [f"{v:.3f}" for v in T.ravel()]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["R0", "R1", "R2"]
    assert ax.get_xlabel() == "To Regime" and ax.get_ylabel() == "From Regime"
    assert np.allclose(ax.images[0].get_array(), T)
    with pytest.raises(ValueError, match="plotly"):
        plot_transition_matrix(types.SimpleNamespace(transition_matrix=T, n_regimes=3),
                               backend="plotly")


@pytest.mark.checks("quantlite.viz.regimes.plot_regime_summary")
def test_regime_summary_table_matches_independent_statistics():
    """The table rows give, per regime, n, mean, sd (ddof=1), historical 5%
    VaR (percentile) and CVaR (tail mean); the top panel is the growth of 1."""
    from quantlite.viz.regimes import plot_regime_summary

    r, reg = regime_data()
    fig, axes = plot_regime_summary(r, reg)
    assert np.allclose(axes[0].lines[0].get_ydata(), np.cumprod(1 + r))
    table = [a for a in axes if a.tables][0].tables[0]
    cells = table.get_celld()
    assert [cells[(0, j)].get_text().get_text() for j in range(6)] == [
        "Regime", "N", "Mean", "Vol", "VaR 95%", "CVaR 95%"]
    for k in range(3):
        x = r[reg == k]
        q = np.percentile(x, 5)
        got = [cells[(k + 1, j)].get_text().get_text() for j in range(6)]
        assert got == [f"R{k}", str(len(x)), f"{x.mean():.5f}", f"{x.std(ddof=1):.5f}",
                       f"{q:.5f}", f"{x[x <= q].mean():.5f}"]


@pytest.mark.checks("quantlite.viz.regimes.plot_changepoints")
def test_changepoints_line_rules_and_labels_with_dates():
    """The line is the growth of 1; a dashed rule sits at each change point;
    with a DatetimeIndex the x axis carries dates and the label is the date of
    the change point; the title states the count."""
    from quantlite.viz.regimes import plot_changepoints

    r, _ = regime_data()
    idx = pd.bdate_range("2022-01-03", periods=len(r))
    s = pd.Series(r, index=idx)
    cps = [types.SimpleNamespace(index=40), 90]
    fig, ax = plot_changepoints(s, cps)
    assert np.allclose(ax.lines[0].get_ydata(), np.cumprod(1 + r))
    xs = [pd.Timestamp(ln.get_xdata()[0]).date() for ln in ax.lines[1:]]
    assert xs == [idx[40].date(), idx[90].date()]
    assert sorted(t.get_text().strip() for t in ax.texts) == [
        idx[40].strftime("%Y-%m-%d"), idx[90].strftime("%Y-%m-%d")]
    assert ax.get_title(loc="left") == "Changepoints (2 detected)"
    fig2, ax2 = plot_changepoints(r, [40])
    assert [t.get_text().strip() for t in ax2.texts] == ["40"]
    assert [ln.get_xdata()[0] for ln in ax2.lines[1:]] == [40]


@pytest.mark.checks("quantlite.viz.regimes.plot_changepoints")
def test_changepoints_outside_series_and_many_points():
    """A position outside the series raises ValueError; beyond eight points
    the per-line labels are dropped and the count stays in the title."""
    from quantlite.viz.regimes import plot_changepoints

    r, _ = regime_data()
    with pytest.raises(ValueError, match="outside the series"):
        plot_changepoints(r, [500])
    fig, ax = plot_changepoints(r, list(range(5, 95, 10)))
    assert len(ax.texts) == 0 and "(9 detected)" in ax.get_title(loc="left")


# --------------------------------------------------------------------------
# quantlite.viz.scenarios
# --------------------------------------------------------------------------

def crisis_returns():
    """Daily returns 2005 to 2021 with a known fall in each of two crises."""
    idx = pd.bdate_range("2006-01-02", "2021-06-30")
    rng = np.random.default_rng(11)
    r = pd.Series(rng.normal(0.0004, 0.006, len(idx)), index=idx)
    return r


def window_path(r, start, end):
    w = r[(r.index > start) & (r.index <= end)]
    return np.r_[1.0, (1 + w.to_numpy()).cumprod()]


@pytest.mark.checks("quantlite.viz.scenarios.plot_replay_summary")
def test_replay_summary_bars_are_the_worst_fall_in_each_crisis():
    """Worst fall in a crisis window = -min_t (V_t / max_{s<=t} V_s - 1) on
    the value path that starts at 1 at the close before the window. One bar
    per crisis, oldest at the top, the largest fall in red."""
    from quantlite.scenarios import replay_all
    from quantlite.viz.scenarios import plot_replay_summary

    r = crisis_returns()
    summary = replay_all(r)
    assert len(summary.replays) >= 3
    fig, ax = plot_replay_summary(summary)
    exp = []
    for rep in summary.replays:
        g = window_path(r, rep.scenario.start_date, rep.scenario.end_date)
        exp.append(-(g / np.maximum.accumulate(g) - 1).min())
    n = len(exp)
    assert np.allclose(bar_widths(ax), exp)
    centres = [p.get_y() + p.get_height() / 2 for p in ax.patches]
    assert centres == pytest.approx(list(range(n))[::-1])
    worst = int(np.argmax(exp))
    colours = [matplotlib.colors.to_hex(p.get_facecolor()) for p in ax.patches]
    assert colours.count(colours[worst]) == 1
    assert texts(ax) == [f"  {v:.1%}" for v in exp]
    names = [f"{rep.scenario.name}, {rep.scenario.year}" for rep in summary.replays]
    assert [t.get_text() for t in ax.get_yticklabels()] == names
    assert ax.get_title(loc="left") == "Worst fall in each crisis"


@pytest.mark.checks("quantlite.viz.scenarios.plot_replay_summary")
def test_replay_summary_nothing_to_plot_raises():
    """A summary with no replayed crisis cannot be drawn: ValueError says so."""
    from quantlite.viz.scenarios import plot_replay_summary

    with pytest.raises(ValueError, match="nothing was replayed"):
        plot_replay_summary(types.SimpleNamespace(replays=(), skipped={}))


@pytest.mark.checks("quantlite.viz.scenarios.plot_replay")
def test_replay_path_lowest_point_and_recovery_labels():
    """The path is the value of 1 invested at the close before the window,
    compounding the returns after it. The lowest point is labelled with its
    return (value - 1) and date; recovery is the first date the value is back
    at 1 after the window."""
    from quantlite.scenarios import replay
    from quantlite.viz.scenarios import plot_replay

    idx = pd.bdate_range("2019-06-03", "2021-06-30")
    r = pd.Series(0.0005, index=idx)
    start, end = pd.Timestamp("2020-02-19"), pd.Timestamp("2020-03-23")
    r[(r.index > start) & (r.index <= end)] = -0.01
    r[r.index > end] = 0.01
    rep = replay(r, "covid_2020")
    fig, ax = plot_replay(rep)
    after = r[r.index > start]
    g = np.r_[1.0, (1 + after.to_numpy()).cumprod()]
    dates = [start] + list(after.index)
    y = ax.lines[0].get_ydata()
    assert np.allclose(y, g[:len(y)])
    low = g[:len(y)].min()
    low_date = dates[int(np.argmin(g[:len(y)]))]
    rec_date = next(d for d, v in zip(dates, g) if d > end and v >= 1.0)
    day = lambda d: f"{d.day} {d.strftime('%b %Y')}"  # noqa: E731
    assert f"  lowest {low - 1:+.1%}, {day(low_date)}" in texts(ax)
    assert f"recovered {day(rec_date)}  " in texts(ax)
    assert any(abs(ln.get_ydata()[0] - 1.0) < 1e-12 for ln in ax.lines[1:2])
    assert " starting value" in texts(ax)


# --------------------------------------------------------------------------
# quantlite.viz.streaming
# --------------------------------------------------------------------------

@pytest.mark.checks("quantlite.viz.streaming.plot_live_feed")
def test_live_feed_price_line_spread_band_and_labels():
    """The line is the price; the band lies between bid and ask; the symbol
    is labelled above the price at 75% of the way along, the spread below
    the bid at 45%, both offset by 4% of the price range."""
    from quantlite.viz.streaming import plot_live_feed

    t = np.arange(20.0)
    p = 100 + np.sin(t / 3) * 2
    bid, ask = p - 0.1, p + 0.1
    fig, ax = plot_live_feed(t, p, bid=bid, ask=ask, symbol="ETH-USD")
    assert np.allclose(ax.lines[0].get_ydata(), p)
    v = ax.collections[0].get_paths()[0].vertices
    assert v[:, 1].min() == pytest.approx(bid.min()) and v[:, 1].max() == pytest.approx(ask.max())
    off = 0.04 * (p.max() - p.min())
    lab = {a.get_text(): a.xy for a in ax.texts}
    assert lab["ETH-USD"] == (t[15], pytest.approx(p[15] + off))
    assert lab["Bid–ask spread"] == (t[9], pytest.approx(bid[9] - off))
    assert ax.get_title() == "ETH-USD Live Feed"
    fig2, ax2 = plot_live_feed(t, p)
    assert len(ax2.collections) == 0 and len(ax2.texts) == 1


@pytest.mark.checks("quantlite.viz.streaming.plot_live_feed")
def test_live_feed_accepts_lists():
    """A list of prices is the plainest array-like; the chart should draw it."""
    from quantlite.viz.streaming import plot_live_feed

    fig, ax = plot_live_feed([0, 1, 2, 3], [1.0, 2.0, 3.0, 2.5])
    assert list(ax.lines[0].get_ydata()) == [1.0, 2.0, 3.0, 2.5]


@pytest.mark.checks("quantlite.viz.streaming.plot_tick_density")
def test_tick_density_histogram_and_median_label():
    """The histogram counts every inter-arrival time; the dashed rule and the
    note give the median, in whole milliseconds."""
    from quantlite.viz.streaming import plot_tick_density

    x = np.random.default_rng(4).exponential(120.0, 500)
    fig, ax = plot_tick_density(x, bins=25, symbol="BTC-USD")
    assert bar_heights(ax).sum() == 500
    counts, _ = np.histogram(x, bins=25)
    assert np.array_equal(bar_heights(ax), counts)
    med = np.median(x)
    assert ax.lines[0].get_xdata()[0] == pytest.approx(med)
    assert texts(ax) == [f"  Median: {med:.0f} ms"]
    assert ax.get_title() == "BTC-USD Tick Arrival Density"


@pytest.mark.checks("quantlite.viz.streaming.plot_stream_latency")
def test_stream_latency_percentile_rules_and_labels():
    """Each rule sits at the linear-interpolation percentile of the latencies
    (numpy default, Hyndman and Fan type 7) and is labelled with it."""
    from quantlite.viz.streaming import plot_stream_latency

    x = np.random.default_rng(6).lognormal(3.0, 0.5, 800)
    fig, ax = plot_stream_latency(x)
    assert bar_heights(ax).sum() == 800
    for ln, p in zip(ax.lines, (50, 95, 99)):
        assert ln.get_xdata()[0] == pytest.approx(np.percentile(x, p))
    assert texts(ax) == [f"  p{p}: {np.percentile(x, p):.1f} ms" for p in (50, 95, 99)]


@pytest.mark.checks("quantlite.viz.streaming.plot_stream_latency")
def test_stream_latency_fractional_percentile_label_is_not_truncated():
    """A rule at the 99.9th percentile must be labelled p99.9."""
    from quantlite.viz.streaming import plot_stream_latency

    x = np.random.default_rng(6).lognormal(3.0, 0.5, 800)
    fig, ax = plot_stream_latency(x, percentiles=(99.0, 99.9))
    assert any(t.startswith("  p99.9:") for t in texts(ax))


# --------------------------------------------------------------------------
# quantlite.viz.volatility
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def garch_case():
    import warnings

    from quantlite.volatility import fit_garch

    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2019-01-01", periods=800)
    r = pd.Series(rng.normal(0.0003, 0.01, 800), index=idx)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return r, fit_garch(r)


@pytest.mark.checks("quantlite.viz.volatility.plot_conditional_volatility")
def test_conditional_volatility_backdrop_levels_and_forecast(garch_case):
    """GARCH(1,1) (Bollerslev 1986): s2_t = omega + alpha e_{t-1}^2 + beta
    s2_{t-1}, with e = 100 (r - mean) and parameters in percent. The drawn
    line is sqrt(s2)/100 * sqrt(252); the long-run level is
    sqrt(omega / (1 - alpha - beta)) annualised; the forecast reverts to it
    as s2_{T+h} = LR + (alpha+beta)^h (s2_{T+1} - LR)."""
    from quantlite.viz.volatility import plot_conditional_volatility

    r, fit = garch_case
    p = fit.params
    fig, ax = plot_conditional_volatility(r, fit, forecast_horizon=3)
    cv = ax.lines[1].get_ydata()
    eps = (r.to_numpy() - fit.mean) * 100
    s2 = (cv / math.sqrt(252) * 100) ** 2
    assert np.allclose(s2[1:], p["omega"] + p["alpha"] * eps[:-1] ** 2 + p["beta"] * s2[:-1],
                       rtol=1e-9)
    assert np.allclose(ax.lines[0].get_ydata(), np.abs(r.to_numpy() - fit.mean) * math.sqrt(252))
    lr = p["omega"] / (1 - p["alpha"] - p["beta"])
    lr_vol = math.sqrt(lr) / 100 * math.sqrt(252)
    assert ax.lines[2].get_ydata()[0] == pytest.approx(lr_vol, rel=1e-9)
    s2_next = p["omega"] + p["alpha"] * eps[-1] ** 2 + p["beta"] * s2[-1]
    fc = [math.sqrt(lr + (p["alpha"] + p["beta"]) ** h * (s2_next - lr)) / 100 * math.sqrt(252)
          for h in range(3)]
    assert np.allclose(ax.lines[3].get_ydata(), fc, rtol=1e-9)
    assert texts(ax) == [f" conditional {cv[-1]:.1%}", f"long run {lr_vol:.1%} ",
                         f" forecast {fc[-1]:.1%}"]
    assert ax.get_title() == "Conditional volatility: GARCH(1,1), Student-t innovations"
    assert ax.get_ylabel() == "Annualised volatility"


@pytest.mark.checks("quantlite.viz.volatility.plot_conditional_volatility")
def test_conditional_volatility_validation(garch_case):
    """A series of the wrong length and a negative horizon raise ValueError."""
    from quantlite.viz.volatility import plot_conditional_volatility

    r, fit = garch_case
    with pytest.raises(ValueError, match="disagree on length"):
        plot_conditional_volatility(r.iloc[:100], fit)
    with pytest.raises(ValueError, match="non-negative"):
        plot_conditional_volatility(r, fit, forecast_horizon=-1)


@pytest.mark.checks("quantlite.viz.volatility.plot_conditional_volatility")
def test_conditional_volatility_forecast_dates_are_the_next_periods(garch_case):
    """The h-th forecast belongs to the h-th business day after the sample."""
    from quantlite.viz.volatility import plot_conditional_volatility

    r, fit = garch_case
    assert r.index[-1].day_name() == "Monday"
    fig, ax = plot_conditional_volatility(r, fit, forecast_horizon=4)
    x = pd.DatetimeIndex(ax.lines[3].get_xdata())
    nxt = pd.bdate_range(r.index[-1] + pd.Timedelta(days=1), periods=4)
    assert list(x) == list(nxt)


@pytest.mark.checks("quantlite.viz.volatility.plot_conditional_volatility")
def test_conditional_volatility_forecast_dates_follow_the_median_gap(garch_case):
    """An index with a weekend day in it continues with its median gap."""
    import warnings

    from quantlite.viz.volatility import plot_conditional_volatility
    from quantlite.volatility import fit_garch

    r, _ = garch_case
    weekly = pd.Series(r.to_numpy()[:300], index=pd.date_range("2019-01-06", periods=300, freq="7D"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fit_garch(weekly)
    fig, ax = plot_conditional_volatility(weekly, fit, forecast_horizon=3)
    x = pd.DatetimeIndex(ax.lines[3].get_xdata())
    assert list(x) == [weekly.index[-1] + pd.Timedelta(days=7 * h) for h in (1, 2, 3)]


@pytest.mark.checks("quantlite.viz.volatility.plot_conditional_correlation")
def test_conditional_correlation_reference_lines_and_labels():
    """The grey rule is the average of the path; the red rule is its average
    on the worst 5% of days for an equal-weight portfolio of the demeaned
    returns (periods with portfolio return at or below the 5% quantile)."""
    import warnings

    from quantlite.viz.volatility import plot_conditional_correlation
    from quantlite.volatility import fit_dcc

    rng = np.random.default_rng(1)
    z = rng.normal(0, 0.01, (600, 3))
    z[:, 1] += 0.6 * z[:, 0]
    d = pd.DataFrame(z, columns=list("ABC"), index=pd.bdate_range("2019-01-01", periods=600))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fit_dcc(d)
    fig, ax = plot_conditional_correlation(fit, "A", "B")
    path = ax.lines[0].get_ydata()
    assert np.allclose(path, fit.correlation("A", "B"))
    port = (d.to_numpy() - np.array([m.mean for m in fit.marginals])).mean(axis=1)
    worst = port <= np.quantile(port, 0.05)
    avg, stressed = path.mean(), path[worst].mean()
    hl = sorted(float(c.get_segments()[0][0][1]) for c in ax.collections)
    assert hl == pytest.approx(sorted([avg, stressed]))
    got = {t.get_text().split()[0] if t.get_text().strip().startswith("average")
           else "worst": t.get_text() for t in ax.texts}
    assert got["average"] == f"  average {avg:.2f}"
    assert got["worst"] == f"  worst 5% of days {stressed:.2f}"
    assert ax.get_title(loc="left") == "Correlation over time: A and B"


@pytest.mark.checks("quantlite.viz.volatility.plot_conditional_correlation")
def test_conditional_correlation_argument_errors():
    """Naming only one asset, or giving dates of the wrong length, raises."""
    import warnings

    from quantlite.viz.volatility import plot_conditional_correlation
    from quantlite.volatility import fit_dcc

    rng = np.random.default_rng(2)
    d = pd.DataFrame(rng.normal(0, 0.01, (300, 2)), columns=["A", "B"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fit_dcc(d)
    with pytest.raises(ValueError, match="both assets"):
        plot_conditional_correlation(fit, "A")
    with pytest.raises(ValueError, match="dates has"):
        plot_conditional_correlation(fit, dates=np.arange(10))
    fig, ax = plot_conditional_correlation(fit)  # two assets: the pair is implied
    assert "A and B" in ax.get_title(loc="left")


# --------------------------------------------------------------------------
# One quantity, two definitions
# --------------------------------------------------------------------------

@pytest.mark.checks("quantlite.viz.risk.plot_drawdown")
@pytest.mark.checks("quantlite.report.sections.drawdown_section")
def test_drawdown_duration_means_one_thing_in_chart_and_report():
    """Values 100, 80, 85, 90, 95, 100: one drawdown of -20%, under water for
    4 periods (from the first value below the peak to recovery), trough one
    period after the peak. The report's duration is the time under water; the
    chart says 'peak to trough' for its own number, so the two words differ."""
    from quantlite.report.sections import drawdown_section
    from quantlite.viz.risk import plot_drawdown

    v = np.array([100.0, 80.0, 85.0, 90.0, 95.0, 100.0])
    report = table_cells(drawdown_section(pd.Series(v)))[2]
    fig, ax = plot_drawdown(v[1:] / v[:-1] - 1)
    note = ax.texts[0].get_text()
    assert report == "4 periods"
    assert "Duration" not in note
    assert re.search(r"peak to trough: 1 periods", note)


# --------------------------------------------------------------------------
# Legends: house style is direct labels. Recorded, not failed.
# --------------------------------------------------------------------------

@pytest.mark.checks("quantlite.visualisation.plot_time_series")
@pytest.mark.checks("quantlite.visualisation.plot_equity_curve")
@pytest.mark.checks("quantlite.visualisation.plot_return_distribution")
@pytest.mark.checks("quantlite.visualisation.plot_multiple_equity_curves")
@pytest.mark.checks("quantlite.report.sections.risk_section")
def test_record_where_a_legend_is_used(captured, quiet_show):
    """Records which charts draw a legend instead of direct labels (house
    style: direct labels). It prints the list and never fails on style."""
    from quantlite import visualisation as V
    from quantlite.report.sections import risk_section

    pv, r = pv_series()
    risk_section(pv)
    found = {"report.sections.risk_section": captured[0].axes[0].get_legend() is not None}
    s = pd.Series(np.arange(1.0, 40.0), index=pd.bdate_range("2021-01-04", periods=39))
    for name, call in (
        ("visualisation.plot_time_series", lambda: V.plot_time_series(s)),
        ("visualisation.plot_return_distribution", lambda: V.plot_return_distribution(r)),
        ("visualisation.plot_equity_curve", lambda: V.plot_equity_curve(s)),
        ("visualisation.plot_multiple_equity_curves",
         lambda: V.plot_multiple_equity_curves({"a": s, "b": s * 2})),
    ):
        plt.close("all")
        call()
        found[name] = any(a.get_legend() is not None for a in plt.gcf().axes)
    LEGENDS.update(found)
    print("LEGENDS:", sorted(k for k, v in found.items() if v))
    assert set(found) == set(found)  # recorded, never failed on
