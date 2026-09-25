"""Tests for quantlite.doctor."""

from __future__ import annotations

from quantlite._doctor import doctor


def test_returns_status_for_every_extra():
    status = doctor(echo=False)
    assert set(status) == {"yahoo", "crypto", "fred", "plotly", "pdf", "all"}
    assert all(isinstance(v, bool) for v in status.values())


def test_silent_when_asked(capsys):
    doctor(echo=False)
    assert capsys.readouterr().out == ""


def test_prints_a_readable_table(capsys):
    status = doctor()
    out = capsys.readouterr().out
    assert out.startswith("QuantLite ")
    for name in status:
        assert name in out
    assert "installed" in out or "missing" in out
    assert "Bundled datasets" in out
    for name, ok in status.items():
        if not ok:
            assert f"pip install quantlite[{name}]" in out


def test_root_lazy_import():
    import quantlite

    assert quantlite.doctor is doctor
