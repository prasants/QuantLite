"""The root namespace: every advertised name resolves, and the new tools are at the front door."""

from __future__ import annotations

import subprocess
import sys

import quantlite as ql


def test_every_public_name_resolves():
    assert [n for n in ql.__all__ if not hasattr(ql, n)] == []


def test_the_front_door_tools():
    from quantlite.scenarios.historical import replay, replay_all
    from quantlite.volatility.dcc import fit_dcc

    assert ql.replay is replay and ql.replay_all is replay_all and ql.fit_dcc is fit_dcc
    for name in ("honesty_check", "versus_gaussian", "ruin_check", "reference_check", "historical_scenarios"):
        assert callable(getattr(ql, name)) and name in dir(ql)


def test_the_score_path_stays_light():
    code = "import sys, quantlite.score; print('pandas' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
