# SPDX-License-Identifier: GPL-3.0-or-later
"""Rig mode's soft weights in the app (R2b): the creature's weights painted by clicks and keys only
(rig_weights_ui.py, its own process): Shift+click softens a part, the probe reads the numbers, drag paints up,
Ctrl+drag down, Alt+drag blurs, ] grows the brush, K locks, S smooths, D switches to dual quaternion, posing keeps
the map, undo."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

HERE = Path(__file__).resolve().parent


def test_soft_weights_by_clicks_and_keys():
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "ORRUNFX_VIEWPORT": "software"}
    p = subprocess.run([sys.executable, str(HERE / "rig_weights_ui.py")], env=env, capture_output=True, text=True,
                       timeout=900)  # fmt: skip
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("WEIGHTS ")), None)
    assert line, p.stdout[-2000:] + p.stderr[-4000:]
    r = json.loads(line[len("WEIGHTS ") :])["creature"]
    assert r["softened"], "Shift+click made the hard segment soft"
    assert r["probe"] and next(iter(r["probe"])) == "tent.L.5", "the probe reads the weights under the cursor"
    assert r["add"][1] > r["add"][0] + 0.05, "a drag painted the picked bone up"
    assert r["subtract"] < r["add"][1] - 0.05, "Ctrl+drag painted it down"
    assert r["brush"][1] > r["brush"][0]
    assert r["ops"][:1] == ["add"] and {"subtract", "blur", "smooth"} <= set(r["ops"])
    assert r["locks"] == ["tent.L.5"] and r["deform"] == "dq"
    assert r["soft_pose"] and r["soft_pose"] >= 1.0, "posed, the soft parts are flagged approximate"
    assert r["undone"] and r["left"]
