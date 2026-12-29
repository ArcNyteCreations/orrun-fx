# SPDX-License-Identifier: GPL-3.0-or-later
"""Rig mode's bone tools in the app (R2a): the robot rigged by clicks and keys only (rig_bones_ui.py, its own
process): a root bone by two clicks, a bone from its tail, an arm chain by a stroke (mirrored), Shift+I, the IK end
dragged in Pose, F to FK keeping the pose, a bone turned, Weights: A, Alt+click and click, undo."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from orrunfx.rig import solve as K

pytest.importorskip("PySide6")

HERE = Path(__file__).resolve().parent


def test_bones_by_clicks_and_keys():
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "ORRUNFX_VIEWPORT": "software"}
    p = subprocess.run([sys.executable, str(HERE / "rig_bones_ui.py")], env=env, capture_output=True, text=True,
                       timeout=900)  # fmt: skip
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("BONES ")), None)
    assert line, p.stdout[-2000:] + p.stderr[-4000:]
    r = json.loads(line[len("BONES ") :])["robot"]
    assert r["tool"] == "build"
    root = r["root"]
    assert root["parent"] == "world" and abs(root["head"][1]) < 2e-3 and abs(root["tail"][1]) < 2e-3, (
        "two clicks on the chest's front: a bone through its middle, not on its skin"
    )
    assert r["head_bone"]["name"] == "bot_head" and r["head_bone"]["parent"] == "bot_chest"
    assert {"bot_upper_arm.L.1", "bot_upper_arm.L.2", "bot_upper_arm.R.1", "bot_upper_arm.R.2"} <= set(r["bones"]), (
        "the stroke along the left arm laid a chain, mirrored to the right"
    )
    assert r["chains"] == {"bot_upper_arm.L.2.ik": "ik"}
    assert r["ik"]["after"] != pytest.approx(r["ik"]["before"], abs=1e-3) and r["ik"]["state"] == "ok"
    assert r["fk"]["mode"] == "fk", "F switched the chain to FK"
    assert r["fk_turn"][1] != pytest.approx(r["fk_turn"][0], abs=1e-3), "dragging the forearm turned it"
    turn = [K.euler(v) if isinstance(v, list) else K.rot([1, 0, 0], v) for v in r["typed_turn"]]
    assert np.degrees(np.arccos((np.trace(turn[0].T @ turn[1]) - 1) / 2)) == pytest.approx(45, abs=0.01), "R 45 Return"
    assert r["typed_turn"][1] == pytest.approx(r["typed_preview"]) and r["dropped_turn"] == r["typed_turn"][1], "Esc puts it back"
    assert r["bound"]["bot_hand_L"] == "bot_upper_arm.L.2" and r["bound"]["bot_upper_arm_R"] == "bot_upper_arm.R.1"
    assert r["unbound"] and r["rebound"] == "bot_chest" and r["undone"] and r["left"]
