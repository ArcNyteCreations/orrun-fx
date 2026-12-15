# SPDX-License-Identifier: GPL-3.0-or-later
"""Sculpt mode in the app (M3 exit test, docs/SCULPT_MODE.md): a Character Body arm sculpted with the mouse and
keys. A Muscle layer made with the arm straight rides on the biceps when the elbow flexes; a corrective made at
120° is gone straight and full at 120° and past it; a longer upper arm (its joint handle dragged) keeps every
layer; undo walks back to the start. Runs tests/app/sculpt_bench.py in its own process."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
if os.environ.get("ORRUNFX_REQUIRE_NATIVE") != "1":  # Sculpt runs on the compiled core only (docs/NATIVE_CORE.md)
    from orrunfx.core import native

    if not native.has("SculptStroke"):
        pytest.skip("Sculpt needs the compiled core (the Compiled core CI job runs this)", allow_module_level=True)

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def run():
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "ORRUNFX_VIEWPORT": "software"}
    p = subprocess.run([sys.executable, str(HERE / "sculpt_bench.py")], env=env, capture_output=True, text=True,
                       timeout=1200)  # fmt: skip
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("SCULPT ")), None)
    assert line, p.stdout[-2000:] + p.stderr[-4000:]
    return json.loads(line[len("SCULPT "):])


def test_sculpt_mode_enters_on_a_body(run):
    assert run["entered"]
    assert run["stage"], "the Stage layout (the panel lives there)"


def test_a_muscle_layer_rides_on_the_flexed_biceps(run):
    assert run["bulge_mm"] > 5.0, "three Clay Strips drags raised the biceps"
    grown = run["biceps_surface_sculpted_mm"] - run["biceps_surface_mm"]
    # flexed 100°, the biceps' middle still carries the bulge (it moved with the muscle, not stayed in space)
    assert run["biceps_surface_flexed_mm"] - run["biceps_surface_mm"] > 0.6 * grown, run


def test_a_corrective_blends_in_by_the_joint_angle(run):
    c = run["corrective"]
    assert c["driver"] == "lowerarm01.L" and c["keys"] == [120.0], c
    assert c["at_120_mm"] > 1.0, "the Inflate drag raised the elbow's back"
    assert abs(c["adds_at_0_mm"]) < 0.3, "straight, the corrective is off"
    assert c["adds_at_120_mm"] > 1.0, "at its key it is full"
    assert 0.0 <= c["adds_at_60_mm"] < c["adds_at_120_mm"], "between rest and its key it blends in"
    assert [c[f"weight_at_{a}"] for a in (0, 120, 160)] == [0.0, 1.0, 1.0], "off at rest, full at its key, held past"
    assert 0.0 < c["weight_at_60"] < 1.0, c
    # past its key the full offset stays on: the elbow's back turns further, so less of it faces the same way
    assert c["adds_at_160_mm"] > 0.25 * c["adds_at_120_mm"], "past its key it is still on (no pop back to nothing)"


def test_a_longer_bone_keeps_the_layers(run):
    assert 1.2 < run["lengths"]["upperarm01.L"] < 1.4, run["lengths"]
    grown = run["biceps_surface_sculpted_mm"] - run["biceps_surface_mm"]
    assert run["biceps_surface_after_drag_mm"] - run["biceps_surface_mm"] > 0.6 * grown, run
    assert [ly[:3] for ly in run["layers"]] == [["arm_sculpt1", "muscle", 3], ["arm_sculpt1_sculpt1", "skin", 1]]


def test_undo_walks_back_to_the_start(run):
    assert run["back"]
