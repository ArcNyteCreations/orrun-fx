# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit mode on fields in the app (M2 exit test, after the judges' call: field feature edits are the hard-surface
default, the poly cage is opt-in): a handgun receiver and a sci-fi crate modelled from keys and clicks at 200 % UI
scale in no more inputs than Blender needs, staying parametric primitives (no cage), with undo through every step."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

HERE = Path(__file__).resolve().parent

# The same parts in Blender 5.3 (a scene in metres, as ours: a length in mm takes its unit; plain hard-surface mesh: no subdivision), every key, click and
# orbit. Blender's bevel is one segment (a chamfer) by default; rounding takes wheel turns for segments.
BLENDER = {
    "receiver": [
        "Tab", "2", "click edge", "Shift+click edge", "Ctrl+B", "8", "m", "m", "Enter",  # chamfer the slide
        "Ctrl+R", "click (place)", "right-click (centered)",  # loop cut
        "orbit", "3", "click face", "E", "9", "0", "m", "m", "Enter", "R", "Y", "1", "5", "Enter",  # grip and rake
        "orbit", "K", "click", "click", "click", "click", "click first", "Enter",  # port outline
        "click face", "E", "-", "3", "m", "m", "Enter",  # sink the port
        "2", "click edge", "Ctrl+B", "3", "m", "m", "Enter",  # chamfer
        "3", "click face", "I", "7", "m", "m", "Enter", "E", "-", "1", "5", "0", "m", "m", "Enter",  # bore
    ],
    "crate": [
        "Tab", "3", "click top", "I", "3", "0", "m", "m", "Enter", "E", "-", "1", "0", "m", "m", "Enter",
        "click front", "I", "3", "0", "m", "m", "Enter", "E", "-", "1", "0", "m", "m", "Enter",
        "2", "Alt+Z", "click", "Shift+click", "Shift+click", "Shift+click", "Alt+Z",
        "Ctrl+B", "2", "0", "m", "m", "wheel", "wheel", "wheel", "wheel", "Enter",  # round: segments by wheel
        "3", "K", "click", "click", "click", "click", "click first", "Enter", "click face", "E", "-", "4", "0", "m", "m", "Enter",
    ],
}  # fmt: skip
OPS = {
    "receiver": ["bevel", "bevel", "loopcut", "extrude", "rotate", "knife", "extrude", "bevel", "inset", "extrude"],
    "crate": ["inset", "extrude", "inset", "extrude", "bevel", "bevel", "bevel", "bevel", "knife", "extrude"],
}  # fmt: skip
KIND = {"receiver": "box", "crate": "box"}


@pytest.mark.parametrize("part", ["receiver", "crate"])
def test_hard_surface_field_edits_at_200_percent_no_slower_than_blender(part):
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "QT_SCALE_FACTOR": "2", "ORRUNFX_VIEWPORT": "software"}
    p = subprocess.run([sys.executable, str(HERE / "edit_parts_bench.py"), part], env=env, capture_output=True,
                       text=True, timeout=900)  # fmt: skip
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("PARTS ")), None)
    assert line, p.stdout[-2000:] + p.stderr[-4000:]
    out = json.loads(line[len("PARTS "):])
    assert out["dpr"] == 2.0, "ran at 200 %"
    assert out["ops"] == OPS[part], out["ops"]
    assert out["states"] == ["ok"] * len(OPS[part]), out["states"]
    assert out["kind"] == KIND[part], "field edits keep the part a parametric primitive (no cage)"
    assert len(out["inputs"]) <= len(BLENDER[part]), (len(out["inputs"]), len(BLENDER[part]), out["inputs"])
    assert out["back"], "undo walked the graph back to where it started"
    lo, hi = out["bounds"]
    if part == "receiver":
        assert lo[2] < -0.08, "the grip hangs 90 mm below"
    else:
        assert hi[0] - lo[0] == pytest.approx(0.6, abs=0.02)
