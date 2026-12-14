# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit mode on poly cages in the app (M2 exit test): a handgun receiver and a sci-fi crate box-modelled from
keys and clicks at 200 % UI scale in no more inputs than Blender needs, with undo through every step."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

HERE = Path(__file__).resolve().parent

# The same parts in Blender 5.3 (mm scene units): every key, click and orbit. A box in Blender needs a
# Subdivision Surface (Ctrl+2) and all edges creased (A, Shift+E 1) to match a promoted box: sharp until told.
BLENDER = {
    "receiver": [
        "Tab", "Ctrl+2", "A", "Shift+E", "1", "Enter",
        "2", "click edge", "Shift+click edge", "S", "Y", "0", ".", "7", "Enter",  # taper the slide
        "Ctrl+R", "click (place)", "right-click (centred)",  # loop cut
        "orbit", "3", "click face", "E", "9", "0", "Enter", "R", "Y", "1", "5", "Enter",  # grip and rake
        "orbit", "K", "click", "click", "Enter", "K", "click", "click", "Enter",  # ejection port cuts
        "click face", "I", "4", "Enter", "E", "-", "3", "Enter",  # sink the port
        "2", "click edge", "Ctrl+B", "3", "Enter",  # chamfer (one segment)
        "3", "click face", "orbit", "Shift+click face", "I", "7", "Enter", "Ctrl+E", "click Bridge Edge Loops",
    ],
    "crate": [
        "Tab", "Ctrl+2", "A", "Shift+E", "1", "Enter",
        "3", "click top", "I", "3", "0", "Enter", "E", "-", "1", "0", "Enter",
        "click front", "I", "3", "0", "Enter", "E", "-", "1", "0", "Enter",
        "2", "Alt+Z", "click", "Shift+click", "Shift+click", "Shift+click", "Alt+Z", "Shift+E", "0", ".", "6", "Enter",
        "3", "click end", "orbit", "Shift+click end", "I", "8", "0", "Enter", "E", "-", "4", "0", "Enter",
    ],
}  # fmt: skip
OPS = {
    "receiver": ["cage", "scale", "loopcut", "extrude", "rotate", "knife", "knife", "inset", "extrude", "bevel",
                 "inset", "bridge"],
    "crate": ["inset", "extrude", "inset", "extrude", "cage", "crease", "inset", "extrude"],
}  # fmt: skip


@pytest.mark.parametrize("part", ["receiver", "crate"])
def test_box_modelling_on_a_cage_at_200_percent_no_slower_than_blender(part):
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "QT_SCALE_FACTOR": "2", "ORRUNFX_VIEWPORT": "software"}
    p = subprocess.run([sys.executable, str(HERE / "edit_cage_bench.py"), part], env=env, capture_output=True,
                       text=True, timeout=900)  # fmt: skip
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("CAGE ")), None)
    assert line, p.stdout[-2000:] + p.stderr[-4000:]
    out = json.loads(line[len("CAGE "):])
    assert out["dpr"] == 2.0, "ran at 200 %"
    assert out["ops"] == OPS[part]
    assert out["states"] == ["ok"] * len(OPS[part]), out["states"]
    assert out["kind"] == "cage", "the part became a poly cage, with the same name"
    assert len(out["inputs"]) <= len(BLENDER[part]), (len(out["inputs"]), len(BLENDER[part]), out["inputs"])
    assert out["back"], "undo walked the graph back to where it started"
    lo, hi = out["bounds"]
    if part == "receiver":
        assert lo[2] < -0.08, "the grip hangs 90 mm below"
    else:
        assert hi[0] - lo[0] == pytest.approx(0.6, abs=0.02)
