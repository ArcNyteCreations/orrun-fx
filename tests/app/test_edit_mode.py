# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit mode in the app (M1): the bracket built from keys and clicks at 200 % UI scale in no more inputs than
Blender needs, with undo through every step; the selection colour; the mode row; Tab in and out."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from orrunfx.app import theme as T
from orrunfx.app import view_modes as VM

HERE = Path(__file__).resolve().parent

# The same bracket in Blender 5.3 (a scene in metres, as ours: a length in mm takes its unit; default bevel = one flat segment): every key and click.
BLENDER = [
    "Tab", "3", "click top", "I", "6", "m", "m", "Enter", "E", "-", "4", "m", "m", "Enter",  # inset and sink the step
    "click end", "E", "4", "0", "m", "m", "Enter",  # raise the block
    "Ctrl+R", "click (place, aimed by hover)", "right-click (keep centered)",  # loop cut
    "2", "click edge", "Shift+click edge", "Ctrl+B", "2", "m", "m", "Enter",  # chamfer two edges
]


def test_bracket_by_keyboard_at_200_percent_no_slower_than_blender():
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "QT_SCALE_FACTOR": "2", "ORRUNFX_VIEWPORT": "software"}
    p = subprocess.run([sys.executable, str(HERE / "edit_bracket.py")], env=env, capture_output=True, text=True,
                       timeout=600)  # fmt: skip
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("BRACKET ")), None)
    assert line, p.stdout[-2000:] + p.stderr[-4000:]
    out = json.loads(line[len("BRACKET "):])
    assert out["dpr"] == 2.0, "ran at 200 %"
    assert [o[0] for o in out["ops"]] == ["inset", "extrude", "extrude", "loopcut", "bevel", "bevel"]
    assert out["states"] == ["ok"] * 6
    assert [o[3] for o in out["ops"][4:]] == ["chamfer", "chamfer"] and out["ops"][4][2] == pytest.approx(0.002)
    assert len(out["inputs"]) <= len(BLENDER), (out["inputs"], BLENDER)
    assert out["undo_counts"] == [4, 3, 2, 1, 0], "every step undoes on its own (the two bevels were one step)"
    assert out["back"], "undo walked the graph back to where it started"


def test_selection_orange_stays_clear_of_amber_and_cyan():
    for appearance in ("dark", "light"):
        t = T.build_tokens("stage", appearance=appearance)
        sel = VM._hex_rgb(t["edit.select"])
        assert VM.signal_distance(sel, t) >= VM.MIN_DISTANCE, appearance
        for other in ("latch.mark", "signal"):
            assert VM.distance(sel, VM._hex_rgb(t[other])) >= VM.MIN_DISTANCE, (appearance, other)
    assert T.TOKENS["edit.select"].lower() == "#ff6200", "Blender orange, moved off Gamma amber (owner 2026-12-14)"
