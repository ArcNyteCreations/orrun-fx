# SPDX-License-Identifier: GPL-3.0-or-later
"""Rig mode in the app (R1): a hatch rigged by clicks and keys (click-a-pin snaps the hinge, a needle drag poses
it, I keys, Alt+R clears, undo), the excavator posed by its ram's needle and flipped Physical and back; and the
gizmos readable on a mid-grey part, with the mode frame its own colour."""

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


def test_rig_mode_by_clicks_and_keys():
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "ORRUNFX_VIEWPORT": "software"}
    p = subprocess.run([sys.executable, str(HERE / "rig_excavator_ui.py")], env=env, capture_output=True, text=True,
                       timeout=900)  # fmt: skip
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RIG ")), None)
    assert line, p.stdout[-2000:] + p.stderr[-4000:]
    out = json.loads(line[len("RIG ") :])
    h = out["hatch"]
    assert h["joint"]["kind"] == "hinge" and h["joint"]["child"] == "lid"
    assert h["joint"]["axis"] == pytest.approx([0, 1, 0]) and h["joint"]["anchor"][2] == pytest.approx(0.07), (
        "the hinge snapped onto the pin's own axis"
    )
    assert abs(h["posed"]) > 20, "dragging the needle swung the lid"
    assert h["keyed"] and h["cleared"] == 0.0 and h["undone"] == pytest.approx(h["posed"])
    assert h["by_label"], "a click on the lid's label picks its hinge"
    assert h["left"], "Tab went back to Object mode"
    x = out["excavator"]
    assert x["story"].startswith("7 hinges, 3 pistons")
    assert x["ram"][1] != pytest.approx(x["ram"][0], abs=1e-6), "the bucket ram's needle drag moved the ram"
    assert x["physical"] == "physical" and x["kinematic"] == "kinematic"


def _lum(rgb) -> float:
    def ch(c):  # c in 0..1
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def _contrast(a, b) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _over(fg: str, bg) -> tuple:
    from orrunfx.app.stage.glass import colour

    c = colour(fg)  # a QColor
    a = c.alphaF()
    return tuple(a * v / 255.0 + (1 - a) * b for v, b in zip((c.red(), c.green(), c.blue()), bg, strict=True)), a


def test_limit_gizmos_read_on_a_mid_grey_part():
    grey = (0.5, 0.5, 0.5)
    for appearance in ("dark", "light"):
        t = T.build_tokens("stage", appearance=appearance)
        halo, _ = _over(t["rig.halo"], grey)
        ink = VM._hex_rgb(t["rig.gizmo"])
        stop = VM._hex_rgb(t["rig.stop"])
        assert _contrast(ink, halo) >= 7.0, appearance  # the needle on its own halo
        assert _contrast(stop, halo) >= 4.5, appearance  # amber at a limit, on the halo
        assert _contrast(halo, grey) >= 3.0, appearance  # the halo itself stands off the part
        wedge, _ = _over(t["rig.wedge"], grey)
        assert abs(_lum(wedge) - _lum(grey)) > 0.05, appearance  # the limit wedge shows over grey
        frame = VM._hex_rgb(t["rig.frame"])
        for other in ("latch.mark", "signal", "edit.select"):
            assert VM.distance(frame, VM._hex_rgb(t[other])) >= VM.MIN_DISTANCE, (appearance, other)
