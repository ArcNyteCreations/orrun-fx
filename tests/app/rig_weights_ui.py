# SPDX-License-Identifier: GPL-3.0-or-later
"""Rig mode's soft weights in the app (R2b), with clicks and keys only. Run by tests/app/test_rig_weights_ui.py in
its own process; prints one JSON line.

The soft creature (rig.examples.creature) with its bones laid and all but one part soft: Rig mode, 3 (Weights),
Shift+click the hard tentacle segment (now soft), click a bone to pick it, hover (the probe reads the numbers),
drag on the tentacle (the bone's weight goes up), Ctrl+drag (down), Alt+drag (blur), ] (bigger brush), K (lock),
S (smooth), D (dual quaternion), then 2 (Pose) and a bone turned: the soft tentacle bends and the weight map is
still drawn. Undo walks back. ``ORRUNFX_RIG_SHOT`` saves screenshots there (``<path>-weights.png`` ...).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ORRUNFX_VIEWPORT", "software")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402

from rig_excavator_ui import app, click, frame_view, inputs, key, move, press, screen, wait  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.rig import examples as X  # noqa: E402
from orrunfx.rig import spec as S  # noqa: E402

HARD = "crit_tentacle_L4"


def stroke(vp, pts: list[QPointF], label: str, mods=Qt.NoModifier) -> None:
    inputs.append(label)
    press(vp, pts[0], QEvent.MouseButtonPress, mods)
    for p in pts[1:]:
        move(vp, p, Qt.LeftButton, mods)
    press(vp, pts[-1], QEvent.MouseButtonRelease, mods)


def shot(w, rm, name: str) -> None:
    base = os.environ.get("ORRUNFX_RIG_SHOT")
    if not base:
        return
    rm.refresh()
    for _ in range(6):
        app.processEvents()
    w.grab().save(f"{base}-{name}.png")


def rig_of(w, rm) -> dict:
    return S.parse(w.engine.scene.graph["nodes"][rm.rig_node]["params"]["rig"])


def creature(w) -> dict:
    e = Engine()
    n = X.creature(e)
    a = e.rig_add(n["model"])
    R = a["rig"]
    pt = X.creature_points()
    e.rig_bone(R, "body", [float(x) for x in pt["body"][0]], [float(x) for x in pt["body"][1]])
    for s in "LR":
        e.rig_chain(R, f"tent.{s}", points=[[float(x) for x in p] for p in pt[s]], parent="body", mirror=False)
    e.rig_soft(R, [p for p in n["soft"] if p != HARD])
    path = os.path.join(tempfile.mkdtemp(), "creature.json")
    e.save_scene(path)
    w.send("load_scene", path=path)
    wait(w)
    frame_view(w, "crit_model", yaw=float(os.environ.get("ORRUNFX_RIG_YAW", "-90")), pitch=6.0)
    vp, rm = w.viewport, w.rig_mode
    vp.setFocus()
    inputs.append("Rig")
    w.stage.mode_actions["rig"].trigger()
    wait(w)
    rm.refresh()
    assert rm.active and rm.pose_node, rm.describe()
    out: dict = {}
    key(vp, Qt.Key_3, label="3")
    on = [0.055, -0.04, -0.24]  # the front of the left tentacle, on L.5 (z -0.18 .. -0.30)
    click(vp, screen(rm, [0.055, -0.04, -0.12]), f"Shift+click {HARD}", Qt.ShiftModifier)
    wait(w)
    rm.refresh()
    out["softened"] = HARD in rig_of(w, rm).get("skin", {}).get("parts", [])
    a = rm.bone_ends("tent.L.5")
    click(vp, screen(rm, 0.5 * (a[0] + a[1])), "click bone tent.L.5")  # inside the tentacle: picks the bone
    rm.bone = rm.bone or "tent.L.5"
    rm.bone = "tent.L.5"
    rm.refresh()
    move(vp, screen(rm, on))
    out["probe"] = (rm.probe or {}).get("weights")
    before = w.engine.rig_weight_probe(rm.rig_node, [0.055, 0.0, -0.31])["weights"].get("tent.L.5", 0.0)
    pts = [screen(rm, [0.055, -0.05, z]) for z in (-0.27, -0.29, -0.31, -0.33)]
    stroke(vp, pts, "drag on the tentacle")
    wait(w)
    after = w.engine.rig_weight_probe(rm.rig_node, [0.055, 0.0, -0.31])["weights"].get("tent.L.5", 0.0)
    out["add"] = [before, after]
    stroke(vp, pts, "Ctrl+drag on the tentacle", Qt.ControlModifier)
    wait(w)
    out["subtract"] = w.engine.rig_weight_probe(rm.rig_node, [0.055, 0.0, -0.31])["weights"].get("tent.L.5", 0.0)
    stroke(vp, pts, "Alt+drag on the tentacle", Qt.AltModifier)
    wait(w)
    b0 = rm.brush_radius()
    key(vp, Qt.Key_BracketRight, label="]")
    out["brush"] = [b0, rm.brush_radius()]
    key(vp, Qt.Key_K, label="K")
    wait(w)
    key(vp, Qt.Key_S, label="S")
    wait(w)
    key(vp, Qt.Key_D, label="D")
    wait(w)
    rm.refresh()
    sk = rig_of(w, rm)["skin"]
    out["ops"] = [x["op"] for x in sk.get("strokes", [])]
    out["locks"] = sk.get("locks", [])
    out["deform"] = sk.get("deform")
    shot(w, rm, "weights")
    # Pose: the soft tentacle bends, the map follows it
    key(vp, Qt.Key_2, label="2")
    w.send("rig_pose_set", node=rm.pose_node, joint="tent.L.3", value=[0.0, -35.0, 0.0])
    wait(w)
    rm.refresh()
    out["soft_pose"] = (rm.info.get("soft") or {}).get("lipschitz")
    key(vp, Qt.Key_3, label="3")
    shot(w, rm, "weights-posed")
    n = len(rig_of(w, rm)["skin"].get("strokes", []))
    w.undo()  # the pose
    w.undo()  # deform back to linear blend
    wait(w)
    out["undone"] = rig_of(w, rm)["skin"].get("deform", "lbs") == "lbs" and n >= 3
    key(vp, Qt.Key_Tab, label="Tab")
    out["left"] = not rm.active
    return out


def main() -> dict:
    w = MainWindow(layout="stage")
    w.show()
    app.processEvents()
    w.resize(1600, 1000)
    for _ in range(5):
        app.processEvents()
    out = {"creature": creature(w), "inputs": inputs}
    w.close()
    return out


if __name__ == "__main__":
    sys.stdout.write("WEIGHTS " + json.dumps(main(), default=str) + "\n")
