# SPDX-License-Identifier: GPL-3.0-or-later
"""Rig mode in the app (R1 exit test), with clicks and keys only. Run by tests/app/test_rig_mode.py in its own
process; prints one JSON line.

1. A hatch rigged by hand: Rig mode puts a Rig and a Pose node on it, click the lid, J, click the pin: the hinge
   snaps to the pin's axis; drag the needle to pose it, I keys it, Alt+R clears it, undo brings it back.
2. The excavator (rig.examples): pose the bucket ram by dragging its needle, P flips Physical and back, Tab leaves.
``ORRUNFX_RIG_SHOT`` saves a screenshot of the excavator in Rig mode there (``ORRUNFX_RIG_PHYSICAL=1``: physical,
rocks falling)."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ORRUNFX_VIEWPORT", "software")

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.rig import examples as X  # noqa: E402

inputs: list[str] = []


def wait(w, t=180):
    end = time.monotonic() + t
    while not (not w.busy and w.pending == 0):
        app.processEvents()
        if time.monotonic() > end:
            raise SystemExit("timed out")
        time.sleep(0.01)
    for _ in range(3):
        app.processEvents()


def key(vp, k, mod=Qt.NoModifier, label=""):
    inputs.append(label)
    QTest.keyClick(vp, k, mod)
    app.processEvents()


def move(vp, p: QPointF, buttons=Qt.NoButton, mods=Qt.NoModifier):
    QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, p, QPointF(vp.mapToGlobal(p.toPoint())), Qt.NoButton,
                                           buttons, mods))  # fmt: skip
    app.processEvents()


def press(vp, p: QPointF, kind=QEvent.MouseButtonPress, mods=Qt.NoModifier):
    QApplication.sendEvent(
        vp,
        QMouseEvent(
            kind,
            p,
            QPointF(vp.mapToGlobal(p.toPoint())),
            Qt.LeftButton,
            Qt.LeftButton if kind == QEvent.MouseButtonPress else Qt.NoButton,
            mods,
        ),
    )
    app.processEvents()


def click(vp, p: QPointF, label: str, mods=Qt.NoModifier):
    inputs.append(label)
    press(vp, p, QEvent.MouseButtonPress, mods)
    press(vp, p, QEvent.MouseButtonRelease, mods)


def drag(vp, a: QPointF, b: QPointF, label: str):
    inputs.append(label)
    press(vp, a)
    for t in (0.33, 0.66, 1.0):
        move(vp, QPointF(a.x() + (b.x() - a.x()) * t, a.y() + (b.y() - a.y()) * t), Qt.LeftButton)
    press(vp, b, QEvent.MouseButtonRelease)


def screen(rm, p) -> QPointF:
    xy, _ = rm._project([p])
    return QPointF(float(xy[0, 0]), float(xy[0, 1]))


def frame_view(w, node: str, yaw=-60.0, pitch=18.0):
    cam = w.viewport.camera
    cam.yaw, cam.pitch = math.radians(yaw), math.radians(pitch)
    cam.frame(*w.engine.field(node, frame=float(w.slider.value())).bounds())
    w.viewport.update()
    for _ in range(4):
        app.processEvents()


def hatch(w) -> dict:
    for cmd, args in [
        ("new_scene", {}),
        ("create_node", {"type": "field_box", "name": "frame", "params": {"size": [0.6, 0.4, 0.05], "center": [0, 0, 0.025]}}),
        ("create_node", {"type": "field_box", "name": "lid", "params": {"size": [0.5, 0.36, 0.02], "center": [0.27, 0, 0.07]}}),
        ("create_node", {"type": "field_cylinder", "name": "pin", "params": {"radius": 0.015, "height": 0.42,
                                                                             "center": [0.0, 0, 0.07], "rotation": [90, 0, 0]}}),
        ("create_node", {"type": "field_boolean", "name": "hatch", "params": {"mode": "union"}}),
        ("connect", {"source": "frame", "output": "field", "target": "hatch", "input": "a"}),
        ("connect", {"source": "lid", "output": "field", "target": "hatch", "input": "b"}),
        ("connect", {"source": "pin", "output": "field", "target": "hatch", "input": "b"}),
        ("set_node_flag", {"node": "hatch", "flag": "display"}),
    ]:  # fmt: skip
        w.send(cmd, **args)
    wait(w)
    frame_view(w, "hatch", yaw=-70.0, pitch=30.0)
    vp, rm = w.viewport, w.rig_mode
    vp.setFocus()
    inputs.append("Rig")
    w.stage.mode_actions["rig"].trigger()
    wait(w)
    assert rm.active and rm.pose_node is None, rm.describe()  # opening Rig mode changes nothing in the scene
    rm.refresh()
    lid_at = screen(rm, [0.4, 0.0, 0.08])
    click(vp, lid_at, "click lid")
    assert rm.parts == ["lid"], rm.describe()
    key(vp, Qt.Key_J, label="J")
    pin_at = screen(rm, [-0.0, -0.12, 0.085])
    move(vp, pin_at)
    snapped = dict(rm.place_snap or {})
    click(vp, pin_at, "click pin")
    pie = rm.pie
    assert pie is not None and pie.isVisible()
    inputs.append("pick Hinge")
    pie.chosen.emit("hinge")
    pie.hide()
    wait(w)
    rm.refresh()
    joints = [j for j in rm.joints() if j["kind"] == "hinge"]
    out = {"snapped": snapped, "joint": joints[0] if joints else None}
    # pose by dragging the needle (up-left opens the lid), key it, clear it, undo the clear
    gz = rm.gizmo(joints[0])
    tip = screen(rm, gz["needle"][1])
    drag(vp, tip, QPointF(tip.x() - 60, tip.y() - 60), "drag needle")
    wait(w)
    rm.refresh()
    out["posed"] = rm.row(joints[0]["id"]).get("value")
    key(vp, Qt.Key_I, label="I")
    wait(w)
    ch = json.loads(w.engine.scene.graph["nodes"][rm.pose_node]["params"]["channels"])
    out["keyed"] = bool(ch.get(joints[0]["id"], {}).get("keys"))
    key(vp, Qt.Key_R, Qt.AltModifier, label="Alt+R")
    wait(w)
    rm.refresh()
    out["cleared"] = rm.row(joints[0]["id"]).get("value")
    w.undo()
    wait(w)
    rm.refresh()
    out["undone"] = rm.row(joints[0]["id"]).get("value")
    # Pose: the label over a part picks its joint too (rigging bot, 2026-12-25)
    rm.set_tool("pose")
    rm.joint = None
    rm.refresh()
    rm.overlay.grab()  # the labels are where they were last drawn
    box = next((r for r, jid in rm.tag_joints if jid == joints[0]["id"]), None)
    if box is not None:
        click(vp, box.center(), "click label")
    out["by_label"] = rm.joint == joints[0]["id"]
    key(vp, Qt.Key_Tab, label="Tab")
    out["left"] = not rm.active and w.edit_mode.mode == "object"
    return out


def excavator(w) -> dict:
    e = Engine()
    X.excavator(e)
    path = os.path.join(tempfile.mkdtemp(), "excavator.json")
    e.save_scene(path)
    w.send("load_scene", path=path)
    wait(w)
    w.slider.setValue(30)
    wait(w)
    frame_view(w, "exc_pose", yaw=float(os.environ.get("ORRUNFX_RIG_YAW", "-62")), pitch=14.0)
    vp, rm = w.viewport, w.rig_mode
    vp.setFocus()
    w.stage.mode_actions["rig"].trigger()
    wait(w)
    rm.refresh()
    assert rm.active and rm.pose_node == "exc_pose", rm.describe()
    out = {"story": rm.info.get("story")}
    ram = next(j for j in rm.joints() if j["id"] == "bucket_ram")
    before = rm.row("bucket_ram")["value"]
    tip = screen(rm, rm.gizmo(ram)["needle"][1])
    drag(vp, tip, QPointF(tip.x() + 40, tip.y()), "drag bucket ram")
    wait(w)
    rm.refresh()
    out["ram"] = [before, rm.row("bucket_ram")["value"]]
    rows = [r for r in rm.info.get("rows") or [] if r["id"] == "bucket"]
    out["bucket_state"] = rows[0]["state"] if rows else None
    shot = os.environ.get("ORRUNFX_RIG_SHOT")
    if os.environ.get("ORRUNFX_RIG_PHYSICAL") == "1":
        rm.joint = "bucket"
        w.send(
            "rig_rocks", node="exc_pose", count=14, over="bucket", radius=0.08, height=0.4, spread=0.22, seed=5, at=26
        )
        wait(w)
    key(vp, Qt.Key_P, label="P")
    wait(w)
    rm.refresh()
    out["physical"] = rm.info.get("mode")
    if shot:
        rm.joint = rm.joint or "boom_ram"
        rm.refresh()
        for _ in range(6):
            app.processEvents()
        w.grab().save(shot)
    key(vp, Qt.Key_P, label="P")
    wait(w)
    rm.refresh()
    out["kinematic"] = rm.info.get("mode")
    key(vp, Qt.Key_Tab, label="Tab")
    return out


def main() -> dict:
    w = MainWindow(layout="stage")
    w.show()
    app.processEvents()
    w.resize(1600, 1000)
    for _ in range(5):
        app.processEvents()
    out = {"hatch": hatch(w), "excavator": excavator(w), "inputs": inputs}
    w.close()
    return out


if __name__ == "__main__":
    sys.stdout.write("RIG " + json.dumps(main(), default=str) + "\n")
