# SPDX-License-Identifier: GPL-3.0-or-later
"""Model the bracket from the Edit mode mockup (BUILD M1 exit test) with keys and clicks only, then undo every
step. Run by tests/app/test_edit_mode.py in its own process, at the UI scale it is given (QT_SCALE_FACTOR=2 for
200 %); prints one JSON line: the inputs used, the op list's states, and whether undo walked back to the start.

Clicks pick elements (as in Blender); every other input is a key. Nothing drags."""

from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ORRUNFX_VIEWPORT", "software")

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])

from orrunfx.app.main_window import MainWindow  # noqa: E402

inputs: list[str] = []


def wait(w, cond=None, t=120):
    end = time.monotonic() + t
    while not (not w.busy and w.pending == 0 and (cond is None or cond())):
        app.processEvents()
        if time.monotonic() > end:
            raise SystemExit("timed out")
        time.sleep(0.01)
    for _ in range(3):
        app.processEvents()


def key(vp, k, mod=Qt.NoModifier, label=None):
    inputs.append(label or (k if isinstance(k, str) else QTest.__name__ and str(k)))
    QTest.keyClick(vp, k, mod)
    app.processEvents()


def typed(vp, text):
    for ch in text:
        key(vp, ch, label=ch)


def _at(w, name) -> QPoint:
    em = w.edit_mode
    s = em._resolve_shown(name)
    assert s is not None, f"{name} is not on screen"
    xy, _z = em._project(s.centre[None, :])
    return QPoint(int(round(xy[0, 0])), int(round(xy[0, 1])))


def hover(w, name):
    """Move the mouse over an element (not an input: Blender's loop cut is aimed the same way)."""
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent

    p = QPointF(_at(w, name))  # a real move event: QTest.mouseMove sends none offscreen at 200 %
    vp = w.viewport
    QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, p, QPointF(vp.mapToGlobal(p.toPoint())), Qt.NoButton,
                                           Qt.NoButton, Qt.NoModifier))
    app.processEvents()


def click(w, name, add=False):
    """Click the named element where it shows on screen (the centre of its drawn points)."""
    em, vp = w.edit_mode, w.viewport
    s = em._resolve_shown(name)
    assert s is not None, f"{name} is not on screen"
    xy, _z = em._project(s.centre[None, :])
    pos = QPoint(int(round(xy[0, 0])), int(round(xy[0, 1])))
    got = em.feature_at(pos)
    assert got == name, f"clicking {name} at {pos} picks {got}"
    inputs.append(f"click {name}")
    QTest.mouseClick(vp, Qt.LeftButton, Qt.ShiftModifier if add else Qt.NoModifier, pos)
    app.processEvents()


def main() -> dict:
    w = MainWindow(layout="stage")
    w.show()
    app.processEvents()
    w.resize(1600, 1000)
    for _ in range(5):
        app.processEvents()
    for cmd, args in [
        ("create_node", {"type": "field_box", "name": "hull", "params": {"size": [0.12, 0.06, 0.04], "center": [0, 0, 0.02]}}),
        ("create_node", {"type": "field_cylinder", "name": "pin_cut", "params": {"radius": 0.008, "height": 0.08,
                                                                                 "center": [0.03, 0, 0.02], "rotation": [90, 0, 0]}}),
        ("create_node", {"type": "field_boolean", "name": "body", "params": {"mode": "subtract"}}),
        ("connect", {"source": "hull", "output": "field", "target": "body", "input": "a"}),
        ("connect", {"source": "pin_cut", "output": "field", "target": "body", "input": "b"}),
        ("set_node_flag", {"node": "body", "flag": "display"}),
    ]:
        w.send(cmd, **args)
    wait(w)
    start = json.dumps(w.engine.scene.graph, sort_keys=True)
    steps_before = len(w.engine.get_history()["undo"])
    vp = w.viewport
    vp.setFocus()
    import math

    cam = w.viewport.camera
    cam.yaw, cam.pitch = math.radians(122.0), math.radians(28.0)  # the mockup's view: front (-y), right (+x), top
    cam.frame(*w.engine.field("body").bounds())
    vp.update()
    app.processEvents()
    key(vp, Qt.Key_Tab, label="Tab")
    assert w.edit_mode.mode == "edit"
    # 1. the step: the left part of the top comes down 20 mm (extrude inward cuts a step)
    click(w, "hull.+z")
    key(vp, Qt.Key_I, label="I")
    typed(vp, "6mm")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    key(vp, Qt.Key_E, label="E")
    typed(vp, "-4mm")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    # 2. the tall block: the +x end grows 40 mm
    click(w, "hull.+x")
    key(vp, Qt.Key_E, label="E")
    typed(vp, "40mm")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    # 3. a loop cut across the top
    key(vp, Qt.Key_R, Qt.ControlModifier, label="Ctrl+R")
    hover(w, "hull.+y|hull.+z")
    key(vp, Qt.Key_Return, label="Enter")  # places the cut (Blender: click)
    key(vp, Qt.Key_Return, label="Enter")  # keeps it centred (Blender: right-click)
    wait(w)
    # 4. chamfer two edges 2 mm
    key(vp, Qt.Key_2, label="2")
    click(w, "hull.+z|hull.-x")
    click(w, "hull.+z|hull.-y", add=True)
    key(vp, Qt.Key_B, Qt.ControlModifier, label="Ctrl+B")
    if w.edit_mode.modal is not None and w.edit_mode.modal.profile != "chamfer":
        key(vp, Qt.Key_C, label="C")
    typed(vp, "2mm")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    en = w.edit_mode.edit_node()
    data = w.engine.field_edit_ops(en)
    ops = [(o["op"], o["target"], o.get("value"), o.get("profile")) for o in data["ops"]]
    states = [r["status"] for r in data["report"]]
    made = len(w.engine.get_history()["undo"]) - steps_before
    shot = os.environ.get("ORRUNFX_BRACKET_SHOT")
    if shot:
        w.grab().save(shot)
    # undo every step, one at a time: each removes one op (or the node with the first)
    counts = []
    for _ in range(made):
        w.undo()
        wait(w)
        n = w.engine.scene.graph["nodes"].get(en)
        counts.append(len(json.loads(n["params"]["ops"])) if n else 0)
    back = json.dumps(w.engine.scene.graph, sort_keys=True) == start
    scale = float(os.environ.get("QT_SCALE_FACTOR", "1"))
    w.close()
    return {"inputs": inputs, "ops": ops, "states": states, "undo_counts": counts, "back": back, "scale": scale,
            "dpr": vp.devicePixelRatioF()}


if __name__ == "__main__":
    out = main()
    sys.stdout.write("BRACKET " + json.dumps(out) + "\n")
