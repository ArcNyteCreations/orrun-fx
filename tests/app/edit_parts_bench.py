# SPDX-License-Identifier: GPL-3.0-or-later
"""Model two hard-surface benchmark parts with field edits (BUILD M2 exit test, the judges' default: no poly
cage) with keys and clicks only, at the UI scale it is given (QT_SCALE_FACTOR=2 for 200 %): a handgun receiver
(chamfered slide, loop cut, grip, rake, knife-cut ejection port, chamfer, bore) and a sci-fi crate (lid and
front panels, round corners, a knife-cut handle slot). Run by tests/app/test_edit_parts.py in its own process
with the part's name; prints one JSON line: the inputs used, the op list's states, the field's bounds, the
part's kind, and whether undo walked back to the start.

Clicks pick elements (as in Blender); every other input is a key, except orbits where another side must be
seen (Blender needs the same)."""

from __future__ import annotations

import json
import math
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ORRUNFX_VIEWPORT", "software")

import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])

from orrunfx.app.main_window import MainWindow  # noqa: E402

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


def key(vp, k, mod=Qt.NoModifier, label=None):
    inputs.append(label or str(k))
    QTest.keyClick(vp, k, mod)
    app.processEvents()


def typed(vp, text):
    for ch in text:
        key(vp, ch, label=ch)


def shown(w, kind):
    em = w.edit_mode
    em._key = None  # rebuild after each op
    return [s for s in em._features() if s.kind == kind]


def face(w, normal, where=lambda c: True):
    """The visible face facing ``normal`` whose centre passes ``where`` (the largest if several)."""
    n = np.asarray(normal, float)
    got = [s for s in shown(w, "face") if s.visible and s.normal is not None and float(s.normal @ n) > 0.9
           and where(s.centre)]  # fmt: skip
    assert got, f"no visible face toward {normal}: " + "; ".join(
        f"{s.name} {np.round(s.centre, 3)} {None if s.normal is None else np.round(s.normal, 2)} {s.visible}"
        for s in shown(w, "face"))
    return max(got, key=lambda s: len(s.pts)).name


def edge_between(w, fname, normal):
    """The edge of face ``fname`` whose other face faces ``normal``."""
    from orrunfx.fields import features as F

    faces = {s.name: s for s in shown(w, "face")}
    for s in shown(w, "edge"):
        part = F.split(s.name)[0].split("|")[0]
        names = [x if "." in x else f"{part}.{x}" for x in s.name.split("|")]
        if fname in names:
            other = faces.get(next((x for x in names if x != fname), ""))
            if other is not None and other.normal is not None and float(other.normal @ np.asarray(normal)) > 0.9:
                return s.name
    raise AssertionError(f"no edge of {fname} toward {normal}")


def _screen(w, p) -> QPoint:
    xy, _z = w.edit_mode._project(np.asarray(p, float)[None, :])
    return QPoint(int(round(xy[0, 0])), int(round(xy[0, 1])))


def _mid(w, name):
    """Where an element is drawn: a face's centre, or the middle of an edge's drawn line."""
    s = w.edit_mode._resolve_shown(name)
    assert s is not None, f"{name} is not on screen"
    if s.kind == "edge" and len(s.pts) > 2:
        return s.pts[len(s.pts) // 2]
    if s.kind == "edge" and len(s.pts) == 2:
        return s.pts.mean(0)
    return s.centre


def click(w, name, add=False, at=None, kind=None):
    em, vp = w.edit_mode, w.viewport
    pos = _screen(w, _mid(w, name) if at is None else at)
    got = em.feature_at(QPointF(pos), kind) if kind else em.feature_at(QPointF(pos))
    assert got == name, f"clicking {name} at {pos} picks {got}"
    inputs.append(f"click {name}")
    QTest.mouseClick(vp, Qt.LeftButton, Qt.ShiftModifier if add else Qt.NoModifier, pos)
    app.processEvents()


def hover(w, name):
    p = QPointF(_screen(w, _mid(w, name)))
    vp = w.viewport
    QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, p, QPointF(vp.mapToGlobal(p.toPoint())), Qt.NoButton,
                                           Qt.NoButton, Qt.NoModifier))  # fmt: skip
    app.processEvents()


def view(w, yaw, pitch, node, label=None):
    cam = w.viewport.camera
    cam.yaw, cam.pitch = math.radians(yaw), math.radians(pitch)
    cam.frame(*w.engine.field(node).bounds())
    w.viewport.update()
    app.processEvents()
    if label:
        inputs.append(label)


def knife_on_face(w, face_name, pts, close=True):
    """K, then clicks at world points on a face; a click back on the first point closes the loop and cuts."""
    em, vp = w.edit_mode, w.viewport
    key(vp, Qt.Key_K, label="K")
    first = _screen(w, pts[0])
    assert em.feature_at(QPointF(first), "face") == face_name, (face_name, em.feature_at(QPointF(first), "face"))
    for p in [*pts, pts[0]] if close else pts:
        inputs.append("knife click")
        QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, _screen(w, p))
        app.processEvents()
    if not close:
        key(vp, Qt.Key_Return, label="Enter")
    wait(w)


def bevel(w, vp, mm, profile):
    key(vp, Qt.Key_B, Qt.ControlModifier, label="Ctrl+B")
    if w.edit_mode.modal is not None and w.edit_mode.modal.profile != profile:
        key(vp, Qt.Key_C, label="C")
    typed(vp, mm)
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)


def receiver(w, vp) -> str:
    w.send("create_node", type="field_box", name="hull", params={"size": [0.18, 0.03, 0.05], "center": [0, 0, 0.025]})
    w.send("set_node_flag", node="hull", flag="display")
    wait(w)
    view(w, 240.0, 25.0, "hull")  # the right (+y) side, the muzzle (+x) and the top
    key(vp, Qt.Key_Tab, label="Tab")
    # 1. taper the slide: chamfer both top edges 8 mm
    key(vp, Qt.Key_2, label="2")
    click(w, "hull.+y|hull.+z")
    click(w, "hull.+z|hull.-y", add=True, kind="edge")
    bevel(w, vp, "8mm", "chamfer")
    # 2. a loop cut round the middle
    key(vp, Qt.Key_R, Qt.ControlModifier, label="Ctrl+R")
    hover(w, "hull.+y|hull.-z")
    key(vp, Qt.Key_Return, label="Enter")  # Blender: click
    key(vp, Qt.Key_Return, label="Enter")  # Blender: right-click (centred)
    wait(w)
    # 3. the grip: the rear bottom face down 90 mm, then raked 15 degrees (R on the extruded face tilts the block)
    view(w, 240.0, -20.0, "hull", label="orbit (middle-drag)")  # from below (the receiver lies on z = 0)
    key(vp, Qt.Key_3, label="3")
    click(w, face(w, [0, 0, -1], lambda c: c[0] < 0))
    key(vp, Qt.Key_E, label="E")
    typed(vp, "90mm")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    key(vp, Qt.Key_R, label="R")
    key(vp, Qt.Key_Y, label="Y")
    typed(vp, "15")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    # 4. the ejection port: a knife loop on the right side, sunk 3 mm (the cut region comes selected)
    view(w, 240.0, 15.0, "hull", label="orbit (middle-drag)")
    side = face(w, [0, 1, 0], lambda c: c[0] > 0.0)
    y = 0.015
    knife_on_face(w, side, [[0.02, y, 0.03], [0.055, y, 0.03], [0.055, y, 0.044], [0.02, y, 0.044]])
    key(vp, Qt.Key_E, label="E")
    typed(vp, "-3mm")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    # 5. chamfer the muzzle top edge 3 mm
    key(vp, Qt.Key_2, label="2")
    muzzle = face(w, [1, 0, 0], lambda c: c[0] > 0.05)
    click(w, edge_between(w, muzzle, [0, 0, 1]))
    bevel(w, vp, "3mm", "chamfer")
    # 6. the bore: inset the muzzle 7 mm and sink it 150 mm
    key(vp, Qt.Key_3, label="3")
    click(w, face(w, [1, 0, 0], lambda c: c[0] > 0.05))
    key(vp, Qt.Key_I, label="I")
    typed(vp, "7mm")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    key(vp, Qt.Key_E, label="E")
    typed(vp, "-150mm")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    return "hull"


def crate(w, vp) -> str:
    w.send("create_node", type="field_box", name="crate", params={"size": [0.6, 0.4, 0.4], "center": [0, 0, 0.2]})
    w.send("set_node_flag", node="crate", flag="display")
    wait(w)
    view(w, 122.0, 28.0, "crate")  # front (-y), right (+x), top
    key(vp, Qt.Key_Tab, label="Tab")
    # 1. the lid and front panels: inset 30 mm, sink 10 mm
    key(vp, Qt.Key_3, label="3")
    for f in ("crate.+z", "crate.-y"):
        click(w, f)
        key(vp, Qt.Key_I, label="I")
        typed(vp, "30mm")
        key(vp, Qt.Key_Return, label="Enter")
        wait(w)
        key(vp, Qt.Key_E, label="E")
        typed(vp, "-10mm")
        key(vp, Qt.Key_Return, label="Enter")
        wait(w)
    # 2. round corners: the four upright edges bevelled 20 mm (one stays hidden: X-ray shows it)
    key(vp, Qt.Key_2, label="2")
    key(vp, Qt.Key_Z, Qt.AltModifier, label="Alt+Z")
    first = True
    for e in ("crate.+x|crate.-y", "crate.+x|crate.+y", "crate.-x|crate.-y", "crate.+y|crate.-x"):
        click(w, e, add=not first, kind="edge")
        first = False
    key(vp, Qt.Key_Z, Qt.AltModifier, label="Alt+Z")
    bevel(w, vp, "20mm", "round")
    # 3. a handle slot in the right end: a knife loop, sunk 40 mm
    key(vp, Qt.Key_3, label="3")
    x = 0.3
    knife_on_face(w, "crate.+x", [[x, -0.08, 0.26], [x, 0.08, 0.26], [x, 0.08, 0.31], [x, -0.08, 0.31]])
    key(vp, Qt.Key_E, label="E")
    typed(vp, "-40mm")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    return "crate"


def main(part: str) -> dict:
    w = MainWindow(layout="stage")
    w.show()
    app.processEvents()
    w.resize(1600, 1000)
    for _ in range(5):
        app.processEvents()
    start = json.dumps(w.engine.scene.graph, sort_keys=True)
    steps_before = len(w.engine.get_history()["undo"])
    vp = w.viewport
    vp.setFocus()
    node = {"receiver": receiver, "crate": crate}[part](w, vp)
    en = w.edit_mode.edit_node()
    data = w.engine.field_edit_ops(en)
    ops = [o["op"] for o in data["ops"]]
    states = [r["status"] for r in data["report"]]
    lo, hi = w.engine.field(en).bounds()
    kinds = {k: v["kind"] for k, v in w.engine.field(en).recipe().nodes.items() if k == node}
    shot = os.environ.get("ORRUNFX_PARTS_SHOT")
    if shot:
        w.edit_mode.set_mode("object")
        view(w, 235.0, 22.0, en)
        wait(w)
        end = time.monotonic() + 20  # the viewport meshes the field off the UI thread
        while time.monotonic() < end:
            app.processEvents()
            time.sleep(0.05)
        w.grab().save(shot)
    made = len(w.engine.get_history()["undo"]) - steps_before
    for _ in range(made):
        w.undo()
        wait(w)
    back = json.dumps(w.engine.scene.graph, sort_keys=True) == start
    w.close()
    return {"inputs": inputs, "ops": ops, "states": states, "bounds": [list(map(float, lo)), list(map(float, hi))],
            "kind": kinds.get(node), "back": back, "dpr": vp.devicePixelRatioF()}  # fmt: skip


if __name__ == "__main__":
    out = main(sys.argv[1])
    sys.stdout.write("PARTS " + json.dumps(out) + "\n")
