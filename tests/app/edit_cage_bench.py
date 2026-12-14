# SPDX-License-Identifier: GPL-3.0-or-later
"""Box-model two benchmark parts on poly cages (BUILD M2 exit test) with keys and clicks only, at the UI scale
it is given (QT_SCALE_FACTOR=2 for 200 %): a handgun receiver (taper, loop cut, grip, rake, knife-cut
ejection port, bridged bore, chamfer) and a sci-fi crate (lid and front panels, handle pockets, soft creased
corners). Run by tests/app/test_edit_cage.py in its own process with the part's name; prints one JSON line:
the inputs used, the op list's states, the field's bounds, and whether undo walked back to the start.

Clicks pick elements (as in Blender); every other input is a key, except one orbit where the far side must be
seen (Blender needs the same). Element names come from where they are, since cage ops name what they make."""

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


def knife_click(w, name, at):
    """A knife click on an edge at a world point (the knife picks edges by itself)."""
    em, vp = w.edit_mode, w.viewport
    pos = _screen(w, at)
    assert em.feature_at(QPointF(pos), "edge") == name, (name, em.feature_at(QPointF(pos), "edge"))
    inputs.append(f"knife click {name}")
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, pos)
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


def receiver(w, vp) -> str:
    w.send("create_node", type="field_box", name="hull", params={"size": [0.18, 0.03, 0.05], "center": [0, 0, 0.025]})
    w.send("set_node_flag", node="hull", flag="display")
    wait(w)
    view(w, 240.0, 25.0, "hull")  # the right (+y) side, the muzzle (+x) and the top
    key(vp, Qt.Key_Tab, label="Tab")
    # 1. taper the slide: the two top edges in to 70 %
    key(vp, Qt.Key_2, label="2")
    click(w, "hull.+y|hull.+z")
    click(w, "hull.+z|hull.-y", add=True, kind="edge")
    key(vp, Qt.Key_S, label="S")
    key(vp, Qt.Key_Y, label="Y")
    typed(vp, "0.7")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    # 2. a loop cut round the middle
    key(vp, Qt.Key_R, Qt.ControlModifier, label="Ctrl+R")
    hover(w, "hull.+y|hull.+z")
    key(vp, Qt.Key_Return, label="Enter")  # Blender: click
    key(vp, Qt.Key_Return, label="Enter")  # Blender: right-click (centred)
    wait(w)
    # 3. the grip: the rear bottom face down 90 mm, then raked 15 degrees
    view(w, 240.0, -20.0, "hull", label="orbit (middle-drag)")  # from below (the receiver lies on z = 0)
    key(vp, Qt.Key_3, label="3")
    click(w, face(w, [0, 0, -1], lambda c: c[0] < 0))
    grip = w.edit_mode.selection[0]
    key(vp, Qt.Key_E, label="E")
    typed(vp, "90")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    assert w.edit_mode.selection == [grip], w.edit_mode.selection
    key(vp, Qt.Key_R, label="R")
    key(vp, Qt.Key_Y, label="Y")
    typed(vp, "15")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    # 4. the ejection port: two knife cuts down the right side, then inset and sink the strip
    view(w, 240.0, 15.0, "hull", label="orbit (middle-drag)")
    for x in (0.02, 0.05):
        side = face(w, [0, 1, 0], lambda c, x=x: c[0] > x - 0.03 and c[2] > 0.0)
        top, bot = edge_between(w, side, [0, 0, 1]), edge_between(w, side, [0, 0, -1])
        ts, bs = w.edit_mode._resolve_shown(top), w.edit_mode._resolve_shown(bot)
        key(vp, Qt.Key_K, label="K")
        knife_click(w, top, _on(ts, x))
        knife_click(w, bot, _on(bs, x))
        key(vp, Qt.Key_Return, label="Enter")
        wait(w)
    port = face(w, [0, 1, 0], lambda c: 0.02 < c[0] < 0.05 and c[2] > 0.0)
    click(w, port)
    key(vp, Qt.Key_I, label="I")
    typed(vp, "4")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    key(vp, Qt.Key_E, label="E")
    typed(vp, "-3")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    # 5. chamfer the muzzle's top edge 3 mm
    key(vp, Qt.Key_2, label="2")
    muzzle = face(w, [1, 0, 0], lambda c: c[2] > 0.0)
    click(w, edge_between(w, muzzle, [0, 0, 1]))
    key(vp, Qt.Key_B, Qt.ControlModifier, label="Ctrl+B")
    if w.edit_mode.modal is not None and w.edit_mode.modal.profile != "chamfer":
        key(vp, Qt.Key_C, label="C")
    typed(vp, "3")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    # 6. the bore: inset the muzzle and the rear and bridge them
    key(vp, Qt.Key_3, label="3")
    click(w, face(w, [1, 0, 0], lambda c: c[2] > 0.0))
    view(w, 300.0, 15.0, "hull", label="orbit (middle-drag)")  # round to the rear
    click(w, face(w, [-1, 0, 0], lambda c: c[2] > 0.0), add=True)
    key(vp, Qt.Key_I, label="I")
    typed(vp, "7")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    key(vp, Qt.Key_E, Qt.ControlModifier, label="Ctrl+E")
    assert w.edit_mode.pie is not None and w.edit_mode.pie.isVisible(), "Ctrl+E shows the edge pie"
    key(w.edit_mode.pie, Qt.Key_1, label="1 (Bridge Faces)")  # the pie has the keyboard while it shows
    wait(w)
    return "hull"


def _on(s, x):
    """The point of a drawn edge at world x (the knife's click)."""
    p = s.pts
    i = int(np.argmin(np.abs(p[:, 0] - x)))
    j = min(i + 1, len(p) - 1) if (p[min(i + 1, len(p) - 1), 0] - x) * (p[i, 0] - x) <= 0 else max(i - 1, 0)
    a, b = p[i], p[j]
    t = 0.0 if abs(b[0] - a[0]) < 1e-12 else (x - a[0]) / (b[0] - a[0])
    return a + float(np.clip(t, 0, 1)) * (b - a)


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
        typed(vp, "30")
        key(vp, Qt.Key_Return, label="Enter")
        wait(w)
        key(vp, Qt.Key_E, label="E")
        typed(vp, "-10")
        key(vp, Qt.Key_Return, label="Enter")
        wait(w)
    # 2. soft corners: the four upright edges creased to 0.6 (one stays hidden: X-ray shows it)
    key(vp, Qt.Key_2, label="2")
    key(vp, Qt.Key_Z, Qt.AltModifier, label="Alt+Z")
    first = True
    for e in ("crate.+x|crate.-y", "crate.+x|crate.+y", "crate.-x|crate.-y", "crate.+y|crate.-x"):
        click(w, e, add=not first, kind="edge")
        first = False
    key(vp, Qt.Key_Z, Qt.AltModifier, label="Alt+Z")
    key(vp, Qt.Key_E, Qt.ShiftModifier, label="Shift+E")
    typed(vp, "0.6")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    # 3. handle pockets in both ends: inset 80 mm, sink 40 mm
    key(vp, Qt.Key_3, label="3")
    click(w, "crate.+x")
    view(w, 300.0, 28.0, "crate", label="orbit (middle-drag)")
    click(w, "crate.-x", add=True)
    key(vp, Qt.Key_I, label="I")
    typed(vp, "80")
    key(vp, Qt.Key_Return, label="Enter")
    wait(w)
    key(vp, Qt.Key_E, label="E")
    typed(vp, "-40")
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
    shot = os.environ.get("ORRUNFX_CAGE_SHOT")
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
    sys.stdout.write("CAGE " + json.dumps(out) + "\n")
