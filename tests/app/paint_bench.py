# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint a field in the real app with the mouse and keys (docs/plans/field-painter.md gate G12). Run by
tests/app/test_paint_mode.py in its own process; prints one JSON line.

1. A box field is shown and Paint mode entered from the mode row's Paint button; the Paint box shows.
2. The box's Add menu lays a smart material (Chipped Paint) under the brush.
3. Two drags across the front with the mirror across X on paint red into a new paint layer (one command each).
4. E picks the eraser; a drag across the first stroke's middle takes it away there.
5. The box puts the paint layer in a folder and adds a Dirt generator mask to the folder.
6. Tab goes back to Object mode; undo walks every step back to the start.

With ORRUNFX_PAINT_SHOTS=<dir> a picture of the window is saved after each step (for the owner's review).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

GPU = os.environ.get("ORRUNFX_PAINT_GPU") == "1"  # paint_mode_shots.py: the real window and viewport, in Rendered
if not GPU:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("ORRUNFX_VIEWPORT", "software")

import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])

from orrunfx.app.main_window import MainWindow  # noqa: E402

SHOTS = os.environ.get("ORRUNFX_PAINT_SHOTS")
VIEW = os.environ.get("ORRUNFX_PAINT_VIEW", "rendered")  # GPU shots: the view mode ("lit" to try them on lavapipe)
SETTLE = float(os.environ.get("ORRUNFX_PAINT_SETTLE", "0"))
inputs: list[str] = []
exposed: list[bool] = []  # GPU shots: whether the window was on screen at each


def show(w):
    """Show the window. ORRUNFX_PAINT_QUIET=1: off the screen and never focused, so a run on a PC someone is using
    stays out of their way (all input here is sent inside the app; the real mouse is not used)."""
    if os.environ.get("ORRUNFX_PAINT_QUIET") == "1":
        w.setAttribute(Qt.WA_ShowWithoutActivating)
        w.setWindowFlag(Qt.WindowDoesNotAcceptFocus)
        w.move(-20000, -20000)
    w.show()
    app.processEvents()
    w.resize(1600, 1000)
    app.processEvents()


def wait(w, t=600):
    end = time.monotonic() + t
    while w.busy or w.pending or w.geo_jobs._busy:
        app.processEvents()
        if time.monotonic() > end:
            raise SystemExit("timed out")
        time.sleep(0.01)
    for _ in range(3):
        app.processEvents()


def shot(w, name):
    if not SHOTS:
        return
    wait(w)
    end = time.monotonic() + SETTLE
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.05)
    os.makedirs(SHOTS, exist_ok=True)
    # the GPU viewport draws the Stage's glass itself: its own picture has both, a widget grab would miss the shot
    if GPU:
        # a window nobody can see (a runner's locked desktop) gets no repaints from Qt, so the glass keeps old
        # pictures: say so, and take them again
        win = w.windowHandle()
        exposed.append(bool(win is not None and win.isExposed()))
        w.viewport.chrome.mark_all()
    img = w.viewport.render_to_image(chrome=True) if GPU else w.grab().toImage()
    if not img.save(os.path.join(SHOTS, name)):
        raise SystemExit(f"could not save {name}")


class CookWatch:
    """Counts paint cooks started on the window's thread while the mouse moves (there must be none: a cook there
    freezes the window)."""

    def __init__(self):
        import threading
        import traceback

        from orrunfx.paint import node as N

        self.on, self.callers, plain = False, [], N.paint_field

        def watched(*a, **k):
            if self.on and threading.current_thread() is threading.main_thread():
                stack = [f"{f.name} {os.path.basename(f.filename)}:{f.lineno}" for f in traceback.extract_stack()]
                if not any("geo_jobs.py" in f for f in stack):  # tests run the geometry thread's jobs in line
                    self.callers.append(stack)
            return plain(*a, **k)

        N.paint_field = watched


cooks = CookWatch()


def _mouse(vp, kind, p, buttons, mod=Qt.NoModifier):
    btn = Qt.LeftButton if kind != QEvent.MouseMove else Qt.NoButton
    ev = QMouseEvent(kind, p, QPointF(vp.mapToGlobal(p.toPoint())), btn, buttons, mod)
    cooks.on = True
    try:
        QApplication.sendEvent(vp, ev)
        app.processEvents()
    finally:
        cooks.on = False


def screen(w, p) -> QPointF:
    xy, _z = w.paint_mode.project(np.asarray(p, float)[None, :])
    return QPointF(float(xy[0, 0]), float(xy[0, 1]))


def drag(w, pts, label):
    vp = w.viewport
    ps = [screen(w, p) for p in pts]
    _mouse(vp, QEvent.MouseMove, ps[0], Qt.NoButton)
    _mouse(vp, QEvent.MouseButtonPress, ps[0], Qt.LeftButton)
    for a, b in zip(ps, ps[1:], strict=False):
        for t in np.linspace(0, 1, 12)[1:]:
            _mouse(vp, QEvent.MouseMove, a + (b - a) * float(t), Qt.LeftButton)
    _mouse(vp, QEvent.MouseButtonRelease, ps[-1], Qt.NoButton)
    inputs.append(label)


def albedo_at(w, pts):
    """The painted base colour (sRGB 0..1) at surface points."""
    from orrunfx.core.import_nodes import store_of

    st = store_of(w.engine.field(w.paint_mode.host))
    c = np.asarray(st.sample("colour", np.asarray(pts, float)), np.float64)
    return c / 255.0 if c.max(initial=0.0) > 1.5 else c


def need_vulkan():
    """Leave with the words tests/app/test_paint_mode.py skips on when no paint can be cooked on this machine."""
    try:
        from orrunfx.simkit import device

        device.sim_device()
    except Exception as e:  # noqa: BLE001 - hosted Windows runners have no Vulkan driver at all
        raise SystemExit(f"no Vulkan device for the paint kernels: {e}") from None


def main() -> dict:
    need_vulkan()
    w = MainWindow(layout="stage")
    said = []
    plain = w.notice
    w.notice = lambda text, ms=5000: (said.append(text), plain(text, ms))
    show(w)
    for _ in range(5):
        app.processEvents()
    vp = w.viewport
    if GPU:
        vp.set_textures("full", 2048 << 20)
        w.set_shading(VIEW)
    out: dict = {}

    # 1. a crate, shown, then Paint mode from the mode row
    w.send("create_node", type="field_box", name="crate", params={"size": [0.3, 0.3, 0.3]})
    w.send("set_node_flag", node="crate", flag="display")
    wait(w)
    start = json.dumps(w.engine.scene.graph, sort_keys=True)
    steps_before = len(w.engine.get_history()["undo"])
    w.stage.set_note("Empty scene · stale")  # what the Stage said before the object was made
    w.stage.mode_actions["paint"].trigger()
    inputs.append("mode row: Paint")
    wait(w)
    pm = w.paint_mode
    cam = vp.camera
    cam.yaw, cam.pitch = math.radians(90.0 + 25.0), math.radians(18.0)  # the front (-y), a little from the side
    cam.frame(np.array([-0.17, -0.17, -0.17]), np.array([0.17, 0.17, 0.17]))
    vp.update()
    app.processEvents()
    vp.setFocus()
    out["entered"] = pm.active and w.edit_mode.mode == "paint"
    out["box"] = pm.panel is not None and pm.panel.isVisible()
    shot(w, "01-paint-mode.png")

    # 2. a smart material from the box's Add menu
    sm = next(a for a in pm.panel.add_btn.menu().actions() if a.menu() is not None and "Smart" in a.text())
    act = next(a for a in sm.menu().actions() if a.text() == "Chipped Paint")
    act.trigger()
    inputs.append("Add > Smart Material > Chipped Paint")
    wait(w)
    out["after_smart"] = [r["kind"] for r in pm.rows]
    shot(w, "02-smart-material.png")

    # 3. two red drags across the front, mirror X on
    pm.set_color([0.85, 0.05, 0.04])
    inputs.append("swatch: red")
    QTest.keyClick(vp, Qt.Key_X)
    inputs.append("X (mirror)")
    pm.radius_px = 14.0
    y = -0.15
    a, b = [-0.12, y, 0.06], [-0.02, y, 0.06]
    drag(w, [a, b], "drag 1")
    for t in range(4):  # the cursor moves on while the stroke cooks
        _mouse(vp, QEvent.MouseMove, screen(w, [-0.1 + 0.02 * t, y, 0.0]), Qt.NoButton)
        vp.repaint()
    wait(w)
    drag(w, [[-0.12, y, -0.05], [-0.04, y, 0.02]], "drag 2")
    wait(w)
    row = pm.active_row()
    out["paint_layer"] = row and {"kind": row["kind"], "strokes": row["strokes"]}
    mid, mirror_mid = [-0.07, y, 0.06], [0.07, y, 0.06]
    out["red_mid"] = albedo_at(w, [mid, mirror_mid]).round(3).tolist()
    shot(w, "03-strokes.png")

    # 4. the eraser across the first stroke's middle
    QTest.keyClick(vp, Qt.Key_E)
    inputs.append("E (eraser)")
    pm.mirror = ""
    drag(w, [[-0.07, y, 0.09], [-0.07, y, 0.03]], "erase drag")
    wait(w)
    out["after_erase"] = albedo_at(w, [mid, mirror_mid, [-0.11, y, 0.06]]).round(3).tolist()
    QTest.keyClick(vp, Qt.Key_E)
    shot(w, "04-erased.png")

    # 5. the paint layer into a folder, a Dirt generator on the folder
    pm.panel._fill_layer_menu()
    next(a for a in pm.panel.layer_btn.menu().actions() if a.text() == "Put in a New Folder").trigger()
    inputs.append("Layer > Put in a New Folder")
    wait(w)
    folder = next(r for r in pm.rows if r["kind"] == "folder")
    pm.pick_layer(folder["path"])
    pm.panel._generator("dirt")
    inputs.append("Add > Generator > Dirt")
    wait(w)
    out["rows"] = [[r["depth"], r["kind"]] for r in pm.rows]
    out["folder_masks"] = [m.get("kind") for m in w.engine.paint_layers("crate_paint")["layers"][int(folder["path"])]
                           ["masks"]]  # fmt: skip
    shot(w, "05-folder-dirt.png")

    # 6. Tab out, then undo everything
    QTest.keyClick(vp, Qt.Key_Tab)
    wait(w)
    out["object_after_tab"] = w.edit_mode.mode == "object" and not pm.panel.isVisible()
    out["note_after_tab"] = w.stage._note
    made = len(w.engine.get_history()["undo"]) - steps_before
    out["steps"] = made
    for _ in range(made):
        w.undo()
        wait(w)
    out["back"] = json.dumps(w.engine.scene.graph, sort_keys=True) == start
    out["cooks_on_the_mouse"] = cooks.callers
    out["inputs"] = inputs
    out["exposed"] = exposed
    out["notices"] = said
    w.close()
    return out


if __name__ == "__main__":
    sys.stdout.write("PAINT " + json.dumps(main()) + "\n")
