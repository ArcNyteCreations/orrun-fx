# SPDX-License-Identifier: GPL-3.0-or-later
"""The modeling build's new tools in the real app, with the mouse and keys (docs/plans/modeling-build.md, G).
Run by tests/app/test_modeling_modes.py in its own process; prints one JSON line.

1. Sculpt mode on a plain field: the Shape group tab, a Blob drag, a Box Mask gesture, Grow Mask, a Lasso Trim.
2. Curve mode: two clicks start a Field Spline, two more extend it, E extrudes at the cursor, C closes it.
3. Retopo mode on a sphere: eight clicks make two quads, R relaxes, M mirrors; U shows the UV layout and checks
   of a Field Quad Remesh.
4. (Shots only) object-mode views of the new field tools: groove and pipe seams, a fillet filter, a weld bead
   with heat tint, a twist deform.

With ORRUNFX_MODELING_SHOTS=<dir> a picture of the window is saved after each step (for the owner's review).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ORRUNFX_VIEWPORT", "software")

import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.fields import curves as CV  # noqa: E402

inputs: list[str] = []
T0 = time.monotonic()
SHOTS = os.environ.get("ORRUNFX_MODELING_SHOTS")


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
    sys.stderr.write(f"step {name} {time.monotonic() - T0:.1f}s\n")
    if not SHOTS:
        return
    if w.viewport.shading != "solid":
        w.viewport.set_shading("solid")  # the surface itself, for the owner's review
    wait(w)
    t = time.monotonic()  # the full view, not the quick one shown while it is made (no crisp edges, coarse cells)
    while (live := w.viewport.traced_field()) is not None and not live.fine and time.monotonic() < t + 120:
        app.processEvents()
        time.sleep(0.25)
    sys.stderr.write(f"  full view after {time.monotonic() - t:.1f}s, fine: {getattr(live, 'fine', None)}\n")
    for _ in range(10):
        app.processEvents()
        time.sleep(0.03)
    os.makedirs(SHOTS, exist_ok=True)
    w.grab().save(os.path.join(SHOTS, name))


def key(vp, k, label):
    inputs.append(label)
    QTest.keyClick(vp, k)
    app.processEvents()


def _mouse(vp, kind, p, buttons):
    btn = Qt.LeftButton if kind != QEvent.MouseMove else Qt.NoButton
    ev = QMouseEvent(kind, p, QPointF(vp.mapToGlobal(p.toPoint())), btn, buttons, Qt.NoModifier)
    QApplication.sendEvent(vp, ev)
    app.processEvents()


def frac(w, fx, fy) -> QPointF:
    """A point of the viewport, as fractions of its width and height."""
    vp = w.viewport
    return QPointF(vp.width() * fx, vp.height() * fy)


def drag(w, pts, label, steps=6):
    vp = w.viewport
    _mouse(vp, QEvent.MouseMove, pts[0], Qt.NoButton)
    _mouse(vp, QEvent.MouseButtonPress, pts[0], Qt.LeftButton)
    for a, b in zip(pts, pts[1:], strict=False):
        for t in np.linspace(0, 1, steps)[1:]:
            _mouse(vp, QEvent.MouseMove, a + (b - a) * float(t), Qt.LeftButton)
    _mouse(vp, QEvent.MouseButtonRelease, pts[-1], Qt.NoButton)
    inputs.append(label)


def click(w, p, label):
    vp = w.viewport
    _mouse(vp, QEvent.MouseMove, p, Qt.NoButton)
    _mouse(vp, QEvent.MouseButtonPress, p, Qt.LeftButton)
    _mouse(vp, QEvent.MouseButtonRelease, p, Qt.NoButton)
    inputs.append(label)


def view(w, node, yaw=35.0, pitch=25.0, pad=1.3):
    cam = w.viewport.camera
    cam.yaw, cam.pitch = math.radians(yaw), math.radians(pitch)
    lo, hi = w.engine.field(node).bounds()
    c, h = (np.asarray(lo) + hi) / 2, (np.asarray(hi) - lo) / 2 * pad
    cam.frame(c - h, c + h)
    w.viewport.update()
    app.processEvents()


def show(w, node):
    w.send("set_node_flag", node=node, flag="display")
    wait(w)


def sculpt(w, out):
    w.send("create_node", type="field_box", name="block", params={"size": [0.3, 0.3, 0.3], "corner_radius": 0.02})
    show(w, "block")
    assert w.edit_mode.set_mode("sculpt"), "Sculpt mode refused"
    inputs.append("mode row: Sculpt")
    wait(w)
    sm, box = w.sculpt_mode, w.sculpt_panel
    view(w, "block")
    box.group_buttons["Shape"].click()
    inputs.append("box: Shape tab")
    out["shape_tab_brush"] = sm.brush
    out["shape_tab_visible"] = sorted(b for b, btn in box.brush_buttons.items() if btn.isVisibleTo(box))
    box.group_buttons["Add"].click()
    box.brush_buttons["blob"].click()
    inputs.append("box: Add tab, Blob")
    drag(w, [frac(w, 0.42, 0.45), frac(w, 0.5, 0.42), frac(w, 0.58, 0.45)], "drag: Blob stroke")
    wait(w)
    layer = sm.layer
    out["blob_layer"] = layer
    shot(w, "01-sculpt-blob.png")
    # Box Mask gesture over the left half, then Grow Mask
    sm.set_tool("mask_box")
    inputs.append("Gesture menu: Box Mask")
    drag(w, [frac(w, 0.3, 0.25), frac(w, 0.5, 0.75)], "drag: box mask", steps=4)
    wait(w)
    sm.mask_filter("grow")
    inputs.append("Mask menu: Grow Mask")
    wait(w)
    rows = {r["name"]: r for r in w.engine.sculpt_layers(sm.node())["layers"]}
    strokes = json.loads(w.engine.scene.graph["nodes"][sm.layer]["params"]["strokes"])
    out["ops"] = [s.get("op") for s in strokes if "op" in s]
    out["layers"] = list(rows)
    shot(w, "02-sculpt-box-mask.png")
    # Lasso Trim: a triangle over the top right corner
    before = set(w.engine.scene.graph["nodes"])
    sm.set_tool("trim_lasso")
    inputs.append("Gesture menu: Lasso Trim")
    drag(
        w,
        [frac(w, 0.55, 0.2), frac(w, 0.8, 0.25), frac(w, 0.75, 0.55), frac(w, 0.6, 0.45), frac(w, 0.55, 0.2)],
        "drag: lasso trim",
    )
    wait(w)
    added = set(w.engine.scene.graph["nodes"]) - before
    out["trim_nodes"] = sorted(w.engine.scene.graph["nodes"][n]["type"] for n in added)
    sm.set_tool(None)
    shot(w, "03-sculpt-lasso-trim.png")
    w.edit_mode.set_mode("object")


def sculpt_together(w):
    """Radial copies and the Project brush, for the owner's review only."""
    w.send("create_node", type="field_sphere", name="dome", params={"radius": 0.15})
    show(w, "dome")
    view(w, "dome", 20.0, 50.0, 1.2)
    assert w.edit_mode.set_mode("sculpt")
    wait(w)
    sm = w.sculpt_mode
    for b in w.sculpt_panel.sym_buttons.values():  # radial alone
        if b.isChecked():
            b.click()
    sm.set_radial(8, "z")
    w.sculpt_panel.group_buttons["Add"].click()
    w.sculpt_panel.brush_buttons["clay"].click()
    drag(w, [frac(w, 0.5, 0.48), frac(w, 0.52, 0.56), frac(w, 0.5, 0.66)], "drag: Clay, 8 radial copies")
    wait(w)
    shot(w, "15-sculpt-radial.png")
    sm.set_radial(1, "z")
    w.edit_mode.set_mode("object")
    w.send("create_node", type="field_box", name="plate", params={"size": [0.4, 0.4, 0.05]})
    w.send("create_node", type="field_sphere", name="button", params={"radius": 0.09, "center": [0.0, 0.0, -0.03]})
    show(w, "plate")
    view(w, "plate", 30.0, 40.0, 1.1)
    assert w.edit_mode.set_mode("sculpt")
    wait(w)
    w.sculpt_panel.group_buttons["Shape"].click()
    w.sculpt_panel.brush_buttons["project"].click()
    sm.set_onto("button")
    sm.strength = 1.0
    for y in (0.43, 0.48, 0.53):
        drag(w, [frac(w, 0.42, y), frac(w, 0.58, y)], "drag: Project onto the hidden ball")
        wait(w)
    shot(w, "16-sculpt-project.png")
    w.edit_mode.set_mode("object")


def curve(w, out):
    w.send("create_node", type="field_sphere", name="ball", params={"radius": 0.15})
    show(w, "ball")
    view(w, "ball", 0.0, 10.0, 1.3)
    assert w.edit_mode.set_mode("curve"), "Curve mode refused"
    inputs.append("mode row: Curve")
    cm = w.curve_mode
    for i, (fx, fy) in enumerate(((0.42, 0.6), (0.45, 0.42), (0.55, 0.4), (0.58, 0.58))):  # on the ball
        click(w, frac(w, fx, fy), f"click: curve point {i + 1}")
        wait(w)
    out["curve"] = cm.describe()
    _mouse(w.viewport, QEvent.MouseMove, frac(w, 0.5, 0.68), Qt.NoButton)
    key(w.viewport, Qt.Key_E, "E")
    wait(w)
    out["curve_after_e"] = cm.describe()["points"]
    key(w.viewport, Qt.Key_C, "C")
    wait(w)
    out["curve_closed"] = cm.describe()["cyclic"]
    out["sweep"] = w.engine.field(cm.curve) is not None
    shot(w, "04-curve-mode.png")
    # NURBS (round two): V steps an auto point's handles on twice; T T makes the curve a NURBS; W pulls it closer
    key(w.viewport, Qt.Key_C, "C")
    wait(w)
    cm.picked = [1]
    types = []
    for _ in range(3):
        key(w.viewport, Qt.Key_V, "V")
        wait(w)
        types.append(cm.data["points"][1]["handle"])
    out["handle_steps"] = types
    for _ in range(2):
        key(w.viewport, Qt.Key_T, "T")
        wait(w)
    cm.picked = [1]
    before = np.asarray(cm.data["points"][1]["co"])
    line = CV.sample(cm.data["points"], False, "nurbs", 40)[0]
    for _ in range(4):
        key(w.viewport, Qt.Key_W, "W")
        wait(w)
    after = CV.sample(cm.data["points"], False, "nurbs", 40)[0]
    out["nurbs"] = {**cm.describe(), "weight": cm.data["points"][1]["weight"],
                    "closer": [float(np.linalg.norm(x - before, axis=1).min()) for x in (line, after)]}  # fmt: skip
    shot(w, "12-nurbs-curve.png")
    w.edit_mode.set_mode("object")


def surface(w, out):
    w.send("nurbs_new", name="leaf", shape="sheet")
    wait(w)
    view(w, "leaf", 20.0, 40.0, 1.3)
    assert w.edit_mode.set_mode("curve"), "Curve mode refused"
    inputs.append("mode row: Curve")
    cm = w.curve_mode
    xy, _z = cm.project(cm.cos())
    at = QPointF(*xy[5])
    drag(w, [at, at + QPointF(0, -120)], "drag: a surface point")
    wait(w)
    key(w.viewport, Qt.Key_W, "W")
    wait(w)
    out["surface"] = {**cm.describe(), "weight": cm.data["points"][5]["weight"],
                      "lifted": float(cm.cos()[5, 2]), "others": float(np.abs(np.delete(cm.cos(), 5, 0)[:, 2]).max())}  # fmt: skip
    n = w.engine.scene.graph["nodes"]
    out["surface_field"] = w.engine.field(cm.curve) is not None and n[cm.curve]["params"]["shape"] == "custom"
    shot(w, "13-nurbs-surface.png")
    key(w.viewport, Qt.Key_S, "S")
    wait(w)
    out["surface_rows"] = [cm.data["nu"], cm.data["nv"]]
    w.edit_mode.set_mode("object")


def retopo(w, out):
    show(w, "ball")
    view(w, "ball", 0.0, 0.0, 1.4)
    assert w.edit_mode.set_mode("retopo"), "Retopo mode refused"
    inputs.append("mode row: Retopo")
    wait(w)
    rm = w.retopo_mode
    quads = [((0.42, 0.38), (0.5, 0.38), (0.5, 0.5), (0.42, 0.5)), ((0.5, 0.38), (0.58, 0.38), (0.58, 0.5), (0.5, 0.5))]
    for q in quads:
        for fx, fy in q:
            click(w, frac(w, fx, fy), "click: quad corner")
        wait(w)
    out["retopo"] = rm.describe()
    key(w.viewport, Qt.Key_R, "R")
    key(w.viewport, Qt.Key_M, "M")
    wait(w)
    out["retopo_after"] = rm.describe()
    shot(w, "05-retopo-mode.png")
    key(w.viewport, Qt.Key_O, "O")
    wait(w)
    key(w.viewport, Qt.Key_O, "O")
    wait(w)
    out["retopo_radial"] = rm.describe()
    out["radial_faces"] = w.engine.geometry(rm.node).counts()["prim"]
    shot(w, "14-retopo-radial.png")
    w.send("create_node", type="field_quad_remesh", name="quads", params={"faces": 600, "layout": "regular"})
    w.send("connect", source="ball", output="field", target="quads", input="field")
    wait(w)
    key(w.viewport, Qt.Key_U, "U")
    wait(w)
    out["uv"] = rm.describe()["uv"]
    shot(w, "06-uv-layout.png")
    w.edit_mode.set_mode("object")


def field_tools(w):
    """Object-mode views of the new field tools, for the owner's review only."""
    e = w.send
    e("create_node", type="field_box", name="slab", params={"size": [0.4, 0.25, 0.08]})
    e("create_node", type="field_cylinder", name="post", params={"radius": 0.06, "height": 0.3,
                                                                  "center": [0.0, 0.0, 0.1]})  # fmt: skip
    e("create_node", type="field_boolean", name="groove", params={"mode": "union", "seam": "groove", "radius": 0.02})
    e("connect", source="slab", output="field", target="groove", input="a")
    e("connect", source="post", output="field", target="groove", input="b")
    show(w, "groove")
    view(w, "groove", 30, 30, 1.2)
    shot(w, "07-seam-groove.png")
    e("set_node_param", name="groove", param="seam", value="pipe")
    show(w, "groove")
    shot(w, "08-seam-pipe.png")
    e("set_node_param", name="groove", param="seam", value="sharp")
    e("create_node", type="field_filter", name="fillet", params={"filter": "fillet", "radius": 0.02, "cell": 0.004})
    e("connect", source="groove", output="field", target="fillet", input="field")
    show(w, "fillet")
    shot(w, "09-filter-fillet.png")
    e("create_node", type="field_box", name="floor", params={"size": [0.2, 0.1, 0.01]})
    e("create_node", type="field_box", name="wall", params={"size": [0.01, 0.1, 0.1], "center": [0.0, 0.0, 0.055]})
    e("create_node", type="field_weld_bead", name="weld", params={"process": "tig", "leg": 0.006,
                                                                   "near": [0.02, 0.0, 0.02]})  # fmt: skip
    e("connect", source="floor", output="field", target="weld", input="a")
    e("connect", source="wall", output="field", target="weld", input="b")
    show(w, "weld")
    view(w, "weld", 60, 30, 0.6)
    shot(w, "10-weld-bead.png")
    e("create_node", type="field_box", name="bar", params={"size": [0.06, 0.06, 0.4]})
    e("create_node", type="field_simple_deform", name="twist", params={"mode": "twist", "angle": 180.0, "axis": "z"})
    e("connect", source="bar", output="field", target="twist", input="field")
    show(w, "twist")
    view(w, "twist", 30, 15, 1.1)
    shot(w, "11-deform-twist.png")


def main() -> dict:
    w = MainWindow(layout="stage")
    said = []
    plain = w.notice
    w.notice = lambda text, ms=5000: (said.append(text), plain(text, ms))
    w.show()
    app.processEvents()
    w.resize(1600, 1000)
    for _ in range(5):
        app.processEvents()
    out: dict = {}
    t = time.monotonic()
    sculpt(w, out)
    out["t_sculpt"] = round(time.monotonic() - t, 1)
    t = time.monotonic()
    curve(w, out)
    out["t_curve"] = round(time.monotonic() - t, 1)
    t = time.monotonic()
    surface(w, out)
    retopo(w, out)
    out["t_retopo"] = round(time.monotonic() - t, 1)
    if SHOTS:
        sculpt_together(w)
        field_tools(w)
    out["notices"] = said
    out["inputs"] = inputs
    w.close()
    return out


if __name__ == "__main__":
    sys.stdout.write("MODELING " + json.dumps(main()) + "\n")
