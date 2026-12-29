# SPDX-License-Identifier: GPL-3.0-or-later
"""Sculpt a Character Body arm in the real app with the mouse and keys (BUILD M3 exit test, docs/SCULPT_MODE.md).
Run by tests/app/test_sculpt_mode.py in its own process; prints one JSON line.

1. A Character Body (arm template) is shown and Sculpt mode entered from the mode row's Sculpt step.
2. Key 2 picks Muscle; three Clay Strips drags on the biceps make a Muscle layer.
3. The elbow is flexed to 100° (the body's pose): the sculpted bulge moves with the biceps.
4. N, then the panel's Driver button picks the elbow; at 120° an Inflate drag on the elbow's outside makes a
   corrective keyed at 120°. Straight (0°) it is gone, at 120° it is full.
5. The upper arm's joint handle is dragged out along its bone (the bone gets longer); every layer follows.
6. Ctrl+Z walks every step back to the start.

With ORRUNFX_SCULPT_SHOTS=<dir> a picture of the window is saved after each step (for the owner's review).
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

inputs: list[str] = []
T0 = time.monotonic()
timings: dict[str, float] = {}
SHOTS = os.environ.get("ORRUNFX_SCULPT_SHOTS")
SETTLE = float(os.environ.get("ORRUNFX_SCULPT_SETTLE", "0"))  # extra seconds before a shot


def wait(w, t=300):
    """Until the command worker and the viewport's geometry thread are both idle."""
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
    wait(w)
    end = time.monotonic() + SETTLE
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.05)
    os.makedirs(SHOTS, exist_ok=True)
    w.grab().save(os.path.join(SHOTS, name))


def key(vp, k, mod=Qt.NoModifier, label=None):
    inputs.append(label or str(k))
    QTest.keyClick(vp, k, mod)
    app.processEvents()


def _mouse(vp, kind, p, buttons, mod=Qt.NoModifier):
    btn = Qt.LeftButton if kind != QEvent.MouseMove else Qt.NoButton
    ev = QMouseEvent(kind, p, QPointF(vp.mapToGlobal(p.toPoint())), btn, buttons, mod)
    QApplication.sendEvent(vp, ev)
    app.processEvents()


def screen(w, p) -> QPointF:
    xy, _z = w.sculpt_mode._project(np.asarray(p, float)[None, :])
    return QPointF(float(xy[0, 0]), float(xy[0, 1]))


def drag(w, pts, label, mod=Qt.NoModifier):
    """Press at the first world point, move through the rest, release: one stroke."""
    vp = w.viewport
    ps = [screen(w, p) for p in pts]
    _mouse(vp, QEvent.MouseMove, ps[0], Qt.NoButton)
    _mouse(vp, QEvent.MouseButtonPress, ps[0], Qt.LeftButton, mod)
    for a, b in zip(ps, ps[1:], strict=False):
        for t in np.linspace(0, 1, 6)[1:]:
            _mouse(vp, QEvent.MouseMove, a + (b - a) * float(t), Qt.LeftButton, mod)
    _mouse(vp, QEvent.MouseButtonRelease, ps[-1], Qt.NoButton, mod)
    inputs.append(label)


def view(w, yaw, pitch, pad=1.0):
    cam = w.viewport.camera
    cam.yaw, cam.pitch = math.radians(yaw), math.radians(pitch)
    lo, hi = w.engine.field(w.sculpt_mode.node()).bounds()
    c, h = (np.asarray(lo) + hi) / 2, (np.asarray(hi) - lo) / 2 * pad
    cam.frame(c - h, c + h)
    w.viewport.update()
    app.processEvents()


def surface(w, p, out, node=None):
    """The surface point seen from ``p + out`` looking back along ``-out`` (what the cursor lands on)."""
    from orrunfx.app.sculpt_mode import hit

    f = w.engine.field(node or w.sculpt_mode.node())
    d = -np.asarray(out, float) / np.linalg.norm(out)
    q = hit(f, np.asarray(p, float) - d * 0.3, d)
    assert q is not None, f"no surface toward {out} from {p}"
    return q


def bones(w):
    return {j: np.asarray(p, float) for j, p, _par in w.sculpt_mode.joints()}


def biceps_mid(w):
    """The middle of the biceps' centre line as the body is posed now."""
    from orrunfx.core.sculpt_nodes import body_of

    k, _r = body_of(w.engine.field(w.sculpt_mode.base)).state.muscle_rows(True)["biceps_brachii.L"]
    return np.asarray(k[len(k) // 2], float)


def depth(w, at, out, node=None):
    """How far the surface stands out from ``at`` along ``out`` (m)."""
    q = surface(w, at, out, node)
    return float((q - at) @ (np.asarray(out) / np.linalg.norm(out)))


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
    vp = w.viewport
    start = json.dumps(w.engine.scene.graph, sort_keys=True)
    steps_before = len(w.engine.get_history()["undo"])
    out: dict = {}

    # 1. the body, shown, then Sculpt mode
    w.send("create_node", type="character_body", name="arm", params={"template": "arm"})
    w.send("set_node_flag", node="arm", flag="display")
    wait(w)
    stage = getattr(w, "stage", None)
    assert w.edit_mode.set_mode("sculpt"), "Sculpt mode refused"
    inputs.append("mode row: Sculpt")
    wait(w)
    sm = w.sculpt_mode
    out["entered"] = sm.active and bool(sm.info.get("body"))
    view(w, 90.0, 4.0, 0.8)  # from the front (-y): the biceps faces us, the elbow bends in the picture's plane
    vp.setFocus()
    shot(w, "01-sculpt-mode.png")

    # 2. Muscle, Clay Strips, three drags along the biceps
    key(vp, Qt.Key_2, label="2")
    sm.set_brush("clay_strips")
    inputs.append("panel: Clay Strips")
    J = bones(w)
    sh, el = J["upperarm01.L"], J["lowerarm01.L"]
    front = np.array([0.0, -1.0, 0.0])
    belly = sh + (el - sh) * 0.62
    before = depth(w, belly, front)
    out["biceps_surface_mm"] = round(depth(w, biceps_mid(w), front) * 1000, 2)
    sm.radius_px, sm.strength = 60.0, 0.35
    t = time.perf_counter()
    for off in (-0.012, 0.0, 0.012):
        side = np.cross(el - sh, front)
        side = side / np.linalg.norm(side) * off
        path = [surface(w, sh + (el - sh) * s + side, front) for s in (0.4, 0.55, 0.7, 0.82)]
        drag(w, path, "drag on biceps")
        wait(w)
    timings["three muscle strokes s"] = time.perf_counter() - t
    muscle = sm.layer
    out["muscle_layer"] = muscle
    out["bulge_mm"] = round((depth(w, belly, front) - before) * 1000, 2)
    out["biceps_surface_sculpted_mm"] = round(depth(w, biceps_mid(w), front) * 1000, 2)
    shot(w, "02-muscle-layer.png")

    # 3. flex the elbow: the bulge rides on the biceps
    t = time.perf_counter()
    w.send("set_node_param", name="arm", param="pose", value=json.dumps({"lowerarm01.L": [0, 100, 0]}))
    inputs.append("pose: elbow 100°")
    wait(w)
    timings["re-pose s"] = time.perf_counter() - t
    view(w, 90.0, 4.0, 0.8)
    out["biceps_surface_flexed_mm"] = round(depth(w, biceps_mid(w), front) * 1000, 2)
    shot(w, "03-elbow-flexed.png")

    # 4. a corrective at 120°: N, Driver -> lowerarm01.L, bend to 120, Inflate on the elbow's back
    key(vp, Qt.Key_N, label="N")
    key(vp, Qt.Key_4, label="4")
    panel = w.sculpt_panel
    panel.driver.setCurrentIndex(panel.driver.findData("lowerarm01.L"))
    panel.driver.activated.emit(panel.driver.currentIndex())
    inputs.append("panel: Driver")
    app.processEvents()
    assert sm.driver == "lowerarm01.L", (sm.driver, sm.info.get("joints"), panel.driver.isEnabled())
    panel.bend.set_value(120.0)
    panel._bend(120.0)
    inputs.append("panel: Bend 120")
    wait(w)
    J = bones(w)
    el, wr, sh = J["lowerarm01.L"], J["wrist.L"], J["upperarm01.L"]
    back = (el - sh) / np.linalg.norm(el - sh) + (el - wr) / np.linalg.norm(el - wr)
    back /= np.linalg.norm(back)
    view(w, 90.0, 4.0, 0.8)
    sm.set_brush("inflate")
    sm.radius_px = 55.0
    side = np.cross(back, [0.0, 1.0, 0.0])
    path = [surface(w, el + side * s, back) for s in (-0.02, 0.0, 0.02)]
    elbow_before = depth(w, el, back)
    drag(w, path, "drag on elbow")
    wait(w)
    corr = sm.layer
    rows = {r["name"]: r for r in w.engine.sculpt_layers(corr)["layers"]}
    out["corrective"] = {"layer": corr, "driver": rows[corr]["driver"], "keys": rows[corr]["keys"],
                         "at_120_mm": round((depth(w, el, back) - elbow_before) * 1000, 2)}  # fmt: skip
    shot(w, "04-corrective-120.png")
    # what the corrective adds at the elbow's back, against the layers under it, as the elbow bends
    for ang in (0, 60, 120, 160):
        panel._bend(float(ang))
        wait(w)
        J = bones(w)
        el, wr, sh = J["lowerarm01.L"], J["wrist.L"], J["upperarm01.L"]
        bk = (el - sh) / np.linalg.norm(el - sh) + (el - wr) / np.linalg.norm(el - wr)
        bk = bk / np.linalg.norm(bk) if np.linalg.norm(bk) > 1e-6 else np.array([0.0, 0.0, 1.0])
        if ang == 0:  # straight: the elbow's back is behind the arm
            bk = np.cross(el - sh, [0.0, 1.0, 0.0])
            bk /= np.linalg.norm(bk)
        out["corrective"][f"adds_at_{ang}_mm"] = round((depth(w, el, bk) - depth(w, el, bk, muscle)) * 1000, 2)
        from orrunfx.core.sculpt_nodes import body_of

        b = body_of(w.engine.field(corr))
        out["corrective"][f"weight_at_{ang}"] = round(float(b.layers[-1].weight_of(b.state).get(120.0, 0.0)), 3)
    panel._bend(100.0)
    wait(w)

    # 5. drag the upper arm's handle out along its bone: 30 % longer
    J = bones(w)
    sh, el = J["upperarm01.L"], J["lowerarm01.L"]
    view(w, 90.0, 4.0, 1.1)
    p0 = screen(w, el)
    p1 = screen(w, sh + (el - sh) * 1.3)
    assert sm.joint_at(p0) is not None, "the elbow handle is not under the cursor"
    t = time.perf_counter()
    _mouse(vp, QEvent.MouseMove, p0, Qt.NoButton)
    _mouse(vp, QEvent.MouseButtonPress, p0, Qt.LeftButton)
    for s in np.linspace(0, 1, 8)[1:]:
        _mouse(vp, QEvent.MouseMove, p0 + (p1 - p0) * float(s), Qt.LeftButton)
    _mouse(vp, QEvent.MouseButtonRelease, p1, Qt.NoButton)
    inputs.append("drag elbow handle")
    wait(w)
    timings["length drag s"] = time.perf_counter() - t
    lengths = json.loads(w.engine.scene.graph["nodes"]["arm"]["params"]["lengths"] or "{}")
    out["lengths"] = lengths
    view(w, 90.0, 4.0, 0.8)
    out["biceps_surface_after_drag_mm"] = round(depth(w, biceps_mid(w), front) * 1000, 2)
    shot(w, "05-longer-upper-arm.png")
    out["layers"] = [(r["name"], r["tissue"], r["strokes"], r["keys"]) for r in w.engine.sculpt_layers(corr)["layers"]]

    # 6. undo everything
    made = len(w.engine.get_history()["undo"]) - steps_before
    w.edit_mode.set_mode("object")
    for _ in range(made):
        w.undo()
        wait(w)
    out["back"] = json.dumps(w.engine.scene.graph, sort_keys=True) == start
    out["inputs"] = inputs
    out["timings"] = {k: round(v, 2) for k, v in timings.items()}
    out["stage"] = stage is not None
    out["notices"] = said
    w.close()
    return out


if __name__ == "__main__":
    sys.stdout.write("SCULPT " + json.dumps(main()) + "\n")
