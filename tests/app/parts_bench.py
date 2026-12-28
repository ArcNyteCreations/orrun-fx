# SPDX-License-Identifier: GPL-3.0-or-later
"""The Parts workspace's speed and memory gates (docs/plans/parts-tab.md, 5, 6 and 9) in the real window, off screen:
python tests/app/parts_bench.py [out.json]. Curved side with a hatch: eight panels, their ribs and bolts. Exits 1 on a miss."""

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ORRUNFX_VIEWPORT", "vulkan")
sys.path[:0] = [str(Path(__file__).parents[1])]
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

R = 0.6
LIMITS = {"drag_ms": 100.0, "change_s": 1.0, "memory_mb": 100.0}


def on(x, deg):
    a = np.radians(deg)
    return [x, R * np.sin(a), R * np.cos(a)]


def side(e):
    e.new_scene()
    e.create_node("field_cylinder", "hull", {"radius": R, "height": 2.4, "rotation": [0, 90, 0]})
    e.set_node_flag("hull", "display", True)
    n = e.parts_add("hull")["node"]
    xs, keys = (-0.9, -0.35, 0.2, 0.55, 0.9), []
    for lo, hi in ((-30, -5), (-5, 22)):
        for a, b in zip(xs[:-1], xs[1:], strict=True):
            keys.append(e.parts_panel(n, corners=[on(a, lo), on(b, lo), on(b, hi), on(a, hi)])["part"])
    e.parts_ribs_behind(n)
    hatch = keys[5]
    for k in keys:
        if k != hatch:
            e.parts_bolt_ring(n, k)
    e.parts_hinge(n, hatch, at=on(-0.075, 22))
    return n, keys, hatch


def card_busy() -> int | None:
    """How busy the graphics card already is (%, the most of three looks): a timing beside another job says little."""
    ask = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
    looks = []
    try:
        for _ in range(3):
            looks.append(int(subprocess.run(ask, capture_output=True, text=True, timeout=20, check=True).stdout.split()[0]))
            time.sleep(1.0)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None
    return max(looks)


def packed_bytes(stores) -> int:
    """What the view puts on the graphics card for these stores."""
    from orrunfx.app.field_store import pack

    return sum(v.nbytes for s in {id(s): s for s in stores}.values() for v in pack(s).values() if isinstance(v, np.ndarray))


def main(out: str | None) -> int:
    from orrunfx.app.main_window import MainWindow
    from orrunfx.app.vk.surface import VkSurfaceWidget as V
    from orrunfx.assembly import view
    from orrunfx.core.commands import Engine

    app = QApplication([])
    e = Engine()
    n, keys, hatch = side(e)
    a = e.parts_list(n)
    said = {"machine": platform.node(), "cores": os.cpu_count(), "card_busy_before": card_busy(), "panels": len(a["panels"]), "bolts": len(a["bolts"]), "ribs": len(a["ribs"])}

    def pieces():
        return e._parts_build(n).pieces()

    view.stores(pieces(), True)
    quick, full = [], []
    for i in range(5):  # a panel's corner radius: that panel and nothing else
        was = {id(p.field) for p in pieces()}
        t = time.perf_counter()
        e.parts_set(n, [keys[0]], {"corner": 0.015 + 0.001 * i})
        now = pieces()
        new = [p for p in now if id(p.field) not in was]
        assert [p.key for p in new] == [keys[0]], new
        view.stores(now, False)
        quick.append(time.perf_counter() - t)
        view.stores(now, True)
        full.append(time.perf_counter() - t)
    said |= {"change_quick_s": round(float(np.median(quick)), 3), "change_s": round(float(np.median(full)), 3)}

    w = MainWindow(engine=e, end_frame=24)
    w.autocook_btn.setChecked(False)
    w.resize(1600, 950)
    w.show()
    w._refresh_scene()
    w._stage_verb("Parts")
    m, vp, cam = w.parts_mode, w.viewport, w.viewport.camera
    cam.target, cam.distance, cam.yaw, cam.pitch = np.array([0.0, 0.0, 0.4]), 2.6, np.radians(70), np.radians(50)
    said["view"] = type(vp).__name__
    draw, V._show_frame = V._show_frame, lambda self: None
    end = time.monotonic() + 120
    while time.monotonic() < end and not (w.pending == 0 and vp.overlay_field is not None and vp.overlay_field.pieces and vp.overlay_field.fine):
        app.processEvents()
        time.sleep(0.01)
    m.wait()
    V._show_frame = draw
    m.choose("select")

    def mouse(kind, p, held):
        QApplication.sendEvent(vp, QMouseEvent(kind, p, vp.mapToGlobal(p), Qt.MouseButton.LeftButton if kind != QEvent.Type.MouseMove else Qt.MouseButton.NoButton,
                                               held, Qt.KeyboardModifier.NoModifier))

    m.choose("hinge")
    p = QPointF(*m.project(np.asarray(on(-0.075, 5), float))[0][0])
    vp._show_frame()
    mouse(QEvent.Type.MouseButtonPress, p, Qt.MouseButton.LeftButton)
    took = []
    for i in range(30):
        t = time.perf_counter()
        mouse(QEvent.Type.MouseMove, p + QPointF(0.0, -4.0 * i), Qt.MouseButton.LeftButton)
        vp._show_frame()
        took.append(1000.0 * (vp.finished - t))  # drawn to the end; the copies to memory after it are for off-screen windows only
    vp.timing, parts = True, []
    for i in range(12):
        t = time.perf_counter()
        mouse(QEvent.Type.MouseMove, p + QPointF(0.0, -100.0 + 4.0 * i), Qt.MouseButton.LeftButton)
        moved = 1000.0 * (time.perf_counter() - t)
        vp._show_frame()
        parts.append([moved, vp.gpu_ms()[0], 1000.0 * (vp.finished - t)])
    draw_one, by = vp.raster._draw, {True: [], False: []}

    def apart(*a, **k):  # every draw writes the blocks it shares with the last one again
        vp.raster._bound = ()
        draw_one(*a, **k)

    for i in range(48):  # by turns, so that what else the machine does weighs on both alike
        kept = i // 4 % 2 == 0
        vp.raster._draw = draw_one if kept else apart
        t = time.perf_counter()
        mouse(QEvent.Type.MouseMove, p + QPointF(0.0, -52.0 - 2.0 * i), Qt.MouseButton.LeftButton)
        vp._show_frame()
        by[kept].append([1000.0 * (vp.finished - t), vp.gpu_ms()[0]])
    vp.raster._draw = draw_one
    said["drag_blocks_kept_ms"], said["drag_blocks_again_ms"] = ([round(float(x), 1) for x in np.median(by[k], 0)] for k in (True, False))
    vp.timing = False
    said["drag_mouse_card_all_ms"] = [round(float(x), 1) for x in np.median(parts[2:], 0)]
    assert m.drag is not None, "nothing was being dragged"

    def still(frames=8):
        """One view drawn again and again: ms in all, on the graphics card, and draws."""
        vp.timing, wall, card = True, [], []
        for _ in range(frames):
            t = time.perf_counter()
            vp._show_frame()
            wall.append(1000.0 * (vp.finished - t))
            card.append(vp.gpu_ms()[0])
        vp.timing = False
        return [round(float(np.median(wall[2:])), 1), round(float(np.median(card[2:])), 1)]

    def one_by_one(live, places=None, **kw):
        for at in places or [None]:
            field(live, places=None if at is None else [at], **kw)

    field, look = vp.raster.field, vp.parts_look
    said["still_ms"] = still()
    vp.raster.field = one_by_one
    said["still_one_by_one_ms"] = still()
    vp.raster.field = field
    vp.parts_look = lambda *a: None
    said["still_hull_only_ms"] = still()
    vp.raster.field = lambda *a, **kw: None
    said["still_nothing_ms"] = still()
    vp.raster.field, vp.parts_look = field, look
    was, vp.shading = vp.shading, "solid"
    said["still_solid_ms"], vp.shading = still(), was
    said |= {"drag_ms": round(float(np.median(took[2:])), 1), "drag_worst_ms": round(max(took[2:]), 1), "dragging": m.drag.get("what")}

    said["card_busy_after"] = card_busy()
    fine = [view.bake(q, True, 0.001) for q in pieces()]
    said["memory_mb"] = round(packed_bytes(fine) / 1e6, 1)
    said["missed"] = [k for k, most in LIMITS.items() if said[k] > most]
    print(json.dumps(said, indent=1), flush=True)
    if out:
        Path(out).write_text(json.dumps(said, indent=1))
    os._exit(1 if said["missed"] else 0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
