# SPDX-License-Identifier: GPL-3.0-or-later
"""Pictures of the Parts workspace in the real window: python tests/app/parts_shots.py <folder> [step ...]"""

import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path[:0] = [str(Path(__file__).parents[1])]
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

R = 0.5


def on(x, deg):
    a = np.radians(deg)
    return [x, R * np.sin(a), R * np.cos(a)]


def main(out: Path, steps: list[str]) -> None:
    from orrunfx.app.main_window import MainWindow
    from orrunfx.core.commands import Engine

    t0 = time.monotonic()
    app = QApplication([])
    out.mkdir(parents=True, exist_ok=True)
    e = Engine()
    e.new_scene()
    e.create_node("field_cylinder", "hull", {"radius": R, "height": 2.0, "rotation": [0, 90, 0]})
    e.set_node_flag("hull", "display", True)
    n = e.parts_add("hull")["node"]
    p1 = e.parts_panel(n, on(-0.6, -40), on(0.0, 0))["part"]
    p2 = e.parts_panel(n, on(0.01, -39), on(0.6, 0.5))["part"]
    p3 = e.parts_panel(n, on(-0.59, 1), on(0.59, 40), settings={"name": "Hatch"})["part"]
    e.parts_ribs_behind(n)
    for p in (p1, p2):
        e.parts_bolt_ring(n, p)
    e.parts_hinge(n, p3, at=on(0, 39))
    w = MainWindow(engine=e, end_frame=24)
    w.autocook_btn.setChecked(False)
    w.resize(1600, 950)
    w.show()
    w._refresh_scene()
    w._stage_verb("Parts")
    m, cam = w.parts_mode, w.viewport.camera
    cam.target, cam.distance, cam.yaw, cam.pitch = np.array([0.0, 0.1, 0.35]), 2.3, np.radians(65), np.radians(38)

    print("window", round(time.monotonic() - t0, 1), flush=True)

    from orrunfx.app.vk.surface import VkSurfaceWidget as V

    draw = V._show_frame

    def settle(fine=True):
        V._show_frame = lambda self: None  # drawing in software takes the processors the bake needs
        end = time.monotonic() + 60
        while time.monotonic() < end:
            app.processEvents()
            lv = w.viewport.overlay_field
            if w.pending == 0 and m.answered >= m.asked and lv is not None and lv.pieces and (lv.fine or not fine):
                break
            time.sleep(0.01)
        m.wait()
        V._show_frame = draw
        w.viewport.request_frame()
        for _ in range(8):
            app.processEvents()
            time.sleep(0.05)

    def shot(name):
        settle()
        w.grab().save(str(out / f"{name}.png"))
        print(name, round(time.monotonic() - t0, 1), flush=True)

    def hover(x):
        p = QPointF(*m.project(np.asarray(x, float))[0][0])
        QApplication.sendEvent(w.viewport, QMouseEvent(QEvent.Type.MouseMove, p, w.viewport.mapToGlobal(p), Qt.MouseButton.NoButton,
                                                       Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))

    if not steps or "check" in steps:
        m.choose("check")
        shot("1-fit-check")
    if not steps or "open" in steps:
        m.choose("hinge")
        e.parts_open(n, p3, 70)
        m.refresh()
        w._scene_changed(w.slider.value())
        m.pick(p3)
        shot("2-hatch-open")
    if not steps or "lift" in steps:
        m.choose("select")
        m.pull_apart(1.0)
        shot("3-pulled-apart")
        m.only([p3])
        shot("4-only-the-hatch")
        m.together()
    os._exit(0)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
