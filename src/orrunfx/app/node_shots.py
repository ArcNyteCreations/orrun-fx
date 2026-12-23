# SPDX-License-Identifier: GPL-3.0-or-later
"""The scenes of app/node_scenes.py in the app's own window: the view, the graph, and the film render of that view.

``QT_QPA_PLATFORM=offscreen python -m orrunfx.app.node_shots OUT [scene ...]`` writes OUT/<scene>_window.png, _graph.png and _film.png. Without a
graphics card it runs on lavapipe. ``ORRUNFX_SHOT_SIZE`` (960,540) and ``ORRUNFX_SHOT_SPP`` (64; 0: no film) set the film render."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path


def _wait(app, seconds: float, done=None) -> None:
    import time

    end = time.time() + seconds
    while time.time() < end and not (done and done()):
        app.processEvents()
        time.sleep(0.02)


def shot(out: Path, name: str) -> int:
    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from orrunfx.app import final_render as FR
    from orrunfx.app.main_window import MainWindow
    from orrunfx.app.node_scenes import build
    from orrunfx.render import orrun as O

    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=2)
    w.resize(1600, 1000)
    w.show()
    failures: list = []
    w.worker.failed.connect(failures.append)
    _wait(app, 2.0)
    w.send("new_scene")
    s = build(w.send, name)
    w.send("set_render_settings", camera={"eye": list(s.eye), "target": list(s.target), "fov": s.fov})
    _wait(app, 120.0, lambda: failures or not w.pending)
    cam = w.viewport.camera
    d = np.asarray(s.target, float) - np.asarray(s.eye, float)
    cam.target, cam.distance, cam.fov = np.asarray(s.target, float), float(np.linalg.norm(d)), math.radians(s.fov)
    cam.yaw, cam.pitch = math.atan2(d[1], d[0]), math.asin(-d[2] / cam.distance)
    w.viewport.show_grid = False
    _wait(app, 4.0)
    w.grab().toImage().save(str(out / f"{name}_window.png"))
    w.toggle_graph_full(True)
    _wait(app, 2.0)
    w.node_view.fitInView(w.node_view.items_rect().adjusted(-40, -40, 40, 40), Qt.AspectRatioMode.KeepAspectRatio)
    _wait(app, 4.0)
    w.grab().toImage().save(str(out / f"{name}_graph.png"))
    w.toggle_graph_full(False)
    w.toggle_drawer("Graph", False)
    _wait(app, 2.0)
    spp = int(os.environ.get("ORRUNFX_SHOT_SPP", "64"))
    if spp and not failures:
        width, height = (int(v) for v in os.environ.get("ORRUNFX_SHOT_SIZE", "960,540").split(","))
        sc, notes = O.build_scene(FR.shot_from_view(w.viewport, w.engine), width, height)
        got = O.render_scene(sc, O.Settings(width=width, height=height, spp=spp), png=str(out / f"{name}_film.png"))
        print(name, f"{got['seconds']:.1f} s", notes, flush=True)
    print(name, "failures", failures, flush=True)
    w.stop()
    w.cancel_cook()
    w.close()
    return int(bool(failures))


def main() -> int:
    from orrunfx.app.node_scenes import SCENES

    if sys.argv[1] == "--one":
        return shot(Path(sys.argv[2]), sys.argv[3])
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    codes = [subprocess.run([sys.executable, "-m", "orrunfx.app.node_shots", "--one", str(out), k], check=False).returncode  # noqa: S603
             for k in sys.argv[2:] or SCENES]
    return int(any(codes))


if __name__ == "__main__":
    sys.exit(main())
