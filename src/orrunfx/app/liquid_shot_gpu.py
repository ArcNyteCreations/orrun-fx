# SPDX-License-Identifier: GPL-3.0-or-later
"""A real-app look shot of water (the FLIP liquid) on a hardware GPU (slang-render.yml target=obelisk gpu=4090,
run by src/orrunfx/flip/gate_gpu.py; app side, as it opens the main window): opens the app offscreen, sets a long
tank, adds water with Add > Water (a column against one wall), a crate dropped in, cooks it and grabs the viewport
in Lit and Rendered (the film path tracer: refraction, Beer-Lambert absorption), far and near, at a few frames of
the dam break. The pictures go to the log as base64 JPEG lines ("LIQUID_SHOT <name> <part>/<parts> <data>").
``ORRUNFX_SHOT`` = "cell,frame[,frame...]" (default 0.01 m cells; frames 12, 24, 48)."""

from __future__ import annotations

import base64
import math
import os
import subprocess
import sys
import time

from orrunfx.app.mpm_shot_gpu import LINE, ROOT, _apt, _wait

DEFAULT = "0.01,12,24,48"


def _emit(img, name: str) -> None:
    from PySide6.QtCore import QBuffer, QIODevice

    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "JPG", 88)
    if os.environ.get("ORRUNFX_SHOT_DIR"):  # (a local run: the pictures as files too)
        img.save(os.path.join(os.environ["ORRUNFX_SHOT_DIR"], f"liquid_{name}.jpg"), "JPG", 92)
    data = base64.b64encode(bytes(buf.data().data())).decode()
    parts = [data[i:i + LINE] for i in range(0, len(data), LINE)]
    for k, part in enumerate(parts):
        print(f"LIQUID_SHOT {name} {k + 1}/{len(parts)} {part}", flush=True)


def shot() -> int:
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow

    cell, *frames = (os.environ.get("ORRUNFX_SHOT") or DEFAULT).split(",")
    cell_f, frames_i = float(cell), [int(f) for f in frames]
    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=max(frames_i))
    w.resize(1400, 900)
    w.show()
    failures: list = []
    w.worker.failed.connect(failures.append)
    _wait(app, 5.0)
    w.send("set_tank", lo=[0.0, 0.0, 0.0], hi=[1.6, 0.6, 0.8])
    _wait(app, 2.0)
    w.add_water()
    _wait(app, 3.0)
    water = w.engine.scene.liquid_bodies[-1].name
    w.send("set_param", name=water, param="cell", value=cell_f)
    w.send("create_object", kind="rigid_box", name="crate", position=[1.1, 0.3, 0.5], half_extents=[0.08, 0.08, 0.08],
           density=500.0)
    _wait(app, 3.0)
    t0 = time.time()
    w.cook_to(max(frames_i))
    _wait(app, 7200.0, lambda: w.cooking is None)
    print(f"cooked to {w.last_cooked} in {time.time() - t0:.1f} s", flush=True)
    cam = w.viewport.camera
    for f in frames_i:
        w.slider.setValue(f)
        _wait(app, 20.0)
        snap = w.viewport.snapshot
        print("frame", f, "stats", getattr(snap, "stats", {}).get("liquid") if snap is not None else None, flush=True)
        for view in ("far", "near"):
            cam.target = np.array([0.8, 0.3, 0.15])
            cam.distance, cam.pitch = (2.6, math.radians(30.0)) if view == "far" else (1.2, math.radians(22.0))
            for mode in ("lit", "rendered"):
                w.set_shading(mode)
                _wait(app, 90.0 if mode == "rendered" else 8.0)  # (Rendered accumulates samples while it waits)
                _emit(w.viewport.grab(), f"f{f:03d}_{view}_{mode}")
    print("failures", failures, flush=True)
    w.stop()
    w.cancel_cook()
    w.close()
    return 1 if any("Traceback" in f for f in failures) else 0


def main() -> int:
    if "--shot" in sys.argv:
        return shot()
    if not os.environ.get("ORRUNFX_SHOT_LOCAL"):
        if sys.platform.startswith("linux"):
            _apt()
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT)], check=True)
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    return subprocess.run([sys.executable, __file__, "--shot"], env=env, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
