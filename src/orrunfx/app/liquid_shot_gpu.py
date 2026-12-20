# SPDX-License-Identifier: GPL-3.0-or-later
"""A real-app look shot of water (the FLIP liquid) on a hardware GPU (slang-render.yml target=obelisk gpu=4090,
run by src/orrunfx/flip/gate_gpu.py; app side, as it opens the main window): opens the app offscreen, sets a long
tank, adds water with Add > Water (a column against one wall), a crate dropped in, cooks it and grabs the viewport
in Lit, and renders the same view as the app's final render does (the film path tracer: refraction, Beer-Lambert
absorption; the live Rendered view shows the water opaque until its film preview takes over), far and near, at a few frames
of the dam break. The pictures go to the log as base64 JPEG lines ("LIQUID_SHOT <name> <part>/<parts> <data>").
``ORRUNFX_SHOT`` = "cell,frame[,frame...]" (default 0.01 m cells; frames 12, 24, 36); ``ORRUNFX_SHOT_SPP``: film
samples (default 256); ``ORRUNFX_SHOT_SIZE``: "width,height" of the film renders (default 1280,720)."""

from __future__ import annotations

import base64
import math
import os
import subprocess
import sys
import time

from orrunfx.app.mpm_shot_gpu import LINE, ROOT, _apt, _wait

DEFAULT = "0.01,12,24,36"
COOK_MINUTES = 50  # the most the cook may take (the 4090 cooks about a frame a minute of 1 M particles)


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


def _film(w, name: str) -> None:
    """The view as the final render makes it (final_render.shot_from_view -> render.orrun), emitted like a grab."""
    from PySide6.QtGui import QImage

    from orrunfx.app import final_render as FR
    from orrunfx.render import orrun as O

    width, height = (int(v) for v in os.environ.get("ORRUNFX_SHOT_SIZE", "1280,720").split(","))
    spp = int(os.environ.get("ORRUNFX_SHOT_SPP", "256"))
    shot = FR.shot_from_view(w.viewport, w.engine)
    t0 = time.time()
    sc, notes = O.build_scene(shot, width, height)
    path = os.path.join(os.environ.get("ORRUNFX_SHOT_DIR") or os.environ.get("TMPDIR", "/tmp"), f"film_{name}.png")
    out = O.render_scene(sc, O.Settings(width=width, height=height, spp=spp), png=path,
                         exposure=float(getattr(shot.look, "exposure", 0.0)))
    print(f"film {name}: {time.time() - t0:.1f} s, spp {spp}, notes {notes + out['notes']}", flush=True)
    _emit(QImage(path), name)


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
    last = max(frames_i)
    for _ in range(COOK_MINUTES):  # a line a minute: a stuck cook shows in the log, and the cap ends it
        _wait(app, 60.0, lambda: w.cooking is None and w.last_cooked >= last)
        print(f"cooking: {w.last_cooked} / {last} after {time.time() - t0:.0f} s"
              f"{'' if w.cooking is not None else ' (cook ended)'}", flush=True)
        if w.last_cooked >= last:
            break
        if w.cooking is None:  # the cook stopped short (shots-1 stopped at 32 of 48): go on from there
            w.cook_to(last)
    frames_i = [f for f in frames_i if f <= w.last_cooked] or [w.last_cooked]  # (shoot what cooked)
    print(f"cooked to {w.last_cooked} in {time.time() - t0:.1f} s", flush=True)
    cam = w.viewport.camera
    for f in frames_i:
        w.slider.setValue(f)
        _wait(app, 20.0)
        snap = w.viewport.snapshot
        print("frame", f, "stats", getattr(snap, "stats", {}).get("liquid") if snap is not None else None, flush=True)
        surf = getattr(snap, "liquid_surfaces", {}) if snap is not None else {}
        print("surfaces", {k: [len(lv) for lv in st.levels] for k, st in surf.items()},
              "traced", [lv.node for lv, _ in w.viewport.mpm_lives()], flush=True)
        for view in ("far", "near"):
            cam.target = np.array([0.8, 0.3, 0.15])
            cam.distance, cam.pitch = (2.6, math.radians(30.0)) if view == "far" else (1.2, math.radians(22.0))
            w.set_shading("lit")
            _wait(app, 8.0)
            _emit(w.viewport.grab(), f"f{f:03d}_{view}_lit")
            _film(w, f"f{f:03d}_{view}_film")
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
