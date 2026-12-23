# SPDX-License-Identifier: GPL-3.0-or-later
"""Fires in the real app on a hardware GPU (slang-render.yml: target=moonhome, app=true,
cmd=src/orrunfx/app/fire_shot_gpu.py): the pyro presets as they were (Pyro Preset version 4) and burning with oxygen
(version 5), in the Lit viewport and as the film renderer draws the same view, with the time each took to simulate.
Runs the renderer's own soot test first (it needs ray tracing hardware).

Pictures go to the log as base64 JPEG lines ("FIRE_APP <name> <part>/<parts> <data>"). ``ORRUNFX_SHOT_DIR`` also writes files,
``ORRUNFX_SHOT_SIZE`` ("width,height") and ``ORRUNFX_SHOT_SPP`` set the film render, ``ORRUNFX_SHOT_PARTS`` picks shots."""

from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import sys
import tempfile
import time

from orrunfx.app.mpm_shot_gpu import LINE, ROOT, _apt, _wait

# name -> (preset, node version, what stands there, eye, target, vertical field of view, frames to draw)
CAMP, TORCH, CANDLE = ((2.0, -2.3, 0.75), (0.0, 0.0, 0.5), 32.0), ((0.75, -0.9, 0.35), (0.0, 0.0, 0.25), 34.0), \
    ((0.13, -0.17, 0.05), (0.0, 0.0, 0.022), 28.0)
WRECK = ((8.0, -9.5, 2.4), (0.0, 0.0, 1.9), 34.0)
SHOTS = {
    "campfire_new": ("campfire", 5, "logs", *CAMP, (48, 72)),
    "campfire_old": ("campfire", 4, "logs", *CAMP, (48,)),
    "torch_new": ("torch", 5, "", *TORCH, (36,)),
    "torch_old": ("torch", 4, "", *TORCH, (36,)),
    "candle_new": ("candle", 5, "", *CANDLE, (24,)),
    "candle_old": ("candle", 4, "", *CANDLE, (24,)),
    "wreckage_new": ("wreckage_fire", 5, "", *WRECK, (96,)),
    "wreckage_old": ("wreckage_fire", 4, "", *WRECK, (96,)),
}


def logs(send) -> None:
    """Four logs leaning in over the bed."""
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        send("create_node", type="field_cylinder", name=f"log{k}",
             params={"radius": 0.04, "height": 0.55, "edge_radius": 0.008,
                     "center": [0.24 * math.cos(a), 0.24 * math.sin(a), 0.1],
                     "rotation": [0.0, 102.0, math.degrees(a)]})
    send("create_node", type="field_boolean", name="logs", params={"mode": "union"})
    send("connect", source="log0", output="field", target="logs", input="a")
    for k in range(1, 4):
        send("connect", source=f"log{k}", output="field", target="logs", input="b")
    send("set_node_flag", node="logs", flag="display", on=True)


def _emit(img, name: str) -> None:
    from PySide6.QtCore import QBuffer, QIODevice

    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "JPG", 90)
    if os.environ.get("ORRUNFX_SHOT_DIR"):
        img.save(os.path.join(os.environ["ORRUNFX_SHOT_DIR"], f"fire_{name}.png"))
    data = base64.b64encode(bytes(buf.data().data())).decode()
    parts = [data[i:i + LINE] for i in range(0, len(data), LINE)]
    for k, part in enumerate(parts):
        print(f"FIRE_APP {name} {k + 1}/{len(parts)} {part}", flush=True)


def _set_version(w, version: int) -> None:
    """The fire's node as an older scene has it: the app opens a file saved with that version."""
    path = os.path.join(tempfile.mkdtemp(), "old.orrun")
    w.engine.save_scene(path)
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    d["graph"]["nodes"]["fire"]["version"] = version
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f)
    w.send("load_scene", path=path)


def shot(name: str) -> int:
    import numpy as np
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    from orrunfx.app import final_render as FR
    from orrunfx.app.main_window import MainWindow
    from orrunfx.render import orrun as O

    preset, version, place, eye, target, fov, frames = SHOTS[name]
    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=max(frames))
    w.resize(1500, 950)
    w.show()
    failures: list = []
    w.worker.failed.connect(failures.append)
    _wait(app, 3.0)
    if place == "logs":
        logs(w.send)
    w.send("create_pyro", preset=preset, name="fire")
    _wait(app, 3.0)
    if version != 5:
        _set_version(w, version)
        _wait(app, 3.0)
    w.send("apply_light_preset", name="moonlit", set_view=True)
    _wait(app, 3.0)
    dom = w.engine.scene.gas_domains[0]
    print(f"{name}: burning {dom.combustion}, air {dom.air}, voxel {dom.voxel_size}", flush=True)
    t0 = time.time()
    w.cook_to(max(frames))
    while time.time() - t0 < 900.0 and w.last_cooked < max(frames):
        _wait(app, 20.0, lambda: w.last_cooked >= max(frames))
        if failures or (w.cooking is None and w.last_cooked < max(frames)):
            break
    print(f"FIRE_TIME {name}: {w.last_cooked} frames in {time.time() - t0:.1f} s", flush=True)
    cam = w.viewport.camera
    d = np.asarray(target, float) - np.asarray(eye, float)
    cam.target, cam.distance, cam.fov = np.asarray(target, float), float(np.linalg.norm(d)), math.radians(fov)
    cam.yaw, cam.pitch = math.atan2(d[1], d[0]), math.asin(-d[2] / cam.distance)
    w.viewport.show_grid = False
    width, height = (int(v) for v in os.environ.get("ORRUNFX_SHOT_SIZE", "960,720").split(","))
    spp = int(os.environ.get("ORRUNFX_SHOT_SPP", "128"))
    for f in frames:
        w.slider.setValue(f)
        _wait(app, 5.0)
        snap = w.viewport.snapshot
        print(name, f, getattr(snap, "stats", {}).get("gas") if snap is not None else None, flush=True)
        w.set_shading("lit")
        _wait(app, 4.0)
        _emit(w.viewport.grab(), f"{name}_{f:03d}_lit")
        if spp:
            t1 = time.time()
            view = FR.shot_from_view(w.viewport, w.engine)
            sc, notes = O.build_scene(view, width, height)
            path = os.path.join(tempfile.mkdtemp(), "film.png")
            out = O.render_scene(sc, O.Settings(width=width, height=height, spp=spp), png=path,
                                 exposure=float(getattr(view.look, "exposure", 0.0)))
            print(f"{name}: film {time.time() - t1:.1f} s, {spp} spp, {notes + out['notes']}", flush=True)
            _emit(QImage(path), f"{name}_{f:03d}_film")
    print("failures", failures, flush=True)
    w.stop()
    w.cancel_cook()
    w.close()
    return 1 if failures else 0


def main() -> int:
    if "--shot" in sys.argv:
        return shot(sys.argv[sys.argv.index("--shot") + 1])
    if not os.environ.get("ORRUNFX_SHOT_LOCAL"):
        if sys.platform.startswith("linux"):
            _apt()
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT), "pytest", "pytest-timeout"], check=True)
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    rc = 0
    if not os.environ.get("ORRUNFX_SHOT_PARTS"):
        rc = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "experimental/orrun-render/tests/test_slang.py"), "-k",
                             "soot"], env=env, check=False).returncode
        print("FIRE_TEST film soot:", "ok" if rc == 0 else f"failed ({rc})", flush=True)
    for name in (os.environ.get("ORRUNFX_SHOT_PARTS") or ",".join(SHOTS)).split(","):
        try:
            rc |= subprocess.run([sys.executable, __file__, "--shot", name], env=env, check=False, timeout=1500).returncode
        except subprocess.TimeoutExpired:
            print(f"{name}: no end after 25 min", flush=True)
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
