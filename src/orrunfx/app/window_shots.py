# SPDX-License-Identifier: GPL-3.0-or-later
"""Windows in the scene (docs/WINDOWS.md) in the real app: added from its menu, shot as the window shows them, and as final renders.

On a hardware GPU: slang-render.yml with target=moonhome, app=true, cmd=src/orrunfx/app/window_shots.py; pictures come back in the log as
effects_shot_gpu.py's do. On this machine: ``ORRUNFX_SHOT_LOCAL=1 ORRUNFX_SHOT_DIR=OUT python -m orrunfx.app.window_shots``.
``ORRUNFX_SHOT_PARTS`` picks shots, ``ORRUNFX_SHOT_SIZE`` and ``ORRUNFX_SHOT_SPP`` set the film render (spp 0: none)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time

from orrunfx.app.effects_shot_gpu import _emit
from orrunfx.app.mpm_shot_gpu import ROOT, _apt, _wait

# shot -> windows (kind, look, position, turned round by degrees, settings by node and param), eye, target, field of view, frames
FRONT = ((0.55, -2.35, 1.35), (0.05, 0.0, 1.12), 34.0)
WIDE = ((0.0, -5.4, 1.4), (0.0, 0.0, 1.14), 38.0)
OPEN = {"window.start": 1, "window.opens": 0.6, "window.writes": 1.4}
SHOTS: dict = {
    "status": ([("status", "modern", (0.0, 0.0, 1.15), 0, {})], *FRONT, (1,)),
    "skills": ([("skills", "fantasy", (0.0, 0.0, 1.15), 0, {})], *FRONT, (1,)),
    "looks": ([("level_up", "sci-fi", (-1.75, -0.35, 1.2), 24, {}), ("quest", "fantasy", (-0.62, 0.0, 1.2), 7, {}), ("item", "system", (0.52, 0.0, 1.2), -7, {}), ("warning", "warning", (1.65, -0.35, 1.2), -24, {})], *WIDE, (1,)),
    "monitor": ([("monitor", "amber", (0.0, 0.0, 1.15), 0, {})], *FRONT, (40,)),
    "opening": ([("level_up", "system", (0.0, 0.0, 1.15), 0, OPEN)], *FRONT, tuple(range(1, 61))),  # every frame, small: a clip
}


def _stage(send) -> None:
    """A corner of plain things for the light to fall on."""
    send("create_node", type="field_boolean", name="things", params={"mode": "union"})
    for i, (t, params) in enumerate([("field_box", {"size": [6.0, 0.2, 2.6], "center": [0.0, 0.55, 1.3], "corner_radius": 0.02}),
                                     ("field_box", {"size": [0.42, 0.42, 0.55], "center": [-0.95, 0.1, 0.275], "corner_radius": 0.03, "rotation": [0.0, 0.0, 24.0]}),
                                     ("field_sphere", {"radius": 0.24, "center": [0.8, -0.1, 0.24]}),
                                     ("field_cylinder", {"radius": 0.13, "height": 0.9, "edge_radius": 0.02, "center": [1.25, 0.2, 0.45]})]):  # fmt: skip
        send("create_node", type=t, name=f"thing{i}", params=params)
        send("connect", source=f"thing{i}", output="field", target="things", input="a" if i == 0 else "b")
    send("set_node_flag", node="things", flag="display", on=True)
    send("apply_light_preset", name="moonlit", set_view=False)
    send("set_moon", name="Moon", light=0.25)
    send("set_lighting", exposure=-0.3)


def shot(name: str) -> int:
    import numpy as np
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    from orrunfx.app import final_render as FR
    from orrunfx.app.main_window import MainWindow
    from orrunfx.render import orrun as O

    windows, eye, target, fov, frames = SHOTS[name]
    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=max(*frames, 2))
    w.resize(1500, 950)
    w.show()
    failures: list = [w.viewport.fallback] if getattr(w.viewport, "fallback", "") else []  # (the plain software view isn't what is judged)
    w.worker.failed.connect(failures.append)
    _wait(app, 3.0)
    w.send("new_scene")
    w.send("set_render_settings", floor=True)
    _stage(w.send)
    for kind, look, at, turn, settings in windows:
        w.add_window(kind, look)
        _wait(app, 120.0, lambda: failures or not w.pending)
        net = list(w.engine.scene.graph["nets"])[-1]
        a = math.radians(turn)
        for key, value in {"window.position": list(at), "window.direction": [math.sin(a), -math.cos(a), 0.0], **settings}.items():
            node, param = key.split(".")
            w.send("set_node_param", name=f"{net}_{node}", param=param, value=value)
    w.send("set_render_settings", glare=0.06, glare_size=0.02)
    cam = w.viewport.camera
    d = np.asarray(target, float) - np.asarray(eye, float)
    spp = int(os.environ.get("ORRUNFX_SHOT_SPP", "512"))
    width, height = (int(v) for v in os.environ.get("ORRUNFX_SHOT_SIZE", "1600,900").split(","))
    clip = len(frames) > 8
    if clip:
        width, height, spp = width * 3 // 5, height * 3 // 5, spp // 4
    w.set_shading("lit")
    for frame in frames:
        w.cook_to(frame)
        _wait(app, 600.0, lambda f=frame: failures or w.last_cooked >= f)
        w.slider.setValue(frame)
        cam.target, cam.distance, cam.fov = np.asarray(target, float), float(np.linalg.norm(d)), math.radians(fov)
        cam.yaw, cam.pitch = math.atan2(d[1], d[0]), math.asin(-d[2] / cam.distance)
        w.viewport.show_grid = False
        if frame == frames[0] and name != "status":  # (one shot keeps the Lens open, to show what can be changed)
            w._set_drawer("Lens", False)
        _wait(app, 12.0 if frame == frames[0] else 0.3 if clip else 3.0)  # (the first time: the fine bake of what stands there)
        tag = name if len(frames) == 1 else f"{name}_{frame:03d}"
        if not clip:
            _emit(w.grab().toImage(), f"{tag}_window")
        if name == "status" and os.environ.get("ORRUNFX_SHOT_RENDERED", "0" if os.environ.get("ORRUNFX_SHOT_LOCAL") else "1") == "1":
            w.set_shading("rendered")

            def still() -> bool:
                w.viewport.request_frame()  # (a window on no screen may not draw by itself)
                return getattr(getattr(w.viewport._rendered, "info", None), "film_spp", 0) >= 64

            _wait(app, 1200.0, lambda: failures or still())  # (its programs are built the first time)
            if not still():
                failures.append("the still Rendered view never came")
            _emit(w.grab().toImage(), f"{tag}_rendered")
            w.set_shading("lit")
        if spp and not failures:
            got = FR.shot_from_view(w.viewport, w.engine)
            t = time.time()
            sc, notes = O.build_scene(got, width, height)
            path = os.path.join(os.environ.get("ORRUNFX_SHOT_DIR") or os.environ.get("TEMP") or "/tmp", f"film_{tag}.png")
            out = O.render_scene(sc, O.Settings(width=width, height=height, spp=spp), png=path, exposure=float(getattr(got.look, "exposure", 0.0) or 0.0))
            print("FILM " + json.dumps({"name": tag, "spp": spp, "size": [width, height], "render_s": round(float(out["seconds"]), 2), "wall_s": round(time.time() - t, 1), "notes": notes + out["notes"]}), flush=True)
            _emit(QImage(path), f"{tag}_film")
    print("failures", failures, flush=True)
    w.stop()
    w.cancel_cook()
    w.close()
    return 1 if failures else 0


def main() -> int:
    if "--part" in sys.argv:
        return shot(sys.argv[sys.argv.index("--part") + 1])
    if not os.environ.get("ORRUNFX_SHOT_LOCAL"):
        if sys.platform.startswith("linux"):
            _apt()
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT)], check=True)
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    if sys.platform == "win32":  # (without it the offscreen window has no letters)
        env.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "Fonts"))
    parts = os.environ.get("ORRUNFX_SHOT_PARTS")
    codes = {}
    for part in parts.split(",") if parts else SHOTS:
        t = time.time()
        codes[part] = subprocess.run([sys.executable, __file__, "--part", part], env=env, check=False).returncode
        print(f"PART {part}: exit {codes[part]}, {time.time() - t:.0f} s", flush=True)
    return int(any(codes.values()))


if __name__ == "__main__":
    sys.exit(main())
