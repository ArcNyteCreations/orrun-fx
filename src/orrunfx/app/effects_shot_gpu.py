# SPDX-License-Identifier: GPL-3.0-or-later
"""Energy effects on a hardware GPU (slang-render.yml: target=moonhome, app=true, cmd=src/orrunfx/app/effects_shot_gpu.py):
every ready effect added from the app's menu and shot in the app (Lit as the window shows it, and the film render of the same
view), the speed of a million particles, and a black hole's film time. Docs: docs/EFFECTS.md, docs/plans/energy-effects.md.

Pictures go to the log as base64 JPEG lines ("EFFECT_SHOT <name> <part>/<parts> <data>"). Each part runs in its own process;
``--part NAME`` runs one (``speed`` or a name in ``SHOTS``). ``ORRUNFX_SHOT_PARTS`` picks parts, ``ORRUNFX_SHOT_DIR`` also writes
files, ``ORRUNFX_SHOT_SIZE`` and ``ORRUNFX_SHOT_SPP`` set the film render (spp 0: none), ``ORRUNFX_SHOT_LOCAL`` installs nothing."""

from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import sys
import time
from typing import Any

from orrunfx.app.mpm_shot_gpu import LINE, ROOT, _apt, _wait

RUINS = [("field_box", {"size": [0.7, 0.7, 2.6], "center": [-2.3, 1.6, 1.3], "corner_radius": 0.04}),
         ("field_box", {"size": [0.7, 0.7, 1.5], "center": [2.4, 1.3, 0.75], "corner_radius": 0.04}),
         ("field_box", {"size": [2.6, 0.5, 0.35], "center": [0.9, 2.6, 0.17], "corner_radius": 0.05, "rotation": [0.0, 0.0, 14.0]}),
         ("field_cylinder", {"radius": 0.33, "height": 3.2, "edge_radius": 0.03, "center": [-0.9, 3.4, 1.6]}),
         ("field_cylinder", {"radius": 0.33, "height": 2.2, "edge_radius": 0.03, "center": [1.9, 3.7, 1.1]}),
         ("field_sphere", {"radius": 0.42, "center": [-1.75, -0.7, 0.18]}),
         ("field_sphere", {"radius": 0.3, "center": [1.7, -0.9, 0.1]})]
# what the portal shows: tall warm-lit columns 15 m away
FAR = [(15.0 + x, -y) for y in (3.0, 6.0, 9.0) for x in (-1.7, 1.7)]
VIEW = ((2.6, -6.6, 1.55), (0.0, 0.2, 1.05), 38.0)
# effect -> (settings on its nodes, eye, target, vertical field of view, frame, glare)
SHOTS: dict = {
    "black_hole": ({}, (0.0, -14.0, 4.1), (0.0, 0.0, 3.0), 32.0, 12, 0.12),
    "force_field": ({}, *VIEW, 30, 0.06),
    "portal": ({"door.to_position": [15.0, 0.0, 1.1]}, (1.3, -5.2, 1.4), (0.0, 0.0, 1.05), 38.0, 36, 0.08),
    "beam": ({}, *VIEW, 30, 0.08),
    "lightning": ({}, (2.6, -8.6, 1.5), (0.0, 0.2, 1.7), 42.0, 5, 0.08),
    "shockwave": ({}, (2.6, -9.0, 2.2), (0.0, 0.2, 0.9), 38.0, 16, 0.08),
    "spell": ({}, *VIEW, 60, 0.08),
}


def _emit(img, name: str) -> None:
    from PySide6.QtCore import QBuffer, QIODevice

    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "JPG", 90)
    if os.environ.get("ORRUNFX_SHOT_DIR"):
        img.save(os.path.join(os.environ["ORRUNFX_SHOT_DIR"], f"effect_{name}.png"))
    data = base64.b64encode(bytes(buf.data().data())).decode()
    parts = [data[i:i + LINE] for i in range(0, len(data), LINE)]
    for k, part in enumerate(parts):
        print(f"EFFECT_SHOT {name} {k + 1}/{len(parts)} {part}", flush=True)


def _stage(send, kind: str) -> None:
    """Ruins by moonlight; for a black hole, empty space."""
    if kind == "black_hole":
        send("set_lighting", world={"kind": "const", "color": [0.0, 0.0, 0.0], "strength": 0.0}, exposure=0.0, no_backdrop=True, no_floor=True)
        send("remove_light", name="key")
        return
    send("create_node", type="field_boolean", name="ruins", params={"mode": "union"})
    for i, (t, params) in enumerate(RUINS):
        send("create_node", type=t, name=f"r{i}", params=params)
        send("connect", source=f"r{i}", output="field", target="ruins", input="a" if i == 0 else "b")
    send("set_node_flag", node="ruins", flag="display", on=True)
    send("apply_light_preset", name="moonlit", set_view=False)
    if kind == "portal":
        send("create_node", type="effect_output", name="far")
        for i, (x, y) in enumerate(FAR):
            send("create_node", type="line", name=f"far_line{i}", params={"origin": [x, y, 0.0], "length": 5.0, "points": 2})
            send("create_node", type="curve_tube", name=f"far_column{i}", params={"radius": 0.4, "sides": 64})
            send("connect", source=f"far_line{i}", output="geometry", target=f"far_column{i}", input="geometry")
        send("create_node", type="merge_geometry", name="far_all")
        for i in range(len(FAR)):
            send("connect", source=f"far_column{i}", output="geometry", target="far_all", input="geometry")
        send("connect", source="far_all", output="geometry", target="far", input="geometry")
        send("add_light", name="far_sun", kind="area", position=[18.5, 0.5, 5.0], target=[15.0, -5.0, 1.5], size=2.0, power=1500.0,
             color=[1.0, 0.62, 0.32])


def shot(name: str) -> int:
    import numpy as np
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    from orrunfx.app import final_render as FR
    from orrunfx.app.main_window import MainWindow
    from orrunfx.render import orrun as O

    settings, eye, target, fov, frame, glare = SHOTS[name]
    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=max(frame, 2))
    w.resize(1500, 950)
    w.show()
    failures: list = []
    w.worker.failed.connect(failures.append)
    _wait(app, 3.0)
    w.send("new_scene")
    w.send("set_render_settings", floor=True)
    _stage(w.send, name)
    w.add_effect(name)
    _wait(app, 120.0, lambda: failures or not w.pending)
    nodes = w.engine.scene.graph["nodes"]
    for key, value in settings.items():
        node, param = key.split(".")
        w.send("set_node_param", name=next(k for k in nodes if k == f"{name}_{node}"), param=param, value=value)
    w.send("set_render_settings", glare=glare, glare_size=0.03)
    w.cook_to(frame)
    _wait(app, 600.0, lambda: failures or w.last_cooked >= frame)
    w.slider.setValue(frame)
    cam = w.viewport.camera
    d = np.asarray(target, float) - np.asarray(eye, float)
    cam.target, cam.distance, cam.fov = np.asarray(target, float), float(np.linalg.norm(d)), math.radians(fov)
    cam.yaw, cam.pitch = math.atan2(d[1], d[0]), math.asin(-d[2] / cam.distance)
    w.viewport.show_grid = False
    w.set_shading("lit")
    _wait(app, 12.0)  # (the ruins' fine bake)
    print(name, "drawn beside the scene:", w.engine.effect_outputs(), "frame", w.last_cooked, flush=True)
    _emit(w.grab().toImage(), f"{name}_window")
    spp = int(os.environ.get("ORRUNFX_SHOT_SPP", "512"))
    if spp and not failures:
        width, height = (int(v) for v in os.environ.get("ORRUNFX_SHOT_SIZE", "1600,900").split(","))
        shot_ = FR.shot_from_view(w.viewport, w.engine)
        t = time.time()
        sc, notes = O.build_scene(shot_, width, height)
        built = time.time() - t
        path = os.path.join(os.environ.get("ORRUNFX_SHOT_DIR") or os.environ.get("TEMP") or "/tmp", f"film_{name}.png")
        out = O.render_scene(sc, O.Settings(width=width, height=height, spp=spp), png=path,
                             exposure=float(getattr(shot_.look, "exposure", 0.0) or 0.0))
        print("FILM " + json.dumps({"name": name, "spp": spp, "size": [width, height], "build_s": round(built, 2),
                                    "render_s": round(float(out["seconds"]), 2), "wall_s": round(time.time() - t, 1),
                                    "notes": notes + out["notes"]}), flush=True)
        _emit(QImage(path), f"{name}_film")
    print("failures", failures, flush=True)
    w.stop()
    w.cancel_cook()
    w.close()
    return 1 if failures else 0


def speed() -> int:
    """A frame of a million particles in a simulation zone (source, turbulence, drag, step, kill): the plan allows 33 ms."""
    from orrunfx.core import gpupoints as GP

    count = int(os.environ.get("ORRUNFX_SPEED_POINTS", "1000000"))
    os.environ["ORRUNFX_POINTS"] = "gpu"
    row: dict[str, Any] = {"budget_mb": None}
    parts = _Parts()
    for what, mb in (("", None), ("full_", "512")):  # full: every new frame first moves an old one off the card
        if mb:
            os.environ["ORRUNFX_POINTS_MB"] = mb
        else:
            row["budget_mb"] = GP.gpu() and GP._budget() >> 20
        row |= {what + k: v for k, v in _speed(count, len(what), parts).items()}
    print("SPEED " + json.dumps({**row, "stats": dict(GP.STATS)}), flush=True)
    return int(row["median_ms"] > 33.0 or not GP.STATS["kernels"])


class _Parts:
    """Where a frame's time goes: seconds inside the named functions, and the card's own time from its timestamps."""

    def __init__(self):
        from orrunfx.core import nodegraph as G
        from orrunfx.simkit import points, vkreplay

        self.s: dict = {}
        self._wrap(vkreplay.Recording, "wait", "wait")  # the card's time (below) is inside this
        self._wrap(points, "buffer", "allocate_upload")
        self._wrap(points, "fetch_all", "fetch")
        self._wrap(G.NODE_TYPES["particle_source"], "cook", "source")
        end = vkreplay.Recording.free

        def free(rec):
            self.s["gpu"] = self.s.get("gpu", 0.0) + rec.gpu_ms() * 1e-3
            end(rec)

        setattr(vkreplay.Recording, "free", free)  # noqa: B010 - (a plain assignment does not type-check)

    def _wrap(self, owner, name: str, key: str) -> None:
        f = getattr(owner, name)

        def timed(*a, **k):
            t = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                self.s[key] = self.s.get(key, 0.0) + time.perf_counter() - t

        object.__setattr__(owner, name, timed) if not isinstance(owner, type) else setattr(owner, name, timed)


def _speed(count: int, seed: int, parts: _Parts) -> dict:
    from orrunfx.core import gpupoints as GP
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene()
    e.set_render_settings(floor=True)
    zone = e.create_zone(kind="simulation")
    prev = zone["start"]
    for name, params in (("particle_source", {"rate": count, "life": 1.0, "life_spread": 0.0, "spread": 1.0, "seed": seed}),
                         ("force_turbulence", {"strength": 2.0}), ("force_drag", {"rate": 0.5}), ("particle_step", {}), ("particle_kill", {})):
        e.create_node(type=name, name=name, params=params)
        e.connect(prev, "geometry", name, "geometry")
        prev = name
    e.connect(prev, "geometry", zone["end"], "geometry")
    ms, geo = [], None
    for f in range(1, 61):
        if f == 37:
            parts.s.clear()
        t = time.perf_counter()
        geo = e.geometry(zone["end"], frame=float(f))
        P = GP.raw(geo, "P")
        if isinstance(P, GP.Column):
            P.buffer()  # (the kernels that are still waiting; each submit is waited for)
        ms.append(1000.0 * (time.perf_counter() - t))
    split = {k: round(1000.0 * v / 24, 2) for k, v in parts.s.items()}  # ms a frame
    full = sorted(ms[-24:])
    t = time.perf_counter()
    np_points = geo.P  # what a node on the CPU, or a picture, would wait for
    read = 1000.0 * (time.perf_counter() - t)
    return {"points": len(np_points), "median_ms": round(full[12], 2), "worst_ms": round(full[-1], 2), "read_back_ms": round(read, 2),
            "split": split}


def main() -> int:
    if "--part" in sys.argv:
        part = sys.argv[sys.argv.index("--part") + 1]
        return speed() if part == "speed" else shot(part)
    if not os.environ.get("ORRUNFX_SHOT_LOCAL"):
        if sys.platform.startswith("linux"):
            _apt()
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT)], check=True)
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    if sys.platform == "win32":  # (without it the offscreen window has no letters)
        env.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "Fonts"))
    parts = os.environ.get("ORRUNFX_SHOT_PARTS")
    codes = {}
    for part in parts.split(",") if parts else ("speed", *SHOTS):
        t = time.time()
        codes[part] = subprocess.run([sys.executable, __file__, "--part", part], env=env, check=False).returncode
        print(f"PART {part}: exit {codes[part]}, {time.time() - t:.0f} s", flush=True)
    return int(any(codes.values()))


if __name__ == "__main__":
    sys.exit(main())
