# SPDX-License-Identifier: GPL-3.0-or-later
"""Close-ups of rocks and textured terrain in the real app on a hardware GPU (slang-render.yml: target=moonhome, app=true,
cmd=src/orrunfx/app/ground_shot_gpu.py). Docs: docs/plans/rocks-and-ground.md, acceptance 13 and 14.

Each shot is the window with its Rendered view, and the final render of the same view. Two slower parts have their own script,
ground_clip_gpu.py: ``clip`` renders a camera
flying low over the ground with a Follow Camera node; ``catch_up`` times how long the fine ground takes after the view stops.
Pictures go to the log as base64 JPEG lines ("GROUND_SHOT <name> <part>/<parts> <data>"). ``--part NAME`` runs one;
``ORRUNFX_SHOT_DIR`` also writes files, ``ORRUNFX_SHOT_SIZE`` and ``ORRUNFX_SHOT_SPP`` set the final render,
``ORRUNFX_SHOT_PARTS`` picks parts."""

from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import sys
import time

from orrunfx.app.mpm_shot_gpu import LINE, ROOT, _apt, _wait

# name -> (what stands there, how it is looked at, light preset, vertical field of view)
SHOTS = {
    "ground_eye": ("rocky_highlands", ("walk", 1.6, 5.0), "clear_noon", 45.0),
    "ground_low": ("rocky_highlands", ("walk", 0.3, 1.6), "golden_hour", 40.0),
    "desert_low": ("stony_desert", ("at", (1.0, 1.0, 12.55), (-0.41, -1.65, 12.33)), "golden_hour", 36.0),
    "boulder": ("rock:granite_boulder", ("round", 2.6, 28.0, 9.0), "golden_hour", 32.0),
    "arch": ("rock:sandstone_arch", ("round", 2.0, 24.0, 6.0), "clear_noon", 38.0),
    "cliff": ("granite_peaks", ("face", 60.0), "clear_noon", 50.0),
    "wide": ("red_canyon", ("at", (-1450.0, -200.0, 330.0), (0.0, 130.0, 150.0)), "clear_noon", 42.0),
}
FAILURES: list = []  # what the open window said went wrong
TILE = {"wide": (3072.0, 4.0), "cliff": (512.0, 1.0)}  # tile size and far cell, else 256 m at 2 m
CLIP = int(os.environ.get("ORRUNFX_CLIP_FRAMES", "48"))


def _emit(img, name: str) -> None:
    from PySide6.QtCore import QBuffer, QIODevice

    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "JPG", 90)
    if os.environ.get("ORRUNFX_SHOT_DIR"):
        img.save(os.path.join(os.environ["ORRUNFX_SHOT_DIR"], f"{name}.jpg"), "JPG", 90)
    data = base64.b64encode(bytes(buf.data().data())).decode()
    parts = [data[i:i + LINE] for i in range(0, len(data), LINE)]
    if os.environ.get("GITHUB_ACTIONS"):
        for k, part in enumerate(parts):
            print(f"GROUND_SHOT {name} {k + 1}/{len(parts)} {part}", flush=True)


def heights(t, half: float, cell: float):
    """(x, y, height, slope) of a terrain on a grid round the origin."""
    import numpy as np

    from orrunfx.terrain.ground import reader

    g = np.arange(-half, half + cell / 2, cell)
    x, y = np.meshgrid(g, g, indexing="ij")
    z = reader(t, cell)(x.ravel(), y.ravel()).reshape(x.shape)
    gx, gy = np.gradient(z, cell)
    return x, y, z, np.hypot(gx, gy), gx, gy


def stand(t, how: tuple) -> tuple:
    """(eye, target) of a way to look at terrain ``t``: on foot on easy ground with the high ground ahead (``walk``), before the
    steepest face (``face``), or from a spot given (``at``)."""
    import numpy as np

    from orrunfx.terrain.ground import reader

    kind, *v = how
    h = lambda x, y: float(reader(t, 0.25)(np.array([x]), np.array([y]))[0])  # noqa: E731
    if kind == "at":
        return v[0], v[1]
    x, y, z, s, gx, gy = heights(t, 90.0, 3.0)
    if kind == "walk":
        near = np.hypot(x, y) + 400.0 * np.clip(s - 0.12, 0, None)  # the easiest ground near the middle
        i = np.unravel_index(int(np.argmin(near)), near.shape)
        px, py = float(x[i]), float(y[i])
        far = np.hypot(x - px, y - py) > 30.0
        j = np.unravel_index(int(np.argmax(np.where(far, z, -1e9))), z.shape)
        a = math.atan2(float(y[j]) - py, float(x[j]) - px)
        eye = (px, py, h(px, py) + v[0])
        tx, ty = px + v[1] * math.cos(a), py + v[1] * math.sin(a)
        return eye, (tx, ty, h(tx, ty) + 0.25 * v[0])
    x, y, z, s, gx, gy = heights(t, 200.0, 4.0)  # face: where the ground rises most over the way to the eye and beyond
    dx, dy = gx / np.maximum(s, 1e-6), gy / np.maximum(s, 1e-6)
    see = reader(t, 4.0)
    at = lambda k: see((x + k * dx).ravel(), (y + k * dy).ravel()).reshape(x.shape)  # noqa: E731
    rise = np.minimum(at(0.4 * v[0]) - at(-0.4 * v[0]), 1.2 * v[0]) - 0.8 * np.abs(at(-0.4 * v[0]) - at(-v[0]))  # a wall over a flat foot
    rise[np.hypot(x, y) > 150] = -1e9
    u = np.linspace(0.0, 0.7, 24)
    best = None
    for i in np.argsort(-rise, axis=None)[:4000:5]:  # the best one that nothing hides
        px, py, d = float(x.flat[i]), float(y.flat[i]), (float(dx.flat[i]), float(dy.flat[i]))
        ex, ey = px - v[0] * d[0] + 0.35 * v[0] * d[1], py - v[0] * d[1] - 0.35 * v[0] * d[0]
        eye, to = (ex, ey, h(ex, ey) + 1.7), (px, py, h(px, py) + 0.12 * v[0])
        best = best or (eye, to)
        way = see(ex + u * (px - ex), ey + u * (py - ey))
        if (eye[2] + u * (to[2] - eye[2]) - way > 1.2 + 3.0 * u).all():
            return eye, to
    assert best is not None
    return best


def place(w, what: str, how: tuple, tile: tuple, fine: float = 0.0125, radius: float = 0.0, **follow) -> tuple:
    """Put ``what`` in the open scene the way a click does; (eye, target) to see it from."""
    import numpy as np

    if what.startswith("rock:"):
        w.send("library_place", ref=what)
        done(w)
        f = w.engine.field(w.engine.scene.graph["display"])
        lo, hi = (np.asarray(v, float) for v in f.bounds())
        _, times, yaw, pitch = how
        mid, r = (lo + hi) / 2, float((hi - lo).max())
        a, b = math.radians(yaw), math.radians(pitch)
        eye = mid + times * r * np.array([math.cos(b) * math.sin(a), -math.cos(b) * math.cos(a), math.sin(b)])
        return tuple(eye), tuple(mid)
    from orrunfx.terrain import presets as TP

    t = TP.preset(what)
    eye, target = stand(t, how)
    w.send("create_node", type="terrain_preset", name="land", params={"preset": what})
    w.send("set_render_settings", camera={"eye": list(eye), "target": list(target), "fov": 45.0})
    w.send("terrain_build", size=tile[0], cell=tile[1], node="land", fine=fine, follow_camera=True, **follow)
    if radius:
        w.send("set_node_param", name="terrain_build", param="radius", value=radius)
    rocks = TP.rocks_of(what)
    if rocks:
        w.send("create_node", type="rock_preset", name="stones", params={"preset": rocks, "count": 6, "variants": 6, "detail": 1.4})
        w.send("connect", source="stones", output="field", target="terrain_build", input="rocks")
        w.send("set_node_flag", node="terrain_build", flag="display", on=True)
    done(w)
    return eye, target


def done(w) -> None:
    """Every command sent has run."""
    from PySide6.QtWidgets import QApplication

    _wait(QApplication.instance(), 600.0, lambda: not w.pending)


def aim(cam, eye, target, fov: float) -> None:
    import numpy as np

    d = np.asarray(target, float) - np.asarray(eye, float)
    cam.target, cam.distance, cam.fov = np.asarray(target, float), float(np.linalg.norm(d)), math.radians(fov)
    cam.yaw, cam.pitch = math.atan2(d[1], d[0]), math.asin(-d[2] / cam.distance)


def film(w, name: str) -> dict:
    from PySide6.QtGui import QImage

    from orrunfx.app import final_render as FR
    from orrunfx.render import orrun as O

    width, height = (int(v) for v in os.environ.get("ORRUNFX_SHOT_SIZE", "1600,900").split(","))
    spp = int(os.environ.get("ORRUNFX_SHOT_SPP", "256"))
    shot_ = FR.shot_from_view(w.viewport, w.engine)
    sc, notes = O.build_scene(shot_, width, height)
    path = os.path.join(os.environ.get("ORRUNFX_SHOT_DIR") or os.environ.get("TEMP") or "/tmp", f"film_{name}.png")
    t = time.time()
    out = O.render_scene(sc, O.Settings(width=width, height=height, spp=spp), png=path,
                         exposure=float(getattr(shot_.look, "exposure", 0.0) or 0.0))
    print(f"{name}: final render {time.time() - t:.1f} s, spp {spp}, notes {notes + out['notes']}", flush=True)
    _emit(QImage(path), f"{name}_final")
    return out


def window(frames: int = 2):
    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=frames)
    w.resize(1600, 1000)
    w.show()
    w.worker.failed.connect(FAILURES.append)
    _wait(app, 2.0)
    return app, w


def settled(app, w, most: float = 1200.0) -> None:
    t0 = time.time()
    _wait(app, most, lambda: time.time() - t0 > 1.0 and w.geo_jobs.idle and not w.busy and not w.pending)


def rendered(app, w, samples: float = 20.0, most: float = 1500.0) -> None:
    """The Rendered view, drawn again and again for ``samples`` seconds so that it follows the light and clears up (a
    window nobody sees gets no paint events of its own)."""
    w.set_shading("rendered")
    vp, t0 = w.viewport, time.time()
    while vp._rendered is None or vp._rendered.sv is None:
        app.processEvents()
        vp.render_to_image()
        if vp._rendered is not None and vp._rendered.failed is not None:
            raise RuntimeError(f"Rendered did not start: {vp._rendered.status}")
        if time.time() - t0 > most:
            raise RuntimeError("Rendered never drew")
        time.sleep(0.05)
    print(f"Rendered drew after {time.time() - t0:.1f} s", flush=True)
    t0 = time.time()
    while time.time() - t0 < samples:
        app.processEvents()
        vp.render_to_image()
        time.sleep(0.02)


def close(w) -> int:
    failures = [f for f in FAILURES if "scene is empty" not in f]  # there is nothing to simulate here
    print("failures", failures, flush=True)
    n = len(failures)
    w.stop()
    w.cancel_cook()
    w.close()
    return int(n > 0)


def shot(name: str) -> int:
    import numpy as np

    what, how, light, fov = SHOTS[name]
    app, w = window()
    t0 = time.time()
    eye, target = place(w, what, how, TILE.get(name, (256.0, 2.0)), radius=8.0 if name == "wide" else 0.0)
    settled(app, w)
    print(f"{name}: built in {time.time() - t0:.1f} s, eye {eye}, target {target}", flush=True)
    lo, hi = (np.asarray(v, float) for v in w.engine.field(w.engine.scene.graph["display"]).bounds())
    toward = (lo + hi) / 2 + 100 * (np.asarray(eye, float) - np.asarray(target, float))
    w.send("apply_light_preset", name=light, set_view=True, eye=toward.tolist())  # the sun by the way the camera looks
    settled(app, w)
    aim(w.viewport.camera, eye, target, fov)
    w.viewport.show_grid = False
    if os.environ.get("ORRUNFX_SHOT_WINDOW", "1") != "0":
        rendered(app, w)
        _emit(w.grab().toImage(), f"{name}_window")
    film(w, name)
    return close(w)


def clip() -> int:
    """A camera walking low over the ground. Every frame is rendered from the one build; the ground's store must be the
    same object throughout (nothing is rebuilt, so nothing can pop)."""
    import numpy as np

    from orrunfx.core.render_camera import camera_at, key_camera
    from orrunfx.terrain import presets as TP
    from orrunfx.terrain.ground import reader

    app, w = window(CLIP)
    t = TP.preset("rocky_highlands")
    (ex, ey, _), (tx, ty, _) = stand(t, ("walk", 0.6, 4.0))
    d = np.array([tx - ex, ty - ey]) / math.hypot(tx - ex, ty - ey)
    way = np.array([ex, ey]) + d * np.linspace(0.0, 12.0, CLIP + 1)[:, None]
    z = reader(t, 1.0)(way[:, 0], way[:, 1])
    z = np.convolve(np.pad(z, 8, mode="edge"), np.ones(17) / 17, "valid")  # a steady hand
    place(w, "rocky_highlands", ("walk", 0.6, 4.0), (256.0, 2.0))
    frames = range(1, CLIP + 1)
    key_camera(w.engine.scene, frames, [
        {"eye": [*map(float, way[f]), float(z[f]) + 0.6], "target": [*map(float, way[f] + 4.0 * d), float(z[f]) + 0.1],
         "up": [0.0, 0.0, 1.0], "fov": 45.0} for f in frames])
    w.send("set_render_settings", camera=dict(w.engine.scene.render.camera))  # any command: Follow Camera reads the keys
    settled(app, w)
    path = w.engine.scene.graph["nodes"]["terrain_follow_camera"]["params"]["path"]
    print("clip: the way has", path.count(";") + 1, "points", flush=True)
    w.send("apply_light_preset", name="golden_hour", set_view=True)
    seen, os.environ["ORRUNFX_SHOT_SIZE"] = set(), os.environ.get("ORRUNFX_CLIP_SIZE", "960,540")
    os.environ["ORRUNFX_SHOT_SPP"] = os.environ.get("ORRUNFX_CLIP_SPP", "96")
    for f in frames:
        c = camera_at(w.engine.scene, f)
        assert c is not None
        aim(w.viewport.camera, c["eye"], c["target"], c["fov"])
        seen.add(id(w.engine.field(w.engine.scene.graph["display"])))
        film(w, f"clip_{f:03d}")
    print("CLIP " + json.dumps({"frames": CLIP, "grounds": len(seen)}), flush=True)
    return close(w) or int(len(seen) != 1)


def catch_up() -> int:
    """Seconds from the view stopping to the ground there being fine, five places."""
    app, w = window()
    eye, target = place(w, "rocky_highlands", ("walk", 1.6, 5.0), (256.0, 2.0), fine=0.02, follow_view=True)
    settled(app, w)
    took = []

    def spot() -> str:
        return w.engine.scene.graph["nodes"]["terrain_follow_camera"]["params"]["spot"]

    for k in range(5):
        dx, was = 12.0 * (k + 1), spot()
        aim(w.viewport.camera, (eye[0] + dx, eye[1], eye[2]), (target[0] + dx, target[1], target[2]), 45.0)
        t0 = time.time()
        _wait(app, 60.0, lambda was=was: spot() != was)
        shown = w.viewport.overlay_field
        _wait(app, 300.0, lambda shown=shown: w.viewport.overlay_field is not shown and w.geo_jobs.idle)
        took.append(round(time.time() - t0, 1))
    print("CATCH_UP " + json.dumps({"seconds": took, "cell_m": 0.02}), flush=True)
    return close(w)


def main(parts: tuple = tuple(SHOTS), script: str = __file__) -> int:
    if "--part" in sys.argv:
        part = sys.argv[sys.argv.index("--part") + 1]
        return {"clip": clip, "catch_up": catch_up}.get(part, lambda: shot(part))()
    if not os.environ.get("ORRUNFX_SHOT_LOCAL"):
        if sys.platform.startswith("linux"):
            _apt()
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT)], check=True)
    from orrunfx.components import manifest, store

    store.activate()
    m = manifest.load()
    wanted = [m.get(k) for k in ("ground-textures", "hdri-overcast", "hdri-set")]  # surfaces and skies, where the app keeps them
    print("downloads:", store.install_many([c for c in wanted if not store.status(c).installed or store.status(c).version != c.version]), flush=True)
    store.activate()
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    if sys.platform == "win32":  # that platform finds no fonts by itself
        env.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
    chosen = os.environ.get("ORRUNFX_SHOT_PARTS")
    codes = {}
    for part in chosen.split(",") if chosen else parts:
        t = time.time()
        codes[part] = subprocess.run([sys.executable, script, "--part", part], env=env, check=False).returncode
        print(f"PART {part}: exit {codes[part]}, {time.time() - t:.0f} s", flush=True)
    return int(any(codes.values()))


if __name__ == "__main__":
    sys.exit(main())
