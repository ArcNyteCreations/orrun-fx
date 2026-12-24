# SPDX-License-Identifier: GPL-3.0-or-later
"""Weather on a hardware GPU (slang-render.yml: target=moonhome, app=true, cmd=src/orrunfx/app/weather_shot_gpu.py): the
published bubble tests at 104 m and 52 m, the time a grown storm takes per frame, and look shots of the real app (Lit
as the window shows it, and the film render of the same view). Docs: docs/plans/sims-weather.md, docs/WEATHER.md.

Pictures go to the log as base64 JPEG lines ("WEATHER_SHOT <name> <part>/<parts> <data>"). ``python weather_shot_gpu.py`` runs
the pictures most likely to change, each in its own process; ``--part NAME`` one part (bubbles, storm_time, or a name in ``SHOTS``).
``ORRUNFX_SHOT_DIR`` also writes files, ``ORRUNFX_SHOT_SIZE`` and ``ORRUNFX_SHOT_SPP`` set the film render (spp 0: none),
``ORRUNFX_SHOT_PARTS`` picks parts (weather/benchmark.py runs the bubbles alone)."""

from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import sys
import time

from orrunfx.app.mpm_shot_gpu import LINE, ROOT, _apt, _wait

# name -> (what stands there, weather preset, its changes, light preset, eye, target, vertical field of view, frame)
ALONE = {"cover": "none", "lightning": 0.0, "darkness": 0.6}  # the simulated storm by itself
SHOTS = {
    "yard_rain": ("yard", "rain", {"fall_rate": 25.0, "start_wet": 10.0}, "overcast", (5.6, -6.4, 1.6), (0.3, 0.6, 1.1), 38.0, 6),
    "yard_snow": ("yard", "snowfall", {"start_snow": 0.12}, "overcast", (5.6, -6.4, 1.6), (0.3, 0.6, 1.1), 38.0, 6),
    "yard_after": ("yard", "after_rain", {"start_wet": 14.0}, "golden_hour", (5.6, -6.4, 1.3), (0.3, 0.6, 0.9), 38.0, 1),
    "range_fair": ("range", "fair", {"cell": 50.0, "head_start": 25.0, "land": True, "ground": False}, "clear_noon",
                   (-5200.0, -5600.0, 2300.0), (200.0, 0.0, 1100.0), 45.0, 1),
    "range_snow": ("range", "snowfall", {"fall": "none", "start_snow": 2.5}, "clear_noon",
                   (-3600.0, -3900.0, 2500.0), (200.0, 0.0, 700.0), 45.0, 1),
    "storm": ("plain", "storm", ALONE, "clear_noon", (-38_000.0, -30_000.0, 60.0), (0.0, 0.0, 6500.0), 38.0, 1),
    "storm_young": ("plain", "storm", {**ALONE, "head_start": 28.0}, "clear_noon", (-38_000.0, -30_000.0, 60.0), (0.0, 0.0, 6500.0), 38.0, 1),
    # the whole sky: the simulated storm in the storm cover with a bolt in the frame; a yard under it; all without a simulation
    "sky_storm": ("yard", "storm", {"lightning": 20.0, "seed": 455, "lo": [-43_500.0, -22_400.0, 0.0],
                                    "hi": [20_500.0, 41_600.0, 16_000.0]},  # it stands 15 km behind the yard
                  "under_storm", (5.0, -9.5, 1.5), (-1.96, -1.2, 3.6), 55.0, 9),
    "sky_yard": ("yard", "storm_sky", {"lightning": 30.0, "seed": 312}, "under_storm", (5.6, -6.4, 1.6), (0.3, 0.6, 2.4), 50.0, 3),
    "sky_snow": ("range", "snowfall", {"fall": "none", "start_snow": 2.5, "cover": "broken", "cover_height": 2.6}, "clear_noon",
                 (-3600.0, -3900.0, 2400.0), (200.0, 0.0, 1500.0), 50.0, 1),
    # from the ground near its edge, the sun behind it
    "storm_dark": ("plain", "storm", ALONE, "clear_noon", (-19_000.0, -15_000.0, 40.0), (0.0, 0.0, 4800.0), 55.0, 1),
}


def yard(send) -> str:
    """A shed with a roof that sticks out, a bench, barrels and boulders on a flat yard, as one field model."""
    parts = [("field_box", "walls", {"size": [3.0, 2.4, 2.2], "center": [-0.6, 2.2, 1.1]}),
             ("field_box", "roof", {"size": [4.2, 3.9, 0.12], "center": [-0.6, 2.0, 2.42], "rotation": [7.0, 0.0, 0.0]}),
             ("field_box", "door", {"size": [0.95, 0.08, 1.9], "center": [-0.6, 0.98, 0.95], "corner_radius": 0.01}),
             ("field_box", "seat", {"size": [1.7, 0.45, 0.06], "center": [1.9, -0.6, 0.47], "corner_radius": 0.01}),
             ("field_box", "seat_leg_a", {"size": [0.08, 0.4, 0.45], "center": [1.2, -0.6, 0.225]}),
             ("field_box", "seat_leg_b", {"size": [0.08, 0.4, 0.45], "center": [2.6, -0.6, 0.225]}),
             ("field_cylinder", "barrel_a", {"radius": 0.3, "height": 0.9, "edge_radius": 0.03, "center": [1.45, 1.6, 0.45]}),
             ("field_cylinder", "barrel_b", {"radius": 0.3, "height": 0.9, "edge_radius": 0.03, "center": [2.1, 1.85, 0.45]}),
             ("field_sphere", "boulder_a", {"radius": 0.5, "center": [-1.9, -1.4, 0.12]}),
             ("field_sphere", "boulder_b", {"radius": 0.3, "center": [-1.25, -1.9, 0.08]})]
    for kind, name, params in parts:
        send("create_node", type=kind, name=name, params=params)
    send("create_node", type="field_boolean", name="yard", params={"mode": "union"})
    send("connect", source="walls", output="field", target="yard", input="a")
    for _, name, _ in parts[1:]:
        send("connect", source=name, output="field", target="yard", input="b")
    send("set_node_flag", node="yard", flag="display", on=True)
    return "yard"


def mountains(send) -> str:
    send("create_node", type="terrain_preset", name="alps", params={"preset": "alpine", "seed": 1})
    send("terrain_build", size=8192.0, cell=16.0, node="alps")
    return "terrain_build"


def _emit(img, name: str) -> None:
    from PySide6.QtCore import QBuffer, QIODevice

    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "JPG", 88)
    if os.environ.get("ORRUNFX_SHOT_DIR"):
        img.save(os.path.join(os.environ["ORRUNFX_SHOT_DIR"], f"weather_{name}.png"))
    data = base64.b64encode(bytes(buf.data().data())).decode()
    parts = [data[i:i + LINE] for i in range(0, len(data), LINE)]
    for k, part in enumerate(parts):
        print(f"WEATHER_SHOT {name} {k + 1}/{len(parts)} {part}", flush=True)


def shot(name: str) -> int:
    import numpy as np
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    from orrunfx.app import final_render as FR
    from orrunfx.app.main_window import MainWindow
    from orrunfx.render import orrun as O

    place, preset, change, light, eye, target, fov, frame = SHOTS[name]
    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=max(frame, 2))
    w.resize(1500, 950)
    w.show()
    failures: list = []
    w.worker.failed.connect(failures.append)

    def crashed(frame: int, resumed: int, log: str) -> None:
        failures.append(f"the sim crashed after frame {frame}")
        if os.path.isfile(log):
            with open(log, encoding="utf-8", errors="replace") as f:
                print("SIM LOG", f.read()[-6000:], flush=True)

    w.worker.simCrashed.connect(crashed)
    _wait(app, 3.0)
    surface = {"yard": yard, "range": mountains, "plain": lambda send: ""}[place](w.send)
    extra: dict = {"yard": {"center": [0.4, 0.0, 0.0], "size": 9.0}}.get(place, {})
    w.send("create_weather", preset=preset, surface=surface, **extra)
    for k, v in change.items():
        w.send("set_param", name="weather", param=k, value=v)
    if name == "storm_dark":
        w.send("apply_light_preset", name=light, set_view=True, eye=[-eye[0], -eye[1], eye[2]])
        w.send("set_lighting", world={"sun_elevation": 25.0})
    else:
        w.send("apply_light_preset", name=light, set_view=True)
    _wait(app, 5.0)
    cam = w.viewport.camera
    d = np.asarray(target, float) - np.asarray(eye, float)
    t0 = time.time()
    w.cook_to(frame)
    while time.time() - t0 < 1800.0 and w.last_cooked < frame:
        _wait(app, 30.0, lambda: w.last_cooked >= frame)
        print(f"{name}: cooked {w.last_cooked} / {frame} after {time.time() - t0:.0f} s", flush=True)
        if failures or (w.cooking is None and w.last_cooked < frame):
            break
    w.slider.setValue(frame)
    _wait(app, 10.0)
    cloud = getattr(w.viewport.snapshot, "cloud_volume", None)
    if place == "plain" and cloud is not None and "copies" not in cloud:  # a storm sails: look at where it is now, from as far off
        h, tiles = cloud["voxel_size"], np.asarray(cloud["tiles"], float)
        weight = np.asarray(cloud["density"]).reshape(len(tiles), -1).mean(1)
        mid = np.average((tiles + 0.5) * 8.0 * h, axis=0, weights=weight) + np.asarray(cloud["translation"])
        target = np.array([mid[0], mid[1], target[2]])
        print(f"{name}: clouds round {mid.round()}, {len(tiles)} tiles of {8 * h:.0f} m", flush=True)
    cam.target, cam.distance, cam.fov = np.asarray(target, float), float(np.linalg.norm(d)), math.radians(fov)
    cam.yaw, cam.pitch = math.atan2(d[1], d[0]), math.asin(-d[2] / cam.distance)
    w.viewport.show_grid = False
    w.set_shading("lit")
    _wait(app, 5.0)
    snap = w.viewport.snapshot
    print(name, "stats", getattr(snap, "stats", {}).get("weather") if snap is not None else None, flush=True)
    ms = []
    for _ in range(5):
        t = time.perf_counter()
        img = w.viewport.render_to_image(1280, 720)
        ms.append(1000.0 * (time.perf_counter() - t))
    print(f"{name}: Lit frame {sorted(ms)[2]:.0f} ms at 1280 x 720", flush=True)
    _emit(img, f"{name}_lit")
    _emit(w.grab().toImage(), f"{name}_window")
    spp = int(os.environ.get("ORRUNFX_SHOT_SPP", "256"))
    if spp:
        width, height = (int(v) for v in os.environ.get("ORRUNFX_SHOT_SIZE", "1280,720").split(","))
        shot_ = FR.shot_from_view(w.viewport, w.engine)
        t = time.time()
        sc, notes = O.build_scene(shot_, width, height)
        path = os.path.join(os.environ.get("ORRUNFX_SHOT_DIR") or os.environ.get("TEMP") or "/tmp", f"film_{name}.png")
        out = O.render_scene(sc, O.Settings(width=width, height=height, spp=spp), png=path,
                             exposure=float(getattr(shot_.look, "exposure", 0.0) or 0.0))
        print(f"{name}: film {time.time() - t:.1f} s, spp {spp}, notes {notes + out['notes']}", flush=True)
        _emit(QImage(path), f"{name}_film")
    print("failures", failures, flush=True)
    w.stop()
    w.cancel_cook()
    w.close()
    return 1 if failures else 0


def bubbles() -> int:
    from orrunfx.weather.benchmark import run

    bad = 0
    for levels, dt in ((96, 5.0), (192, 2.5)):
        for moist in (False, True):
            t = time.time()
            r = run(moist, levels, dt)
            off = r["w"] / r["paper"]["w"] - 1.0
            bad += abs(off) > 0.15
            print("BUBBLE " + json.dumps({**r, "w_off": round(off, 3), "seconds": round(time.time() - t, 1)}, default=float),
                  flush=True)
    return int(bad > 0)


def storm_time() -> int:
    """A grown storm, one shot frame of weather at a time as the app steps it (24 fps, real time and 60 x)."""
    from orrunfx.core.commands import Engine

    for cell in (200.0, 100.0):
        e = Engine()
        e.create_weather(preset="storm")
        for k, v in {"cell": cell, "head_start": 25.0, "max_tiles": 200_000, "time_scale": 60.0}.items():
            e.set_param("weather", k, v)
        t = time.time()
        e.step(1)
        first = time.time() - t
        ts = []
        for _ in range(12):
            t = time.perf_counter()
            e.step(1)
            ts.append(time.perf_counter() - t)
        s = e.sim.stats()["weather"]
        print("STORM " + json.dumps({"cell": cell, "head_start_s": round(first, 1), "frame_ms": round(1000 * sorted(ts)[6], 1),
                                     **{k: s.get(k) for k in ("steps_last_frame", "active_tiles", "updraught", "cloud_water_kg",
                                                              "rain_mm_h", "nonfinite")}}, default=float), flush=True)
        e.sim.close()
    return 0


def tray() -> int:
    """A picture of every ready-made cloud cover (weather/cover.py)."""
    import numpy as np
    from PySide6.QtGui import QImage

    from orrunfx.core.commands import Engine
    from orrunfx.render import orrun as O
    from orrunfx.weather.cover import COVERS

    e = Engine()
    for name in COVERS:
        e.new_scene()
        e.set_render_settings(floor=True)
        t = time.time()
        e.set_sky_cover(cover=name)
        e.set_param("weather", "darkness", 0.15 if name in ("storm", "pouches", "grey") else 0.0)
        e.apply_light_preset(name="under_storm", set_view=True)
        e.step(1)
        up = math.radians({"pouches": 35.0, "high": 30.0}.get(name, 15.0))
        eye = np.array([0.0, 0.0, 30.0])
        d = np.array([0.8 * math.cos(up), 0.6 * math.cos(up), math.sin(up)])
        s = O.shot_from_engine(e, O.ShotCamera(tuple(eye), tuple(eye + 100.0 * d), fov=math.radians(50.0)))
        s.ground = 0.0
        sc, _ = O.build_scene(s, 960, 600)
        path = os.path.join(os.environ.get("ORRUNFX_SHOT_DIR") or os.environ.get("TEMP") or "/tmp", f"tray_{name}.png")
        O.render_scene(sc, O.Settings(width=960, height=600, spp=int(os.environ.get("ORRUNFX_SHOT_SPP", "128"))), png=path,
                       exposure=float(getattr(s.look, "exposure", 0.0) or 0.0))
        print(f"tray {name}: {time.time() - t:.1f} s", flush=True)
        _emit(QImage(path), f"tray_{name}")
    e.sim.close()
    return 0


def main() -> int:
    if "--part" in sys.argv:
        part = sys.argv[sys.argv.index("--part") + 1]
        return {"bubbles": bubbles, "storm_time": storm_time, "tray": tray}.get(part, lambda: shot(part))()
    if not os.environ.get("ORRUNFX_SHOT_LOCAL"):
        if sys.platform.startswith("linux"):
            _apt()
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT)], check=True)
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    parts = os.environ.get("ORRUNFX_SHOT_PARTS")
    codes = {}
    for part in parts.split(",") if parts else ("sky_yard", "sky_storm", "sky_snow"):
        t = time.time()
        codes[part] = subprocess.run([sys.executable, __file__, "--part", part], env=env, check=False).returncode
        print(f"PART {part}: exit {codes[part]}, {time.time() - t:.0f} s", flush=True)
    return int(any(codes.values()))


if __name__ == "__main__":
    sys.exit(main())
