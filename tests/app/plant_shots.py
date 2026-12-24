# SPDX-License-Identifier: GPL-3.0-or-later
"""Plants as a person sees them: the real app window and finals (slang-render workflow: cmd=tests/app/plant_shots.py, app=true).
Not a pytest file: ``python tests/app/plant_shots.py <out> [name ...]``.

- ``app_forest``: the window with a forest and one plant's settings; ``app_kilometre``: a square kilometre of forest, with the
  view's milliseconds a frame and the process's memory; ``app_map``: a map of the person's own being drawn.
- finals through ``render_final`` (Render Image's own path): woods at eye height, landscapes, a windfall, plants of other worlds
  at night, and tall grass in a gale without and with motion blur.
- ``library``: the Library's pictures of landscapes and signs of life.
Prints PLANTS <json> and the pictures as VK_SHOT lines. PLANTS_QUICK=1: tiny pictures for a smoke run."""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # (nothing appears on a PC that someone is using)
if sys.platform == "win32":  # (without it the offscreen window has no letters)
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "Fonts"))
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "scripts")]
import library_pictures as LP  # noqa: E402  (also keeps the person's own Library out of this)
from vk_gate import _log_shot  # noqa: E402

QUICK = bool(os.environ.get("PLANTS_QUICK"))
W, H, SPP = (240, 136, 4) if QUICK else (1600, 900, 192)
OTHER = (("glowvein tree", 0.6), ("ember willow", 0.5), ("coil tree", 0.6), ("bell lantern", 1.0), ("star moss", 1.0), ("glass fern", 1.0))


def meter(e, out: Path) -> float:
    """Expose for what is in front of the camera, as a photographer in a dark wood does; the light presets expose for open ground."""
    from PySide6.QtGui import QImage

    for _ in range(3):
        r = e.render_final(output=str(out / "meter.png"), width=160, height=90, spp=16 if not QUICK else 2)
        img = QImage(str(r["image"])).convertToFormat(QImage.Format.Format_RGB888)
        a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())[:, : 3 * img.width()] / 255.0
        seen = float(np.minimum(a**2.2, 0.5).mean())  # (bright gaps of sky don't count for more than half)
        if 0.08 < seen < 0.2:
            break
        e.set_lighting(exposure=e.scene.lighting["exposure"] + float(np.clip(1.2 * np.log2(0.13 / max(seen, 1e-3)), -3.0, 6.0)))
    return round(e.scene.lighting["exposure"], 2)


def final(e, name: str, out: Path, rep: dict, **settings) -> None:
    from PySide6.QtGui import QImage

    t = time.perf_counter()
    e.set_render_settings(denoise=True, **settings)
    stops = meter(e, out)
    t1 = time.perf_counter()
    r = e.render_final(output=str(out / f"{name}.png"), width=W, height=H, spp=SPP)
    rep[name] = {"s": round(time.perf_counter() - t1, 1), "film_s": r.get("seconds"), "metering_s": round(t1 - t, 1), "exposure": stops, "notes": r.get("notes")}
    _log_shot(name, QImage(str(r["image"])))


# the workflow gives a script no arguments: what to make when it is given none
ONLY = ("app_forest", "app_kilometre", "windfall", "library")  # () for all of them
LIBRARY = ("life:burrows", "life:old_logs", "life:felled_trees", "life:fresh_windfall")  # ("growth:", "life:") for all of them


def gap_in(e, node: str, clear: float = 1.0) -> tuple[np.ndarray, float]:
    """Where a person would stand among what ``node`` grew, and the ground's height there: the widest gap between its larger
    plants near the middle."""
    from scipy.spatial import cKDTree

    from orrunfx.core import instances

    lo, hi = instances.bounds(e.geometry(node))
    mid, tall = 0.5 * (lo + hi)[:, :2], hi[:, 2] - lo[:, 2]
    big = mid[tall > min(1.0, 0.8 * tall.max())]
    x = np.linspace(-14.0, 14.0, 57) * clear
    spots = np.stack(np.meshgrid(x, x), -1).reshape(-1, 2) + np.median(mid, 0)
    at = spots[np.argmax(np.minimum(cKDTree(big).query(spots)[0], 4.0) - 0.05 * np.linalg.norm(spots - np.median(mid, 0), axis=1))]
    return at, float(np.median(lo[cKDTree(mid).query(at, k=min(20, len(mid)))[1], 2]))


def stand_in(e, node: str, yaw: float, light: str, high: float = 1.7, down: float = 0.02, clear: float = 1.0) -> None:
    """Look from where a person would stand among what ``node`` grew."""
    at, floor = gap_in(e, node, clear)
    y = np.radians(yaw)
    e.set_render_settings(camera={"eye": [*at.tolist(), floor + high], "fov": 55.0,
                                  "target": [at[0] + 10 * np.sin(y), at[1] + 10 * np.cos(y), floor + high - 10 * down]})
    e.apply_light_preset(light)


def landscape(kind: str, size: float, grass: float, **more):
    from orrunfx.core.commands import Engine

    e = Engine()
    LP.earth(e, grass)
    return e, e.plants_add(kind, size=size, **more)["nodes"]["plants"]


def finals(out: Path, rep: dict) -> dict:
    """The pictures Render Image makes, by name."""
    size = 24.0 if QUICK else 90.0

    def wood(kind, yaw, light, grass=0.3, high=1.7):
        def make(name):
            e, node = landscape(kind, size, grass)
            stand_in(e, node, yaw, light, high)
            final(e, name, out, rep)
        return make

    def windfall(name):
        from orrunfx.core import instances

        e, plants = landscape("mixed forest", size, 0.3, density=0.3)  # (a storm leaves a clearing)
        for what in ("leaf litter", "old logs", "fresh windfall"):
            e.life_add(what, size=size, density=1.0 if what == "leaf litter" else 2.0)
        lo, hi = instances.bounds(e.geometry(plants))
        tall = hi[:, 2] - lo[:, 2] > 0.8
        lo, hi, free = lo[tall], hi[tall], {}
        for yaw in range(0, 360, 10):  # from where the fewest plants stand before the camera
            LP.crowd(e, LP.newest(e, "scatter_things"), yaw, 16.0, 11.0)
            c = e.scene.render.camera
            a, b = (np.asarray(c[k], float) for k in ("eye", "target"))
            on = a + np.linspace(0.0, 0.85, 40)[:, None, None] * (b - a)
            free[yaw] = int(((on > lo) & (on < hi)).all(2).sum())  # steps of the way that are inside a plant's box
        LP.crowd(e, LP.newest(e, "scatter_things"), min(free, key=free.get), 16.0, 11.0)
        final(e, name, out, rep)

    def other(name):
        from orrunfx.core.commands import Engine

        e = Engine()
        LP.earth(e, 0.4)
        for k, d in OTHER:
            node = e.plants_add(k, size=0.4 * size, density=d)["nodes"]["plants"]
        stand_in(e, node, 20.0, "blue_hour", 1.6, 0.03, 0.4)
        final(e, name, out, rep)

    def gale(name):
        e, node = landscape("meadow", 0.3 * size, 1.0)
        e.plants_wind(speed=16.0)
        stand_in(e, node, 20.0, "golden_hour", 0.9, 0.08, 0.3)
        for tag, blur in (("sharp", False), ("blur", True)):
            final(e, f"{name}_{tag}", out, rep, motion_blur=blur, shutter=1.0)

    def oak(name):
        from orrunfx.core.commands import Engine

        e = Engine()
        LP.earth(e, 1.0)
        LP.seen(e, e.plants_add("one oak")["nodes"]["grown"], 24.0, 4.0, 1.5)
        final(e, name, out, rep)

    return {"oak": oak, "broadleaf": wood("broadleaf forest", 30.0, "partly_cloudy"), "boreal": wood("boreal forest", 60.0, "partly_cloudy"),
            "birch": wood("birch wood", 10.0, "partly_cloudy", 0.6), "savanna": wood("savanna", 40.0, "golden_hour", 0.5, 2.2),
            "meadow": wood("meadow", 20.0, "golden_hour", 1.0, 1.2), "windfall": windfall, "otherworld": other, "gale": gale}


def windows(out: Path, rep: dict) -> dict:
    """The pictures of the app's own window, by name."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from orrunfx.app.main_window import MainWindow

    def pump(sec: float) -> None:
        end = time.perf_counter() + sec
        while time.perf_counter() < end:
            app.processEvents()
            time.sleep(0.001)

    def quiet(w, most: float = 900.0) -> None:
        end = time.perf_counter() + most
        still = lambda: w.busy or w.pending or w.geo_jobs._busy  # noqa: E731  (edits, cooks and what they make for the view)
        pump(0.5)
        while still() and time.perf_counter() < end:
            pump(0.2)
        pump(0.5)
        if still():
            raise RuntimeError(f"still busy after {most:.0f} s")

    def do(w, op: str, **a) -> None:
        w._graph_edit(op, **a)
        quiet(w)

    def ground(w, width: float, cell: float) -> None:
        do(w, "create_node", type="terrain_preset", name="land", params={"preset": "hills"})
        do(w, "terrain_build", size=width, cell=cell)
        LP.earthy(w.engine, "terrain_build", 0.4)
        w._refresh_scene()
        quiet(w)

    def grab(w, name: str, shading: str) -> None:
        vp, ms = w.viewport, []
        w.set_shading(shading)
        quiet(w)
        vulkan = hasattr(vp, "gpu_ms")
        end = time.perf_counter() + 600.0
        while vulkan and shading == "rendered" and getattr(vp._rendered, "sv", None) is None:  # (its programs are made the first time)
            vp.request_frame()
            pump(0.2)
            if time.perf_counter() > end or vp._rendered is not None and vp._rendered.failed:
                raise RuntimeError(f"Rendered did not start: {vp.rendered_status()}")
        for i in range((8 if QUICK else 240) if vulkan else 1):
            if vulkan:
                vp.timing = True
                vp.request_frame()
            app.processEvents()
            g = vp.gpu_ms() if vulkan else None
            if g is not None and i > 4:
                ms.append(g[0])
        rep[name] = {"gpu_ms": round(statistics.median(ms), 2) if ms else None, "view": type(vp).__module__}
        img = vp.render_to_image(chrome=True) if vulkan else w.grab().toImage()  # (the Stage's cards lie over the view)
        img.save(str(out / f"{name}.png"))
        _log_shot(name, img)

    def look_at(w, target, distance: float, pitch: float) -> None:
        c = w.viewport.camera
        c.target, c.distance, c.pitch = np.asarray(target, float), distance, pitch
        land = w.engine.field(w.engine.scene.graph["display"])
        while c.pitch < 1.4 and float(land.distance(np.asarray(c.eye(), float)[None])[0]) < 0.12 * distance:  # (not from inside a hill)
            c.pitch += 0.05

    def middle(w, node: str) -> np.ndarray:
        from orrunfx.core import instances

        lo, hi = instances.bounds(w.engine.geometry(node))
        mid = np.column_stack([0.5 * (lo + hi)[:, :2], lo[:, 2] + 6.0])
        return mid[np.argmin(np.linalg.norm((mid - np.median(mid, 0))[:, :2], axis=1))]

    def memory() -> float:
        """The most this process has held, GB."""
        if sys.platform != "win32":
            import resource

            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
        import ctypes

        class Counters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS
            _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32), *((k, ctypes.c_size_t) for k in ("peak", "now", "a", "b", "c", "d", "e", "f"))]

        c = Counters(cb=ctypes.sizeof(Counters))
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.K32GetProcessMemoryInfo(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.byref(c), c.cb)
        return round(c.peak / 2**30, 2)

    def forest(w, name: str) -> None:
        ground(w, 256.0, 1.0)
        do(w, "plants_add", what="mixed forest", size=40.0 if QUICK else 160.0)
        do(w, "create_node", type="plant", name="my_oak", params={"species": "oak"})
        w._on_node_select("my_oak")
        quiet(w)
        at, floor = gap_in(w.engine, LP.newest(w.engine, "plant_community"))
        c = w.viewport.camera
        c.distance, c.pitch = 10.0, 0.0
        c.target = np.array([*at, floor + 1.7]) + np.asarray(c.target, float) - np.asarray(c.eye(), float)
        pump(1.0)
        for shading in ("lit", "rendered"):
            grab(w, f"{name}_{shading}", shading)

    def kilometre(w, name: str) -> None:
        ground(w, 256.0 if QUICK else 1024.0, 2.0)
        t = time.perf_counter()
        do(w, "plants_add", what="mixed forest", size=200.0 if QUICK else 1000.0)
        took = round(time.perf_counter() - t, 1)
        look_at(w, middle(w, LP.newest(w.engine, "plant_community")), 420.0, 0.35)
        pump(2.0)
        for shading in ("solid", "rendered"):
            grab(w, f"{name}_{shading}", shading)
        rep[name] = {"grow_s": took, "memory_gb": memory(), "plants": int(w.engine.geometry(LP.newest(w.engine, "plant_community")).count("point"))}

    def drawn(w, name: str) -> None:
        w._stage_verb("Terrain")
        do(w, "create_node", type="terrain_preset", name="land", params={"preset": "hills"})
        end = time.perf_counter() + 120.0
        while w.terrain_watch.current() is None and time.perf_counter() < end:  # (the map card reads the land by itself)
            pump(0.2)
        do(w, "own_map_add", name="Old roads")
        node = w.engine.own_maps()["maps"][0]["node"]
        x0, _, x1, _ = w.terrain_watch.terrain.extent()
        s = (x1 - x0) / 10
        w.land_pen.set_target(node)
        do(w, "land_draw", on=node, mark={"kind": "line", "width": 0.5 * s, "points": [[-4 * s, -2 * s], [-s, -s, s, 1, 0.6], [s, 2 * s], [4 * s, s]]})
        do(w, "land_draw", on=node, mark={"kind": "line", "width": 0.4 * s, "points": [[-3 * s, 3 * s], [0, 0], [2 * s, -3 * s]]})
        do(w, "terrain_build", size=2048.0, cell=8.0)
        w.edit_mode.set_mode("land")
        look_at(w, [0.0, 0.0, 100.0], 2600.0, 0.6)
        end = time.perf_counter() + 30.0
        while getattr(w, "map_card", None) is None and time.perf_counter() < end:  # (the card comes a moment after its bench)
            pump(0.2)
        w.map_card.refresh(force=True)
        pump(3.0)
        grab(w, name, "solid")

    def window(job):
        def run(name):
            w = MainWindow(layout="stage")
            w.resize(1920, 1080)
            w.show()
            pump(2.0)
            try:
                quiet(w)
                job(w, name)
            finally:
                w.close()
                pump(0.5)
        return run

    return {"app_forest": window(forest), "app_map": window(drawn), "app_kilometre": window(kilometre)}


def library(_name: str) -> None:
    """The Library's own pictures of landscapes and signs of life, made again (the workflow gives a script no arguments)."""
    if LP.main(list(LIBRARY)):
        raise RuntimeError("some Library pictures failed")


def main(argv: list[str]) -> int:
    out, want = Path(argv[0] if argv else "plant_shots"), argv[1:]
    out.mkdir(parents=True, exist_ok=True)
    LP.skies()
    rep: dict = {}
    jobs = windows(out, rep) | finals(out, rep) | {"library": library}
    bad = 0
    for name in want or ONLY or jobs:
        t = time.perf_counter()
        try:
            jobs[name](name)
        except Exception:  # noqa: BLE001  (the other pictures still come)
            traceback.print_exc()
            bad += 1
        print(f"{name}: {time.perf_counter() - t:.0f} s", flush=True)
    print("PLANTS " + json.dumps(rep, default=str), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
