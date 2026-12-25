# SPDX-License-Identifier: GPL-3.0-or-later
"""Villages as a person sees them: finals and the real app window (slang-render workflow: cmd=tests/app/village_shots.py, app=true).
Not a pytest file: ``python tests/app/village_shots.py <out> [name ...]``.

- finals through ``render_final``: a street at eye height, a village on hills from above, a hall one goes into, a ruin, a town.
- ``app_village``: the window with a village on a terrain, with the view's milliseconds a frame and the seconds it took to build.
Prints PLANTS-style numbers as VILLAGE <json> and the pictures as VK_SHOT lines. PLANTS_QUICK=1: tiny pictures for a smoke run."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path

import plant_shots as PS  # (also makes Qt draw off the screen, so nothing appears on a PC that someone is using)

LP = PS.LP
MINUTES = 20


def view(e, eye, target, fov=55.0, light="partly_cloudy") -> None:
    e.set_render_settings(camera={"eye": [float(v) for v in eye], "target": [float(v) for v in target], "fov": fov})
    e.apply_light_preset(light)


def land(e) -> None:
    e.create_node("terrain_macro", "land", {"size": 128, "cell": 8.0, "steps": 20, "uplift": 0.12, "seed": 4})


def down_the_street(e, layout: str, far: float = 26.0):
    """Where someone stands at the edge of the open middle, and what they see down the first street."""
    o = e._cooked_value(layout, "village")
    p = o.ways[0].points
    r = [math.dist(q[:2], o.centre) for q in p]
    a = next(i for i, d in enumerate(r) if d > 0.6 * o.square)
    b = next((i for i, d in enumerate(r) if d > r[a] + far), len(p) - 1)
    return (p[a][0], p[a][1], p[a][2] + 1.7), (p[b][0], p[b][1], p[b][2] + 2.6)


def lit(e, name: str, out: Path, rep: dict, exposure: float) -> None:
    """A final at an exposure measured before: measuring it again takes three times as long as the picture."""
    meter = PS.meter
    PS.meter = lambda e, out: e.set_lighting(exposure=exposure) and exposure
    try:
        PS.final(e, name, out, rep)
    finally:
        PS.meter = meter


def finals(out: Path, rep: dict) -> dict:
    from orrunfx.core.commands import Engine

    def street(name):
        e = Engine()
        r = e.village_add(count=160, seed=2, settings={"wealth": 0.7}, style="half timber")
        view(e, *down_the_street(e, r["nodes"]["layout"]), 68.0)
        lit(e, name, out, rep, -1.1)

    def hills(name):
        e = Engine()
        land(e)
        r = e.village_add(count=100, seed=3, on="land", settings={"threat": 0.6})
        o = e._cooked_value(r["nodes"]["layout"], "village")
        x, y = o.centre
        z = float(o.height([x], [y])[0])
        view(e, (x + 0.9 * o.radius, y - 0.9 * o.radius, z + 0.5 * o.radius), (x, y, z), 50.0)
        PS.final(e, name, out, rep)

    def inside(name):
        e = Engine()
        LP.earth(e, 0.6)
        e.building_add("cottage", seed=3, detail="hero")
        view(e, (0.35, -1.5, 1.6), (-2.9, 1.3, 0.9), 80.0)
        lit(e, name, out, rep, 5.0)  # (measured, it comes out as bright as day: 7.6)

    def ruin(name):
        e = Engine()
        LP.earth(e, 0.9)
        e.building_add("house", style="stone and slate", seed=3, age=1.0)
        view(e, (-7.5, -9.0, 1.7), (0.0, 0.0, 1.6), 55.0, "golden_hour")
        PS.final(e, name, out, rep)

    def house(name):
        e = Engine()
        LP.earth(e, 0.8)
        e.building_add("house", seed=3)
        view(e, (-6.5, -9.0, 1.7), (0.0, 0.0, 2.4), 55.0)
        lit(e, name, out, rep, -0.28)

    def town(name):
        e = Engine()
        r = e.village_add(size="town", count=1000, seed=2, settings={"wealth": 0.6}, style="stone and slate")
        o = e._cooked_value(r["nodes"]["layout"], "village")
        view(e, (0.75 * o.radius, -0.75 * o.radius, 0.35 * o.radius), (0, 0, 0), 50.0, "golden_hour")
        PS.final(e, name, out, rep)

    return {"street": street, "house": house, "inside": inside, "ruin": ruin, "hills": hills, "town": town}


def window(out: Path, rep: dict):
    def run(name):
        import statistics

        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        from orrunfx.app.main_window import MainWindow

        def pump(sec):
            end = time.perf_counter() + sec
            while time.perf_counter() < end:
                app.processEvents()
                time.sleep(0.001)

        def quiet(most=600.0):
            end = time.perf_counter() + most
            pump(0.5)
            while w.busy or w.pending or w.geo_jobs._busy:
                pump(0.2)
                if time.perf_counter() > end:
                    raise RuntimeError(f"still busy after {most:.0f} s")
            pump(0.5)

        w = MainWindow(layout="stage")
        w.resize(1920, 1080)
        w.show()
        pump(2.0)
        try:
            w._graph_edit("create_node", type="terrain_macro", name="land", params={"size": 128, "cell": 8.0, "steps": 20, "uplift": 0.12, "seed": 4})
            quiet()
            t = time.perf_counter()
            w._graph_edit("village_add", count=100, seed=3, on="land")
            quiet()
            took = round(time.perf_counter() - t, 1)
            layout = LP.newest(w.engine, "village_layout")
            w._on_node_select(LP.newest(w.engine, "village_people"))
            quiet()
            eye, target = down_the_street(w.engine, layout)
            c = w.viewport.camera
            c.target, c.distance, c.pitch = PS.np.asarray(target, float), 60.0, 0.45
            for shading in ("solid", "rendered"):
                w.set_shading(shading)
                quiet()
                vp, ms = w.viewport, []
                vulkan = hasattr(vp, "gpu_ms")
                end = time.perf_counter() + 600.0
                while vulkan and shading == "rendered" and getattr(vp._rendered, "sv", None) is None and time.perf_counter() < end:
                    vp.request_frame()
                    pump(0.2)
                for i in range(240 if vulkan else 1):
                    if vulkan:
                        vp.timing = True
                        vp.request_frame()
                    app.processEvents()
                    g = vp.gpu_ms() if vulkan else None
                    if g is not None and i > 4:
                        ms.append(g[0])
                img = vp.render_to_image(chrome=True) if vulkan else w.grab().toImage()
                PS._log_shot(f"{name}_{shading}", img)
                rep[f"{name}_{shading}"] = {"gpu_ms": round(statistics.median(ms), 2) if ms else None, "build_s": took}
        finally:
            w.close()
            pump(0.5)

    return run


def main(argv: list[str]) -> int:
    out, want = Path(argv[0] if argv else "village_shots"), argv[1:]
    out.mkdir(parents=True, exist_ok=True)
    LP.skies()
    rep: dict = {}
    jobs = {"app_village": window(out, rep)} | finals(out, rep)
    bad = 0
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip()
    keep = Path.home() / ".cache" / "orrunfx-village-shots" / head  # what earlier runs on this commit have shown already
    keep.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for name in want or [n for n in jobs if not (keep / n).exists()]:
        if not want and time.perf_counter() - start > 60 * MINUTES:  # others use this graphics card too
            print(f"{name} and what follows are left for the next run", flush=True)
            break
        t = time.perf_counter()
        try:
            jobs[name](name)
            (keep / name).touch()
        except Exception:  # noqa: BLE001  (the other pictures still come)
            traceback.print_exc()
            bad += 1
        print(f"{name}: {time.perf_counter() - t:.0f} s", flush=True)
        print("VILLAGE " + json.dumps(rep, default=str), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
