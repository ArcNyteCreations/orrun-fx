# SPDX-License-Identifier: GPL-3.0-or-later
"""Pictures with and without the light and render upgrades (docs/plans/light-and-render.md), and what a scene that uses none of
them costs: the code of ``BASE`` and this branch's in turns on the same PC. Not a pytest file.

slang-render workflow: cmd=tests/app/light_render_shots.py, app=true, target=moonhome. By hand: ``light_render_shots.py --small [names]``
(tiny pictures, no timing). It puts BASE's code into this checkout for the timing and the branch's back afterwards, so nothing may be
uncommitted then."""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = "4cbc09d2530e90a464555e0a9dbe19d954fcba64"  # what this work started from
CODE = ("src", "experimental/orrun-render/src")
OUT = ROOT / "slang-out"


def engine():
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene()
    e.set_render_settings(floor=True)
    return e


def picture(e, name: str, eye, target, small: bool, *, fov=40.0, spp=256, blur=0.0, denoise=True, exposure=0.0) -> None:
    from orrunfx.render import orrun as O

    w, h = (160, 90) if small else (1280, 720)
    cam = O.ShotCamera(tuple(eye), tuple(target), fov=math.radians(fov))
    sc, notes = O.build_motion_scene(O.shot_from_engine(e, camera=cam), w, h, blur)
    if blur:
        sc.shutter = blur
    r = O.render_scene(sc, O.Settings(width=w, height=h, spp=16 if small else spp, denoise=denoise, max_bounces=8, motion_blur=blur > 0, shutter=blur or 0.5),
                       png=OUT / f"{name}.png", exposure=exposure)
    print(f"SHOT {name} {r['seconds']:.1f} s {notes} {r['notes']}", flush=True)


def light(e, world: dict | None = None, *kinds) -> None:
    """The scene's world and lamps, in place of the studio's."""
    from dataclasses import replace

    from orrunfx.core.lighting_commands import scene_look
    from orrunfx.look import World

    look = scene_look(e.scene)
    e._set_look(replace(look, world=World(**world) if world else look.world, lights=[]), "bare")
    for kind, name, settings in kinds:
        e.add_light(kind, name, **settings)


# -- the pictures -------------------------------------------------------------------------------------------------------


def splash(small: bool) -> None:
    e = engine()
    e.create_object("rigid_box", "crate", position=[0.0, 0.0, 0.2], half_extents=[0.2, 0.2, 0.2], density=5000.0)
    e.create_object("liquid_body", "water", lo=[-0.25, -0.25, 1.1], hi=[0.25, 0.25, 1.7], cell=0.05 if small else 0.0125)
    e.step(14)
    for name, blur in (("water_sharp", 0.0), ("water_blur", 0.5)):
        picture(e, name, (1.9, -2.4, 1.0), (0.0, 0.0, 0.35), small, blur=blur)


def fire(small: bool) -> None:
    e = engine()
    e.create_pyro(preset="explosion", name="blast", detail=0.6 if small else 1.5)
    e.step(4)  # early, while it goes fast
    light(e, {"kind": "const", "color": (0.03, 0.04, 0.06)}, ("area", "key", {"position": [-4.0, -3.0, 5.0], "target": [0, 0, 1.2], "power": 900.0, "size": 1.5}))
    for name, blur in (("smoke_sharp", 0.0), ("smoke_blur", 0.5)):
        picture(e, name, (3.5, -5.5, 1.8), (0.0, 0.0, 1.0), small, blur=blur)


def stage(e) -> None:
    e.create_object("rigid_box", "wall", position=[0.0, 1.6, 1.5], half_extents=[3.0, 0.1, 1.5])
    e.create_object("rigid_box", "plinth", position=[0.0, 0.0, 0.35], half_extents=[0.3, 0.3, 0.35])
    e.create_node("sphere_mesh", "ball", {"radius": 0.3, "center": [0.0, 0.0, 1.0], "rows": 48, "columns": 96})
    e.set_node_flag("ball", "display", True)


def lamp(small: bool) -> None:
    for name, extra in (("lamp_plain", {}), ("lamp_window", {"pattern": "window", "pattern_distance": 0.8, "gel": [1.0, 0.72, 0.42]}),
                        ("lamp_leaves", {"pattern": "leaves", "pattern_distance": 0.8, "flap_length": 0.3, "flap_top": 5.0, "flap_bottom": 12.0})):
        e = engine()
        stage(e)
        light(e, {"kind": "const", "color": (0.02, 0.025, 0.04)}, ("spot", "key", dict(position=[-2.4, -2.2, 2.6], target=[0.1, 0.6, 1.0], power=900.0, size=0.02, spot_angle=55.0, **extra)))
        picture(e, name, (0.6, -4.6, 1.5), (0.0, 0.4, 1.15), small)


def street(small: bool) -> None:
    """A house front with one flat pane behind its openings: a plain glow, and the Window Room node."""
    for name in ("windows_flat", "windows_rooms"):
        e = engine()
        e.create_node("box_mesh", "pane", {"size": [15.0, 0.02, 8.4], "center": [0.0, 0.2, 4.2]})
        e.create_node("look_surface", "glass", {"colour": [0.01, 0.01, 0.012], "roughness": 0.02, "glow": 1.0, "glow_colour": [0.12, 0.09, 0.05]})
        e.create_node("look_output", "look", {})
        if name == "windows_rooms":
            e.create_node("look_room", "room", {"width": 3.0, "height": 2.8, "lit": 0.55, "lamps": 1.5, "daylight": 0.1})
            e.connect("room", "light", "glass", "glow_colour")
        e.connect("pane", "geometry", "look", "geometry")
        e.connect("glass", "shader", "look", "shader")
        e.set_node_flag("look", "display", True)
        for k in range(6):  # piers between the windows
            e.create_object("rigid_box", f"pier{k}", position=[3.0 * k - 7.5, 0.0, 4.2], half_extents=[0.55, 0.2, 4.2])
        for k in range(4):  # what is under and over them
            e.create_object("rigid_box", f"band{k}", position=[0.0, 0.01, 2.8 * k + (0.35 if k == 0 else 0.0)], half_extents=[8.0, 0.19, 0.35 if k == 0 else 0.5])
        light(e, {"kind": "gradient", "zenith": (0.05, 0.08, 0.18), "horizon": (0.25, 0.2, 0.25), "ground": (0.02, 0.02, 0.02)})
        picture(e, name, (5.5, -9.5, 1.7), (-0.5, 0.0, 3.6), small, fov=50.0, exposure=1.0)


def interior(small: bool) -> None:
    """A room lit by the sky through one window, and a cottage with its shutters open: few samples, no denoiser."""
    sky = {"kind": "gradient", "zenith": (0.5, 0.7, 1.0), "horizon": (0.9, 0.95, 1.0), "ground": (0.15, 0.13, 0.1), "strength": 1.5}
    for name in ("room_plain", "room_portals"):
        e = engine()
        boxes = {"back": ((0, 2.1, 1.35), (2.6, 0.1, 1.45)), "front": ((0, -2.1, 1.35), (2.6, 0.1, 1.45)), "right": ((2.6, 0, 1.35), (0.1, 2.2, 1.45)),
                 "roof": ((0, 0, 2.8), (2.7, 2.2, 0.1)), "under": ((-2.6, 0, 0.45), (0.1, 2.2, 0.45)), "over": ((-2.6, 0, 2.45), (0.1, 2.2, 0.35)),
                 "side_a": ((-2.6, -1.4, 1.5), (0.1, 0.8, 0.6)), "side_b": ((-2.6, 1.4, 1.5), (0.1, 0.8, 0.6)),
                 "table": ((0.2, 0.6, 0.7), (0.8, 0.5, 0.04)), "leg_a": ((-0.45, 0.6, 0.33), (0.05, 0.4, 0.33)), "leg_b": ((0.85, 0.6, 0.33), (0.05, 0.4, 0.33)),
                 "shelf": ((1.6, 1.8, 0.9), (0.5, 0.2, 0.9))}  # fmt: skip
        for k, (at, half) in boxes.items():
            e.create_object("rigid_box", k, position=list(at), half_extents=list(half))
        e.create_node("sphere_mesh", "ball", {"radius": 0.2, "center": [0.2, 0.55, 0.94], "rows": 48, "columns": 96})
        e.set_node_flag("ball", "display", True)
        if name == "room_portals":
            light(e, sky, ("area", "window", {"position": [-2.6, 0.0, 1.5], "target": [0.0, 0.0, 1.5], "size": 1.2, "portal": True}))
        else:
            light(e, sky)
        picture(e, name, (1.9, -1.7, 1.5), (-0.6, 0.8, 1.05), small, fov=70.0, spp=64, denoise=False, exposure=1.5)
    e = engine()
    node = e.building_add("cottage", detail="village" if small else "hero")["nodes"]["building"]
    e.set_node_param(node, "open", 1.0)
    light(e, sky)
    e.add_portals(node)
    from orrunfx.core.lighting_commands import scene_look

    ps = [x for x in scene_look(e.scene).lights if x.portal]
    a = ps[0]
    eye = [p + 0.5 * d for p, d in zip(a.position, a.direction, strict=True)]
    to = [p + 3.0 * d for p, d in zip(a.position, a.direction, strict=True)]
    to[2] -= 0.4
    for name in ("cottage_portals", "cottage_plain"):
        if name == "cottage_plain":
            for x in ps:
                e.remove_light(x.name)
        picture(e, name, eye, to, small, fov=75.0, spp=64, denoise=False, exposure=2.0)


# -- the cost of a scene that uses none of it ---------------------------------------------------------------------------


def timing() -> None:
    """Three plain scenes: the simulation, the view's copy of a frame and the render, each warmed up first."""
    from orrunfx.render import orrun as O

    def solids(e):
        stage(e)
        for i, k in enumerate(("area", "spot", "point")):
            e.add_light(k, f"l{k}", position=[2.0 * i - 2.0, -2.0, 2.5], target=[0, 0, 0.6])

    def gas(e):
        e.create_pyro(preset="campfire", name="fire", detail=1.0)
        e.step(16)

    def water(e):
        e.create_object("liquid_body", "water", lo=[-0.25, -0.25, 0.0], hi=[0.25, 0.25, 0.6], cell=0.0125)
        e.step(6)

    from orrunfx.core.snapshot import snapshot

    for make in (solids, gas, water):
        ts, vs = [], []
        for _ in range(4):  # the first compiles and warms up
            e = engine()
            t = time.perf_counter()
            make(e)
            ts.append(time.perf_counter() - t)
            if e.sim is not None:
                for _ in range(3 if make is water else 15):  # what the view gets of every frame while it plays
                    e.step()
                    t = time.perf_counter()
                    snapshot(e)
                    vs.append(time.perf_counter() - t)
        t, view = sorted(ts[1:])[1], sorted(vs[len(vs) // 4:])[len(vs) * 3 // 8] if vs else 0.0
        b = time.perf_counter()
        sc, _ = O.build_scene(O.shot_from_engine(e, camera=O.ShotCamera((1.5, -4.0, 1.6), (0, 0, 0.7))), 1280, 720)
        b = time.perf_counter() - b
        from orrunrender.slang import FilmRenderer

        with FilmRenderer(sc, "vulkan") as r:
            r.render(16, seed=0)
            s = []
            for k in range(3):
                q = time.perf_counter()
                r.render(256, seed=k + 1)
                s.append(time.perf_counter() - q)
        print(f"TIME {make.__name__} simulate {t:.3f} view {1000 * view:.1f} ms build {b:.2f} render {min(s):.3f} s", flush=True)


def git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def main(argv: list[str]) -> int:
    OUT.mkdir(exist_ok=True)
    shots = {f.__name__: f for f in (splash, fire, lamp, street, interior)}
    if argv[:1] == ["--time"]:
        timing()
        return 0
    small = argv[:1] == ["--small"]
    bad = 0
    for name in (argv[1:] if small else argv) or shots:
        try:
            shots[name](small)
        except Exception as err:  # noqa: BLE001 - the other pictures still come
            import traceback

            traceback.print_exc()
            print(f"FAILED {name}: {err}", flush=True)
            bad += 1
    if small or argv:
        return bad
    return bad or compare()


def compare() -> int:
    """The timing with BASE's code and with this branch's, in turns."""
    bad = 0
    if git("status", "--porcelain", "--untracked-files=no"):
        print("this checkout has uncommitted changes: no timing")
        return 2
    mine = git("rev-parse", "HEAD")
    git("fetch", "-q", "--depth", "1", "origin", BASE)
    try:
        for name, sha in 2 * (("base", BASE), ("branch", mine), ("branch", mine), ("base", BASE)):  # both orders, so a drift counts for neither
            git("restore", f"--source={sha}", "--staged", "--worktree", "--", *CODE)
            print(f"CODE {name}", flush=True)
            bad += subprocess.run([sys.executable, __file__, "--time"], cwd=ROOT).returncode != 0
    finally:
        git("restore", f"--source={mine}", "--staged", "--worktree", "--", *CODE)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
