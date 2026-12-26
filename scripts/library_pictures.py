# SPDX-License-Identifier: GPL-3.0-or-later
"""Make the pictures of the built-in presets the Library shows (``src/orrunfx/library/pictures/<prefix>/<key>.jpg``).

    python scripts/library_pictures.py [light:portrait effect: ...]

Every picture is a small final render (``render_final``) of the preset put in a scene by the command a person's click
sends. It wants a GPU. Without arguments, every preset that has no picture yet; ``effect:`` makes a whole kind again. Run
it after adding a preset; tests/library checks that none is missing. ORRUNFX_PICTURE_SPP=4 makes quick rough ones.
"""

from __future__ import annotations

import base64
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
TMP = Path(tempfile.mkdtemp(prefix="orrun-pictures-"))
os.environ["ORRUNFX_LIBRARY_DIR"] = str(TMP / "library")  # never the person's own

import numpy as np  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402

from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.library import sources as SRC  # noqa: E402

W, H = 480, 320
MINUTES = 25  # a run on a PC runner starts no picture after this; the next run on the same commit goes on from there
SPP = int(os.environ.get("ORRUNFX_PICTURE_SPP", "128"))
SMOKE = ("smoke_column", "smoke_trail", "dust_puff", "steam_vent")  # seen by daylight; fire and spells by night
FRAMES = {"explosion": 8, "spell_burst": 4, "dust_puff": 10, "candle": 24, "torch": 30, "thruster": 24}  # else 48
FINE = ("candle", "torch", "spell_burst", "spell_wisp", "explosion")  # small or quick flames, lost at half the detail
STARTS = {  # the frame a start scene is seen at, and where the camera looks from how far
    "fluid_tank_gate": (14, [0.6, 0.3, 0.35], 2.4), "dam_break": (12, [0.8, 0.25, 0.3], 2.7),
    "heavy_splash": (10, [0.6, 0.3, 0.35], 2.4), "destruction_gate": (4, [0.8, 0.1, 0.5], 4.2)}


def shape(e: Engine, kind: str, name: str, **params) -> str:
    e.create_node(kind, name, params=params)
    return name


def join(e: Engine, name: str, a: str, bs: list[str], **params) -> str:
    def change(g):  # a boolean refuses to stand without its shapes: wired in the same step
        g.add_node("field_boolean", name, params)
        g.connect(a, "field", name, "a")
        for b in bs:
            g.connect(b, "field", name, "b")

    e._edit(f"join {name}", change)
    return name


def look(e: Engine, target, distance: float, yaw: float, pitch: float, fov: float = 30.0) -> list[float]:
    """Put the shot camera ``distance`` from ``target``, seen from ``yaw`` (0 = the front, -Y) and ``pitch`` degrees up."""
    y, p = math.radians(yaw), math.radians(pitch)
    eye = [target[0] + distance * math.cos(p) * math.sin(y), target[1] - distance * math.cos(p) * math.cos(y),
           target[2] + distance * math.sin(p)]
    e.set_render_settings(camera={"eye": eye, "target": list(target), "fov": fov})
    return eye


def forms(e: Engine) -> None:
    """The plaster forms of a drawing class, a ball, a cone and a block: they show key, fill, rim and shadow."""
    ball = shape(e, "field_sphere", "ball", radius=0.3, center=[-0.12, -0.28, 0.3])
    cone = shape(e, "field_cone", "cone", bottom_radius=0.27, top_radius=0.0, height=1.0, center=[0.42, 0.18, 0.5])
    block = shape(e, "field_box", "block", size=[0.5, 0.5, 0.72], center=[-0.42, 0.3, 0.36], corner_radius=0.015,
                  rotation=[0, 0, 24])
    e.set_node_flag(join(e, "forms", ball, [cone, block], mode="union"), "display")
    look(e, [0.0, 0.0, 0.44], 3.1, 8.0, 10.0)


def light(e: Engine, key: str) -> None:
    if key == "enchanted_glow":  # aimed up at a face: the low forms sit under its light, a ball on a plinth is in it
        plinth = shape(e, "field_box", "plinth", size=[0.3, 0.3, 0.6], center=[0, 0, 0.3], corner_radius=0.015,
                       rotation=[0, 0, 24])
        ball = shape(e, "field_sphere", "ball", radius=0.21, center=[0, 0, 0.8])
        e.set_node_flag(join(e, "forms", plinth, [ball], mode="union"), "display")
        look(e, [0.0, 0.0, 0.62], 2.4, 8.0, 6.0)
    else:
        forms(e)
    e.library_place(f"light:{key}")
    night = e.scene.lighting.get("night")
    if night:  # from near the ground, so that the sky and its first moon stand behind the forms
        yaw = -night["moons"][0]["azimuth"] if night["moons"] else 0.0
        look(e, [0.15, 0.0, 0.85], 3.4, yaw, -8.0 if key != "moonlit" else -12.0, 40.0)


def hdri(e: Engine, key: str) -> None:
    from orrunfx.look.lighting import hdri_mean

    forms(e)
    e.apply_light_preset("overcast")
    level = e.scene.lighting["exposure"] + math.log2(hdri_mean("overcast") / hdri_mean(key))  # every sky as bright
    e.library_place(f"hdri:{key}")
    e.set_lighting(exposure=level)


def smart(e: Engine, key: str) -> None:
    """A machined block with a bore and bolts: edges for wear, corners for dirt."""
    base = shape(e, "field_box", "base", size=[0.34, 0.24, 0.03], center=[0, 0, 0.015], corner_radius=0.005)
    body = shape(e, "field_box", "body", size=[0.22, 0.16, 0.13], center=[0, 0, 0.085], corner_radius=0.014)
    boss = shape(e, "field_cylinder", "boss", radius=0.06, height=0.05, edge_radius=0.004, center=[0, 0, 0.17])
    bolts = [shape(e, "field_cylinder", f"bolt{i}", radius=0.013, height=0.016, edge_radius=0.002, center=[x, y, 0.036])
             for i, (x, y) in enumerate([(-0.142, -0.092), (0.142, -0.092), (-0.142, 0.092), (0.142, 0.092)])]
    join(e, "casting", base, [body, boss, *bolts], mode="union", seam="round", radius=0.006)
    bore = shape(e, "field_cylinder", "bore", radius=0.036, height=0.09, center=[0, 0, 0.19])
    e.set_node_flag(join(e, "housing", "casting", [bore], mode="subtract"), "display")
    e.library_place(f"smart:{key}", target="housing")
    look(e, [0.0, 0.0, 0.085], 0.72, 28.0, 26.0)
    e.apply_light_preset("product")


def gas_box(e: Engine):
    """The box round the smoke and flame there is now; None before there is any."""
    import numpy as np

    v = e.sim.solvers["gas"].volume()
    if v is None:
        return None
    seen = v["density"] > 0.05
    if v.get("flame") is not None:
        seen |= v["flame"] > 0.1
    t, *cell = np.nonzero(seen)
    if not len(t):
        return None
    p = (v["tiles"][t] * 8 + np.stack(cell, 1)) * v["voxel_size"] + np.array(v["translation"])
    return np.percentile(p, 1, axis=0), np.percentile(p, 99, axis=0)


def effect(e: Engine, key: str) -> None:
    import numpy as np

    e.create_pyro(key, key, detail=1.0 if key in FINE else 0.5)  # half the detail is more than a small picture shows
    e.step(FRAMES.get(key, 48))
    box = gas_box(e)
    if box is None:
        raise RuntimeError(f"{key} has no smoke or flame at frame {FRAMES.get(key, 48)}")
    lo, hi = box
    wide, tall = float(max(hi[:2] - lo[:2])), float(hi[2] - lo[2])
    look(e, (0.5 * (lo + hi)).tolist(), 2.4 * max(tall, wide / 1.4), 20.0, 6.0)
    ground = np.array([lo[0], lo[1], 0.0])
    e.apply_light_preset("overcast" if key in SMOKE else "moonlit", lo=ground.tolist(), hi=hi.tolist())


YARD = {  # what a weather preset shows from a yard: (its changes, light, eye, target, field of view, frame)
    "rain": ({"fall_rate": 25.0, "start_wet": 10.0}, "overcast", (5.6, -6.4, 1.6), (0.3, 0.6, 1.1), 38.0, 6),
    "snowfall": ({"start_snow": 0.12}, "overcast", (5.6, -6.4, 1.6), (0.3, 0.6, 1.1), 38.0, 6),
    "after_rain": ({"start_wet": 14.0}, "golden_hour", (5.6, -6.4, 1.3), (0.3, 0.6, 0.9), 38.0, 1),
    "downpour": ({"start_wet": 14.0}, "overcast", (5.6, -6.4, 1.6), (0.3, 0.6, 1.1), 38.0, 6),
    "blizzard": ({"start_snow": 0.15}, "overcast", (5.6, -6.4, 1.6), (0.3, 0.6, 1.1), 38.0, 6),
    "storm": ({"lightning": 20.0, "seed": 455, "lo": [-43_500.0, -22_400.0, 0.0], "hi": [20_500.0, 41_600.0, 16_000.0]},
              "under_storm", (5.0, -9.5, 1.5), (-1.96, -1.2, 3.6), 55.0, 9),
    "storm_sky": ({"lightning": 30.0, "seed": 312}, "under_storm", (5.6, -6.4, 1.6), (0.3, 0.6, 2.4), 50.0, 3)}


def view(e: Engine, eye, target, fov: float) -> None:
    e.set_render_settings(camera={"eye": list(eye), "target": list(target), "fov": fov})


def weather(e: Engine, key: str) -> None:
    from orrunfx.app.weather_shot_gpu import yard

    e.apply_light_preset("clear_noon")
    if key not in YARD:  # clouds alone, looked up at
        e.create_weather(key)
        view(e, (0.0, 0.0, 2.0), (0.0, 100.0, 45.0), 55.0)
        e.step(1)
        return
    change, light, eye, target, fov, frame = YARD[key]
    e.create_weather(key, surface=yard(lambda command, **kw: getattr(e, command)(**kw)), center=[0.4, 0.0, 0.0], size=9.0)
    for k, v in change.items():
        e.set_param("weather", k, v)
    e.apply_light_preset(light)
    view(e, eye, target, fov)
    e.step(frame)


def cover(e: Engine, key: str) -> None:
    e.library_place(f"cover:{key}")
    e.apply_light_preset("under_storm" if key in ("storm", "pouches", "grey") else "clear_noon")
    view(e, (0.0, 0.0, 2.0), (0.0, 100.0, 45.0), 55.0)
    e.step(1)


def crates(e: Engine, key: str) -> None:
    """Small crates that show what a push, drag, spring or bend does to them."""
    def crate(i: int, x: float, y: float, z: float, v: tuple = (0.0, 0.0, 0.0)) -> None:
        e.create_object("breakable", f"crate{i}", position=[x, y, z], half_extents=[0.04] * 3, material="oak", pieces=2,
                        strength=1000.0, anchored="off", velocity=list(v))

    if key == "push":  # a floor of them, thrown out from the middle
        for i in range(25):
            crate(i, 0.13 * (i % 5 - 2), 0.13 * (i // 5 - 2), 0.041)
        e.create_force("push", "force", position=[0.0, 0.0, -0.05])
        e.set_param("force", "push", 35.0)
        e.step(6)
    elif key == "drag":  # a falling layer: the middle hangs back
        for i in range(25):
            crate(i, 0.2 * (i % 5 - 2), 0.2 * (i // 5 - 2), 0.95)
        e.create_force("drag", "force", position=[0.0, 0.0, 0.75])
        for k, v in {"damping": 25.0, "far": 0.42}.items():
            e.set_param("force", k, v)
        e.step(9)
    elif key == "spring":  # gathered to a ball in the air
        for i in range(25):
            crate(i, 0.2 * (i % 5 - 2), 0.2 * (i // 5 - 2), 0.041)
        e.create_force("spring", "force", position=[0.0, 0.0, 0.55])
        for k, v in {"stiffness": 150.0, "damping": 8.0, "rest": 0.28}.items():
            e.set_param("force", k, v)
        e.step(40)
    else:  # flying straight on, each would leave the wheel it runs round
        for i in range(12):
            a = math.pi * i / 6.0
            x, z = 0.42 * math.cos(a), 0.42 * math.sin(a)
            crate(i, x, 0.0, 0.62 + z, (-4.0 * z, 0.0, 4.0 * x))
        e.create_force("bend", "force", position=[0.0, 0.0, 0.62], rotation=[90.0, 0.0, 0.0])
        for k, v in {"bend": 4.0, "far": 0.0}.items():
            e.set_param("force", k, v)
        e.create_force("push", "float", rotation=[0.0, 0.0, 0.0])
        for k, v in {"push": 9.81, "acts_from": "direction", "falloff": 0.0, "far": 0.0}.items():
            e.set_param("float", k, v)
        e.step(12)


def force(e: Engine, key: str) -> None:
    """Each force on what shows it best: a flag, a jet of smoke, a twister of smoke and crates, a tank, iron and wood."""
    if key == "wind":
        panel = {"name": "p", "outline": [[0, 0], [0.9, 0], [0.9, 0.6], [0, 0.6]], "position": [0, 0, 1.0], "rotation": [90, 0, 0],
                 "material": "silk"}
        e.create_object("garment", "flag", panels=[panel], resolution=0.025)
        e.attach("flag", "p:3")
        e.create_object("rigid_box", "pole", position=[-0.03, 0, 0.8], half_extents=[0.02, 0.02, 0.8], density=2700.0)
        e.create_force("wind", "force")
        for k, v in {"speed": 4.5, "gusts": 0.6, "gust_size": 0.5, "solids": False}.items():  # the pole stays up
            e.set_param("force", k, v)
        e.step(40)
        look(e, [0.4, 0.0, 1.15], 3.2, 35.0, 4.0)
        e.apply_light_preset("golden_hour")
    elif key in ("fan", "whirlwind"):
        fan = key == "fan"
        e.create_object("gas_domain", "air", lo=[-1.0, -1.0, 0.0], hi=[1.0, 1.0, 2.0], voxel_size=0.025, vorticity=0.4)
        e.create_object("gas_source", "smoke", center=[-0.8, 0.0, 0.6] if fan else [0.0, 0.0, 0.12], temperature=0.0,
                        size=[0.1, 0.1, 0.1] if fan else [0.5, 0.5, 0.06], density=5.0 if fan else 2.5, noise=0.5, shape="sphere" if fan else "box")
        e.create_force(key, "force", position=[-1.1, 0.0, 0.6] if fan else [0.0, 0.0, 0.0])
        if not fan:
            e.set_param("force", "height", 2.2)
            e.set_param("force", "radius", 0.22)
            e.set_param("force", "speed", 6.0)
            e.set_param("force", "inflow", 2.5)
            e.set_param("force", "lift", 3.0)
            for i in range(7):  # light crates in it
                a = 2.4 * i
                e.create_object("rigid_box", f"crate{i}", position=[0.4 * math.cos(a), 0.4 * math.sin(a), 0.05 + 0.02 * i],
                                half_extents=[0.04] * 3, density=6.0)
        e.step(36)
        look(e, [0.2, 0.0, 0.65] if fan else [0.0, 0.0, 0.9], 4.2, 20.0, 6.0)
        e.apply_light_preset("overcast")
    elif key == "whirlpool":
        e.set_tank([0.0, 0.0, 0.0], [0.8, 0.8, 0.6])
        e.create_object("liquid_body", "water", lo=[0.0, 0.0, 0.0], hi=[0.8, 0.8, 0.35], cell=0.0125)
        e.create_force("whirlpool", "force", position=[0.4, 0.4, 0.0])
        e.set_param("force", "speed", 2.2)
        e.step(48)
        look(e, [0.4, 0.4, 0.25], 2.0, 28.0, 38.0)
        e.apply_light_preset("product")
    elif key == "turbulence":
        e.create_object("gas_domain", "air", lo=[-0.8, -0.8, 0.0], hi=[0.8, 0.8, 1.8], voxel_size=0.025, vorticity=0.2)
        e.create_object("gas_source", "smoke", center=[0.0, 0.0, 0.12], size=[0.12] * 3, density=5.0, temperature=300.0, noise=0.3)
        e.create_force("turbulence", "force", position=[0.0, 0.0, 0.9])
        for k, v in {"speed": 1.5, "gust_size": 0.45, "far": 1.2}.items():
            e.set_param("force", k, v)
        e.step(40)
        look(e, [0.0, 0.0, 0.85], 3.8, 20.0, 6.0)
        e.apply_light_preset("overcast")
    elif key in ("push", "drag", "spring", "bend"):
        crates(e, key)
        look(e, [0.0, 0.0, 0.55 if key == "bend" else 0.3], 3.9 if key == "push" else 2.6, 22.0 if key == "bend" else 28.0, 35.0 if key == "push" else 12.0)
        e.apply_light_preset("clear_noon" if key == "push" else "product")
    else:
        for i, (x, y) in enumerate([(0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1), (2, 0), (-2, 0)]):
            e.create_object("breakable", f"steel{i}", position=[0.12 * x, 0.12 * y, 0.036], half_extents=[0.035] * 3, material="steel",
                            pieces=2, strength=1000.0, anchored="off")
        for i, (x, y) in enumerate([(-0.42, -0.2), (0.4, -0.26), (-0.14, -0.42), (0.36, 0.3), (-0.34, 0.32)]):
            e.create_object("breakable", f"wood{i}", position=[x, y, 0.046], half_extents=[0.045] * 3, material="oak", pieces=2,
                            strength=1000.0, anchored="off")
        e.create_force("magnet", "force", position=[0.0, 0.0, 0.32])
        e.set_param("force", "boost", 10.0)
        e.step(30)
        look(e, [0.0, 0.0, 0.2], 1.7, 25.0, 12.0)
        e.apply_light_preset("product")


def terrain(e: Engine, key: str) -> None:
    """The middle of the land as it is laid, from the air, its water with it."""
    e.library_place(f"terrain:{key}")
    x0, y0, x1, y1 = e._terrain(None)[1].extent()
    n = 65
    X, Y = np.meshgrid(np.linspace(0.3 * x0, 0.3 * x1, n), np.linspace(0.3 * y0, 0.3 * y1, n))
    h = e._terrain(None)[1].sample(X, Y)["height"]
    wide = 0.62 * (x1 - x0)
    look(e, [0.0, 0.0, float(np.median(h))], wide + float(np.ptp(h)), 32.0, 24.0, 40.0)
    e.apply_light_preset("partly_cloudy")  # a real sky, and enough light to see the ground's own colours


def rock(e: Engine, key: str) -> None:
    import numpy as np

    e.library_place(f"rock:{key}")
    lo, hi = (np.asarray(v, float) for v in e.field(e.scene.graph["display"]).bounds())
    look(e, (0.5 * (lo + hi)).tolist(), 2.0 * float(np.linalg.norm(hi - lo)), 32.0, 14.0)
    e.apply_light_preset("golden_hour")


def start(e: Engine, key: str) -> None:
    from orrunfx.core.places import PLACES

    e.library_place(f"start:{key}")
    if key in PLACES:  # a finished scene, seen by its own camera
        return
    frame, target, distance = STARTS.get(key, (30, None, 0.0))
    e.step(frame)
    if target is not None:
        look(e, target, distance, 28.0, 16.0)


def seen(e: Engine, node: str, yaw: float, pitch: float, room: float, most: float = 0.0, light: str = "partly_cloudy") -> None:
    """Look at what ``node`` made, copies included; ``most`` keeps the camera within that many metres of its middle."""
    from orrunfx.core import instances

    lo, hi = instances.bounds(e.geometry(node))
    if not len(lo):
        raise RuntimeError(f"{node} grew nothing")
    lo, hi = lo.min(0), hi.max(0)
    far = room * math.dist(lo, hi)
    look(e, (0.5 * (lo + hi)).tolist(), min(far, most) if most else far, yaw, pitch)
    e.apply_light_preset(light)


def whole(e: Engine, node: str, yaw: float, pitch: float) -> None:
    """All of what ``node`` made, however tall, as large as the picture lets it be."""
    import numpy as np

    from orrunfx.core import instances

    lo, hi = instances.bounds(e.geometry(node))
    lo, hi = lo.min(0), hi.max(0)
    y, p, t = math.radians(yaw), math.radians(pitch), math.tan(math.radians(15.0))
    back = np.array([math.cos(p) * math.sin(y), -math.cos(p) * math.cos(y), math.sin(p)])
    right = np.array([math.cos(y), math.sin(y), 0.0])
    q = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
    mid = 0.5 * (lo + hi)
    for _ in range(8):  # the nearest camera that sees every corner, looking at the middle of what it sees
        r = q - mid
        x, u, z = r @ right, r @ np.cross(back, right), r @ back
        far = 1.08 * max(float((np.abs(x) * H / W / t + z).max()), float((np.abs(u) / t + z).max()))
        v = u / (far - z)
        mid = mid + np.cross(back, right) * 0.5 * (v.max() + v.min()) * far
    look(e, mid.tolist(), far, yaw, pitch)
    e.apply_light_preset("partly_cloudy")


def crowd(e: Engine, node: str, yaw: float, pitch: float, most: float) -> None:
    """Look at a few things that stand close together near the middle of what ``node`` scattered."""
    import numpy as np
    from scipy.spatial import cKDTree

    from orrunfx.core import instances

    lo, hi = instances.bounds(e.geometry(node))
    if not len(lo):
        raise RuntimeError(f"{node} placed nothing")
    mid, large = 0.5 * (lo + hi), float(np.median(np.linalg.norm(hi - lo, axis=1)))
    gap = cKDTree(mid).query(mid, k=min(4, len(mid)))[0].reshape(len(mid), -1)[:, -1]
    at = int(np.argmin(gap + 0.4 * np.linalg.norm((mid - np.median(mid, 0))[:, :2], axis=1)))
    across = hi[at] - lo[at]
    if across[1] > 1.5 * across[0]:  # a long thing is seen from its side
        yaw += 90.0
    look(e, mid[at].tolist(), float(np.clip(2.2 * large + min(1.2 * gap[at], 2.5 * large), 0.8, most)), yaw, pitch)
    e.apply_light_preset("partly_cloudy")


def earth(e: Engine, grass: float = 1.0, rise: float = 0.7) -> None:
    """Gently rolling ground, 128 m wide, for what grows and lies on it."""
    e.create_node("terrain_macro", "land", {"size": 64, "cell": 2.0, "steps": 10, "uplift": 0.0, "base_relief": 1.5})
    e.create_node("terrain_noise", "bumps", {"amplitude": rise, "scale": 28.0, "octaves": 5})
    e.create_node("terrain_material", "soil", {"grass": grass, "sand": 0.0})
    e.create_node("terrain_to_field", "ground", {"size": 96.0, "cell": 0.28})
    e.connect("land", "terrain", "bumps", "terrain")
    e.connect("bumps", "terrain", "soil", "terrain")
    e.connect("soil", "terrain", "ground", "terrain")
    earthy(e, "ground", grass)


def earthy(e: Engine, node: str, grass: float) -> None:
    """Soil with patches of short green on the field model ``node`` makes."""
    soil, green = (0.115, 0.082, 0.052), (0.062, 0.070, 0.026)
    e.create_node("paint_fill", "earth", {"albedo": list(soil), "set_roughness": True, "roughness": 0.95})
    e.create_node("mask_noise", "patches", {"scale": 2.5, "octaves": 6, "roughness": 0.65, "lo": max(0.0, 0.6 - 0.6 * grass), "hi": 1.0 - 0.4 * grass})
    e.create_node("paint_fill", "uneven", {"albedo": list(green if grass > 0.2 else (0.21, 0.165, 0.11))})
    e.connect("patches", "mask", "uneven", "mask")
    e.create_node("field_paint", "painted_ground", {"resolution": 512})
    e.connect("earth", "layers", "uneven", "layers")
    e.connect("uneven", "layers", "painted_ground", "layers")
    e.connect(node, "field", "painted_ground", "field")
    e.set_node_flag("painted_ground", "display")


def newest(e: Engine, *types: str) -> str:
    return [k for k, n in e.scene.graph["nodes"].items() if n["type"] in types][-1]


def climb(e: Engine, tall: float) -> None:
    """Give the vine a post to go up."""
    vine, grown = newest(e, "plant"), newest(e, "grow_plant")
    e.create_node("box_mesh", "post", {"size": (0.14, 0.14, 1.05 * tall), "center": (0.0, 0.0, 0.525 * tall)})
    e.create_node("effect_output", "post_shown", {})
    e.connect("post", "geometry", "post_shown", "geometry")
    e.create_node("curve_shape", "way", {"shape": "helix", "position": (0.0, 0.0, 0.0), "radius": 0.13, "inner": 0.13, "height": 0.9 * tall, "turns": 0.8 * tall})
    e.create_node("plant_vine", "climbing", {})
    e.connect(vine, "plant", "climbing", "plant")
    e.connect("way", "geometry", "climbing", "path")
    e.connect("climbing", "plant", grown, "plant")


def plant(e: Engine, key: str) -> None:
    from orrunfx.plants.presets import preset

    e.library_place(f"plant:{key}")
    s = preset(key.replace("_", " "))
    if s.form == "vine":
        climb(e, s.herb.height)
    seen(e, newest(e, "grow_plant"), 24.0, 6.0 if s.form in ("tree", "palm") else 16.0, 1.9, light="blue_hour" if "magical" in s.tags else "partly_cloudy")


BARE = {"desert": 0.0, "savanna": 0.5}  # how grassy the ground is under a landscape; the rest: a little, under leaves


def growth(e: Engine, key: str) -> None:
    earth(e, 1.0 if key in ("meadow", "riverside", "reeds") else BARE.get(key, 0.3))
    e.library_place(f"growth:{key}")
    node = newest(e, "plant_community")
    e.set_node_param(node, "size", 60.0)
    seen(e, node, 24.0, 14.0, 0.8, 48.0)


LARGE = {"fresh_windfall": 20.0, "old_logs": 11.0, "felled_trees": 13.0, "standing_dead_trees": 26.0, "burnt_patch": 24.0, "old_stumps": 4.5, "broken_branches": 4.0}  # m the camera stands away at most


def life(e: Engine, key: str) -> None:
    earth(e, 0.6, 5.0 if key == "burrows" else 0.7)  # (dug into banks)
    if key == "browsed_bushes" or LARGE.get(key, 0.0) > 5.0:
        e.library_place("growth:meadow")
        for k, v in {"size": 60.0, "layers": "grass", "density": 0.05}.items():
            e.set_node_param(newest(e, "plant_community"), k, v)
    e.library_place(f"life:{key}")
    node = newest(e, "scatter_things", "footprints")
    if key != "animal_trail":
        e.set_node_param(node, "size", 40.0)
    if key == "animal_trail":
        seen(e, node, 24.0, 28.0, 0.6, 9.0)
    elif key in LARGE:
        crowd(e, node, 24.0, 16.0, LARGE[key])
    else:
        crowd(e, node, 24.0, 26.0, 9.0)


def plot(e: Engine) -> None:
    """The ground of a village with its street, for one building beside it. (On a terrain it would need a program of its own, and that
    takes the renderer longer to compile than all the pictures.)"""
    from orrunfx.village.design import KINDS

    e.create_node("village_people", "folk", {"count": 1})
    e.create_node("village_buildings", "list", {"without": ",".join(k for k in KINDS if k != "well"), "changes": '{"well 1": {"pinned": [0, -140, 0]}}'})
    e.create_node("village_layout", "plot", {})
    e.create_node("village_build", "yard", {"ground": "whole", "detail": "far", "from_camera": False, "props": False})
    for a, out, b in (("folk", "people", "list"), ("list", "buildings", "plot"), ("plot", "village", "yard")):
        e.connect(a, out, b, out)
    e.set_node_flag("yard", "display")


def single(e: Engine, ref: str, yaw: float, pitch: float) -> None:
    from orrunfx.core import instances

    plot(e)
    e.library_place(ref)
    node = newest(e, "building")
    front = float(instances.bounds(e.geometry(node))[0].min(0)[1])
    e.set_node_param(node, "at", [0.0, 5.5 - front, 0.0])  # its front on the street
    whole(e, node, yaw, pitch)


def house(e: Engine, key: str) -> None:
    single(e, f"house:{key}", -32.0, 11.0)


def ruin(e: Engine, key: str) -> None:
    single(e, f"ruin:{key}", -32.0, 14.0)


# Where some places show best what they are: (what the camera looks at, how far off, yaw, degrees down)
SHOWN = {"mining_camp": ((-14.0, 2.0, 1.0), 72.0, -30.0, 20.0), "orc_camp": ((19.0, 0.0, 1.5), 40.0, -14.0, 14.0), "dwarven_village": ((18.0, -42.0, 1.0), 60.0, -112.0, 15.0),
         "elven_village": ((104.0, 27.0, 9.0), 58.0, 158.0, -6.5)}  # (from the ground, up at the tree houses)


def place(e: Engine, key: str) -> None:
    """Over the roofs, from outside the last houses."""
    from orrunfx.village.sets import PLACES

    e.library_place(f"place:{key}")
    node = newest(e, "village_build")
    r = e.village_read(node)["radius"]
    e.set_node_param(node, "near", 160.0 if PLACES[key].count < 400 else 110.0)
    if key in SHOWN:
        look(e, *SHOWN[key], 40.0)
    else:
        look(e, (0.0, 0.0, 2.0), 1.05 * r + 18.0, -38.0, 21.0)
    e.apply_light_preset("partly_cloudy")


def prop(e: Engine, key: str) -> None:
    """A ready-made model on plain ground, by daylight, seen a little from above."""
    from orrunfx.library import props as P

    w, d, h = P.prop(key)["size"]
    beast = bool(P.prop(key).get("clips"))
    made = e.library_place(f"prop:{key}", resolution="1k")["nodes"][0]
    if beast:  # seen in a stride, from its side
        e.set_node_param(made, "motion", "walk")
        e.set_node_param(made, "rotation", [0.0, 0.0, 20.0])
    flat = h < 0.35 * max(w, d)
    yaw, pitch = math.radians(28.0), math.radians(48.0 if flat else 16.0)
    wide = w * math.cos(yaw) + d * math.sin(yaw)
    high = h * math.cos(pitch) + (w * math.sin(yaw) + d * math.cos(yaw)) * math.sin(pitch)
    fov = 24.0
    far = 1.02 * max(high, wide * H / W) / (2 * math.tan(math.radians(fov / 2))) + 0.5 * max(w, d)
    look(e, [0.0, 0.0, 0.47 * h], far, 28.0, 48.0 if flat else 16.0, fov)
    e.apply_light_preset("partly_cloudy")


MAKE = {"light": light, "smart": smart, "terrain": terrain, "rock": rock, "start": start, "effect": effect,
        "hdri": hdri, "cover": cover, "weather": weather, "force": force,
        "plant": plant, "growth": growth, "life": life, "prop": prop, "house": house, "ruin": ruin, "place": place}  # the quick ones first


def picture(ref: str, out: Path) -> None:
    prefix, _, key = ref.partition(":")
    e = Engine()
    MAKE[prefix](e, key)
    png = e.render_final(output=str(TMP / f"{prefix}-{key}.png"), spp=SPP, width=2 * W, height=2 * H)["image"]
    img = QImage(str(png)).convertToFormat(QImage.Format.Format_RGB888).scaled(
        W, H, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    out.parent.mkdir(parents=True, exist_ok=True)
    if img.isNull() or not img.save(str(out), "JPG", 88):
        raise RuntimeError(f"no picture at {png}")


def skies() -> None:
    """The photographed skies some lights use, put where the app keeps them; without them a sky is plain grey."""
    from orrunfx.components import manifest, store
    from orrunfx.look.lighting import HDRIS, hdri_path

    store.activate()
    if any(hdri_path(k) is None for k in HDRIS):
        for name, why in store.install_many([manifest.load().get(i) for i in ("hdri-overcast", "hdri-set")]).items():
            if why:
                raise SystemExit(f"{name} did not download: {why}")
        store.activate()


def surfaces() -> None:
    """The scanned rock and ground surfaces; without them rocks and terrains are plain colours."""
    from orrunfx.components import manifest, store
    from orrunfx.fields.ground import scanned

    store.activate()
    if not scanned():
        for name, why in store.install_many([manifest.load().get("ground-textures")]).items():
            if why:
                raise SystemExit(f"{name} did not download: {why}")
        store.activate()


def kept() -> Path | None:
    """On a PC runner: where this commit's finished pictures wait for the next run, which makes the ones still missing."""
    if not os.environ.get("GITHUB_ACTIONS"):
        return None
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip()
    return Path.home() / ".cache" / "orrunfx-library-pictures" / head


def main(want: list[str]) -> int:
    from orrunfx.village.folk import FREE

    skies()
    surfaces()
    rows = [r["ref"] for p in MAKE for r in SRC.find() if r["ref"].startswith(f"{p}:")]
    if want:
        rows = [r for r in rows if any(r == x or (x.endswith(":") and r.startswith(x)) for x in want)]
    else:
        rows = [r for r in rows if not SRC.lookup(r)["picture"]]
        def turn(r: str) -> int:  # the places and buildings of other peoples first: they share a program, which takes minutes to compile
            kind, _, key = r.partition(":")
            return 0 if key in SHOWN else 1 if kind == "house" and key.replace("_", " ") in FREE else 2 if kind == "place" else 3

        rows.sort(key=turn)
    bad = 0
    keep = kept()
    started = time.monotonic()
    if keep:
        rows = [r for r in rows if not (keep / (r.replace(":", "/", 1) + ".jpg")).exists()]
    for i, ref in enumerate(rows):
        t0 = time.monotonic()
        if keep and t0 - started > 60 * MINUTES:  # others use this graphics card too
            sys.stdout.write(f"{len(rows) - i} pictures left for the next run: {' '.join(rows[i:])}\n")
            break
        out = SRC.PICTURES / ref.replace(":", "/", 1)
        out = out.with_name(out.name + ".jpg")
        try:
            picture(ref, out)
        except Exception:  # noqa: BLE001 - said, and the others are still made
            traceback.print_exc()
            bad += 1
            continue
        if keep:  # made on a PC runner: the job log carries the picture out
            sys.stdout.write(f"VK_SHOT {out.parent.name}/{out.name} {base64.b64encode(out.read_bytes()).decode()}\n")
            done = keep / out.parent.name / out.name
            done.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(out, done)
        sys.stdout.write(f"{ref}: saved in {time.monotonic() - t0:.0f} s\n")
        sys.stdout.flush()
    return 1 if bad else 0


if __name__ == "__main__":
    code = main(sys.argv[1:])
    sys.stdout.flush()
    os._exit(code)  # the GPU's worker threads are not waited for
