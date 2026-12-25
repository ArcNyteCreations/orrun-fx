# SPDX-License-Identifier: GPL-3.0-or-later
"""Places: finished scenes to start from instead of a blank floor (docs/plans/scene-starters.md).

Each is made of ordinary nodes, lamps, fog and a shot camera, so every part can be moved, changed or deleted. ``build`` returns
the scene; ``core.commands.PRESETS`` lists them beside the simulation templates. The numbers that fit a place to its ground (where
the camera stands, how high the water is) belong to that terrain preset's first seed; tests/core/test_places.py checks them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..look import Atmosphere, Light, Look, World
from ..scene.presets import Preset
from ..scene.scene import Scene

if TYPE_CHECKING:
    from .commands import Engine

GROUP = "Places"
WORN = {"herb.worn": 0.7}  # grass that has stood a while: some blades bent, snapped, bitten off or dry


class _Set:
    """The nodes of a place, gathered first and put into the scene as one edit."""

    def __init__(self) -> None:
        self.nodes: dict[str, tuple[str, dict]] = {}
        self.wires: list[str] = []
        self.shown: list[str] = []

    def node(self, name: str, type_: str, /, **params: Any) -> str:
        if name in self.nodes:
            raise ValueError(f"two nodes named {name!r}")
        self.nodes[name] = (type_, params)
        return name

    def wire(self, *wires: str) -> None:
        """"node.output node.input" each."""
        self.wires += wires

    # -- shapes ----------------------------------------------------------------------------------------------------------
    def cut(self, name: str, solid: str, *holes: str, mode: str = "subtract", seam: str = "sharp", radius: float = 0.0) -> str:
        """``solid`` with each of ``holes`` taken out (or joined on: mode="union")."""
        last = solid
        for k, hole in enumerate(holes):
            b = self.node(name if k == len(holes) - 1 else f"{name}_{k + 1}", "field_boolean", mode=mode, seam=seam, radius=radius)
            self.wire(f"{last}.field {b}.a", f"{hole}.field {b}.b")
            last = b
        return last

    def mesh(self, solid: str, resolution: int = 96) -> str:
        m = self.node(f"{solid}_mesh", "field_to_mesh", resolution=resolution)
        self.wire(f"{solid}.field {m}.field")
        return m

    def box(self, name: str, size, center, soft: float = 0.012, rotation=(0.0, 0.0, 0.0), resolution: int = 72,
            worn: float = 0.0) -> str:
        """A box with worn edges, as a mesh; ``worn``: metres its faces are eaten away."""
        self.node(name, "field_box", size=list(size), center=list(center), corner_radius=soft, rotation=list(rotation))
        return self.mesh(self.worn(name, worn, 0.22) if worn else name, resolution)

    def rod(self, name: str, radius: float, height: float, center, rotation=(0.0, 0.0, 0.0), soft: float = 0.006, resolution: int = 72) -> str:
        self.node(name, "field_cylinder", radius=radius, height=height, center=list(center), rotation=list(rotation), edge_radius=soft)
        return self.mesh(name, resolution)

    # -- materials -------------------------------------------------------------------------------------------------------
    def stuff(self, name: str, dark, light, scale: float = 3.0, stretch=(1.0, 1.0, 1.0), roughness: float = 0.8, bump: float = 0.004,
              vary: float = 0.35, detail: float = 7.0, **surface: Any) -> str:
        """A natural material: noise between two colours, the same noise as relief, and copies that differ (``vary``)."""
        n = {k: f"{name}_{k}" for k in ("place", "stretch", "grain", "each", "shift", "colour", "relief")}
        self.node(n["place"], "look_place")
        self.node(n["stretch"], "value_mapping", scale=list(stretch))
        self.node(n["grain"], "value_noise", scale=scale, detail=detail, roughness=0.6, distortion=0.3)
        self.node(n["each"], "look_object")
        self.node(n["shift"], "value_math", operation="multiply_add", b=vary)
        rgb = lambda c, k: " ".join(f"{min(x * k, 1.0):.3f}" for x in c)  # noqa: E731
        self.node(n["colour"], "value_ramp", ramp=f"0.3: {rgb(dark, 0.7)}, 0.5: {rgb(dark, 1.0)}, 0.8: {rgb(light, 1.0)}, 1.1: {rgb(light, 1.15)}"
                  .replace("1.1:", "1:"))
        self.node(n["relief"], "look_bump", distance=bump, strength=0.8)
        self.node(name, "look_surface", roughness=roughness, **surface)
        self.wire(f"{n['place']}.object {n['stretch']}.vector", f"{n['stretch']}.value {n['grain']}.at", f"{n['each']}.random {n['shift']}.a",
                  f"{n['grain']}.value {n['shift']}.c", f"{n['shift']}.value {n['colour']}.factor", f"{n['colour']}.colour {name}.colour",
                  f"{n['grain']}.value {n['relief']}.height", f"{n['relief']}.normal {name}.normal")
        return name

    def worn(self, solid: str, depth: float = 0.02, size: float = 0.16, seed: int = 0) -> str:
        """``solid`` with its faces and edges eaten away by weather, as real shape."""
        self.node(f"{solid}_worn", "field_texture_displace", source="noise", amplitude=depth, scale=size, octaves=5, seed=seed)
        self.wire(f"{solid}.field {solid}_worn.field")
        return f"{solid}_worn"

    def weathered(self, name: str, dark, light, moss: float = 0.5, crust=(0.62, 0.6, 0.5), scale: float = 2.4, bump: float = 0.03, pits: float = 26.0,
                  **kw: Any) -> str:
        """Old stone: ``stuff`` with small pits, pale crusts of lichen, and moss where it faces up (``moss``: how much of that)."""
        self.stuff(name, dark, light, scale=scale, bump=bump, **{"roughness": 0.95, "detail": 13.0, "vary": 0.18, "specular": 0.25, **kw})
        n = {k: f"{name}_{k}" for k in ("place", "pits", "rough_height", "crust", "crust_where", "crusted", "facing", "up", "up_noise", "moss_where", "mossy", "grain", "relief", "colour")}
        self.node(n["pits"], "value_voronoi", scale=pits, detail=2.0)
        self.node(n["rough_height"], "value_math", operation="multiply_add", b=0.3)
        self.node(n["crust"], "value_noise", scale=5.5, detail=9.0, roughness=0.72, distortion=0.8)
        self.node(n["crust_where"], "value_range", from_low=0.55, from_high=0.62, to_high=0.75)
        self.node(n["crusted"], "value_mix", colour_b=list(crust))
        self.node(n["facing"], "look_face")
        self.node(n["up"], "value_separate")
        self.node(n["up_noise"], "value_math", operation="multiply_add", b=0.55)
        self.node(n["moss_where"], "value_range", from_low=1.02 - 0.3 * moss, from_high=1.12 - 0.3 * moss, to_high=0.9)
        self.node(n["mossy"], "value_mix", colour_b=[0.075, 0.095, 0.028])
        self.wires = [w for w in self.wires if w not in (f"{n['grain']}.value {n['relief']}.height", f"{n['colour']}.colour {name}.colour")]
        self.wire(f"{n['place']}.object {n['pits']}.at", f"{n['place']}.object {n['crust']}.at", f"{n['pits']}.distance {n['rough_height']}.a",
                  f"{n['grain']}.value {n['rough_height']}.c", f"{n['rough_height']}.value {n['relief']}.height",
                  f"{n['crust']}.value {n['crust_where']}.value", f"{n['crust_where']}.value {n['crusted']}.factor", f"{n['colour']}.colour {n['crusted']}.a",
                  f"{n['facing']}.true_normal {n['up']}.value", f"{n['up']}.z {n['up_noise']}.a", f"{n['crust']}.value {n['up_noise']}.c",
                  f"{n['up_noise']}.value {n['moss_where']}.value", f"{n['moss_where']}.value {n['mossy']}.factor", f"{n['crusted']}.value {n['mossy']}.a",
                  f"{n['mossy']}.value {name}.colour")
        return name

    def wood(self, name: str, dark, light, along: str = "z", **kw: Any) -> str:
        """Grain that runs ``along`` an axis."""
        stretch = [9.0, 9.0, 9.0]
        stretch["xyz".index(along)] = 0.7
        return self.stuff(name, dark, light, scale=1.6, stretch=stretch, **{"roughness": 0.62, "bump": 0.003, **kw})

    def glowing(self, name: str, colour, strength: float) -> str:
        return self.node(name, "look_surface", colour=[0.0, 0.0, 0.0], glow_colour=list(colour), glow=strength)

    def dress(self, shape: str, material: str, name: str = "", show: bool = True) -> str:
        """``shape`` in ``material``; shown unless copies of it follow."""
        out = self.node(name or shape.removesuffix("_mesh") + "_look", "look_output")
        self.wire(f"{shape}.geometry {out}.geometry", f"{material}.shader {out}.shader")
        if show:
            self.shown.append(out)
        return out

    def copies(self, name: str, of: str, at=None, turn: float = 0.0, **params: Any) -> str:
        """Copies of a dressed shape, shown. Copies turn and scale about the zero point, so a shape made there is copied first and
        the row put in its place (``at``) after."""
        row = self.node(name if at is None else f"{name}_row", "copies_array", **params)
        self.wire(f"{of}.geometry {row}.things")
        if at is not None:
            self.node(name, "transform_geometry", translate=list(at), rotate=[0.0, 0.0, turn])
            self.wire(f"{row}.geometry {name}.geometry")
        self.shown.append(name)
        return name

    # -- into the scene --------------------------------------------------------------------------------------------------
    def put(self, e: Engine, label: str, all_of_it: str = "everything") -> None:
        if self.shown:
            self.node(all_of_it, "merge_geometry")
            self.node(f"{all_of_it}_shown", "effect_output")
            self.wire(*(f"{s}.geometry {all_of_it}.geometry" for s in self.shown), f"{all_of_it}.geometry {all_of_it}_shown.geometry")

        def change(g):
            for n, (type_, params) in self.nodes.items():
                g.add_node(type_, n, params, pos=[0.0, 0.0])
            for w in self.wires:
                (a, out), (b, into) = (x.split(".") for x in w.split())
                g.connect(a, out, b, into)

        e._edit(label, change)


def _laid_out(nodes: dict, wires: list[str]) -> dict[str, list[float]]:
    """Where each node stands in the Graph: a column for each step towards the picture, and under each other what is made for the
    same thing."""
    goes: dict[str, list[str]] = {n: [] for n in nodes}
    for w in wires:
        a, b = (x.split(".")[0] for x in w.split())
        goes[a].append(b)
    depth: dict[str, int] = {}

    def far(n: str) -> int:
        if n not in depth:
            depth[n] = max((far(m) + 1 for m in goes[n]), default=0)
        return depth[n]

    most, rows, pos = max(map(far, nodes), default=0), {}, {}
    for n in nodes:
        c = most - depth[n]
        rows[c] = rows.get(c, -1) + 1
        pos[n] = [240.0 * c, 120.0 * rows[c]]
    return pos


def _start(seed: int, device: str | None) -> Engine:
    from .commands import Engine

    e = Engine()
    e.scene.settings.seed, e.scene.settings.device = seed, device
    return e


def _light(name: str, kind: str, position, target, power: float, size: float, color: tuple[float, float, float] = (1.0, 1.0, 1.0), **kw: Any) -> Light:
    d = [t - p for p, t in zip(position, target, strict=True)]
    n = math.sqrt(sum(x * x for x in d))
    dx, dy, dz = d
    px, py, pz = map(float, position)
    return Light(name, kind, color=color, power=power, position=(px, py, pz), direction=(dx / n, dy / n, dz / n), size=size, **kw)


def _shot(e: Engine, eye, target, fov: float, look: Look, spp: int = 256) -> None:
    e._set_look(look, "light")
    e.set_render_settings(camera={"eye": [float(v) for v in eye], "target": [float(v) for v in target], "fov": fov}, spp=spp)


def _done(e: Engine) -> Scene:
    g = e.scene.graph
    e.set_node_layout(_laid_out(g["nodes"], [f"{ln['from']}.{ln['out']} {ln['to']}.{ln['in']}" for ln in g["links"]]))
    return e.scene


def _land(e: Engine, preset: str, size: float, cell: float, fine: float, crags: float | None = None) -> None:
    """A terrain preset, its ground built finely where the camera stands. ``crags``: above this height the slopes are cut by gullies
    and broken into rock faces, for a mountain that is seen from afar."""
    e.create_node("terrain_preset", "land", {"preset": preset}, pos=[0.0, -400.0])
    last = "land"
    if crags is not None:
        k = _Set()
        k.node("high_ground", "terrain_mask", source="altitude", lo=crags, hi=100000.0, soft=40.0)
        k.node("gullies", "terrain_amplify", wavelength=150.0, amplitude=20.0, octaves=4, roughness=1.1, sharpness=2.0)
        k.node("rock_bands", "terrain_strata", spacing=34.0, amount=0.55, sharpness=4.0, vary=1.0, warp=14.0, tilt=0.12, min_slope=0.35)
        k.node("broken_rock", "terrain_noise", type="ridged", amplitude=4.0, scale=70.0, octaves=5, dimension=1.0, distortion=0.6)
        k.wire("land.terrain gullies.terrain", "high_ground.feature gullies.mask", "gullies.terrain rock_bands.terrain", "high_ground.feature rock_bands.mask", "rock_bands.terrain broken_rock.terrain", "high_ground.feature broken_rock.mask")
        k.put(e, "break up the slopes")
        last = "broken_rock"
    e.terrain_build(size=size, cell=cell, node=last, fine=fine, follow_camera=True)
    e.set_node_flag("terrain_build", "display", True)


# -- the places ----------------------------------------------------------------------------------------------------------------
def mountain_morning(spacing: float | None = None, seed: int = 0, device: str | None = None) -> Scene:
    """A slope above a high valley just after sunrise: three peaks across it, mist and spruces on the valley floor, boulders close by."""
    e = _start(seed, device)
    eye, target = (520.0, -440.0, 283.2), (379.0, -491.3, 287.2)
    _shot(e, eye, target, 62.0, Look(
        exposure=-2.1, world=World(kind="sky", sun_elevation=13.0, sun_rotation=122.0, altitude=1800.0, aerosol=1.4),
        atmosphere=Atmosphere(visibility=5000.0, color=(0.93, 0.95, 1.0), anisotropy=0.55, height=24.0, base=215.0, noise=0.35, noise_scale=90.0,
                              lo=(-2900.0, -2900.0, 150.0), hi=(620.0, 1000.0, 520.0))))
    k = _Set()  # the ground of the Granite peaks preset, with rougher faces and a lower snow line
    k.node("land", "terrain_macro", size=224, cell=30.0, uplift=1.0, uplift_scale=3500.0, uplift_variation=1.4, base_relief=300.0, m=0.33, years=8.0e6, steps=90,
           diffusion=0.01, talus=58.0, thermal_iterations=20)
    k.node("rills", "terrain_detail", cell=3.75, years=15000.0)
    k.node("ravines", "terrain_amplify", wavelength=70.0, amplitude=6.0, octaves=3)
    k.node("high_ground", "terrain_mask", source="altitude", lo=330.0, hi=100000.0, soft=40.0)
    k.node("gullies", "terrain_amplify", wavelength=150.0, amplitude=20.0, octaves=4, roughness=1.1, sharpness=2.0)
    k.node("ledges", "terrain_strata", spacing=42.0, amount=0.3, sharpness=5.0, vary=1.0, warp=16.0)
    k.node("broken_rock", "terrain_noise", type="ridged", amplitude=12.0, scale=70.0, octaves=6, dimension=0.6, distortion=0.6)
    k.node("cliffs", "terrain_cliffs", rock="granite", block=9.0, slope=40.0, rough=2.4)
    k.node("snow", "terrain_climate", snow_line=390.0, snow_blend=80.0, snow_slope=55.0, wind=250.0)
    k.node("layers", "terrain_material", rock_slope=30.0, grass_line=330.0)
    k.wire("land.terrain rills.terrain", "rills.terrain ravines.terrain", "ravines.terrain gullies.terrain", "high_ground.feature gullies.mask", "gullies.terrain ledges.terrain",
           "ledges.terrain broken_rock.terrain", "high_ground.feature broken_rock.mask", "broken_rock.terrain cliffs.terrain", "cliffs.terrain snow.terrain", "snow.terrain layers.terrain")
    k.put(e, "raise the mountains")
    e.terrain_build(size=4096.0, cell=4.0, center=[-900.0, -950.0], node="layers", fine=0.03, follow_camera=True)
    for name, value in {"rock": "slate", "crags": 1.2, "crags_size": 2.5, "tint": 0.8}.items():  # darker than granite, which looks like sand in this sun
        e.set_node_param("terrain_build", name, value)
    e.set_node_flag("terrain_build", "display", True)
    e.create_node("rock_preset", "boulders", {"preset": "granite_boulder", "count": 6, "variants": 5, "detail": 1.0}, pos=[0.0, -240.0])
    e.connect("boulders", "field", "terrain_build", "rocks")
    e.plants_add("boreal forest", climate="alpine", density=0.55, size=400.0, center=[245.0, -540.0], seed=3, name="woods")  # on the valley floor, below the view
    tufts = e.plants_add("meadow grass", climate="alpine", density=4.0, size=60.0, center=[500.0, -447.0], seed=5, name="grass")
    e.plant_set(tufts["nodes"]["plant"], WORN)
    return _done(e)


def cottage_interior(spacing: float | None = None, seed: int = 0, device: str | None = None) -> Scene:
    """One plastered room: sun through a small window onto a table, a stone hearth with embers, beams and floorboards."""
    e, k = _start(seed, device), _Set()
    oak = k.wood("oak", (0.13, 0.07, 0.035), (0.33, 0.19, 0.1), along="y")
    dark_oak = k.wood("dark_oak", (0.05, 0.028, 0.016), (0.13, 0.075, 0.042), along="x", bump=0.006)
    pale = k.wood("pale_wood", (0.22, 0.13, 0.07), (0.42, 0.27, 0.15), along="x")
    plaster = k.stuff("plaster", (0.36, 0.31, 0.245), (0.56, 0.505, 0.42), scale=1.7, roughness=0.92, bump=0.02)
    stone = k.stuff("hearth_stone", (0.12, 0.11, 0.1), (0.32, 0.3, 0.27), scale=5.0, roughness=0.88, bump=0.03, vary=0.45)
    clay = k.stuff("clay", (0.24, 0.1, 0.05), (0.42, 0.2, 0.11), scale=6.0, roughness=0.45, bump=0.001, vary=0.6)
    wool = k.stuff("wool", (0.2, 0.035, 0.03), (0.36, 0.08, 0.055), scale=26.0, roughness=1.0, bump=0.006, detail=3.0, sheen=0.4)
    iron = k.stuff("iron", (0.03, 0.03, 0.032), (0.07, 0.068, 0.066), scale=9.0, roughness=0.55, bump=0.001, metallic=0.8)
    # the room: a thick box with the inside, a window and a doorway cut out
    k.node("outside", "field_box", size=[5.6, 4.8, 3.0], center=[0.0, 0.0, 1.25], corner_radius=0.05)
    k.node("inside", "field_box", size=[4.8, 4.0, 2.5], center=[0.0, 0.0, 1.25], corner_radius=0.04)
    k.node("window_hole", "field_box", size=[1.1, 1.2, 1.05], center=[0.15, 2.2, 1.5], corner_radius=0.05)
    k.dress(k.mesh(k.cut("walls", "outside", "inside", "window_hole"), 256), plaster)
    # floorboards, each its own shade
    board = k.dress(k.box("board", (0.19, 4.0, 0.03), (-2.35, 0.0, 0.015), 0.004), oak, show=False)
    k.copies("floorboards", board, count=25, move=[0.196, 0.0, 0.0], first=0, vary_move=[0.0, 0.0, 0.002], seed=3)
    # window frame and bars, outside of the middle of the wall
    k.dress(k.box("window_sill", (1.3, 0.34, 0.05), (0.15, 2.06, 0.985)), pale)
    bar = k.dress(k.box("window_bar", (0.045, 0.05, 1.05), (-0.38, 2.24, 1.5), 0.006), pale, show=False)
    k.copies("window_bars", bar, count=3, move=[0.53, 0.0, 0.0])
    rail = k.dress(k.box("window_rail", (1.1, 0.05, 0.045), (0.15, 2.24, 1.0), 0.006), pale, show=False)
    k.copies("window_rails", rail, count=3, move=[0.0, 0.0, 0.5])
    beam = k.dress(k.box("beam", (4.9, 0.18, 0.2), (0.0, -1.5, 2.41), 0.02, resolution=128), dark_oak, show=False)
    k.copies("beams", beam, count=4, move=[0.0, 1.05, 0.0], vary_move=[0.0, 0.03, 0.015], vary_turn=[0.0, 0.0, 0.8], seed=2)
    # the hearth on the right: blocks round an opening, a chimney breast above
    k.node("hearth_block", "field_box", size=[0.7, 1.7, 1.3], center=[2.1, 0.55, 0.65], corner_radius=0.03)
    k.node("hearth_hole", "field_box", size=[0.6, 1.0, 0.9], center=[1.9, 0.55, 0.47], corner_radius=0.12)
    k.dress(k.mesh(k.cut("hearth", "hearth_block", "hearth_hole"), 128), stone)
    k.dress(k.box("chimney", (0.5, 1.4, 1.25), (2.2, 0.55, 1.9), 0.03), plaster)
    k.dress(k.box("mantel", (0.85, 1.9, 0.12), (2.03, 0.55, 1.34), 0.015), dark_oak)
    k.dress(k.box("hearth_slab", (0.55, 1.8, 0.07), (1.6, 0.55, 0.05), 0.02), stone)
    log = k.dress(k.rod("log", 0.055, 0.62, (0.0, 0.0, 0.0), (90.0, 0.0, 0.0), 0.01), dark_oak, show=False)
    k.copies("logs", log, at=(1.88, 0.55, 0.15), count=3, move=[0.09, 0.0, 0.035], vary_turn=[6.0, 0.0, 22.0], seed=4)
    ember = k.dress(k.node("ember", "sphere_mesh", radius=0.035, center=[0.0, 0.0, 0.0]), k.glowing("ember_glow", (1.0, 0.25, 0.04), 30.0), show=False)
    k.copies("embers", ember, at=(1.84, 0.33, 0.11), count=14, move=[0.012, 0.03, 0.0], vary_move=[0.08, 0.03, 0.02], vary_scale=0.6, seed=9)
    # the table by the window, laid
    k.dress(k.box("table_top", (1.5, 0.8, 0.055), (0.15, 1.1, 0.755), 0.012), pale)
    leg = k.dress(k.box("table_leg", (0.075, 0.075, 0.7), (-0.5, 0.8, 0.38), 0.01), pale, show=False)
    k.copies("table_legs", leg, layout="grid", columns=2, count=4, gap=[1.3, 0.6, 1.0])
    k.dress(k.box("bench_top", (1.25, 0.28, 0.05), (0.1, 0.4, 0.45), 0.012), pale)
    foot = k.dress(k.box("bench_foot", (0.06, 0.24, 0.4), (-0.4, 0.4, 0.23), 0.01), pale, show=False)
    k.copies("bench_feet", foot, count=2, move=[1.0, 0.0, 0.0])
    k.node("bowl_out", "field_sphere", radius=0.15, center=[0.0, 0.0, 0.0])
    k.node("bowl_in", "field_sphere", radius=0.135, center=[0.0, 0.0, 0.01])
    k.node("bowl_top", "field_box", size=[0.4, 0.4, 0.3], center=[0.0, 0.0, 0.17])
    k.node("bowl_at", "field_transform", translate=[-0.12, 1.05, 0.922])
    k.wire(f"{k.cut('bowl', 'bowl_out', 'bowl_in', 'bowl_top')}.field bowl_at.field")
    k.dress(k.mesh("bowl_at", 96), clay, "bowl_look")
    k.node("jug_body", "field_sphere", radius=0.1, center=[0.45, 1.22, 0.87])
    k.node("jug_neck", "field_cylinder", radius=0.05, height=0.16, center=[0.45, 1.22, 0.99], edge_radius=0.01)
    k.node("jug_hole", "field_cylinder", radius=0.038, height=0.2, center=[0.45, 1.22, 1.02])
    k.node("jug_ear", "field_torus", center=[0.55, 1.22, 0.95], rotation=[90.0, 0.0, 0.0], major_radius=0.05, minor_radius=0.011)
    k.cut("jug_whole", "jug_body", "jug_neck", "jug_ear", mode="union", seam="smooth", radius=0.03)
    k.dress(k.mesh(k.cut("jug", "jug_whole", "jug_hole"), 112), clay)
    k.dress(k.rod("candle", 0.022, 0.13, (0.2, 0.93, 0.86)), k.node("wax", "look_surface", colour=[0.85, 0.78, 0.6], roughness=0.4, subsurface=0.5, subsurface_scale=0.02))
    k.dress(k.node("flame", "sphere_mesh", radius=0.011, center=[0.2, 0.93, 0.95]), k.glowing("flame_glow", (1.0, 0.55, 0.16), 60.0))
    # a shelf of jars on the left wall, a rug, a pot by the fire
    k.dress(k.box("shelf", (0.24, 1.7, 0.035), (-2.28, 0.9, 1.5)), dark_oak)
    k.node("jar_body", "field_cylinder", radius=0.07, height=0.2, center=[-2.27, 0.25, 1.62], edge_radius=0.03)
    k.node("jar_lip", "field_cylinder", radius=0.048, height=0.05, center=[-2.27, 0.25, 1.735], edge_radius=0.008)
    jar = k.dress(k.mesh(k.cut("jar", "jar_body", "jar_lip", mode="union", seam="smooth", radius=0.015)), clay, show=False)
    k.copies("jars", jar, count=6, move=[0.0, 0.25, 0.0], vary_move=[0.015, 0.03, 0.0], seed=6)
    k.dress(k.box("rug", (1.7, 1.1, 0.016), (0.25, -0.6, 0.038), 0.006, (0.0, 0.0, 7.0), 160), wool)
    k.node("pot_out", "field_sphere", radius=0.17, center=[1.45, 0.0, 0.25])
    k.node("pot_in", "field_sphere", radius=0.155, center=[1.45, 0.0, 0.26])
    k.node("pot_top", "field_box", size=[0.4, 0.4, 0.2], center=[1.45, 0.0, 0.46])
    k.dress(k.mesh(k.cut("pot", "pot_out", "pot_in", "pot_top")), iron)
    k.put(e, "furnish the room")
    # sun and sky come through the window; a lamp in the opening is the sky's share, so few samples are enough
    lights = [
        _light("sun", "sun", (1.6, 6.0, 5.2), (0.1, 0.6, 0.6), 30.0, 0.8, (1.0, 0.8, 0.56)),
        _light("window_sky", "area", (0.15, 2.5, 1.55), (0.0, 0.0, 0.9), 42.0, 1.05, (0.72, 0.84, 1.0), size_y=1.0, shape="rectangle", camera=False, volume=2.0),
        _light("hearth_fire", "point", (1.75, 0.55, 0.3), (0.0, 0.0, 0.3), 24.0, 0.09, (1.0, 0.42, 0.13)),
        _light("candle_light", "point", (0.2, 0.93, 0.99), (0.0, 0.0, 0.0), 1.2, 0.012, (1.0, 0.55, 0.2)),
        _light("room_bounce", "area", (-0.6, -1.7, 2.2), (0.2, 0.8, 0.8), 2.5, 1.6, (1.0, 0.88, 0.74), size_y=1.0, shape="rectangle", camera=False, volume=0.0),
    ]
    _shot(e, (-1.75, -1.75, 1.45), (0.55, 1.3, 0.98), 62.0, Look(
        exposure=0.0, lights=lights, world=World(kind="const", color=(0.55, 0.7, 0.95), strength=1.6),
        atmosphere=Atmosphere(visibility=190.0, color=(0.95, 0.93, 0.9), anisotropy=0.5, lo=(-2.4, -2.0, 0.0), hi=(2.4, 2.0, 2.5))), spp=512)
    return _done(e)


def old_ruin(spacing: float | None = None, seed: int = 0, device: str | None = None) -> Scene:
    """What is left of a stone hall in a meadow: two rows of columns, some broken, an arch at the end, morning haze between them."""
    e, k = _start(seed, device), _Set()
    x0, y0, z0 = RUIN
    stone = k.weathered("old_stone", (0.15, 0.135, 0.105), (0.4, 0.365, 0.29), moss=0.12)
    k.node("drum_round", "field_cylinder", radius=0.42, height=0.86, center=[0.0, 0.0, 0.43], edge_radius=0.035)
    k.node("flute", "field_cylinder", radius=0.06, height=1.2, center=[0.44, 0.0, 0.43])
    k.node("flutes", "field_radial", count=16)
    k.wire("flute.field flutes.field")
    drum = k.dress(k.mesh(k.worn(k.cut("drum", "drum_round", "flutes"), 0.03, 0.2), 176), stone, show=False)
    foot = k.dress(k.box("column_foot", (1.15, 1.15, 0.6), (0.0, 0.0, -0.18), 0.04, resolution=144, worn=0.035), stone, show=False)
    head = k.dress(k.box("column_head", (1.1, 1.1, 0.32), (0.0, 0.0, 0.16), 0.05, resolution=144, worn=0.04), stone, show=False)

    def column(name: str, at: tuple[float, float], drums: int, whole: bool, lean: float) -> None:
        k.node(f"{name}_drums", "copies_array", count=drums, move=[0.0, 0.0, 0.865], vary_move=[0.025, 0.025, 0.0], vary_turn=[0.0, 0.0, 40.0], seed=len(name) + drums)
        k.node(f"{name}_parts", "merge_geometry")
        k.wire(f"{drum}.geometry {name}_drums.things", f"{name}_drums.geometry {name}_parts.geometry", f"{foot}.geometry {name}_parts.geometry")
        if whole:
            k.node(f"{name}_head", "transform_geometry", translate=[0.0, 0.0, 0.865 * drums])
            k.wire(f"{head}.geometry {name}_head.geometry", f"{name}_head.geometry {name}_parts.geometry")
        k.node(name, "transform_geometry", translate=[x0 + at[0], y0 + at[1], z0 + 0.1], rotate=[lean, lean * 0.6, 17.0 * at[1]])
        k.wire(f"{name}_parts.geometry {name}.geometry")
        k.shown.append(name)

    for i, (left, right) in enumerate((((5, True, 0.0), (2, False, 1.5)), ((3, False, -1.0), (5, True, 0.4)), ((5, True, 0.7), (4, False, 0.0)), ((1, False, 0.0), (5, True, -0.5)))):
        column(f"left_{i + 1}", (-2.9, 3.4 * i), *left)
        column(f"right_{i + 1}", (2.9, 3.4 * i), *right)
    # a lintel still resting on two of the right-hand columns' heads is gone; its pieces and some drums lie in the grass
    for i, (dx, dy, turn, tip) in enumerate(((-0.9, 1.2, 35.0, 90.0), (0.55, 2.35, -20.0, 90.0), (-4.4, 5.6, 70.0, 82.0), (1.4, 6.9, 10.0, 97.0))):
        n = k.node(f"fallen_drum_{i + 1}", "transform_geometry", translate=[x0 + dx, y0 + dy, z0 + 0.3], rotate=[tip, 0.0, turn])
        k.wire(f"{drum}.geometry {n}.geometry")
        k.shown.append(n)
    k.dress(k.box("fallen_lintel", (0.6, 2.7, 0.55), (x0 + 1.35, y0 + 4.5, z0 + 0.22), 0.05, (7.0, -9.0, 28.0), 224, worn=0.045), stone)
    # the end wall and its arch
    k.node("wall_block", "field_box", size=[7.4, 1.0, 5.4], center=[x0, y0 + 13.8, z0 + 2.1], corner_radius=0.06)
    k.node("arch_door", "field_box", size=[2.5, 1.6, 3.4], center=[x0, y0 + 13.8, z0 + 1.0])
    k.node("arch_round", "field_cylinder", radius=1.25, height=1.6, center=[x0, y0 + 13.8, z0 + 2.7], rotation=[90.0, 0.0, 0.0])
    k.node("break_left", "field_sphere", radius=2.5, center=[x0 - 4.2, y0 + 13.6, z0 + 5.2])
    k.node("break_right", "field_sphere", radius=1.7, center=[x0 + 3.9, y0 + 14.0, z0 + 5.4])
    k.dress(k.mesh(k.worn(k.cut("end_wall", "wall_block", "arch_door", "arch_round", "break_left", "break_right"), 0.07, 0.4), 320), stone)
    slab = k.dress(k.box("slab", (1.3, 1.3, 0.22), (0.0, 0.0, 0.0), 0.03, resolution=144, worn=0.03), stone, show=False)
    k.copies("paving", slab, at=(x0 - 1.4, y0 - 1.2, z0 - 0.03), layout="grid", columns=3, count=33, gap=[1.4, 1.4, 1.0], vary_move=[0.05, 0.05, 0.05], vary_turn=[1.6, 1.6, 5.0], seed=8)
    k.put(e, "raise the ruin")
    _shot(e, (x0 + 0.6, y0 - 7.2, z0 + 1.9), (x0 - 0.1, y0 + 6.0, z0 + 2.2), 58.0, Look(
        exposure=-2.4, world=World(kind="sky", sun_elevation=14.0, sun_rotation=38.0, aerosol=1.6),
        atmosphere=Atmosphere(visibility=380.0, color=(0.95, 0.94, 0.9), anisotropy=0.65, height=7.0, base=z0, noise=0.3, noise_scale=6.0,
                              lo=(x0 - 60.0, y0 - 25.0, z0 - 3.0), hi=(x0 + 60.0, y0 + 110.0, z0 + 30.0))))
    _land(e, "river_plain", 512.0, 2.0, 0.03)
    # a closed turf with longer clumps in it; the hall stays open to see
    turf = e.plants_add("lawn grass", density=9.0, size=34.0, center=[x0, y0 + 4.0], seed=2, name="short_grass")
    e.plant_set(turf["nodes"]["plant"], WORN)
    g = _Set()
    for i in range(1, 5):  # four tufts to pick from
        g.node(f"long_grass_{i}", "plant", species="meadow grass", seed=i, settings=json.dumps(WORN))
        g.node(f"long_grass_{i}_grown", "grow_plant", trunk=False)
        g.wire(f"long_grass_{i}.plant long_grass_{i}_grown.plant")
    for name, at, wide in (("clumps_left", (x0 - 9.6, y0 + 3.0), 13.0), ("clumps_right", (x0 + 10.4, y0 + 3.0), 13.0), ("clumps_front", (x0, y0 - 6.2), 7.0)):
        g.node(name, "scatter_things", name=name, density=14.0, size=wide, center=[*at, z0], scale_low=0.3, scale_high=0.75, clump=0.75, clump_size=1.6, lean=8.0)
        g.wire(*(f"long_grass_{i}_grown.geometry {name}.things" for i in range(1, 5)), f"land.terrain {name}.terrain")
        g.shown.append(name)
    g.put(e, "let the grass grow long", "long_clumps")
    e.plants_add("meadow", density=0.7, size=60.0, center=[x0, y0 + 46.0], seed=2, name="meadow")
    e.plants_add("mixed forest", density=0.7, size=130.0, center=[x0, y0 + 95.0], seed=4, name="wood_behind")
    return _done(e)


def night_lake(spacing: float | None = None, seed: int = 0, device: str | None = None) -> Scene:
    """A still lake under the moon and the stars: a jetty with two lanterns, reeds at the edge, dark slopes across the water."""
    e, k = _start(seed, device), _Set()
    level = LAKE
    a = math.radians(205.0)  # the way out over the water
    out, side = (math.sin(a), math.cos(a)), (math.cos(a), -math.sin(a))
    at = lambda f, s, z: (-21.2 + out[0] * f + side[0] * s, 104.9 + out[1] * f + side[1] * s, level + z)  # noqa: E731
    wood = k.wood("grey_wood", (0.07, 0.06, 0.05), (0.2, 0.17, 0.14), along="x", roughness=0.8, bump=0.006)
    iron = k.stuff("iron", (0.02, 0.02, 0.022), (0.06, 0.058, 0.055), scale=9.0, roughness=0.5, bump=0.001, metallic=0.8)
    # water: a sheet with small ripples; the ground's shape makes the shore
    k.node("lake", "grid", size=[1900.0, 1900.0, 0.0], rows=2, columns=2, center=[0.0, 0.0, level])
    k.node("lake_place", "look_place")
    k.node("ripples", "value_noise", scale=1.4, detail=4.0, distortion=0.6)
    k.node("ripple_relief", "look_bump", distance=0.012, strength=0.6)
    k.node("water", "look_surface", colour=[0.004, 0.009, 0.012], roughness=0.04, ior=1.33)
    k.wire("lake_place.object ripples.at", "ripples.value ripple_relief.height", "ripple_relief.normal water.normal")
    k.dress("lake", "water")
    turn = -math.degrees(a)  # turns +Y (a plank's row) onto the way out
    plank = k.dress(k.box("plank", (1.5, 0.17, 0.045), (0.0, 0.0, 0.62), 0.008), wood, show=False)
    post = k.dress(k.rod("post", 0.075, 3.6, (-0.72, 0.4, -0.75)), wood, show=False)
    k.node("planks", "copies_array", count=78, move=[0.0, 0.185, 0.0], vary_move=[0.03, 0.005, 0.004], vary_turn=[0.4, 0.4, 0.8], seed=3)
    k.node("posts", "copies_array", layout="grid", columns=2, count=12, gap=[1.44, 2.7, 1.0], vary_turn=[1.2, 1.2, 0.0], vary_move=[0.0, 0.0, 0.1], seed=5)
    k.node("jetty_parts", "merge_geometry")
    k.node("jetty", "transform_geometry", translate=list(at(1.0, 1.9, 0.0)), rotate=[0.0, 0.0, turn])
    k.wire(f"{plank}.geometry planks.things", f"{post}.geometry posts.things", "planks.geometry jetty_parts.geometry", "posts.geometry jetty_parts.geometry",
           "jetty_parts.geometry jetty.geometry")
    k.shown.append("jetty")
    k.node("lantern_box", "field_box", size=[0.2, 0.2, 0.3], corner_radius=0.015)
    k.node("lantern_holes", "field_box", size=[0.15, 0.4, 0.21])
    k.node("lantern_holes_2", "field_box", size=[0.4, 0.15, 0.21])
    k.node("lantern_top", "field_cone", bottom_radius=0.15, top_radius=0.03, height=0.1, center=[0.0, 0.0, 0.2])
    k.cut("lantern_cage", "lantern_box", "lantern_holes", "lantern_holes_2")
    lantern = k.dress(k.mesh(k.cut("lantern", "lantern_cage", "lantern_top", mode="union")), iron, show=False)
    flame = k.dress(k.node("flame", "sphere_mesh", radius=0.035, center=[0.0, 0.0, -0.03]), k.glowing("flame_glow", (1.0, 0.5, 0.14), 45.0), show=False)
    k.node("lantern_lit", "merge_geometry")
    k.wire(f"{lantern}.geometry lantern_lit.geometry", f"{flame}.geometry lantern_lit.geometry")
    lamps = []
    for name, f, s in (("near", 6.2, 1.25), ("far", 14.4, 1.35)):
        p = at(f, s, 0.8)
        k.node(f"lantern_{name}", "transform_geometry", translate=list(p), rotate=[0.0, 0.0, turn + 12.0])
        k.wire(f"lantern_lit.geometry lantern_{name}.geometry")
        k.shown.append(f"lantern_{name}")
        lamps.append(_light(f"lantern_{name}", "point", (p[0], p[1], p[2] - 0.03), (p[0], p[1], p[2] - 1.0), 45.0, 0.045, (1.0, 0.5, 0.17), volume=1.5))
    k.node("stars", "star_sky", density=0.4, brightness=0.8, size=0.03)
    k.node("stars_shown", "effect_output")
    k.wire("stars.geometry stars_shown.geometry")
    k.put(e, "build the jetty")
    moon = _light("moon", "sun", at(70.0, -200.0, 95.0), at(0.0, 0.0, 0.0), 0.6, 0.6, (0.62, 0.76, 1.0))
    _shot(e, at(-3.5, -0.6, 2.15), at(16.0, 0.4, 1.5), 56.0, Look(
        exposure=1.5, lights=[moon, *lamps], world=World(kind="gradient", zenith=(0.0035, 0.006, 0.015), horizon=(0.011, 0.017, 0.032), ground=(0.002, 0.003, 0.004)),
        atmosphere=Atmosphere(visibility=1300.0, color=(0.9, 0.93, 1.0), anisotropy=0.5, height=2.5, base=level, noise=0.5, noise_scale=14.0,
                              lo=(-260.0, -260.0, level - 1.0), hi=(220.0, 180.0, level + 25.0))), spp=512)
    _land(e, "glacial_valley", 2048.0, 2.0, 0.03, crags=LAKE + 30.0)
    # reeds beside the jetty: put down as things, since the ground does not know of a lake that is only a sheet
    r = _Set()
    r.node("reed", "plant", species="reed")
    r.node("reed_grown", "grow_plant", trunk=False)
    r.wire("reed.plant reed_grown.plant")
    for name, f, s, wide in (("reeds_left", 5.0, -6.5, 7.0), ("reeds_right", 6.5, 7.5, 7.0)):
        r.node(name, "scatter_things", name=name, density=5.0, size=wide, center=list(at(f, s, 0.0)), scale_low=0.6, scale_high=1.1, clump=0.6, clump_size=2.0, lean=6.0)
        r.wire(f"reed_grown.geometry {name}.things", f"land.terrain {name}.terrain")
        r.shown.append(name)
    # and rough grass over the shore, thin where people walk to the jetty
    r.node("shore_grass", "plant", species="meadow grass")
    r.node("shore_grass_grown", "grow_plant", trunk=False)
    r.wire("shore_grass.plant shore_grass_grown.plant")
    for name, f, s, wide, many in (("grass_left", -1.5, -3.6, 6.5, 26.0), ("grass_right", 0.0, 6.0, 7.0, 26.0), ("grass_path", -1.0, 1.0, 5.0, 7.0)):
        r.node(name, "scatter_things", name=name, density=many, size=wide, center=list(at(f, s, 0.0)), scale_low=0.25, scale_high=0.6, clump=0.5, clump_size=0.7, lean=10.0)
        r.wire(f"shore_grass_grown.geometry {name}.things", f"land.terrain {name}.terrain")
        r.shown.append(name)
    r.put(e, "plant the shore", "shore_plants")
    e.plants_add("boreal forest", climate="boreal", density=0.6, size=520.0, center=list(at(500.0, 0.0, 0.0)[:2]), seed=6, name="far_woods")
    return _done(e)


def cave(spacing: float | None = None, seed: int = 0, device: str | None = None) -> Scene:
    """A cavern with a hole in its roof: daylight falls through it onto mossy boulders beside a dark pool, and a fire out of sight
    warms the passage to the side."""
    e, k = _start(seed, device), _Set()
    rock = k.weathered("cave_rock", (0.085, 0.072, 0.058), (0.26, 0.225, 0.185), moss=-1.0, crust=(0.34, 0.31, 0.26), scale=1.5, bump=0.16, pits=5.0, roughness=0.8)
    # the rock, and the rooms cut out of it, run together
    k.node("rock_mass", "field_box", size=[27.0, 34.0, 14.0], center=[0.0, 4.5, 3.5], corner_radius=0.5)
    for name, r, c in (("hall", 7.4, (0.0, 6.0, 0.9)), ("near_hall", 4.6, (-0.6, -3.4, 1.0)), ("side_hall", 4.4, (6.0, 9.5, 0.6)), ("back_hall", 4.0, (-5.0, 13.5, 0.7))):
        k.node(name, "field_sphere", radius=r, center=list(c))
    k.cut("rooms", "hall", "near_hall", "side_hall", "back_hall", mode="union", seam="smooth", radius=1.6)
    k.node("floor_level", "field_box", size=[28.0, 35.0, 12.0], center=[0.0, 4.5, 5.6])
    k.cut("rooms_flat", "rooms", "floor_level", mode="intersect", seam="smooth", radius=0.7)
    k.node("roof_hole", "field_cylinder", radius=1.7, height=9.0, center=[0.6, 7.4, 10.0], edge_radius=0.3)
    k.node("pool_bed", "field_sphere", radius=5.4, center=[-2.2, 4.2, 3.9])
    k.cut("hollow", "rooms_flat", "roof_hole", "pool_bed", mode="union", seam="smooth", radius=0.8)
    k.mesh(k.cut("cavern", "rock_mass", "hollow"), 384)
    # broken rock: big bulges and small ones, as real shape
    k.node("rock_place", "value_position")
    k.node("bulges", "value_noise", scale=0.3, detail=6.0, roughness=0.5, distortion=0.3)
    k.node("bulges_even", "value_vector_math", operation="subtract", b=[0.5, 0.5, 0.5])
    k.node("bulges_size", "value_vector_math", operation="multiply", b=[2.4, 2.4, 1.3])
    k.node("cavern_rough", "value_position_set")
    k.wire("rock_place.position bulges.at", "bulges.colour bulges_even.a", "bulges_even.value bulges_size.a", "bulges_size.value cavern_rough.offset",
           "cavern_mesh.geometry cavern_rough.geometry")
    k.dress("cavern_rough", rock, "cavern_look")
    # stalactites: cones whose tops are lost in the roof, so each comes out as far as the roof there lets it
    k.node("stalactite", "field_cone", bottom_radius=0.025, top_radius=0.42, height=4.6, center=[0.0, 0.0, 2.3])
    cone = k.dress(k.mesh(k.worn("stalactite", 0.09, 0.42), 224), rock, "stalactite_look", show=False)
    for i, (x, y, z, n) in enumerate(((-4.2, 3.2, 4.9, 6), (-3.4, 7.4, 5.3, 7), (1.8, 9.2, 4.7, 5), (-2.4, -0.6, 4.7, 4))):
        k.node(f"stalactites_{i + 1}_row", "copies_array", count=n, move=[0.75, 0.12, 0.0], vary_move=[0.35, 0.8, 0.45], vary_scale=0.35, vary_turn=[2.0, 2.0, 180.0], seed=i + 1)
        k.node(f"stalactites_{i + 1}", "transform_geometry", translate=[x, y, z])
        k.wire(f"{cone}.geometry stalactites_{i + 1}_row.things", f"stalactites_{i + 1}_row.geometry stalactites_{i + 1}.geometry")
        k.shown.append(f"stalactites_{i + 1}")
    k.node("pool", "grid", size=[11.0, 11.0, 0.0], rows=2, columns=2, center=[-2.2, 4.2, -0.6])
    k.node("pool_place", "look_place")
    k.node("ripples", "value_noise", scale=2.2, detail=3.0)
    k.node("ripple_relief", "look_bump", distance=0.004, strength=0.5)
    k.node("water", "look_surface", colour=[0.004, 0.014, 0.014], roughness=0.03, ior=1.33)
    k.wire("pool_place.object ripples.at", "ripples.value ripple_relief.height", "ripple_relief.normal water.normal")
    k.dress("pool", "water")
    k.put(e, "hollow out the cave")
    # boulders under the hole, shown with their own surface
    e.create_node("rock_preset", "boulders", {"preset": "mossy_boulder", "count": 5, "variants": 4, "spread": 2.6, "scale": 1.7, "seed": 4}, pos=[0.0, -260.0])
    e.create_node("field_transform", "boulders_placed", {"translate": [1.6, 7.6, -0.2]}, pos=[240.0, -260.0])
    e.connect("boulders", "field", "boulders_placed", "field")
    e.set_node_flag("boulders_placed", "display", True)
    lights = [
        _light("daylight", "spot", (2.3, 9.6, 15.5), (0.9, 7.0, -0.4), 28000.0, 0.35, (1.0, 0.94, 0.82), spot_angle=26.0, spot_blend=0.3, volume=1.6),
        _light("sky_through_the_hole", "area", (0.6, 7.4, 9.0), (0.6, 7.4, 0.0), 160.0, 2.4, (0.62, 0.8, 1.0), shape="disk", camera=False, volume=0.4),
        _light("from_the_entrance", "area", (-6.4, -5.0, 3.4), (2.0, 3.0, 0.0), 60.0, 1.6, (0.6, 0.76, 1.0), camera=False, volume=0.0),
        _light("fire_in_the_passage", "point", (6.6, 10.6, 0.9), (0.0, 6.0, 0.5), 240.0, 0.3, (1.0, 0.52, 0.2), camera=False, volume=0.6),
    ]
    _shot(e, (-1.4, -5.0, 1.4), (0.3, 6.0, 2.5), 70.0, Look(
        exposure=1.3, lights=lights, world=World(kind="const", color=(0.002, 0.003, 0.004)),
        atmosphere=Atmosphere(visibility=130.0, color=(0.93, 0.95, 0.95), anisotropy=0.55, noise=0.3, noise_scale=2.0,
                              lo=(-10.0, -8.0, -1.4), hi=(11.0, 18.0, 10.0))), spp=512)
    return _done(e)


RUIN = (-200.0, -200.0, 3.5)  # the hall's near end on river_plain (seed 1), metres: the ground there is 3.2 to 3.9 m high
LAKE = -13.0  # the lake's level in glacial_valley (seed 1), metres: its shore is then 4 m out from the start of the jetty


def _place(label: str, build: Callable[..., Scene]) -> Preset:
    return Preset(label, " ".join((build.__doc__ or "").split()), build, GROUP)


PLACES: dict[str, Preset] = {
    "mountain_morning": _place("Mountain morning", mountain_morning),
    "cottage_interior": _place("Cottage interior", cottage_interior),
    "old_ruin": _place("Old ruin", old_ruin),
    "night_lake": _place("Night by the lake", night_lake),
    "cave": _place("Cave", cave),
}
