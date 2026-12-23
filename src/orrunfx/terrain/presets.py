# SPDX-License-Identifier: GPL-3.0-or-later
"""Terrain presets: starting points an artist (or agent) drops in and then edits (docs/plans/terrain.md, 8).

Each preset is a full recipe (world, macro parameters, features, stages), so ``preset("alpine")`` is a
``Terrain`` and ``graph_snippet("alpine")`` is the same recipe as graph nodes. The alpine and hills presets
are tuned against real landscapes (``tests/terrain/dem_stats.json``; the test says which numbers must match).
"""

from __future__ import annotations

import copy

from .core import Terrain

_SURFACE = [{"kind": "climate", "snow_line": 2200.0, "wind": 270.0}, {"kind": "material"}]

PRESETS: dict[str, dict] = {
    "alpine": {
        "label": "Alpine range", "matches": "alpine",
        "help": "Steep eroded mountains with sharp ridges, deep valleys and snow on the tops.",
        "world": {"size": 256, "cell": 30.0},
        "macro": {"uplift": 1.0, "m": 0.33, "years": 1.0e7, "steps": 100, "talus": 40.0, "thermal_iterations": 80,
                  "base_relief": 400.0, "uplift_scale": 4000.0, "uplift_variation": 1.5, "diffusion": 0.01},
        "features": [],
        "stages": [{"kind": "detail", "cell": 3.75, "years": 20000.0},
                   {"kind": "amplify", "wavelength": 90.0, "amplitude": 5.0, "octaves": 3},
                   {"kind": "climate", "snow_line": 600.0, "wind": 270.0}, {"kind": "material"}],
    },
    "hills": {
        "label": "Rolling hills", "matches": "hills",
        "help": "Low, finely dissected hills with many small valleys.",
        "world": {"size": 160, "cell": 30.0},
        "macro": {"uplift": 1.0, "years": 6.0e6, "steps": 80, "base_relief": 60.0, "uplift_scale": 1500.0,
                  "talus": 36.0},
        "features": [],
        "stages": [{"kind": "amplify", "wavelength": 60.0, "amplitude": 1.5, "octaves": 2},
                   {"kind": "noise", "amplitude": 0.6, "scale": 30.0}, {"kind": "material"}],
    },
    "canyon": {
        "label": "Canyon lands", "matches": None,
        "help": "A high plateau of hard caprock cut by a river canyon and its side canyons, with rock benches.",
        "world": {"size": 256, "cell": 30.0},
        "macro": {"erodibility": 0.0003, "uplift": 0.02, "uplift_variation": 0.1, "m": 0.7, "years": 4.0e6,
                  "steps": 80, "talus": 60.0, "base_relief": 20.0, "diffusion": 0.0},
        "features": [{"kind": "shape", "shape": "plateau", "center": (0.0, 0.0), "radius": 5200.0, "height": 700.0,
                      "edge": 0.12, "mode": "stamp"},
                     {"kind": "spline", "spline": "river", "points": "-3800 -900; -1500 200; 600 -400; 3800 700",
                      "width": 120.0, "soft": 80.0, "depth": 30.0, "grade": 0.002, "strength": 0.3}],
        "stages": [{"kind": "strata", "spacing": 40.0, "amount": 0.6, "sharpness": 5.0, "warp": 6.0},
                   {"kind": "noise", "amplitude": 1.0, "scale": 25.0},
                   {"kind": "material", "sand": 1.0, "grass": 0.05}],
    },
    "mesas": {
        "label": "Desert mesas", "matches": None,
        "help": "Flat-topped mesas and buttes over a sandy desert floor.",
        "world": {"size": 192, "cell": 30.0},
        "macro": {"uplift": 0.15, "years": 2.0e6, "steps": 40, "base_relief": 30.0, "talus": 55.0},
        "features": [{"kind": "shape", "shape": "mesa", "center": c, "radius": r, "height": hgt, "mode": "pin",
                      "strength": 0.6}
                     for c, r, hgt in (((-900.0, 600.0), 600.0, 160.0), ((800.0, -300.0), 900.0, 220.0),
                                        ((-200.0, -1300.0), 350.0, 140.0), ((1500.0, 1400.0), 300.0, 120.0))],
        "stages": [{"kind": "strata", "spacing": 20.0, "amount": 0.7, "sharpness": 5.0},
                   {"kind": "noise", "amplitude": 0.8, "scale": 20.0},
                   {"kind": "material", "sand": 1.0, "grass": 0.05}],
    },
    "volcanic_island": {
        "label": "Volcanic island", "matches": None,
        "help": "A volcano rising out of a lowland, a crater lake in its caldera and gullies down its flanks.",
        "world": {"size": 256, "cell": 30.0},
        "macro": {"uplift": 0.3, "years": 3.0e6, "steps": 60, "base_relief": 20.0, "talus": 36.0},
        "features": [{"kind": "shape", "shape": "island", "center": (0.0, 0.0), "radius": 3200.0, "height": 200.0,
                      "mode": "uplift", "gain": 3.0},
                     {"kind": "shape", "shape": "volcano", "center": (300.0, -200.0), "radius": 2200.0,
                      "height": 1200.0, "caldera": 0.14, "mode": "pin", "strength": 0.35}],
        "stages": [{"kind": "detail", "cell": 3.75, "years": 15000.0},
                   {"kind": "amplify", "wavelength": 80.0, "amplitude": 3.0, "octaves": 3},
                   {"kind": "climate", "snow_line": 1500.0, "wind": 90.0}, {"kind": "material"}],
    },
}


def _p(kind, amplitude, scale, **kw):
    return {"kind": "pattern", "type": kind, "amplitude": amplitude, "scale": scale, **kw}


def _cliffs(rock, block=4.0, slope=42.0, **kw):
    if rock in ("granite", "gneiss"):  # few cracks and no beds: without coarse faces its big blocks look like clay
        kw.setdefault("rough", 2.4)
    return {"kind": "cliffs", "rock": rock, "block": block, "slope": slope, **kw}


def _rocks(spacing, density, lo, hi, material="", **kw):
    return {"kind": "scatter", "spacing": spacing, "density": density, "material": material, "scale": [lo, hi],
            "slope_max": 40.0, "align": 0.4, "assets": 8, "sink": 0.25, **kw}


def _mat(surfaces=None, **kw):
    """The material stage; ``surfaces`` names the scanned surface of a layer (terrain/ground.py ``surfaces``)."""
    return {"kind": "material", **({"surfaces": surfaces} if surfaces else {}), **kw}


def _add(name, label, help, world, macro, features, stages):
    PRESETS[name] = {"label": label, "matches": None, "help": help, "world": {"size": world[0], "cell": world[1]}, "macro": macro,
                     "features": features, "stages": stages}


_FLAT = {"uplift": 0.02, "uplift_variation": 0.3, "years": 5.0e5, "steps": 20, "base_relief": 8.0, "talus": 34.0, "diffusion": 0.0005}
_LOW = {"uplift": 0.4, "years": 3.0e6, "steps": 50, "base_relief": 40.0, "uplift_scale": 1800.0, "talus": 36.0}
_HIGH = {"uplift": 1.0, "m": 0.33, "years": 8.0e6, "steps": 90, "talus": 42.0, "thermal_iterations": 60, "base_relief": 300.0,
         "uplift_scale": 3500.0, "uplift_variation": 1.4, "diffusion": 0.01}
_RED = {"rock": "sandstone", "scree": "sand", "dirt": "sand"}


def _shape(shape, center, radius, height, **kw):
    return {"kind": "shape", "shape": shape, "center": center, "radius": radius, "height": height, "mode": "stamp", "ragged": 0.45, **kw}


_add("granite_peaks", "Granite peaks", "Bare granite walls and towers above scree, with snow in the high hollows.", (224, 30.0),
     {**_HIGH, "talus": 58.0, "thermal_iterations": 20}, [],
     [{"kind": "detail", "cell": 3.75, "years": 15000.0}, {"kind": "amplify", "wavelength": 70.0, "amplitude": 6.0, "octaves": 3},
      {"kind": "strata", "spacing": 42.0, "amount": 0.7, "sharpness": 5.0, "vary": 1.0, "warp": 16.0}, _cliffs("granite", 9.0, 40.0), {"kind": "climate", "snow_line": 900.0, "wind": 250.0}, _mat({"rock": "granite"}, grass_line=500.0, rock_slope=33.0),
      _rocks(9.0, 0.4, 0.5, 2.2, "scree")])
_add("snowfield", "Snowfields", "Smooth snow over a high plateau with rock ribs showing through.", (192, 30.0),
     {**_LOW, "base_relief": 120.0, "uplift": 0.7}, [],
     [_p("billow", 6.0, 220.0, octaves=3, dimension=1.4), _p("ripples", 0.12, 3.0, angle=30.0), _cliffs("gneiss", 4.0, 44.0),
      {"kind": "climate", "snow_line": -400.0, "snow_slope": 48.0, "wind": 270.0}, _mat()])
_add("glacial_valley", "Glacial valley", "A wide flat-floored valley between steep walls, with a river and boulders.", (224, 30.0),
     {**_HIGH, "uplift": 0.7, "talus": 55.0},
     [{"kind": "spline", "spline": "river", "points": "-3300 -300; -1200 200; 900 -200; 3300 300", "width": 420.0, "soft": 380.0,
       "depth": 60.0, "grade": 0.003, "strength": 0.8}],
     [{"kind": "detail", "cell": 3.75, "years": 12000.0}, _cliffs("gneiss", 5.0, 44.0),
      {"kind": "climate", "snow_line": 1100.0, "wind": 270.0}, _mat(grass_line=800.0), _rocks(14.0, 0.35, 0.4, 2.0)])
_add("alpine_meadow", "Alpine meadow", "Grass slopes dotted with boulders under rocky crests.", (192, 30.0),
     {**_LOW, "uplift": 0.9, "base_relief": 90.0}, [],
     [_p("hetero", 5.0, 120.0, octaves=6), _cliffs("limestone", 3.0, 40.0), _mat({"rock": "limestone"}, rock_slope=36.0),
      _rocks(8.0, 0.3, 0.3, 1.6)])
_add("karst_towers", "Karst towers", "Steep limestone towers standing out of a green plain.", (192, 30.0),
     {**_FLAT, "talus": 75.0},
     [_shape("mesa", c, r, h, mode="pin", strength=0.8, edge=0.55) for c, r, h in (
         ((-1500, 900), 260.0, 230.0), ((-900, 300), 200.0, 190.0), ((-300, 1100), 230.0, 260.0), ((200, -200), 280.0, 240.0),
         ((700, 700), 190.0, 200.0), ((1300, -500), 250.0, 220.0), ((-800, -900), 220.0, 210.0), ((500, -1300), 240.0, 250.0),
         ((1700, 900), 210.0, 180.0), ((-1900, -400), 230.0, 200.0))],
     [_p("ridged_multi", 14.0, 90.0, octaves=5, basis="voronoi_f1"), _cliffs("limestone", 5.0, 42.0, ledges=0.7),
      _mat({"rock": "limestone"}, rock_slope=45.0, dry=True), _rocks(12.0, 0.25, 0.4, 1.8)])
_add("dune_sea", "Dune sea", "Endless wind-blown dunes with sharp crests and small ripples.", (160, 30.0), dict(_FLAT), [],
     [_p("dunes", 18.0, 210.0, stretch=(1.0, 2.2), angle=20.0, distortion=0.15), _p("dunes", 2.2, 38.0, stretch=(1.0, 2.0), angle=38.0, seed=3),
      _p("ripples", 0.035, 0.45, angle=20.0, distortion=0.3), _mat({"dirt": "sand", "scree": "sand", "grass": "sand", "rock": "sand"}, sand=1.0, grass=0.0, rock_slope=60.0)])
_add("stony_desert", "Stony desert", "A flat desert floor covered in stones, with low rock ledges.", (160, 30.0),
     {**_FLAT, "base_relief": 25.0}, [],
     [_p("terraced", 7.0, 260.0, octaves=4, sharp=2.0), _cliffs("sandstone", 1.6, 34.0), _mat(_RED, grass=0.0, rock_slope=30.0),
      _rocks(1.6, 0.5, 0.05, 0.5)])
_add("badlands", "Badlands", "Soft layered clay cut into a maze of gullies and fins.", (160, 20.0),
     {**_LOW, "erodibility": 4.0, "m": 0.45, "uplift": 0.9, "talus": 46.0}, [],
     [{"kind": "detail", "cell": 2.5, "years": 20000.0, "erodibility": 3.0}, {"kind": "amplify", "wavelength": 26.0, "amplitude": 4.0, "octaves": 3},
      {"kind": "strata", "spacing": 6.0, "amount": 0.45, "sharpness": 3.0, "warp": 1.5}, _mat({"rock": "tuff", "scree": "tuff"}, grass=0.03, rock_slope=24.0)])
_add("red_canyon", "Red rock canyon", "Tall sandstone walls in steps down to a river.", (224, 30.0),
     {"erodibility": 0.0004, "uplift": 0.02, "uplift_variation": 0.1, "m": 0.7, "years": 4.0e6, "steps": 70, "talus": 68.0,
      "base_relief": 15.0, "diffusion": 0.0},
     [_shape("plateau", (0.0, 0.0), 4600.0, 420.0, edge=0.1),
      {"kind": "spline", "spline": "river", "points": "-3300 600; -1500 -300; 0 200; 1400 -500; 3300 300", "width": 150.0, "soft": 60.0,
       "depth": 25.0, "grade": 0.002, "strength": 0.5}],
     [{"kind": "strata", "spacing": 70.0, "amount": 0.85, "sharpness": 6.0, "vary": 0.9, "warp": 8.0}, _cliffs("sandstone", 18.0, 40.0),
      _p("fbm", 0.8, 24.0), _mat(_RED, grass=0.05), _rocks(9.0, 0.35, 0.4, 2.5, "scree")])
_add("monument_buttes", "Monument buttes", "Lone sandstone buttes and spires over red sand.", (192, 30.0),
     {**_FLAT, "talus": 72.0},
     [_shape("mesa", c, r, h, mode="pin", strength=0.8, edge=e) for c, r, h, e in (
         ((-1000.0, 500.0), 330.0, 260.0, 0.35), ((900.0, 300.0), 260.0, 280.0, 0.4), ((-100.0, -1000.0), 420.0, 240.0, 0.3),
         ((1500.0, -900.0), 130.0, 230.0, 0.6), ((-1600.0, -700.0), 160.0, 210.0, 0.6))],
     [{"kind": "strata", "spacing": 45.0, "amount": 0.7, "sharpness": 6.0, "vary": 0.8}, _cliffs("sandstone", 14.0, 42.0), _p("dunes", 1.6, 55.0, stretch=(1.0, 2.0)),
      _mat(_RED, grass=0.04, dry=True), _rocks(10.0, 0.25, 0.3, 1.8)])
_add("salt_flat", "Salt flat", "A dead-level pan of cracked crust with hills on the horizon.", (192, 30.0),
     {**_FLAT, "base_relief": 1.0},
     [_shape("hill", c, r, h, mode="pin", strength=0.8) for c, r, h in (((-2300.0, 1900.0), 900.0, 300.0), ((600.0, 2500.0), 1100.0, 380.0), ((2500.0, 1500.0), 800.0, 260.0))],
     [_p("fbm", 0.035, 2.6, basis="crackle", octaves=1, distortion=0.25),
      _mat({"dirt": "marble", "sand": "marble", "grass": "marble"}, grass=0.0, dry=True)])
_add("shield_volcano", "Shield volcano", "A broad, low volcano of dark lava with a wide crater.", (224, 30.0), dict(_FLAT),
     [_shape("volcano", (0.0, 0.0), 3100.0, 520.0, caldera=0.22, mode="pin", strength=0.8)],
     [_p("ridged_multi", 5.0, 70.0, octaves=6, stretch=(1.0, 1.6)), _cliffs("basalt", 3.0, 40.0),
      _mat({"rock": "basalt", "scree": "basalt", "dirt": "basalt"}, grass=0.15, sand=0.0, rock_slope=24.0, dry=True), _rocks(6.0, 0.35, 0.2, 1.4)])
_add("lava_field", "Lava field", "Broken, ropy black lava, new and bare.", (128, 20.0), dict(_FLAT), [],
     [_p("hybrid", 7.0, 90.0, octaves=6, dimension=0.8), _p("marble", 0.5, 7.0, octaves=4, distortion=1.0, sharp=2.0),
      _cliffs("basalt", 1.5, 34.0), _mat({"rock": "basalt", "scree": "basalt", "dirt": "basalt", "sand": "basalt"}, grass=0.0), _rocks(3.0, 0.4, 0.15, 0.9)])
_add("impact_crater", "Impact crater", "A fresh crater with a raised rim and thrown-out blocks.", (160, 30.0), dict(_FLAT),
     [_shape("crater", (0.0, 0.0), 900.0, 320.0, mode="pin", strength=0.9)],
     [{"kind": "amplify", "wavelength": 60.0, "amplitude": 5.0, "octaves": 3}, _cliffs("gneiss", 4.0, 38.0), _mat(grass=0.05, dry=True), _rocks(9.0, 0.4, 0.3, 2.6)])
_add("moon", "Moon surface", "Grey dust with craters of every size.", (128, 30.0), dict(_FLAT),
     [_shape("crater", c, r, 0.2 * r, ragged=0.12, mode="pin", strength=0.9) for c, r in (((-700.0, 500.0), 420.0), ((500.0, -300.0), 260.0), ((900.0, 900.0), 330.0), ((-300.0, -900.0), 180.0),
                                                   ((100.0, 300.0), 110.0), ((-1100.0, -300.0), 140.0), ((600.0, 400.0), 80.0), ((-200.0, -200.0), 60.0))],
     [_p("fbm", 4.0, 150.0, octaves=6, dimension=1.2), _p("fbm", 0.8, 14.0, basis="voronoi_f1", octaves=3, highest=0.25),
      _mat({"dirt": "grey rock", "grass": "grey rock", "sand": "grey rock"}, grass=0.0, sand=0.0, dry=True), _rocks(5.0, 0.3, 0.1, 0.9)])
_add("mars_plain", "Mars plain", "Rusty dust, low dunes and scattered dark rocks.", (160, 30.0), {**_FLAT, "base_relief": 30.0},
     [_shape("crater", (900.0, 600.0), 380.0, 70.0, mode="pin", strength=0.9), _shape("mesa", (-1200.0, 900.0), 500.0, 120.0, edge=0.3, mode="pin", strength=0.8)],
     [_p("dunes", 0.9, 26.0, stretch=(1.0, 1.8)), _cliffs("sandstone", 3.0, 38.0), _mat({"rock": "sandstone", "dirt": "sand", "grass": "sand"}, grass=0.0, dry=True),
      _rocks(2.2, 0.45, 0.06, 0.6)])
_add("tropical_island", "Tropical island", "A green island with steep ridges and sand at the shore.", (192, 30.0), {**_LOW, "uplift": 0.5},
     [_shape("island", (0.0, 0.0), 2300.0, 260.0, mode="uplift", gain=3.0)],
     [{"kind": "amplify", "wavelength": 70.0, "amplitude": 4.0, "octaves": 3}, _p("fbm", 0.0, 100.0, falloff="round", falloff_width=0.5, level=-30.0),
      _cliffs("basalt", 3.5, 46.0), _mat({"rock": "basalt"}, sand=2.0, rock_slope=44.0), _rocks(10.0, 0.25, 0.3, 1.4)])
_add("sea_cliffs", "Sea cliffs", "A grassy headland that ends in high cliffs.", (160, 30.0), {**_FLAT, "base_relief": 25.0, "talus": 78.0},
     [_shape("plateau", (0.0, 1500.0), 2100.0, 130.0, edge=0.08, mode="pin", strength=0.9)],
     [_p("fbm", 7.0, 260.0, octaves=5), _cliffs("limestone", 5.0, 40.0, depth=0.8), _mat({"rock": "limestone"}, rock_slope=42.0), _rocks(7.0, 0.3, 0.3, 1.9)])
_add("fjord", "Fjord", "Deep drowned valleys between sheer walls.", (224, 30.0), {**_HIGH, "talus": 66.0, "uplift": 0.9},
     [{"kind": "spline", "spline": "river", "points": "-3300 0; -1300 500; 700 -200; 3300 100", "width": 500.0, "soft": 200.0, "depth": 220.0,
       "grade": 0.0005, "strength": 1.0}],
     [{"kind": "detail", "cell": 3.75, "years": 10000.0}, _cliffs("gneiss", 7.0, 44.0), {"kind": "climate", "snow_line": 1000.0, "wind": 260.0}, _mat()])
_add("rocky_highlands", "Rocky highlands", "Heather hills with granite tors and boulder fields.", (192, 30.0), {**_LOW, "uplift": 0.5}, [],
     [_p("hybrid", 9.0, 180.0, octaves=6), _cliffs("granite", 3.0, 36.0), _mat({"rock": "granite"}, rock_slope=30.0), _rocks(5.0, 0.4, 0.3, 1.7)])
_add("river_plain", "River plain", "Level grassland with a winding river and gravel banks.", (192, 30.0), dict(_FLAT),
     [{"kind": "spline", "spline": "river", "points": "-2800 -200; -2000 400; -1200 -300; -300 350; 500 -350; 1400 300; 2800 -100", "width": 60.0,
       "soft": 90.0, "depth": 6.0, "grade": 0.0008, "strength": 0.9}],
     [_p("fbm", 1.6, 140.0, octaves=5), _mat({"sand": "scree"}, sand=2.0), _rocks(6.0, 0.25, 0.1, 0.7)])
_add("forest_floor", "Forest hills", "Soft wooded hills with mossy ground and half-buried rocks.", (128, 20.0), {**_LOW, "uplift": 0.3}, [],
     [_p("billow", 1.4, 22.0, octaves=4), _mat({"rock": "moss", "dirt": "grass"}, rock_slope=34.0), _rocks(4.0, 0.35, 0.2, 1.3)])
_add("slate_quarry", "Slate quarry", "Cut benches in dark slate.", (96, 20.0), {**_FLAT, "talus": 80.0},
     [_shape("crater", (0.0, 0.0), 560.0, 180.0, mode="pin", strength=0.9)],
     [{"kind": "strata", "spacing": 14.0, "amount": 0.95, "sharpness": 12.0, "warp": 1.0}, _cliffs("slate", 3.0, 38.0),
      _mat({"rock": "slate", "scree": "slate", "dirt": "slate"}, grass=0.3, rock_slope=36.0, dry=True), _rocks(4.0, 0.4, 0.2, 1.3)])


def names() -> tuple[str, ...]:
    return tuple(PRESETS)


def rocks_of(name: str) -> str | None:
    """The rock preset (rocks/presets.py) that suits what this terrain scatters, or None when it scatters nothing."""
    st = PRESETS[name]["stages"]
    if not any(s["kind"] == "scatter" for s in st):
        return None
    rock = next((s["rock"] for s in st if s["kind"] == "cliffs"), None) or next(
        ((s.get("surfaces") or {}).get("rock") for s in st if s["kind"] == "material"), None)
    return {"granite": "granite_boulder", "limestone": "limestone_boulder", "sandstone": "sandstone_boulder", "basalt": "basalt_boulder",
            "slate": "scree_stone", "gneiss": "gneiss_boulder", "tuff": "tuff_boulder", "moss": "mossy_boulder"}.get(rock or "", "granite_boulder")


def preset(name: str, seed: int = 1) -> Terrain:
    if name not in PRESETS:
        raise KeyError(f"unknown terrain preset {name!r} (one of {', '.join(PRESETS)})")
    p = copy.deepcopy(PRESETS[name])
    t = Terrain(dict(p["world"], seed=seed), p["macro"])
    for f in p["features"]:
        t = t.with_feature(f)
    for s in p["stages"]:
        t = t.with_stage(s)
    return t
