# SPDX-License-Identifier: GPL-3.0-or-later
"""Terrain presets: finished landscapes to start from and change (docs/TERRAIN.md "Presets").

Each is a full recipe (world, how it was worn, features, stages), so ``preset("alpine")`` is a ``Terrain``. ``like`` names the real place
it was put beside (latitude and longitude; scripts/terrain/preset_sheet.py draws the two next to each other).
"""

from __future__ import annotations

import copy

from .core import Terrain

PRESETS: dict[str, dict] = {}
GROUPS: dict[str, tuple[str, ...]] = {  # the Add menu's: every preset stands in one
    "Mountains": ("alpine", "granite_peaks", "glacial_valley", "snowfield", "karst_towers", "rocky_highlands"),
    "Hills and Plains": ("hills", "forest_floor", "alpine_meadow", "river_plain", "slate_quarry"),
    "Desert": ("canyon", "red_canyon", "mesas", "monument_buttes", "badlands", "dune_sea", "stony_desert", "salt_flat"),
    "Coast": ("tropical_island", "sea_cliffs", "fjord"),
    "Volcanic": ("volcanic_island", "shield_volcano", "lava_field"),
    "Planets": ("moon", "mars_plain", "impact_crater"),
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


def _colour(palette, **times):
    return {"kind": "colour", "palette": palette, "times": times}


def _climate(snow_line, wind=270.0, **kw):
    return {"kind": "climate", "snow_line": snow_line, "wind": wind, **kw}


def _river(points="", **kw):
    return {"kind": "river", "points": points, **kw}


def _ravines(wavelength, amplitude, octaves=3):
    return {"kind": "amplify", "wavelength": wavelength, "amplitude": amplitude, "octaves": octaves}


def _shape(shape, center, radius, height, **kw):
    return {"kind": "shape", "shape": shape, "center": center, "radius": radius, "height": height, "mode": "stamp", "ragged": 0.45, **kw}


def _range(points, height, width=500.0, soft=1500.0, gain=2.0):
    return {"kind": "spline", "spline": "ridge", "points": points, "height": height, "width": width, "soft": soft, "gain": gain}


def _add(name, label, help, world, worn, features, stages, like=None):
    PRESETS[name] = {"label": label, "help": help, "world": {"size": world[0], "cell": world[1]}, "macro": worn, "features": features,
                     "stages": stages, "like": like}


# how the land was made: high ranges, hills, and ground that hardly rises
_HIGH = {"uplift": 0.65, "erodibility": 0.11, "m": 0.65, "years": 5.0e6, "base_relief": 500.0, "uplift_scale": 7000.0, "uplift_variation": 1.0,
         "talus": 29.0, "cliff": 54.0, "beds": 260.0, "bed_contrast": 0.6, "dip": 0.22, "dip_direction": 235.0, "diffusion": 0.02, "gravel": 0.7, "rock_variation": 0.35,
         "floors": 80.0, "steps": 60}
_LOW = {"uplift": 0.14, "erodibility": 0.085, "m": 0.65, "years": 3.0e6, "base_relief": 120.0, "base_scale": 4000.0, "uplift_scale": 2600.0,
        "talus": 33.0, "diffusion": 0.02, "gravel": 0.4, "rock_variation": 0.2, "steps": 40}
_FLAT = {"uplift": 0.0, "years": 2.0e5, "base_relief": 14.0, "base_scale": 3000.0, "steps": 16, "talus": 33.0, "diffusion": 0.01, "erodibility": 0.5, "gravel": 0.5}
_DRY = {"lake_min_depth": 1000.0}  # no water stands in its hollows
# a high plain of level rock beds, cut from its edges
_BEDS = {"lake_min_depth": 8.0, "uplift": 0.0, "erodibility": 1.0, "m": 0.5, "years": 1.6e5, "base_relief": 16.0, "talus": 31.0, "cliff": 76.0, "beds": 70.0,
         "bed_contrast": 1.0, "dip": 0.004, "diffusion": 0.001, "gravel": 0.6, "steps": 50}
_RED = {"rock": "sandstone", "scree": "sand", "dirt": "sand"}
_NORMAL = (1025, 7.5)

_add("alpine", "Alpine Range", "Steep eroded mountains with sharp ridges, deep valleys, scree and snow on the tops.", (1025, 9.0),
     {**_HIGH, "uplift_scale": 5100.0, "cliff": 50.0, "base_scale": 8200.0, "m": 0.53, "years": 7.2e6, "diffusion": 0.028, "talus": 18.0, "gravel": 0.71}, [],
     [_ravines(90.0, 5.0), _climate(1150.0), _mat(grass_line=800.0, rock_slope=39.0), _colour("rockies")], (39.07, -106.99))
_add("hills", "Rolling Hills", "Low hills with many small valleys, smooth and green.", _NORMAL,
     {**_LOW, "diffusion": 0.015, "uplift": 0.3, "floors": 30.0, "uplift_scale": 7900.0, "uplift_variation": 0.9, "talus": 30.0, "base_scale": 5000.0, "gravel": 0.1, "m": 0.53, "years": 1500000.0, "base_relief": 500.0, "erodibility": 0.3}, [], [_mat(rock_slope=44.0, grass=1.4), _colour("forest", grass=(1.6, 1.7, 1.3))], (38.30, -80.60))
_add("canyon", "Canyon Lands", "A high plateau of level rock cut by a river canyon and its side canyons, in steps of cliff and slope.", (1025, 9.0),
     {**_BEDS, "years": 1.6e5, "m": 0.6, "beds": 110.0, "erodibility": 2.2},
     [_shape("plateau", (0.0, 0.0), 40000.0, 1420.0),
      {"kind": "spline", "spline": "river", "points": "-6200 -1500; -2600 300; 900 -600; 6200 1100", "width": 110.0, "soft": 400.0, "depth": 1180.0, "grade": 0.004}],
     [_river("-4600 -700; -2600 300; 900 -600; 4600 700", width=80.0, floor=130.0, side=120.0, slope=72.0, bends=0.15, bank=3.0, depth=6.0, old_bends=False), _ravines(60.0, 3.0), _mat({"rock": "sandstone"}, grass=0.35, rock_slope=33.0), _colour("canyon")], (36.10, -112.11))
_add("mesas", "Desert Mesas", "Flat-topped mesas and buttes with skirts of rubble over a sandy desert floor.", _NORMAL,
     {**_BEDS, "years": 1.0e5, "beds": 120.0, "talus": 32.0, "base_relief": 60.0, "cliff": 84.0, "diffusion": 0.001, "base_scale": 4400.0, "gravel": 1.0, "m": 0.4},
     [_shape("mesas", (0.0, 0.0), 9000.0, 330.0, cover=0.77, edge=0.02)],
     [_mat(_RED, grass=0.2, rock_slope=30.0, dry=True), _colour("red rock")], (38.47, -109.87))
_add("volcanic_island", "Volcanic Island", "A volcano out of the sea, its flanks cut by deep gullies.", _NORMAL,
     {**_FLAT, "years": 3.0e4, "steps": 40, "talus": 38.0, "rain_shadow": 0.7, "wind": 230.0, "rain_variation": 0.3, "base_relief": 60.0, "cliff": 58.0, "erodibility": 0.75, "lake_min_depth": 8.0, "lake_fill": 0.0, "gravel": 0.2},
     [_shape("volcano", (100.0, -100.0), 4600.0, 1500.0, caldera=0.13, ragged=0.5)],
     [_ravines(80.0, 3.0), {"kind": "sea", "level": 130.0, "cliffs": 70.0, "deepest": 90.0}, _mat({"rock": "basalt", "scree": "basalt"}, rock_slope=42.0, grass=1.3, grass_line=850.0, sunburn=0.0),
      _colour("coast", grass=(1.0, 1.25, 0.8), rock=(0.45, 0.45, 0.5), scree=(0.45, 0.45, 0.5))], (54.76, -163.97))
_add("granite_peaks", "Granite Peaks", "Bare granite walls and towers above scree, with snow in the high hollows.", _NORMAL,
     {**_HIGH, "talus": 20.0, "cliff": 50.0, "beds": 340.0, "dip": 0.12, "bed_contrast": 0.8, "uplift": 0.7, "erodibility": 0.13, "diffusion": 0.035, "m": 0.51, "base_scale": 8200.0, "uplift_scale": 6100.0, "years": 3.2e6, "gravel": 0.89, "base_relief": 440.0}, [],
     [_ravines(70.0, 5.0), _cliffs("granite", 9.0, 40.0),
      _climate(1500.0, 250.0), _mat({"rock": "granite"}, grass_line=750.0, rock_slope=48.0), _colour("rockies", rock=(0.95, 1.05, 1.2)), _rocks(9.0, 0.4, 0.5, 2.2, "scree")], (42.76, -109.21))
_add("snowfield", "Snowfields", "Smooth snow over a high plateau with rock ribs showing through.", _NORMAL,
     {**_LOW, **_DRY, "uplift": 0.25, "erodibility": 0.05, "base_relief": 4800.0, "diffusion": 0.02, "m": 0.5, "base_scale": 9000.0, "uplift_scale": 7000.0, "gravel": 0.6, "talus": 42.0, "cliff": 50.0, "years": 1.0e6}, [],
     [_p("ripples", 0.12, 3.0, angle=30.0), _cliffs("gneiss", 4.0, 44.0), _climate(-400.0, snow_slope=40.0), _mat(), _colour("rockies")], (48.78, -121.80))
_add("glacial_valley", "Glacial Valley", "A wide flat-floored valley between steep walls, with a winding river and lakes.", (1025, 9.0),
     {**_HIGH, "talus": 32.0, "uplift": 0.24, "cliff": 60.0, "bed_contrast": 0.8, "beds": 500.0, "dip": 0.05, "m": 0.52, "erodibility": 0.11},
     [{"kind": "spline", "spline": "river", "points": "-6500 -900; -2400 500; 1500 -400; 6500 600", "width": 200.0, "soft": 300.0, "depth": 500.0, "grade": 0.01}],
     [_river("-4550 -300; -2400 500; 1500 -400; 4550 300", width=36.0, floor=1000.0, side=250.0, slope=60.0, bends=0.35, bank=1.5, old_bends=False), _ravines(90.0, 4.0), _cliffs("gneiss", 5.0, 44.0),
      _climate(1300.0), _mat(grass_line=700.0, rock_slope=50.0), _colour("rockies"), _rocks(14.0, 0.35, 0.4, 2.0)], (37.74, -119.58))
_add("alpine_meadow", "Alpine Meadow", "Grass slopes dotted with boulders under rocky crests.", (1025, 5.0),
     {**_LOW, "uplift": 0.3, "erodibility": 0.24, "base_relief": 2200.0, "diffusion": 0.008, "talus": 34.0, "m": 0.5, "base_scale": 7000.0, "gravel": 0.8, "years": 8.0e5, "uplift_scale": 5000.0}, [],
     [_cliffs("limestone", 3.0, 40.0), _mat({"rock": "limestone"}, rock_slope=40.0, grass=1.4), _colour("rockies", grass=(1.7, 1.8, 1.2)), _rocks(8.0, 0.3, 0.3, 1.6)], (39.68, -105.90))
_add("karst_towers", "Karst Towers", "Steep limestone towers standing out of a green plain with a slow river.", (1025, 5.0),
     {**_FLAT, "years": 6.0e4, "talus": 74.0, "cliff": 82.0, "beds": 60.0, "bed_contrast": 0.4, "erodibility": 0.075, "m": 0.3, "lake_min_depth": 100.0, "base_relief": 170.0, "base_scale": 900.0},
     [_shape("mesa", c, r, h, edge=0.75, ragged=0.7) for c, r, h in (
         ((-1700, 1200), 330.0, 260.0), ((-1050, 420), 240.0, 210.0), ((-300, 1300), 290.0, 290.0), ((250, -250), 340.0, 270.0), ((820, 820), 230.0, 220.0),
         ((1500, -600), 310.0, 250.0), ((-900, -1000), 270.0, 235.0), ((560, -1500), 300.0, 280.0), ((1900, 1050), 260.0, 200.0), ((-2150, -450), 280.0, 220.0),
         ((-1500, -1850), 330.0, 260.0), ((1350, 1900), 300.0, 270.0), ((-700, 2050), 240.0, 210.0), ((2150, -1850), 280.0, 240.0), ((-250, -650), 150.0, 150.0))],
     [_river("-2560 -900; -1500 -450; -500 250; 600 280; 1200 200; 2560 500", width=55.0, floor=150.0, side=120.0, slope=78.0, bends=0.25, old_bends=False, bank=1.0, depth=3.0),
      _cliffs("limestone", 5.0, 48.0, ledges=0.7), _mat({"rock": "limestone"}, rock_slope=50.0, grass=1.5), _colour("forest", grass=(1.5, 1.7, 1.2), rock=(8.0, 7.6, 7.0), scree=(7.0, 6.8, 6.4)), _rocks(12.0, 0.25, 0.4, 1.8)], (18.42, -66.65))
_add("dune_sea", "Dune Sea", "Endless wind-blown dunes with sharp crests and small ripples.", (513, 7.5), {**_FLAT, **_DRY, "base_relief": 220.0}, [],
     [_p("dunes", 42.0, 340.0, stretch=(1.0, 2.2), angle=20.0, distortion=0.15), _p("dunes", 9.0, 95.0, stretch=(1.0, 2.0), angle=38.0, seed=3),
      _p("ripples", 0.035, 0.45, angle=20.0, distortion=0.3), _mat({"dirt": "sand", "scree": "sand", "grass": "sand", "rock": "sand"}, sand=1.0, grass=0.0, rock_slope=60.0, dry=True),
      _colour("red sand", rock=(1.15, 1.1, 1.0), scree=(1.2, 1.2, 1.2))], (37.77, -105.55))
_add("stony_desert", "Stony Desert", "A flat desert floor covered in stones, with dry washes and low rock ledges.", (1025, 4.0),
     {**_BEDS, **_DRY, "beds": 18.0, "years": 3.0e5, "base_relief": 300.0, "base_scale": 2600.0, "erodibility": 1.6, "talus": 28.0, "diffusion": 0.001, "gravel": 0.4, "m": 0.5, "cliff": 76.0}, [{"kind": "spline", "spline": "river", "points": "-3000 -1900; -900 -700; 300 500; 2600 1500", "width": 50.0, "soft": 60.0, "depth": 42.0, "grade": 0.004}],
     [_cliffs("sandstone", 1.6, 34.0), _mat(_RED, grass=0.25, rock_slope=26.0, dry=True), _colour("red rock"), _rocks(1.6, 0.5, 0.05, 0.5)], (38.70, -110.15))
_add("badlands", "Badlands", "Soft layered clay cut into a maze of gullies and fins.", (1025, 3.0),
     {**_LOW, **_DRY, "uplift": 0.0, "erodibility": 8.0, "m": 0.6, "years": 40000.0, "base_relief": 24.0, "talus": 50.0, "cliff": 70.0, "beds": 11.0, "bed_contrast": 0.55, "diffusion": 0.0002,
      "gravel": 0.36, "floors": 1.0, "rock_variation": 0.0, "steps": 50},
     [_shape("mesas", (0.0, 0.0), 1700.0, 145.0, cover=0.62, edge=0.1, seed=2)],
     [_ravines(26.0, 3.5), {"kind": "strata", "spacing": 5.0, "amount": 0.2, "sharpness": 3.0, "warp": 1.0}, _mat({"rock": "tuff", "scree": "tuff"}, grass=0.3, rock_slope=9.0, dry=True), _colour("badlands")],
     (43.76, -101.95))
_add("red_canyon", "Red Rock Canyon", "Tall sandstone walls in steps down to a winding river.", (1025, 6.0),
     {**_BEDS, "beds": 73.0, "years": 1.1e5, "cliff": 76.0, "erodibility": 3.0, "base_relief": 13.0, "gravel": 0.63, "base_scale": 8000.0, "diffusion": 0.001, "m": 0.5},
     [_shape("plateau", (0.0, 0.0), 40000.0, 420.0),
      {"kind": "spline", "spline": "river", "points": "-4200 900; -2100 -500; -300 700; 1500 -700; 4200 500", "width": 260.0, "soft": 180.0, "depth": 300.0, "grade": 0.002}],
     [_river("-3070 150; -2100 -500; -300 700; 1500 -700; 3070 80", width=34.0, floor=130.0, side=90.0, bends=0.35, bank=1.5),
      _cliffs("sandstone", 18.0, 44.0), _ravines(40.0, 2.0), _mat(_RED, grass=0.3, rock_slope=34.0), _colour("red rock"), _rocks(9.0, 0.35, 0.4, 2.5, "scree")], (38.20, -109.90))
_add("monument_buttes", "Monument Buttes", "Lone sandstone buttes and spires over red sand.", _NORMAL,
     {**_BEDS, "years": 3.0e4, "beds": 160.0, "cliff": 84.0, "talus": 24.0, "base_relief": 26.0, "base_scale": 7000.0, "erodibility": 1.8, "gravel": 0.71},
     [_shape("mesas", (0.0, 0.0), 7000.0, 360.0, cover=0.26, edge=0.01)],
     [_cliffs("sandstone", 14.0, 46.0), _p("dunes", 1.6, 55.0, stretch=(1.0, 2.0)), _mat(_RED, grass=0.15, rock_slope=32.0, dry=True), _colour("red sand"), _rocks(10.0, 0.25, 0.3, 1.8)], (36.96, -110.08))
_add("salt_flat", "Salt Flat", "A dead-level pan of cracked crust with bare ranges at its edge.", _NORMAL,
     {**_FLAT, **_DRY, "base_relief": 1.0, "uplift": 0.0, "years": 2.0e5, "steps": 40, "gravel": 0.8, "talus": 38.0, "erodibility": 0.25},
     [_range("-4600 3300; -1200 3000; 1800 3500; 4600 3000", 720.0, 500.0, 1900.0), _range("3500 -4600; 3300 -2400; 4200 -300", 460.0, 300.0, 1500.0)],
     [_p("fbm", 0.035, 2.6, basis="crackle", octaves=1, distortion=0.25), _mat({"dirt": "marble", "sand": "marble", "grass": "marble"}, grass=0.0, dry=True), _colour("dunes", dirt=(1.8, 1.8, 2.0), sand=(1.3, 1.35, 1.5), rock=(0.6, 0.55, 0.55), scree=(0.7, 0.66, 0.65))], (40.83, -113.93))
_add("shield_volcano", "Shield Volcano", "A broad, low volcano of dark lava with a wide crater.", (1025, 9.0), {**_FLAT, **_DRY, "years": 3.0e4},
     [_shape("volcano", (0.0, 0.0), 4600.0, 690.0, caldera=0.2, ragged=0.25), _shape("crater", (-150.0, 50.0), 900.0, 170.0, ragged=0.15),
      _shape("crater", (1100.0, -1300.0), 260.0, 80.0, ragged=0.1), _shape("crater", (1500.0, -1900.0), 190.0, 60.0, ragged=0.1)],  # and two pits down the side
     [_p("ridged_multi", 2.0, 70.0, octaves=6, stretch=(1.0, 1.6)), _cliffs("basalt", 3.0, 40.0),
      _mat({"rock": "basalt", "scree": "basalt", "dirt": "basalt"}, grass=0.25, sand=0.0, rock_slope=24.0, dry=True), _colour("lava"), _rocks(6.0, 0.35, 0.2, 1.4)], (19.47, -155.59))
_add("lava_field", "Lava Field", "New black lava: a row of cinder cones, and flows that end in steep broken fronts.", (513, 5.0), {**_FLAT, **_DRY, "years": 1.0e3, "steps": 4, "base_relief": 90.0},
     # a crack in the ground with its row of cinder cones, a low shield, and flows that end in steep fronts, one over another
     [_shape("volcano", (820.0, 520.0), 1050.0, 100.0, caldera=0.06, ragged=0.35),
      *(_shape("volcano", c, r, h, caldera=0.32, ragged=0.2) for c, r, h in (
          ((-640.0, 760.0), 230.0, 90.0), ((-300.0, 330.0), 300.0, 135.0), ((-10.0, 40.0), 190.0, 76.0), ((110.0, -130.0), 90.0, 30.0), ((190.0, -260.0), 70.0, 20.0),
          ((270.0, -400.0), 100.0, 34.0), ((380.0, -540.0), 60.0, 16.0), ((460.0, -660.0), 80.0, 22.0), ((-600.0, -560.0), 270.0, 112.0))),
      _shape("mesas", (0.0, 0.0), 2600.0, 14.0, cover=0.45, edge=0.01), _shape("mesas", (400.0, -300.0), 1500.0, 9.0, cover=0.4, edge=0.01)],
     [_p("billow", 4.0, 200.0, octaves=6, dimension=0.8), _p("marble", 0.5, 7.0, octaves=4, distortion=1.0, sharp=2.0),
      _cliffs("basalt", 1.5, 38.0), _mat({"rock": "basalt", "scree": "basalt", "dirt": "basalt", "sand": "basalt"}, grass=0.1, rock_slope=18.0, dry=True),
      _colour("lava", rock=(3.2, 1.5, 1.2), scree=(2.4, 1.3, 1.1), sand=(1.4, 1.4, 1.7)), _rocks(3.0, 0.4, 0.15, 0.9)], (43.44, -113.55))
_add("impact_crater", "Impact Crater", "A fresh crater with a raised rim, gullied walls and thrown-out blocks.", (1025, 5.0),
     {**_FLAT, "years": 4.0e3, "steps": 12, "gravel": 0.0, "lake_fill": 0.0, **_DRY, "talus": 38.0, "beds": 40.0, "bed_contrast": 0.6, "cliff": 55.0, "base_relief": 30.0},
     [_shape("crater", (0.0, 0.0), 620.0, 170.0, ragged=0.16)],
     [_cliffs("gneiss", 4.0, 40.0), _mat(grass=0.2, dry=True), _colour("canyon"), _rocks(9.0, 0.4, 0.3, 2.6)], (35.03, -111.02))
_add("moon", "Moon Surface", "Gray dust with craters of every size.", (769, 5.0), {**_FLAT, **_DRY, "years": 0.0, "steps": 1},
     [_shape("crater", c, r, 0.2 * r, ragged=0.12) for c, r in (((-700.0, 500.0), 420.0), ((500.0, -300.0), 260.0), ((900.0, 900.0), 330.0), ((-300.0, -900.0), 180.0),
                                                   ((100.0, 300.0), 110.0), ((-1100.0, -300.0), 140.0), ((600.0, 400.0), 80.0), ((-200.0, -200.0), 60.0))],
     [_p("fbm", 4.0, 150.0, octaves=6, dimension=1.2), _p("fbm", 0.8, 14.0, basis="voronoi_f1", octaves=3, highest=0.25),
      _mat({"dirt": "grey rock", "grass": "grey rock", "sand": "grey rock"}, grass=0.0, sand=0.0, dry=True), _colour("as scanned", dirt=(0.33, 0.38, 0.46), rock=(0.42, 0.48, 0.58), scree=(0.6, 0.66, 0.76)),
      _rocks(5.0, 0.3, 0.1, 0.9)])
_add("mars_plain", "Mars Plain", "Rusty dust, low dunes, an old crater and a worn mesa.", _NORMAL, {**_BEDS, **_DRY, "years": 5.0e4, "beds": 40.0, "base_relief": 40.0},
     [_shape("crater", (1500.0, 1000.0), 900.0, 150.0, ragged=0.2), _shape("mesa", (-1700.0, 1100.0), 900.0, 170.0, edge=0.2, ragged=0.8)],
     [_p("dunes", 0.9, 26.0, stretch=(1.0, 1.8)), _cliffs("sandstone", 3.0, 38.0), _mat({"rock": "sandstone", "dirt": "sand", "grass": "sand"}, grass=0.0, dry=True),
      _colour("red sand", dirt=(0.95, 0.75, 1.0), sand=(0.95, 0.78, 1.0), scree=(0.8, 0.65, 0.9), rock=(0.65, 0.55, 0.8)), _rocks(2.2, 0.45, 0.06, 0.6)])
_add("tropical_island", "Tropical Island", "A green island with steep ridges, bays and sand at the shore.", (1025, 6.0),
     {**_FLAT, "years": 5.2e5, "steps": 50, "uplift": 0.4, "uplift_variation": 0.6, "uplift_scale": 1200.0, "erodibility": 0.09, "talus": 24.0, "base_relief": 40.0, "m": 0.57, "rain_shadow": 0.4, "gravel": 0.73, "base_scale": 5000.0, "diffusion": 0.0073},
     [_shape("island", (0.0, 0.0), 2700.0, 290.0, ragged=0.85)],
     [_ravines(60.0, 1.5), {"kind": "sea", "level": 215.0, "cliffs": 30.0, "beach": 60.0, "shelf": 0.06, "deepest": 40.0}, _cliffs("basalt", 3.5, 48.0),
      _mat({"rock": "basalt"}, rock_slope=50.0, grass=1.6), _colour("forest", grass=(1.4, 1.9, 0.9), rock=(3.0, 2.8, 2.6)), _rocks(10.0, 0.25, 0.3, 1.4)], (18.34, -64.73))
_add("sea_cliffs", "Sea Cliffs", "Grassy headlands that end in high cliffs, with beaches in the bays between.", (1025, 4.0),
     {**_LOW, "uplift": 0.08, "erodibility": 0.15, "years": 3.0e6, "base_relief": 160.0, "uplift_scale": 2500.0, "diffusion": 0.003, "gravel": 0.3, "talus": 34.0},
     [_shape("plateau", (0.0, 3000.0), 3300.0, 900.0, edge=0.12, ragged=0.6)],
     [{"kind": "sea", "coast": "-3000 -500; -1500 -800; -500 -350; 500 -900; 1500 -500; 3000 -750", "level": 45.0, "cliffs": 170.0, "steep": 78.0, "beach": 55.0, "deepest": 45.0}, _cliffs("limestone", 5.0, 42.0, depth=0.8),
      _mat({"rock": "limestone"}, rock_slope=42.0, grass=1.6), _colour("coast", grass=(1.7, 1.7, 1.3)), _rocks(7.0, 0.3, 0.3, 1.9)], (36.33, -121.88))
_add("fjord", "Fjord", "A deep arm of the sea between sheer walls, with side valleys that hang above it.", (1025, 9.0),
     {**_HIGH, "talus": 26.0, "uplift": 0.4, "cliff": 56.0, "beds": 420.0, "floors": 20.0},
     [{"kind": "spline", "spline": "river", "points": "-6500 0; -2500 900; 1200 -500; 6500 300", "width": 900.0, "soft": 700.0, "depth": 750.0, "grade": 0.002}],
     [{"kind": "sea", "level": -430.0, "cliffs": 10.0, "beach": 20.0, "shelf": 0.5, "deepest": 250.0}, _ravines(90.0, 5.0), _cliffs("gneiss", 7.0, 46.0),
      _climate(1100.0, 260.0), _mat(rock_slope=56.0, grass_line=350.0, grass=1.3), _colour("rockies")], (59.90, -149.62))
_add("rocky_highlands", "Rocky Highlands", "Heather hills with granite tors and boulder fields.", (1025, 6.0), {**_LOW, "uplift": 0.3, "erodibility": 0.25, "base_relief": 5000.0, "lake_fill": 0.05, "years": 8.0e5, "m": 0.5, "base_scale": 6500.0, "diffusion": 0.03, "talus": 38.0, "gravel": 0.6, "uplift_scale": 5000.0}, [],
     [_p("hybrid", 7.0, 180.0, octaves=6), _cliffs("granite", 3.0, 36.0), _mat({"rock": "granite"}, rock_slope=34.0), _colour("coast", grass=(2.4, 1.7, 1.2)), _rocks(5.0, 0.4, 0.3, 1.7)], (44.27, -71.30))
_add("river_plain", "River Plain", "Level grassland with a winding river, old bends beside it and gravel banks.", _NORMAL, {**_FLAT, "base_relief": 180.0, "base_scale": 5000.0, "years": 5.0e5, "lake_min_depth": 100.0},
     [], [_river("-3900 -200; -1700 500; 900 -500; 3900 200", width=60.0, floor=1500.0, side=700.0, bends=0.65, bank=1.6, depth=3.0, seed=3),
          _p("fbm", 0.5, 90.0, octaves=5), _mat({"sand": "scree"}, sand=1.3, grass=1.5), _colour("prairie", grass=(0.5, 0.62, 0.42)), _rocks(6.0, 0.25, 0.1, 0.7)], (48.18, -106.55))
_add("forest_floor", "Forest Hills", "Soft wooded hills with mossy ground, streams and half-buried rocks.", (1025, 3.0), {**_LOW, "uplift": 0.45, "erodibility": 0.4, "m": 0.53, "base_relief": 500.0, "uplift_scale": 2500.0, "diffusion": 0.01, "base_scale": 3500.0, "talus": 33.0, "years": 4.0e6, "gravel": 0.15}, [],
     [_river(source="land", width=9.0, depth=0.6, bank=0.5, least=0.4, count=5), _p("billow", 0.9, 22.0, octaves=4), _mat({"rock": "moss", "dirt": "grass"}, rock_slope=38.0, grass=1.6),
      _colour("forest", grass=(1.3, 1.35, 1.0)), _rocks(4.0, 0.35, 0.2, 1.3)], (35.60, -83.50))
_add("slate_quarry", "Slate Quarry", "Cut benches in dark slate.", (513, 3.75), {**_FLAT, **_DRY, "years": 0.0, "steps": 1, "base_relief": 370.0, "base_scale": 1300.0},
     [_shape("crater", (0.0, 0.0), 560.0, 180.0, ragged=0.3)],
     [{"kind": "strata", "spacing": 14.0, "amount": 0.95, "sharpness": 12.0, "warp": 1.0}, _cliffs("slate", 3.0, 38.0),
      _mat({"rock": "slate", "scree": "slate", "dirt": "slate"}, grass=0.3, rock_slope=36.0, dry=True), _rocks(4.0, 0.4, 0.2, 1.3)], (46.018, -112.512))


def names() -> tuple[str, ...]:
    return tuple(PRESETS)


def rocks_of(name: str) -> str | None:
    """The rock preset (rocks/presets.py) that suits what this terrain scatters, or None when it scatters nothing."""
    return rocks_for(PRESETS[name]["stages"])


def rocks_for(stages) -> str | None:
    """The rock preset that suits a land with these ``stages``, or None when no loose rock lies on it."""
    if not any(s["kind"] in ("scatter", "cliffs") for s in stages):
        return None
    rock = next((s["rock"] for s in stages if s["kind"] == "cliffs"), None) or next(
        ((s.get("surfaces") or {}).get("rock") for s in stages if s["kind"] == "material"), None)
    return {"granite": "granite_boulder", "limestone": "limestone_boulder", "sandstone": "sandstone_boulder", "basalt": "basalt_boulder",
            "slate": "scree_stone", "gneiss": "gneiss_boulder", "tuff": "tuff_boulder", "moss": "mossy_boulder"}.get(rock or "", "granite_boulder")


def preset(name: str, seed: int = 1) -> Terrain:
    if name not in PRESETS:
        raise KeyError(f"unknown terrain preset {name!r} (one of {', '.join(PRESETS)})")
    p = copy.deepcopy(PRESETS[name])
    for s in p["features"] + p["stages"]:  # another seed: other outlines, bends and bays too
        if s["kind"] in ("shape", "river", "sea") and seed != 1:
            s["seed"] = int(s.get("seed", 0 if s["kind"] == "shape" else 1)) + int(seed) - 1
    t = Terrain(dict(p["world"], seed=seed), p["macro"])
    for f in p["features"]:
        t = t.with_feature(f)
    for s in p["stages"]:
        t = t.with_stage(s)
    return t
