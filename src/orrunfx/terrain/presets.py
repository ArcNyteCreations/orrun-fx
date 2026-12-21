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


def names() -> tuple[str, ...]:
    return tuple(PRESETS)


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
