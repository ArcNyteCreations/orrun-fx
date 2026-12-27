# SPDX-License-Identifier: GPL-3.0-or-later
"""A finished terrain recipe as nodes whose every setting can be changed (docs/TERRAIN.md "Starting from a landform").

``nodes_of(terrain)`` turns a :class:`~orrunfx.terrain.core.Terrain` into the Terrain nodes that make it, first to last;
``put(graph, terrain, ...)`` adds them, wired, to a graph.
"""

from __future__ import annotations

from ..terrain.core import MATERIALS, Terrain
from ..terrain.erosion import START

STAGE_NODES = {"erode": "terrain_erode", "place": "terrain_place", "amplify": "terrain_amplify", "strata": "terrain_strata", "pattern": "terrain_noise",
               "image": "terrain_image", "sculpt": "terrain_sculpt", "river": "terrain_river", "sea": "terrain_sea", "climate": "terrain_climate",
               "material": "terrain_material", "scatter": "terrain_scatter", "cliffs": "terrain_cliffs", "colour": "terrain_colour"}
NAMES = {"terrain_macro": "land", "terrain_amplify": "ravines", "terrain_strata": "rock_layers", "terrain_noise": "pattern", "terrain_river": "river", "terrain_sea": "sea",
         "terrain_climate": "snow_and_rain", "terrain_material": "ground_cover", "terrain_colour": "colours", "terrain_scatter": "stones", "terrain_cliffs": "cliffs",
         "terrain_erode": "erosion", "terrain_sculpt": "shaped_by_hand", "terrain_place": "real_place", "terrain_image": "height_picture"}
ACROSS, DOWN = 200.0, 110.0  # between nodes in the graph


def _wide(v) -> list[float]:
    return [float(a) for a in v][:2] + [0.0]


def _params(t: Terrain, s: dict) -> dict:
    """The settings of the node that makes stage ``s``."""
    p = {k: v for k, v in s.items() if k not in ("kind", "mask", "map", "stamp")}
    kind = s["kind"]
    if kind == "material":
        for m, surface in p.pop("surfaces", {}).items():
            p[f"{m}_is"] = surface
        climate = next((c for c in reversed(t.stages) if c["kind"] == "climate"), None)  # what it follows when nothing is said
        p.setdefault("rock_slope", float(t.macro_params.get("talus", 38.0)) + 2.0)
        p.setdefault("grass_line", 1e4 if climate is None else float(climate.get("snow_line", 2200.0)) - 300.0)
    elif kind == "scatter":
        lo, hi = p.pop("scale")
        p |= {"scale_min": lo, "scale_max": hi, "material": p.get("material") or "any"}
    elif kind == "colour":
        p = {"palette": p["palette"], **{m: [float(a) for a in v] for m, v in p.get("times", {}).items() if m in MATERIALS}}
    elif kind == "place":
        p["lift"] = -float(p.get("lift", 0.0))
    if "center" in p:
        p["center"] = _wide(p["center"])
    if kind == "pattern":
        p |= {k: [*p[k][:2], 1.0 if k == "stretch" else 0.0] for k in ("move", "stretch") if k in p}
    return p


def nodes_of(t: Terrain) -> tuple[tuple[str, dict], list[tuple[str, dict]], list[tuple[str, dict]]]:
    """(the land node, its features, the stages after it), each a node type and its settings."""
    land = {**{k: t.world[k] for k in ("seed", "size", "cell")}, **{k: v for k, v in t.macro_params.items() if k in START}}
    features = []
    for f in t.features:
        p = {k: v for k, v in f.items() if k != "kind"}
        if f["kind"] == "shape":
            p = {"edge": 0.35 if p["shape"] == "plateau" else 0.08, "ragged": 0.0, "strength": 1.0, **p, "center": _wide(p["center"])}
        features.append(("terrain_" + f["kind"], p))
    return ("terrain_macro", land), features, [(STAGE_NODES[s["kind"]], _params(t, s)) for s in t.stages]


def put(g, t: Terrain, pos=(0.0, 0.0)) -> tuple[str, str]:
    """Add the nodes that make ``t``. Returns (the land node, the last node)."""
    x, y = float(pos[0]), float(pos[1])
    (kind, p), features, stages = nodes_of(t)
    land = last = g.add_node(kind, g.unique_id(NAMES[kind]), p, pos=[x, y])
    for i, (kind, p) in enumerate(features):
        name = str(p.get("shape") or {"ridge": "range", "river": "valley"}.get(p.get("spline"), "feature"))
        n = g.add_node(kind, g.unique_id(name), p, pos=[x - ACROSS, y + i * DOWN])
        g.connect(n, "feature", land, "features")
    for kind, p in stages:
        x += ACROSS
        n = g.add_node(kind, g.unique_id(NAMES[kind]), p, pos=[x, y])
        g.connect(last, "terrain", n, "terrain")
        last = n
    return land, last
