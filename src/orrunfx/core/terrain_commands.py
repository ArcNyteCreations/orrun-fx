# SPDX-License-Identifier: GPL-3.0-or-later
"""The terrain generator for agents, scripts and the Terrain board's Build panel (docs/TERRAIN.md).

``terrain_info`` says which terrain the scene shows and what it is; ``terrain_preview`` writes its map pictures;
``terrain_build`` bakes a tile of it into a field model (a Terrain Surface node, displayed), one undo step;
``terrain_start`` lays a new land from a landform or a real place, as nodes whose every setting can be changed; ``terrain_draw``
shapes and paints it by hand (one stroke, one undo step); ``terrain_add`` puts the sea, water, erosion or another part on it, ``terrain_remove`` takes a part away;
``terrain_export`` writes tiles with shared edges as EXR / PNG16 / OBJ / USD plus metadata. The terrain is the one
the board shows: what feeds a To Field Model node, else the end of the last terrain chain (``node`` picks another).
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

import numpy as np

TERRAIN_COMMANDS = ("terrain_info", "terrain_preview", "terrain_build", "terrain_export", "terrain_follow_view", "terrain_lay", "terrain_start", "terrain_draw", "terrain_add", "terrain_remove")
TERRAIN_READS = ("terrain_info", "terrain_preview", "terrain_export")  # change nothing in the scene
FOLLOW_NODE = "terrain_follow_camera"
ACROSS = 1024  # cells across a whole land when it is first laid
BUILD_NODE = "terrain_build"  # the node terrain_build makes (and then updates)
TILE_SIZES = (128.0, 256.0, 512.0, 1024.0, 2048.0)  # Build panel choices, metres
NEAR_DETAIL = (0.5, 1.0, 2.0, 4.0, 8.0)  # Build panel choices: the brick cell near the camera, metres
FORMATS = ("exr", "png", "obj", "usd")
SCULPT = ("raise", "lower", "smooth", "flatten")
LINES = ("river", "range", "valley", "coast")
ADDS = {"sea": "terrain_sea", "erosion": "terrain_erode", "ravines": "terrain_amplify", "rock layers": "terrain_strata", "rivers": "terrain_river", "snow line": "terrain_climate",
        "colours": "terrain_colour", "cliffs": "terrain_cliffs", "pattern": "terrain_noise", "water": "terrain_water"}
ONCE = ("sea", "snow line", "colours", "water")
KEPT = ("terrain_sculpt", "terrain_cover", "terrain_snow")  # work of the hand: it stays when another land is laid under it


def chain(g) -> list[str]:
    """The nodes the shown terrain comes from, first to last. ``g``: a node graph."""
    from ..terrain.watch import shown_node

    out, at = [], shown_node(g.data)
    while at is not None and at not in out:
        out.insert(0, at)
        at = next((ln["from"] for ln in g.links if ln["to"] == at and ln["in"] == "terrain"), None)
    return out


def _after(g, nid: str, new: str) -> None:
    """Put node ``new`` between ``nid`` and everything that reads its terrain."""
    for ln in [ln for ln in g.links if ln["from"] == nid and ln["out"] == "terrain" and ln["to"] != new and g.nodes[ln["to"]]["type"] != "own_map"]:
        g.disconnect(nid, "terrain", ln["to"], ln["in"])
        g.connect(new, "terrain", ln["to"], ln["in"])
    g.connect(nid, "terrain", new, "terrain")
    if g.data.get("display") == nid:
        g.set_flag(new, "display", True)


def _beside(g, nid: str, dx: float = 110.0, dy: float = 90.0) -> list[float]:
    x, y = g.nodes[nid].get("pos", [0.0, 0.0])
    return [x + dx, y + dy]


def _lay(g, nid: str, what: str, label: str, settings: dict | None) -> dict:
    from .plant_commands import _free

    made = {"map": _free(g, label), "node": ""}
    g.add_node("own_map", made["map"], {"name": label, "join": "strongest"}, pos=_beside(g, nid, 0.0, 160.0))
    made["node"] = _free(g, f"{label} on land")
    own = {} if what == "snow" else {"material": what}
    g.add_node("terrain_snow" if what == "snow" else "terrain_cover", made["node"], {**own, **(settings or {})}, pos=_beside(g, nid))
    _after(g, nid, made["node"])
    g.connect(made["map"], "map", made["node"], "map")
    return made


def _line_text(points) -> str:
    return "; ".join(f"{float(q[0]):.2f} {float(q[1]):.2f}" for q in points)


def _shore(t, P, flip: bool | None = None) -> tuple[bool, float]:
    """Whether the sea lies left of a drawn shore (on the side where the land is lower), and a level for it that leaves the land behind it, and
    the rivers there, above water."""
    from ..terrain.shapes import Path, densify

    q = np.asarray(P, float)
    x0, y0, x1, y1 = t.extent()
    X, Y = np.meshgrid(np.linspace(x0, x1, 49), np.linspace(y0, y1, 49))
    d, _s, left = Path(densify(q, max(float(np.ptp(q, axis=0).max()) / 100.0, 1.0))).side(X, Y)
    near = d < 0.25 * (x1 - x0)
    got = t.draft().sample(X, Y)
    h = got["height"]
    a, b = h[near & (left > 0)], h[near & (left < 0)]
    flip = bool(len(a) and len(b) and a.mean() < b.mean()) if flip is None else flip
    level = float(np.percentile(t.draft().sample(q[:, 0], q[:, 1])["height"], 40))
    land = (left < 0) if flip else (left > 0)
    if land.any():
        level = min(level, float(np.percentile(h[land], 8)))
    for s in t.stages:
        if s["kind"] == "river" and s.get("points"):
            r = np.array([[float(v) for v in p.split()] for p in str(s["points"]).split(";")])
            r = densify(r, max(0.25 * float(s["width"]), 1.0))
            r = r[(r[:, 0] > x0) & (r[:, 0] < x1) & (r[:, 1] > y0) & (r[:, 1] < y1)]
            if len(r):
                w = t.draft().sample(r[:, 0], r[:, 1])["water"]
                w = w[np.isfinite(w)]
                level = min(level, float(w.min()) - 0.3) if len(w) else level
    return flip, round(level, 1)


def _across_the_mouth(t) -> tuple[list | None, bool]:
    """A shore for a land with a drawn river: across its lower end, so that the river runs into the sea; and whether that
    lies left of it."""
    s = next((s for s in reversed(t.stages) if s["kind"] == "river" and s.get("points")), None)
    if s is None:
        return None, False
    x0, y0, x1, y1 = t.extent()
    ex, ey = (float(v) for v in str(s["points"]).split(";")[-1].split())
    wide = x1 - x0
    side = int(np.argmin([ex - x0, x1 - ex, ey - y0, y1 - ey]))
    along = np.linspace(-0.05, 1.05, 7)
    into = wide * (0.22 + 0.03 * np.sin(np.arange(7) * 2.1))
    at = [x0 + into, x1 - into, y0 + into, y1 - into][side]
    # going up the map the left is west, going right it is north
    return [[float(a), float(y0 + v * wide)] if side < 2 else [float(x0 + v * wide), float(a)] for a, v in zip(at, along, strict=True)], side in (0, 3)


def _water(g, end: str, settings: dict) -> dict:
    """The land's water surface with a water look, shown beside the ground."""
    x, y = _beside(g, end, 220.0, 220.0)
    ids = {}
    for name, kind, p, dx, dy in (("surface", "terrain_water", settings, 0.0, 0.0), ("place", "look_place", {}, -440.0, 140.0),
                                  ("ripples", "value_noise", {"scale": 0.8, "detail": 5.0, "distortion": 0.6}, -220.0, 140.0),
                                  ("relief", "look_bump", {"distance": 0.03, "strength": 0.5}, 0.0, 140.0),
                                  ("look", "look_surface", {"colour": [0.012, 0.04, 0.045], "roughness": 0.05, "ior": 1.33}, 220.0, 140.0),
                                  ("dressed", "look_output", {}, 440.0, 0.0), ("shown", "effect_output", {}, 660.0, 0.0)):
        ids[name] = g.add_node(kind, g.unique_id(f"water_{name}"), p, pos=[x + dx, y + dy])
    for a, out, b, into in (("place", "object", "ripples", "at"), ("ripples", "value", "relief", "height"), ("relief", "normal", "look", "normal"),
                            ("surface", "geometry", "dressed", "geometry"), ("look", "shader", "dressed", "shader"), ("dressed", "geometry", "shown", "geometry")):
        g.connect(ids[a], out, ids[b], into)
    g.connect(end, "terrain", ids["surface"], "terrain")
    return {"node": ids["surface"], "shown": ids["shown"]}


def _water_of(g) -> str | None:
    """The node that makes the shown land's water surface."""
    at = set(chain(g))
    return next((ln["to"] for ln in g.links if ln["from"] in at and g.nodes[ln["to"]]["type"] == "terrain_water"), None)


def _tile(land: dict) -> dict:
    """The Tile Size and Cell Size that show a whole land."""
    size = (int(land["size"]) - 1) * float(land["cell"])
    return {"size": math.ceil(size), "cell": max(round(size / ACROSS, 2), 0.05)}


def set_param(g, node: str, param: str, value) -> None:
    """Set one setting. A Terrain Base that becomes wider or narrower takes the Terrain that showed all of it along."""
    land = g.nodes[node] if node in g.nodes and g.nodes[node]["type"] == "terrain_macro" and param in ("size", "cell") else None
    before = _tile(g.params_at(node, 0.0)) if land else {}
    g.set_param(node, param, value)
    if not land:
        return
    seen, after = {node}, _tile(g.params_at(node, 0.0))
    while more := {ln["to"] for ln in g.links if ln["from"] in seen and ln["in"] == "terrain"} - seen:
        seen |= more
    for k in seen:
        if g.nodes[k]["type"] == "terrain_to_field" and all(abs(float(g.params_at(k, 0.0)[p]) - v) < 1e-6 for p, v in before.items()):
            for p, v in after.items():
                g.set_param(k, p, v)


def _drain(g, surface: str) -> None:
    """Take a water surface away, with the look only it wears."""
    gone = {surface}
    while True:
        more = {ln["to"] for ln in g.links if ln["from"] in gone} - gone
        more |= {k for k in g.nodes if k not in gone and (to := [ln["to"] for ln in g.links if ln["from"] == k])
                 and all(b in gone for b in to) and not str(g.nodes[k]["type"]).startswith("terrain_")}
        if not more:
            break
        gone |= more
    for k in gone:
        g.remove_node(k)


def _wet(t) -> bool:
    """Whether water lies on land ``t``: a sea, a river, or lakes worth seeing (from a quick look at it)."""
    if any(s["kind"] in ("sea", "river") for s in t.stages):
        return True
    x0, y0, x1, y1 = t.extent()
    step = max(1, math.ceil((x1 - x0) / 256.0))
    level = t.draft().raster(math.ceil(x0 / step), math.ceil(y0 / step), int((x1 - x0) / step), int((y1 - y0) / step), step, surface=False)["water"]
    return bool(np.isfinite(level).mean() > 5e-4)


class TerrainCommands:
    """Mixed into Engine."""

    if TYPE_CHECKING:
        scene: Any

        def _edit(self, label: str, change, verify=None) -> Any: ...
        def own_maps(self) -> dict: ...
        def _follow_set(self, param: str, todo: dict[str, str]) -> None: ...

    def _terrain(self, node: str | None):
        from . import nodegraph as G
        from .commands import CommandError
        from ..terrain.core import Terrain
        from ..terrain.watch import shown_node

        g = self.scene.graph
        nid = node if node is not None else shown_node(g)
        if nid is None:
            raise CommandError("the scene has no terrain: start one with terrain_start")
        if nid not in g["nodes"]:
            raise CommandError(f"no node {nid!r}")
        try:
            t = G.Graph(g).evaluate(nid).get("terrain")
        except G.GraphError as e:
            raise CommandError(str(e)) from None
        if not isinstance(t, Terrain):
            raise CommandError(f"node {nid!r} has no terrain output")
        return nid, t

    def terrain_info(self, node: str | None = None, stats: bool = False) -> dict:
        """The terrain the scene shows: its node, world (size, cell, seed), extent in metres, features and stages.
        stats: also solve it and add height range and slope / drainage numbers (docs/TERRAIN.md "Gates")."""
        nid, t = self._terrain(node)
        out = {"node": nid, "key": t.key(), "world": dict(t.world), "extent": list(t.extent()),
               "features": [f["kind"] for f in t.features], "stages": [s["kind"] for s in t.stages]}
        if stats:
            from ..terrain.metrics import stats as S

            x0, _y0, x1, _y1 = t.extent()
            n = int(t.world["size"])
            R = t.raster(-(n - 1) // 2, -(n - 1) // 2, n, n, t.cell, surface=False)
            s = S(R["height"], t.cell)
            out["stats"] = {k: round(float(v), 4) for k, v in s.items()}
            out["height_range"] = [float(R["height"].min()), float(R["height"].max())]
        return out

    def terrain_follow_view(self, eye: list, target: list, fov: float = 40.0) -> dict:
        """Build the fine ground where a view looks from too: for Follow Camera nodes with Also where you fly on (the app
        calls this when its view stops). No undo step. Returns the nodes it changed."""
        from .commands import CommandError
        from .follow_nodes import live, spot

        if len(eye) != 3 or len(target) != 3 or not all(math.isfinite(float(v)) for v in (*eye, *target, fov)):
            raise CommandError("eye and target are x, y, z in meters")
        s = spot(eye, target, fov)
        todo = {k: s for k, was in live(self.scene).items() if was != s}
        self._follow_set("spot", todo)
        return {"nodes": sorted(todo)}

    def terrain_preview(self, path: str, layer: str = "plan", node: str | None = None, size: int = 385) -> dict:
        """Write the map card's picture of the terrain as a PNG: layer plan (materials, hillshade, water, contours),
        height (a fixed-range ramp) or flow (where water runs). North is up."""
        from .commands import CommandError
        from ..terrain.images import write_png
        from ..terrain.preview import preview

        if layer not in ("plan", "height", "flow"):
            raise CommandError(f"layer must be plan, height or flow, not {layer!r}")
        if not 33 <= int(size) <= 2049:
            raise CommandError("size must be 33..2049 pixels")
        nid, t = self._terrain(node)
        pv = preview(t, int(size))
        p = write_png(path, getattr(pv, layer)[::-1])
        return {"node": nid, "path": str(p), "layer": layer, "extent": list(pv.extent),
                "height_range": list(pv.hrange)}

    def terrain_build(self, size: float = 512.0, cell: float = 2.0, center: list | None = None,
                      node: str | None = None, channels: bool = True, fine: float = 0.0, at: list | None = None,
                      follow_camera: bool = False, follow_view: bool = False) -> dict:
        """Bake a size x size metre tile of the terrain round center (x, y) into a field model with bricks of
        ``cell`` metres (the Build panel's Tile size and Far detail), and display it. Makes a Terrain Surface
        node named terrain_build fed by the terrain, or updates it. ``fine`` (metres, 0: off) builds the ground down to that
        cell round ``at`` (x, y; default the centre), with loose rocks of the land's own stone, or with ``follow_camera`` along the shot camera's whole way (a Follow
        Camera node, which then keeps up with the camera by itself); ``follow_view`` builds it where the app's view stops too.
        ``channels`` is for scripts that still build the
        first version of the node. One undo step."""
        from .commands import CommandError

        if not 16.0 <= float(size) <= 65536.0:
            raise CommandError("size must be 16..65536 m")
        if not 0.05 <= float(cell) <= 64.0:
            raise CommandError("cell must be 0.05..64 m")
        if float(size) / float(cell) > 8192:
            raise CommandError(f"{size:g} m at {cell:g} m is over 8192 cells across: raise the cell or build less")
        nid, t = self._terrain(node)
        c = [float(v) for v in (center or (0.0, 0.0))][:2] + [0.0]
        if not (float(fine) == 0.0 or 0.002 <= float(fine) <= 10.0):
            raise CommandError("fine must be 0 (off) or 0.002..10 m")
        spot = [float(v) for v in (at or c)][:2] + [0.0]
        follow_camera = bool(follow_camera or follow_view)
        params = {"size": float(size), "cell": float(cell), "center": c, "hero": float(fine) > 0, "at": spot}
        if fine:
            params["near"] = float(fine)
        from ..terrain.presets import rocks_for

        stones = rocks_for(t.stages) if fine else None  # too small to see on coarse ground

        def change(g):
            if BUILD_NODE in g.nodes and g.nodes[BUILD_NODE]["type"] != "terrain_to_field":
                raise CommandError(f"a node named {BUILD_NODE!r} is not a Terrain Surface node")
            if BUILD_NODE not in g.nodes:
                pos = g.nodes[nid].get("pos", [0.0, 0.0])
                g.add_node("terrain_to_field", BUILD_NODE, params, pos=[pos[0] + 220.0, pos[1]])
            else:
                old = dict(params, channels=bool(channels))
                for k, v in old.items():
                    if k in g.type_of(BUILD_NODE).params:
                        g.set_param(BUILD_NODE, k, v)
            for ln in [ln for ln in g.links if ln["to"] == BUILD_NODE and ln["in"] == "terrain"]:
                g.disconnect(ln["from"], ln["out"], BUILD_NODE, "terrain")
            g.connect(nid, "terrain", BUILD_NODE, "terrain")
            for ln in [ln for ln in g.links if ln["to"] == BUILD_NODE and ln["in"] == "focus"]:
                if not follow_camera and ln["from"] == FOLLOW_NODE:  # one the user wired in stays
                    g.disconnect(ln["from"], ln["out"], BUILD_NODE, "focus")
            if follow_camera:
                feeds = next((ln["from"] for ln in g.links if ln["to"] == BUILD_NODE and ln["in"] == "focus"), None)
                if feeds is None:
                    pos = g.nodes[BUILD_NODE].get("pos", [0.0, 0.0])
                    if FOLLOW_NODE not in g.nodes:
                        g.add_node("follow_camera", FOLLOW_NODE, {}, pos=[pos[0] - 220.0, pos[1] + 140.0])
                    g.connect(FOLLOW_NODE, "focus", BUILD_NODE, "focus")
                    feeds = FOLLOW_NODE
                if g.nodes[feeds]["type"] == "follow_camera":
                    g.set_param(feeds, "live", bool(follow_view))
            if stones and not any(ln["to"] == BUILD_NODE and ln["in"] == "rocks" for ln in g.links):
                pos = g.nodes[BUILD_NODE].get("pos", [0.0, 0.0])
                k = g.add_node("rock_preset", g.unique_id("loose_rocks"), {"preset": stones, "count": 4, "variants": 4, "detail": 1.0}, pos=[pos[0] - 220.0, pos[1] + 280.0])
                g.connect(k, "field", BUILD_NODE, "rocks")
            from . import scene_objects as SO

            SO.adopt(g, g.data.get("display"))  # what was shown alone stays in the scene
            g.set_flag(BUILD_NODE, "display", True)
            SO.adopt(g, BUILD_NODE)  # and so does the land when something else is picked

        self._edit(f"build terrain {size:g} m at {cell:g} m", change)
        return {"node": BUILD_NODE, "terrain": nid, **params}

    def terrain_lay(self, what: str = "snow", name: str = "", node: str | None = None, settings: dict | None = None) -> dict:
        """Lay snow, or make the ground rock, scree, dirt, grass or sand, where you then draw: adds a map of your own called
        ``name`` (land_draw draws on it: a lasso's area, lines, spots, brush strokes) and a Terrain Snow or Terrain Cover node that reads it, after
        the shown terrain (or after ``node``) and before everything made from that terrain. ``settings``: of the new node, such as {"type": "fresh",
        "depth": 0.4}. Nothing lies there until something is drawn. One undo step."""
        from .. import usermaps as M
        from ..terrain.core import MATERIALS
        from .commands import CommandError

        if what not in MATERIALS:
            raise CommandError(f"what is one of {', '.join(MATERIALS)}, not {what!r}")
        nid, _t = self._terrain(node)
        taken = {str(k["name"]).lower() for k in self.own_maps()["maps"]}
        label = str(name).strip() or what.capitalize()
        if name and label.lower() in taken:
            raise CommandError(f"there is already a map called {label!r}")
        base, i = label, 2
        while label.lower() in taken:
            label, i = f"{base} {i}", i + 1
        try:
            M.new(label, "strongest")
        except M.MapError as e:
            raise CommandError(str(e)) from None
        made = {}
        self._edit(f"lay {what} on the land", lambda g: made.update(_lay(g, nid, what, label, settings)))
        return {**made, "name": label}

    def rough_ground(self, node: str, frame: float = 0.0, graph: dict | None = None):
        """What a Terrain Surface node shows while its ground is still being built: the whole tile coarsely, as a FieldModel; None when
        there is no need for it. For the live view only: nothing of it is kept as the node's result."""
        from . import nodegraph as G
        from .terrain_nodes import rough_field

        graph = self.scene.graph if graph is None else graph
        n = graph["nodes"].get(node)
        if n is None or n["type"] != "terrain_to_field" or n.get("flags", {}).get("bypass"):
            return None
        g = G.Graph(graph)
        up = next((ln for ln in g.links if ln["to"] == node and ln["in"] == "terrain"), None)
        try:
            t = g.evaluate(up["from"], frame=frame).get(up["out"]) if up else None
            return None if t is None else rough_field(node, t, g.params_at(node, frame, self.scene.settings.fps))
        except (G.GraphError, ValueError, KeyError, TypeError):
            return None

    def _free_map(self, base: str) -> str:
        taken = {str(k["name"]).lower() for k in self.own_maps()["maps"]}
        label, i = base, 2
        while label.lower() in taken:
            label, i = f"{base} {i}", i + 1
        return label

    def terrain_start(self, preset: str = "", place: str = "", path: str = "", wide: float = 8000.0, seed: int = 1, build: bool = True) -> dict:
        """Lay a new land and show all of it: ``preset`` (a landform, terrain/presets.py), ``place`` ("latitude, longitude" in the United
        States, ``wide`` metres across, fetched from the US Geological Survey) or ``path`` (a GeoTIFF survey file). It comes as nodes, one for each
        part, so every setting can be changed. In the place of the terrain that is shown, if there is one: what was shaped, painted
        and laid on it by hand stays. One undo step."""
        from ..terrain import presets as TP
        from ..terrain import places as RP
        from ..terrain.geotiff import Survey, SurveyError
        from . import terrain_unfold as U
        from .commands import CommandError

        if sum(map(bool, (preset, place, path))) != 1:
            raise CommandError("give one of preset, place or path")
        if preset and preset not in TP.PRESETS:
            raise CommandError(f"no landform {preset!r}; there are {', '.join(TP.names())}")
        if not preset:
            if not (100.0 <= float(wide) <= 1e5):
                raise CommandError("wide must be 100..100000 m")
            try:
                where = path or str(RP.fetch(*RP.parse(place), float(wide)))
                sv = Survey.open(where)
                across = min(float(wide), *sv.size())
                floor = math.floor(float(np.nanmin(sv.land(None, across, across / 256.0)[0])))
            except (SurveyError, OSError, ValueError) as e:
                raise CommandError(str(e)) from None
        out: dict = {}
        wet = not preset or _wet(TP.preset(preset, int(seed)))  # (a survey's lakes and rivers are found in it)

        def change(g):
            old = chain(g)
            pool = _water_of(g)
            pos = g.nodes[old[0]].get("pos", [0.0, 0.0]) if old else [0.0, -400.0]
            end = old[-1] if old else None
            kept = [k for k in old if g.nodes[k]["type"] in KEPT]
            readers = [dict(ln) for ln in g.links if ln["out"] == "terrain" and ln["to"] not in old and (ln["from"] == end or ln["from"] in old and ln["from"] not in kept)]
            shown = end is not None and g.data.get("display") == end
            for k in old:
                ups = [ln["from"] for ln in g.links if ln["to"] == k and ln["in"] in ("features", "mask")]
                if k in kept:
                    for ln in [ln for ln in g.links if ln["to"] == k and ln["in"] == "terrain"]:
                        g.disconnect(ln["from"], ln["out"], k, "terrain")
                    continue
                g.remove_node(k)
                for u in ups:
                    if u in g.nodes and not any(ln["from"] == u for ln in g.links):
                        g.remove_node(u)
            if preset:
                first, last = U.put(g, TP.preset(preset, int(seed)), pos)
                box = TP.preset(preset).extent()
                size = box[2] - box[0]
            else:
                first = last = g.add_node("terrain_place", g.unique_id("real_place"), {"path": path, "place": place, "wide": across, "lift": floor}, pos=pos)
                for kind, name, p in (("terrain_material", "ground_cover", {"rock_slope": 38.0}), ("terrain_colour", "colours", {"palette": "rockies"})):
                    n = g.add_node(kind, g.unique_id(name), p, pos=_beside(g, last, 200.0, 0.0))
                    g.connect(last, "terrain", n, "terrain")
                    last = n
                size = across
            for k in kept:
                g.connect(last, "terrain", k, "terrain")
                last = k
            if pool is not None and not wet:
                _drain(g, pool)
            for ln in readers:
                if ln["to"] in g.nodes and ln["to"] not in kept:
                    for was in [q for q in g.links if q["to"] == ln["to"] and q["in"] == ln["in"]]:
                        g.disconnect(was["from"], was["out"], ln["to"], ln["in"])
                    g.connect(last, "terrain", ln["to"], ln["in"])
            if wet and pool is None:
                _water(g, last, {})
            if shown:
                g.set_flag(last, "display", True)
            out.update(first=first, terrain=last, size=size)
            made = next((ln["to"] for ln in g.links if ln["from"] == last and g.nodes[ln["to"]]["type"] == "terrain_to_field"), None)
            if build:
                p = {"size": math.ceil(size), "cell": max(round(size / ACROSS, 2), 0.05), "center": [0.0, 0.0, 0.0]}
                if made is None:
                    made = g.add_node("terrain_to_field", BUILD_NODE if BUILD_NODE not in g.nodes else g.unique_id(BUILD_NODE), {**p, "hero": False}, pos=_beside(g, last, 220.0, 0.0))
                    g.connect(last, "terrain", made, "terrain")
                else:
                    for k, v in p.items():
                        g.set_param(made, k, v)
                g.set_flag(made, "display", True)
                out["build"] = made

        what = TP.PRESETS[preset]["label"] if preset else "from a real place"
        self._edit(f"add terrain {what}", change)
        return out

    def terrain_draw(self, tool: str, points: list, size: float = 200.0, strength: float | None = None, soft: float = 0.7, on: str = "", erase: bool = False) -> dict:
        """One stroke on the land. ``tool``: raise or lower (``strength`` metres), smooth or flatten (``strength`` 0 to 1) along ``points`` [[x, y], ...] with
        a brush ``size`` metres in radius; river, range, valley or coast along a line (a river from its spring to its mouth; ``size``: how
        wide; ``strength``: a range's height, a valley's depth); rock, scree, dirt, grass, sand or snow to paint that there (``erase``
        takes it away). A range and a valley are laid under the erosion, so rivers wear them into shape; so is the valley
        of a river drawn through hills. ``on``: the node of an earlier
        line, which then gets these points. Makes the node it needs. One undo step."""
        from ..terrain.core import MATERIALS
        from ..terrain.lines import as_asked, downhill, in_the_way, much_hill, river_levels, to_the_sea, until_a_river
        from ..terrain.shapes import densify
        from ..terrain.sculpt import strokes
        from ..terrain.watch import shown_node
        from . import nodegraph as G
        from .commands import CommandError
        from .plant_commands import marks_of

        if tool not in (*SCULPT, *LINES, *MATERIALS):
            raise CommandError(f"tool is one of {', '.join((*SCULPT, *LINES, *MATERIALS))}, not {tool!r}")
        try:
            P = [[round(float(q[0]), 2), round(float(q[1]), 2)] for q in points]
        except (TypeError, ValueError, IndexError):
            raise CommandError("points is a list of [x, y] in meters") from None
        size = float(size)
        if not P or not all(math.isfinite(v) for q in P for v in q) or not 0.01 <= size <= 1e5:
            raise CommandError("a stroke needs a place on the land and a size of 0.01..100000 m")
        if tool in LINES and len(P) < 2:
            raise CommandError(f"a {tool} needs two points or more")
        usual = {"raise": 0.25 * size, "lower": 0.25 * size, "range": 1.2 * size, "valley": 0.3 * size}.get(tool, 1.0)
        much = usual if strength is None else float(strength)
        end, _t = self._terrain(None)
        x0, y0, x1, y1 = _t.extent()
        if not any(x0 - size <= x <= x1 + size and y0 - size <= y <= y1 + size for x, y in P):
            raise CommandError("that is beside the land: draw on the land itself")
        out: dict = {}

        def add(g, kind, name, p):
            n = g.add_node(kind, g.unique_id(name), p, pos=_beside(g, end))
            _after(g, end, n)
            return n

        def sculpt(g):
            node = next((k for k in reversed(chain(g)) if g.nodes[k]["type"] == "terrain_sculpt"), None) or add(g, "terrain_sculpt", "shaped_by_hand", {})
            was = strokes(str(g.nodes[node]["params"].get("strokes", "")))
            was.append({"tool": tool if tool in SCULPT else "raise" if tool == "range" else "lower", "points": P, "size": 3.0 * size if tool in LINES else size, "strength": much, "soft": float(soft),
                        **({"ragged": True} if tool in LINES else {})})
            g.set_param(node, "strokes", json.dumps(was, separators=(",", ":")))
            return node

        def land(g):
            """The node whose erosion wears what is laid under it, or None."""
            return next((k for k in chain(g) if any(s.name == "features" for s in g.type_of(k).inputs)), None)

        def river(g, node=None):
            """A new river along the line, or river ``node`` moved to it."""
            t = G.Graph(g.data).evaluate(shown)["terrain"] if node and (shown := shown_node(g.data)) else _t
            made = land(g)
            Q = until_a_river(t.draft(), to_the_sea(t.draft(), np.array(P), size), size, 50.0 if made else 5.0)
            hill, up = in_the_way(t.draft(), Q, size)
            if hill > much_hill(size) and made is None:  # a real place keeps its valleys: the river takes them
                Q = downhill(t.draft(), Q[::-1] if up else Q, size)
                up = False
                p_ = {"bends": 0.3, "floor": 3.0 * size, "side": 2.0 * size, "slope": 34.0}
            else:
                way = densify(Q, max(size, 1.0))
                h = t.draft().sample(way[:, 0], way[:, 1])["height"]
                steep = abs(h[0] - h[-1]) > 0.03 * np.linalg.norm(np.diff(way, axis=0), axis=1).sum()
                p_ = {"floor": 3.0 * size, "side": 3.0 * size, "slope": 40.0} if steep else {}
            Q = Q[::-1] if up else Q
            text = _line_text(Q.tolist())
            if node:
                p: dict[str, Any] = {"points": text}
                size_ = float(g.nodes[node]["params"].get("width", size))
            else:
                size_ = size
                p = {"points": text, "width": size, "depth": max(0.3, 0.12 * size**0.75), "floor": 16.0 * size, "side": 6.0 * size, "bank": max(0.3, 0.02 * size), **p_}
            if made and hill > much_hill(size_):  # hills: the erosion wears its valley, as it would have, rather than a cut through them
                deep = {"points": text, "levels": river_levels(t.draft(), Q, size_)}
                dug = g.add_node("terrain_spline", g.unique_id("river_valley"), {"spline": "river", "width": 2.0 * size_ + min(3.0 * size_, 300.0), "soft": min(14.0 * size_, 900.0) + size_,
                                                                                 "grade": 0.0, "depth": 10.0, "hard": 1.0, **deep}, pos=_beside(g, made, -200.0, 0.0))
                g.connect(dug, "feature", made, "features")
                p.update(bends=0.2, floor=4.0 * size_, side=2.0 * size_, slope=75.0)
            if node is None:
                return add(g, "terrain_river", "river", p)
            for k, v in p.items():
                g.set_param(node, k, v)
            return node

        def line(g):
            text = _line_text(P)
            if on:
                if on not in g.nodes or g.nodes[on]["type"] not in ("terrain_river", "terrain_spline", "terrain_sea"):
                    raise CommandError(f"{on!r} is not a drawn river, range, valley or coast")
                n = g.nodes[on]
                if n["type"] == "terrain_river":
                    was = n["params"].get("points")
                    dug = next((k for k, q in g.nodes.items() if q["type"] == "terrain_spline" and q["params"].get("points") == was), None)
                    g.set_param(on, "points", "")  # what the land is without it and its valley
                    if dug:
                        g.remove_node(dug)
                    return river(g, on)
                g.set_param(on, "coast" if n["type"] == "terrain_sea" else "points", text)
                return on

            def under(p):
                n = g.add_node("terrain_spline", g.unique_id(tool), p, pos=_beside(g, land(g), -200.0, 0.0))
                g.connect(n, "feature", land(g), "features")
                return n

            if tool == "river":
                return river(g)
            if tool == "coast":
                sea = next((k for k in reversed(chain(g)) if g.nodes[k]["type"] == "terrain_sea"), None)
                if sea is None:
                    sea = add(g, "terrain_sea", "sea", {"level": _shore(_t, P)[1]})
                g.set_param(sea, "coast", text)
                g.set_param(sea, "flip", _shore(_t, P)[0])
                return sea
            if land(g) is None:  # nothing here rises or wears (a real place): move the ground itself
                return sculpt(g)
            ridge = tool == "range"
            return under(as_asked(_t.draft(), {"spline": "ridge" if ridge else "river", "points": text, "width": size, "soft": 2.5 * size, "grade": 0.0,
                                       **({"height": much} if ridge else {"depth": much})}, much))

        def paint(g):
            node = None
            for k in reversed(chain(g)):
                n = g.nodes[k]
                if n["type"] in ("terrain_snow", "terrain_cover") and (n["params"].get("material", "") if n["type"] == "terrain_cover" else "snow") != tool and not erase:
                    break  # painted over since: a new layer on top of it
                if n["type"] == ("terrain_snow" if tool == "snow" else "terrain_cover") and (tool == "snow" or n["params"].get("material") == tool):
                    node = next((ln["from"] for ln in g.links if ln["to"] == k and ln["in"] == "map" and g.nodes[ln["from"]]["type"] == "own_map"), None)
                    if node:
                        break
            if node is None:
                if erase:
                    raise CommandError(f"no {tool} has been painted yet")
                node = _lay(g, end, tool, label, {"edge": 2.0} if tool == "snow" else {"rough_size": max(2.0, 0.1 * size)})["map"]
            mark = {"kind": "brush", "points": P, "size": size, "strength": min(max(much, 0.0), 1.0), "soft": float(soft), "erase": bool(erase)}
            g.set_param(node, "marks", json.dumps([*marks_of(g.nodes[node]), mark], separators=(",", ":")))
            return node

        label = self._free_map(tool.capitalize())

        def change(g):
            out["node"] = (sculpt if tool in SCULPT else line if tool in LINES else paint)(g)
            if tool not in MATERIALS and _water_of(g) is None and (tool in ("river", "coast") or _wet(G.Graph(g.data).evaluate(chain(g)[-1])["terrain"])):
                _water(g, chain(g)[-1], {})  # (a hollow with no way out fills up)

        self._edit({"raise": "raise the land", "lower": "lower the land", "smooth": "smooth the land", "flatten": "flatten the land"}.get(tool, f"draw a {tool}" if tool in LINES else f"paint {tool}"), change)
        return out

    def terrain_add(self, what: str, settings: dict | None = None) -> dict:
        """Put another part on the shown land, with settings that suit its size: sea, rivers (the ones the erosion made, with banks and water), erosion (wear
        down what was shaped by hand), ravines, rock layers, cliffs, pattern, snow line, colours, or water (the surface of its lakes, rivers and
        sea, with a water look). ``settings``: of the new node. One undo step."""
        from . import nodegraph as G
        from .commands import CommandError

        if what not in ADDS:
            raise CommandError(f"what is one of {', '.join(ADDS)}, not {what!r}")
        end, t = self._terrain(None)
        have = next((k for k in reversed(chain(G.Graph(self.scene.graph))) if self.scene.graph["nodes"][k]["type"] == ADDS[what]), None)
        if what == "water":
            have = _water_of(G.Graph(self.scene.graph))
        if have is not None and what in ONCE:  # a second sea would lie in the first
            if settings:
                self._edit(f"change the {what}", lambda g: [g.set_param(have, k, v) for k, v in settings.items()])
            return {"node": have}
        if what == "sea" and "coast" not in (settings or {}) and "level" not in (settings or {}):
            shore, flip = _across_the_mouth(t)
            if shore:
                settings = {"coast": _line_text(shore), "flip": flip, "level": _shore(t, shore, flip)[1], **(settings or {})}
        p: dict = {}
        if what in ("sea", "snow line"):
            n = 65
            x0, y0, x1, y1 = t.extent()
            h = t.quick().sample(*np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n)))["height"]
            p = {"level": round(float(np.percentile(h, 20)), 1)} if what == "sea" else {"snow_line": round(float(np.percentile(h, 80)), 0)}
        elif what == "rivers":
            p = {"source": "land", "count": 6, "width": max(2.0, round(t.cell * 2.0, 1)), "least": 0.5}
        elif what == "erosion":
            like = {k: t.macro_params[k] for k in ("lake_min_depth", "lake_fill", "talus", "cliff") if k in t.macro_params}  # it wears as this land does
            p = {"years": 2.0e5, "steps": 24, **like}
        out: dict = {}

        def change(g):
            if what != "water":
                out["node"] = g.add_node(ADDS[what], g.unique_id(what.replace(" ", "_")), {**p, **(settings or {})}, pos=_beside(g, end))
                _after(g, end, out["node"])
                if what in ("sea", "rivers") and _water_of(g) is None:
                    _water(g, chain(g)[-1], {})
                return
            out.update(_water(g, end, settings or {}))

        self._edit(f"add {what} to the land", change)
        return out

    def terrain_remove(self, node: str) -> dict:
        """Take a part of the land away, with the maps and shapes only it read; what came after it goes on from what came before. One undo step."""
        from . import nodegraph as G
        from .commands import CommandError

        at = chain(G.Graph(self.scene.graph))
        if node not in at[1:]:
            raise CommandError(f"{node!r} is not a part of the shown land that can be taken away" + (f"; its parts are {', '.join(at[1:])}" if at[1:] else ""))

        def change(g):
            before = next(ln["from"] for ln in g.links if ln["to"] == node and ln["in"] == "terrain")
            shown = g.data.get("display") == node
            readers = [dict(ln) for ln in g.links if ln["from"] == node and ln["out"] == "terrain"]
            fed = [ln["from"] for ln in g.links if ln["to"] == node and ln["in"] != "terrain"]
            g.remove_node(node)
            for ln in readers:
                g.connect(before, "terrain", ln["to"], ln["in"])
            for k in fed:
                if k in g.nodes and not any(ln["from"] == k for ln in g.links):
                    g.remove_node(k)
            if shown:
                g.set_flag(before, "display", True)

        self._edit(f"take {node} away", change)
        return {"removed": node}

    def terrain_export(self, out_dir: str, size: float = 512.0, step: float = 1.0, tile: int = 512,
                       formats: list | None = None, center: list | None = None, overlap: int = 0,
                       scatter: bool = True, node: str | None = None) -> dict:
        """Write the size x size metre region round center as tiles of ``tile`` samples at ``step`` metres:
        heights (exr: float32 metres; png: 16-bit with the range in the metadata), meshes (obj, usd with splat
        primvars and scatter instances). Neighbouring tiles share their edge samples exactly. Returns the index."""
        from .commands import CommandError
        from ..terrain.export import export_tiles

        fm = [str(f).lower() for f in (formats or ["exr"])]
        bad = [f for f in fm if f not in FORMATS]
        if bad:
            raise CommandError(f"unknown format {bad[0]!r}; choose from {', '.join(FORMATS)}")
        if not 0.05 <= float(step) <= 64.0:
            raise CommandError("step must be 0.05..64 m")
        if float(size) / float(step) > 16384:
            raise CommandError("over 16384 samples across: raise the step or export less")
        if not 4 <= int(tile) <= 8192:
            raise CommandError("tile must be 4..8192 samples")
        if not 0 <= int(overlap) <= int(tile) // 2:
            raise CommandError("overlap must be 0..tile/2 samples")
        if not float(size) > 0.0:
            raise CommandError("size must be more than 0 m")
        nid, t = self._terrain(node)
        cx, cy = [float(v) for v in (center or (0.0, 0.0))][:2]
        half = float(size) / 2.0
        idx = export_tiles(t, (cx - half, cy - half, cx + half, cy + half), int(tile), float(step), out_dir,
                           formats=tuple(fm), overlap=int(overlap), scatter=bool(scatter))
        return {"node": nid, "out_dir": str(out_dir), **idx}
