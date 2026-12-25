# SPDX-License-Identifier: GPL-3.0-or-later
"""The terrain generator for agents, scripts and the Terrain board's Build panel (docs/TERRAIN.md).

``terrain_info`` says which terrain the scene shows and what it is; ``terrain_preview`` writes its map pictures;
``terrain_build`` bakes a tile of it into a field model (a Terrain To Field Model node, displayed), one undo step;
``terrain_export`` writes tiles with shared edges as EXR / PNG16 / OBJ / USD plus metadata. The terrain is the one
the board shows: what feeds a To Field Model node, else the end of the last terrain chain (``node`` picks another).
"""

from __future__ import annotations

import math

from typing import TYPE_CHECKING, Any

TERRAIN_COMMANDS = ("terrain_info", "terrain_preview", "terrain_build", "terrain_export", "terrain_follow_view", "terrain_lay")
TERRAIN_READS = ("terrain_info", "terrain_preview", "terrain_export")  # change nothing in the scene
FOLLOW_NODE = "terrain_follow_camera"
BUILD_NODE = "terrain_build"  # the node terrain_build makes (and then updates)
TILE_SIZES = (128.0, 256.0, 512.0, 1024.0, 2048.0)  # Build panel choices, metres
NEAR_DETAIL = (0.5, 1.0, 2.0, 4.0, 8.0)  # Build panel choices: the brick cell near the camera, metres
FORMATS = ("exr", "png", "obj", "usd")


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
            raise CommandError("the scene has no terrain: add a Terrain Macro or Terrain Preset node")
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
            raise CommandError("eye and target are x, y, z in metres")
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
        ``cell`` metres (the Build panel's Tile size and Far detail), and display it. Makes a Terrain To Field Model
        node named terrain_build fed by the terrain, or updates it. ``fine`` (metres, 0: off) builds the ground down to that
        cell round ``at`` (x, y; default the centre), or with ``follow_camera`` along the shot camera's whole way (a Follow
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
        nid, _t = self._terrain(node)
        c = [float(v) for v in (center or (0.0, 0.0))][:2] + [0.0]
        if not (float(fine) == 0.0 or 0.002 <= float(fine) <= 10.0):
            raise CommandError("fine must be 0 (off) or 0.002..10 m")
        spot = [float(v) for v in (at or c)][:2] + [0.0]
        follow_camera = bool(follow_camera or follow_view)
        params = {"size": float(size), "cell": float(cell), "center": c, "hero": float(fine) > 0, "at": spot}
        if fine:
            params["near"] = float(fine)

        def change(g):
            if BUILD_NODE in g.nodes and g.nodes[BUILD_NODE]["type"] != "terrain_to_field":
                raise CommandError(f"a node named {BUILD_NODE!r} is not a Terrain To Field Model node")
            if BUILD_NODE not in g.nodes:
                pos = g.nodes[nid].get("pos", [0.0, 0.0])
                g.add_node("terrain_to_field", BUILD_NODE, params, pos=[pos[0] + 220.0, pos[1]])
            else:
                if (fine or follow_camera) and "focus" not in {s.name for s in g.type_of(BUILD_NODE).inputs}:
                    g.upgrade_node(BUILD_NODE)  # made before there was fine ground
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
            g.set_flag(BUILD_NODE, "display", True)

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
        from .plant_commands import _free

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

        def change(g):
            x, y = g.nodes[nid].get("pos", [0.0, 0.0])
            made["map"], made["node"] = _free(g, label), _free(g, f"{label} on land")
            g.add_node("own_map", made["map"], {"name": label, "join": "strongest"}, pos=[x, y + 160.0])
            own = {} if what == "snow" else {"material": what}
            g.add_node("terrain_snow" if what == "snow" else "terrain_cover", made["node"], {**own, **(settings or {})}, pos=[x + 110.0, y + 80.0])
            for ln in [ln for ln in g.links if ln["from"] == nid and ln["out"] == "terrain" and g.nodes[ln["to"]]["type"] != "own_map"]:
                g.disconnect(nid, "terrain", ln["to"], ln["in"])
                g.connect(made["node"], "terrain", ln["to"], ln["in"])
            g.connect(nid, "terrain", made["node"], "terrain")
            g.connect(made["map"], "map", made["node"], "map")
            if g.data.get("display") == nid:
                g.set_flag(made["node"], "display", True)

        self._edit(f"lay {what} on the land", change)
        return {**made, "name": label}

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
