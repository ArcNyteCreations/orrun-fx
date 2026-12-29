# SPDX-License-Identifier: GPL-3.0-or-later
"""Feather commands of the command API (MCP group ``hair``): put feathers on a shape, or make a wing (docs/FEATHERS.md). Both make
ordinary nodes, wired in the order they are read, so everything about them can be changed afterwards."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core import nodegraph as G
from ..core import scene_objects as SO
from .feather_nodes import KIND

FEATHER_COMMANDS = ("add_feathers", "add_wing")
MOST = 1500  # feathers add_feathers places by itself: they are pushed apart in a few seconds


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _whole(v, what: str, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) or not lo <= v <= hi:
        raise _err(f"{what} is a whole number, {lo} to {hi}")
    return int(v)


def _number(v, what: str, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:  # (a NaN fails too)
        raise _err(f"{what} is a number, {lo} to {hi}")
    return float(v)


class FeatherCommands:
    """Mixed into Engine (core/commands.py)."""

    scene: Any
    _edit: Any
    _shape: Any
    _kind_of: Any
    list_objects: Any
    geometry: Any
    field: Any

    def add_feathers(self, object: str | None = None, kinds: list | None = None, count: int = 0, length: float = 0.0,
                     clean: bool = True, seed: int = 0) -> dict:
        """Cover a shape with feathers (``object``; none: the active one). ``kinds``: the types to mix, of contour, flight, covert,
        tail and down (contour when left out). ``count`` and ``length`` [m] of 0 are worked out from the shape's size. ``clean``: push
        overlapping feathers apart. The feathers become a part of the shape, so they move with it. The answer names every node made:
        change a type on its Feather Shape, and paint where each grows with groom_stroke on ``paint``. One undo step."""
        kinds = ["contour"] if kinds is None else kinds
        if not isinstance(kinds, list) or not kinds or len(set(map(str, kinds))) != len(kinds) or any(not isinstance(k, str) or k not in KIND for k in kinds):
            raise _err(f"kinds is a list of different ones of {', '.join(KIND)}")
        count, seed = _whole(count, "count", 0, 1_000_000), _whole(seed, "seed", 0, 2**31 - 1)
        length = _number(length, "length", 0.0, 10.0)
        if object is None:
            object = self.list_objects()["active"]
            if object is None:
                raise _err("pick a shape to put feathers on, or name one")
        key, end = self._shape(object)
        kind = self._kind_of(self.scene.graph, end)
        if kind not in ("geometry", "field"):
            raise _err(f"{SO.label(self.scene.graph, key)} has no surface for feathers to grow on")
        if any(n["type"] == "feather_strands" and k in {end, *SO.upstream(self.scene.graph, end)} for k, n in self.scene.graph["nodes"].items()):
            raise _err(f"{SO.label(self.scene.graph, key)} has feathers already; change them on its nodes")
        area, size = self._skin_size(end, kind)
        longest = max(KIND[k][0] for k in kinds)
        if not length:
            length = round(float(0.16 * size), 4)
        many = count or int(np.clip(4.5 * area / (0.42 * length * length), 12, MOST))
        made: dict[str, Any] = {}

        def change(g: G.Graph) -> str:
            SO.adopt(g, end)
            mine = SO.of_node(g.data, end) or end
            x, y = g.nodes[end].get("pos") or [0.0, 0.0]

            def add(what: str, type_: str, params: dict, col: float, row: float = 0.0) -> str:
                made[what] = g.add_node(type_, g.unique_id(f"{end}_{what}"), params, [x + 220.0 * col, y + 130.0 * row])
                return made[what]

            skin, out = end, next(s.name for s in g.type_of(end).outputs if s.type == kind)
            if kind == "field":
                g.connect(end, out, add("mesh", "field_to_mesh", {}, 1), "field")
                skin, out = made["mesh"], "geometry"
            roots = add("roots", "hair_roots", {"count": many, "even": True, "seed": seed}, 2, 1)
            groom = add("groom", "groom_fibres", {"kind": "feather", "length": length, "gravity": 0.0}, 3, 1)
            g.connect(skin, out, roots, "skin")
            g.connect(roots, "roots", groom, "roots")
            g.connect(skin, out, groom, "skin")
            paint = add("paint", "feather_paint", {"brush": kinds[0], "radius": round(min(max(0.15 * size, 0.002), 1.0), 4)}, 3, 3)
            types = add("types", "feather_types", {"size": round(length / longest, 4), "seed": seed}, 4, 1)
            g.connect(groom, "fibres", types, "feathers")
            made["shapes"] = []
            for n, k in enumerate(kinds):
                shape = g.add_node("feather_shape", g.unique_id(f"{end}_{k}"), {"kind": k}, [x + 660.0, y + 130.0 * (4 + n)])
                made["shapes"].append(shape)
                g.connect(shape, "type", types, "types")
            g.connect(skin, out, types, "skin")
            g.connect(paint, "strokes", types, "strokes")
            last = types
            if clean:
                last = add("layers", "feather_layering", {}, 5, 1)
                g.connect(types, "feathers", last, "feathers")
                g.connect(skin, out, last, "body")
            strands = add("strands", "feather_strands", {}, 6)
            g.connect(last, "feathers", strands, "feathers")
            g.connect(types, "types", strands, "types")
            g.connect(skin, out, strands, "body")
            SO.put(g.data, mine, node=strands)
            g.data["display"] = strands
            return mine

        got = self._edit(f"feathers on {SO.label(self.scene.graph, key)}", change)
        return {"id": got, "name": SO.label(self.scene.graph, got), "count": many, "length": length, "nodes": made}

    def _skin_size(self, end: str, kind: str) -> tuple[float, float]:
        """(area, the middle one of its three sizes) of a shape."""
        if kind == "field":
            f = self.field(end)
            if f is None:
                raise _err("that shape cannot be made now; put it right first")
            lo, hi = f.bounds()
            d = np.sort(np.asarray(hi, float) - np.asarray(lo, float))
            if not np.isfinite(d).all() or d[2] > 1e4:
                raise _err("that shape is endless; feathers need one with an end")
            return float(2 * (d[0] * d[1] + d[1] * d[2] + d[0] * d[2]) * 0.6), float(d[1])
        g = self.geometry(end)
        tris, _ = g.triangles()
        if not len(tris):
            raise _err("that shape has no surface for feathers to grow on")
        P = np.asarray(g.P, float)
        a, b, c = (P[tris[:, k]] for k in range(3))
        return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()), float(np.sort(np.ptp(P, axis=0))[1])

    def add_wing(self, name: str | None = None, feathers: int = 24, rows: int = 2, fold: float = 0.0, size: float = 1.0,
                 other_side: bool = False) -> dict:
        """Make a wing of feathers as an object of its own, at the origin, its arm along X: a few main feathers that shape it, ``feathers``
        in all in its long row, and ``rows`` of shorter ones over their roots. ``fold``: 0 spread to 1 folded; key it on the ``main`` node
        to open and close the wing. ``size``: 1 is an arm of 40 cm. ``other_side``: the other wing of a pair. The answer names every node made.
        One undo step."""
        feathers, rows = _whole(feathers, "feathers", 2, 5000), _whole(rows, "rows", 0, 12)
        fold, size = _number(fold, "fold", 0.0, 1.0), _number(size, "size", 0.001, 1000.0)
        if not isinstance(other_side, bool):
            raise _err("other_side is true or false")
        if name is not None and (not isinstance(name, str) or not name.strip() or len(name.strip()) > SO.MAX_LABEL):
            raise _err(f"an object's name is a text of 1 to {SO.MAX_LABEL} letters")
        text = (name or "Wing").strip()
        made: dict[str, str] = {}

        def change(g: G.Graph) -> str:
            SO.adopt(g, g.data.get("display"))  # what was shown alone stays in the scene
            y = max((n["pos"][1] for n in g.nodes.values() if n.get("pos")), default=-200.0) + 200.0

            def add(what: str, type_: str, params: dict, col: float, row: float = 0.0) -> str:
                made[what] = g.add_node(type_, g.unique_id(f"wing_{what}"), params, [220.0 * col, y + 130.0 * row])
                return made[what]

            by = {"inner_length": round(min(0.16 * size, 100.0), 6), "outer_length": round(min(0.3 * size, 100.0), 6)}
            main = add("main", "main_feathers", {"fold": fold, "arm_size": size, "other_side": other_side, **by}, 0)
            between = add("between", "feathers_between", {"count": feathers, "rows": rows, "row_shift": round(min(0.002 * size, 1.0), 6),
                                                          "row_rise": round(min(0.005 * size, 1.0), 6)}, 1)
            g.connect(main, "feathers", between, "main")
            g.connect(main, "arm", between, "arm")
            add("flight", "feather_shape", {"kind": "flight"}, 1, 1)
            add("covert", "feather_shape", {"kind": "covert"}, 1, 2)
            types = add("types", "feather_types", {"pick": "layer", "own_length": True, "bend": 0.0, "mirror": False}, 2)
            g.connect(between, "feathers", types, "feathers")
            g.connect(made["flight"], "type", types, "types")
            g.connect(made["covert"], "type", types, "types")
            layers = add("layers", "feather_layering", {"side": "left over right" if other_side else "right over left"}, 3)
            g.connect(types, "feathers", layers, "feathers")
            strands = add("strands", "feather_strands", {}, 4)
            g.connect(layers, "feathers", strands, "feathers")
            g.connect(types, "types", strands, "types")
            key = SO.fresh(g.data, strands)
            SO.put(g.data, key, node=strands, label=SO.fresh_label(g.data, text, self.scene.object_names()))
            g.data["display"] = strands
            return key

        key = self._edit(f"add {text}", change)
        return {"id": key, "name": SO.label(self.scene.graph, key), "nodes": made}
