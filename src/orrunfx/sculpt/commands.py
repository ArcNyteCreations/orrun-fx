# SPDX-License-Identifier: GPL-3.0-or-later
"""Sculpt mode commands (M3, MCP group ``sculpt``): add a stroke to a Sculpt Layer, list and change the layer stack,
read a body's joints, tissues and corrective angles. Stage's Sculpt mode calls the same commands, so an agent can
sculpt and undo the same way. Each stroke is one undo step.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from .brushes import Stroke, StrokeError
from .layer import TARGETS

SCULPT_COMMANDS = ("sculpt_stroke", "sculpt_layers", "sculpt_layer_add", "sculpt_layer_set", "sculpt_body",
                   "sculpt_op", "sculpt_marks", "sculpt_trim", "sculpt_extract", "sculpt_health",
                   "sculpt_remeasure")
SCULPT_READS = ("sculpt_layers", "sculpt_body", "sculpt_marks", "sculpt_health")
REGION_MAX = 60_000  # balls in an extract or slice region
LAYER_SETTINGS = ("opacity", "tissue", "driver", "cell", "name")


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class SculptCommands:
    """Sculpt mode's commands; mixed into the Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any
        _gens: dict

        def field(self, node: str, frame: float = 0.0, graph: dict | None = None) -> Any: ...
        def _edit(self, label: str, change: Callable) -> Any: ...
        def _prune_gens(self) -> None: ...

    # -- reading ----------------------------------------------------------------------------------------------------
    def _node(self, node: str) -> dict:
        g = self.scene.graph
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        return g["nodes"][node]

    def _upstream(self, node: str) -> str | None:
        for lk in self.scene.graph.get("links", []):
            if lk["to"] == node and lk["in"] == "field":
                return lk["from"]
        return None

    def _onto(self, node: str | None, graph: dict | None = None) -> list[str]:
        """The nodes a Sculpt Layer's Project strokes go to, in wire order."""
        links = (graph or self.scene.graph).get("links", [])
        return [lk["from"] for lk in links if lk["to"] == node and lk["in"] == "project onto"]

    def _stack(self, node: str) -> list[str]:
        """The Sculpt Layer nodes ending at ``node`` (the layer stack), first to last."""
        out = []
        cur: str | None = node
        while cur is not None and self.scene.graph["nodes"].get(cur, {}).get("type") == "sculpt_layer":
            out.append(cur)
            cur = self._upstream(cur)
        return out[::-1]

    def sculpt_layers(self, node: str) -> dict:
        """The layer stack ending at ``node``: each layer's name, tissue, opacity, driver, stroke count, keys, and
        the field under the stack (``base``)."""
        self._node(node)
        stack = self._stack(node)
        base = self._upstream(stack[0]) if stack else node
        rows = []
        for n in stack:
            p = self.scene.graph["nodes"][n]["params"]
            strokes = json.loads(p.get("strokes") or "[]")
            keys = sorted({s["key"] for s in strokes if s.get("key") is not None})
            rows.append({"name": n, "tissue": p.get("tissue", "surface"), "opacity": p.get("opacity", 1.0),
                         "driver": p.get("driver", ""), "strokes": len(strokes), "keys": keys,
                         "bypass": bool(self.scene.graph["nodes"][n].get("bypass", False))})  # fmt: skip
        return {"base": base, "layers": rows}

    def sculpt_body(self, node: str) -> dict:
        """What Sculpt mode needs to know about the body ``node`` outputs: joints, muscles, the pose's joint angles,
        and whether it is a body at all (a plain field sculpts on its surface only)."""
        from ..core.sculpt_nodes import body_of
        from .body import joint_angle

        f = self.field(node)
        if f is None:
            raise _err(f"{node!r} does not output a field")
        b = body_of(f)
        if b is None:
            return {"body": False, "tissues": ["surface"]}
        st = b.state
        return {"body": True, "tissues": list(TARGETS[1:]), "joints": list(st.ch.skeleton.joints),
                "muscles": list(st.muscle_names), "angles": {j: joint_angle(st, j) for j in st.pose},
                "lengths": st.lengths}  # fmt: skip

    # -- changing ---------------------------------------------------------------------------------------------------
    def sculpt_layer_add(self, node: str, tissue: str = "surface", name: str = "") -> dict:
        """Start a new Sculpt Layer after ``node`` (the display moves to it). ``tissue``: where its strokes land
        on a Character Body (surface, bone, muscle, fat, skin, detail)."""
        if tissue not in TARGETS:
            raise _err(f"tissue must be one of {', '.join(TARGETS)}")
        self._node(node)
        if self.field(node) is None:
            raise _err(f"{node!r} does not output a field: sculpt a field node")
        out = {}

        def change(g):
            from ..fields.commands import _insert_after

            nid = g.add_node("sculpt_layer", g.unique_id(name or f"{node}_sculpt", numbered=not name), {})
            g.set_param(nid, "tissue", tissue)
            _insert_after(g, node, nid, "field")
            out["layer"] = nid

        self._edit(f"Sculpt layer ({tissue})", change)
        return out

    def sculpt_layer_set(self, layer: str, **settings) -> dict:
        """Change a layer: ``opacity`` (-2..2), ``tissue``, ``driver`` (a joint whose angle blends in its keyed
        strokes), ``cell`` (metres, 0 automatic)."""
        n = self._node(layer)
        if n["type"] != "sculpt_layer":
            raise _err(f"{layer!r} is not a Sculpt Layer node")
        extra = set(settings) - set(LAYER_SETTINGS)
        if extra:
            raise _err(f"unknown settings {sorted(extra)}; a layer takes {', '.join(LAYER_SETTINGS)}")
        settings.pop("name", None)

        def change(g):
            for k, v in settings.items():
                g.set_param(layer, k, v)
            if {"tissue", "cell"} & set(settings):  # the stored bricks were made on the old tissue or cell
                g.set_param(layer, "gens", "")

        self._edit("Sculpt layer settings", change)
        return {"layer": layer, **settings}

    def sculpt_stroke(self, node: str, stroke: dict, layer: str | None = None, tissue: str | None = None,
                      driver: str | None = None, new_layer: bool = False,
                      project_onto: list[str] | None = None) -> dict:
        """Add one stroke to a Sculpt Layer: ``stroke`` is {brush, radius, strength, dabs: [[x, y, z, pressure],
        ...] in world space as the view shows the field now, invert, falloff, symmetry ("x"), radial, stamp, height,
        cavity, ...} (docs/SCULPT_MODE.md). It goes into ``layer``, or into ``node`` when that is a Sculpt Layer, or
        into a new layer after ``node`` (with ``tissue`` and ``driver``; ``new_layer`` asks for one even when ``node`` is a
        Sculpt Layer). On a Character Body the dabs are moved back into the
        layer's rest frames, so the stroke stays where it was made when the body is posed again; a layer with a
        driver joint records the joint's angle now as the stroke's key (a pose corrective). A "project" stroke
        moves the surface onto other field nodes' surfaces: name them in ``project_onto`` (they are wired into the
        layer and stay its targets); ``invert`` lets it only push outward."""
        plan = self._stroke_plan(node, stroke, layer, tissue, driver, new_layer, project_onto)
        gens_text = self._stroke_gens(plan["target"] or node, plan["f"], plan["body"], plan["p"],
                                      plan["frames_text"], plan["text"], plan["onto"])  # fmt: skip
        change, out = self._stroke_change(node, plan, gens_text)
        try:
            self._edit(f"Sculpt: {plan['brush'].replace('_', ' ')}", change)
        except Exception:
            self._prune_gens()  # a refused stroke: its generations are held by nothing
            raise
        return {**out, "strokes": plan["count"], "key": plan["data"].get("key")}

    def sculpt_op(self, node: str, op: dict, layer: str | None = None, new_layer: bool = False) -> dict:
        """Add one mask, face set or hide op to a Sculpt Layer (one undo step; it replays like a stroke):
        ``op`` is {"op": "mask_filter", "mode": grow|shrink|smooth|sharpen|contrast|invert|clear, "amount": cells},
        {"op": "mask_from", "source": cavity|slope|set, "amount" | "direction" + "angle" | "set", "combine"},
        {"op": "expand", "seed": [x, y, z], "distance": m, "target": mask|set, "set"},
        {"op": "gesture", "shape": box|lasso|line|polyline, "points": [[x, y], ...] in the view's NDC (-1..1),
        "matrix": the view's 4x4 world-to-clip matrix (16 numbers, rows first), "target": mask|unmask|set|hide,
        "set", "combine"}, or {"op": "hide" | "show", "sets": [ids]} (empty = all). The box the op works in
        (``lo``, ``hi``) defaults to the field's bounds. docs/SCULPT_MODE.md "Masks, face sets and gestures"."""
        from . import ops as OP

        if not isinstance(op, dict):
            raise _err("op is an object such as {\"op\": \"mask_filter\", \"mode\": \"grow\"}")
        d = dict(op)
        plan = self._stroke_plan(node, {"brush": "mask", "radius": 1.0, "dabs": [[0.0, 0.0, 0.0]]}, layer, None,
                                 None, new_layer)
        if "lo" not in d or "hi" not in d:
            lo, hi = plan["f"].bounds()
            pad = 4 * 0.004
            d.setdefault("lo", [float(v) - pad for v in lo])
            d.setdefault("hi", [float(v) + pad for v in hi])
        try:
            data = OP.parse(d).to_dict()
        except StrokeError as e:
            raise _err(str(e)) from None
        strokes = json.loads(plan["p"].get("strokes") or "[]")
        strokes.append(data)
        plan.update(data=data, text=json.dumps(strokes, separators=(",", ":")), count=len(strokes), brush=data["op"])
        gens_text = self._stroke_gens(plan["target"] or node, plan["f"], plan["body"], plan["p"],
                                      plan["frames_text"], plan["text"], plan["onto"])  # fmt: skip
        change, out = self._stroke_change(node, plan, gens_text)
        label = data["op"].replace("_", " ") + (f" {data['mode']}" if "mode" in data else "")
        self._edit(f"Sculpt: {label}", change)
        return {**out, "strokes": plan["count"]}

    def sculpt_health(self, node: str, samples: int = 20000) -> dict:
        """Whether the distances round a field's surface are true ones, which trims, bevels, offsets, collisions and
        the view all rely on: {"within": the share of points within 3 cells of the surface where the field changes
        by 0.8 to 1.2 metres a metre, "steepest": its 99th percentile within a cell of the surface (1 is perfect),
        "healthy": bool, "old_strokes": strokes from before new strokes re-measured theirs, "cell": m}. For a Sculpt
        Layer it looks where the layer's strokes are, for another field node everywhere on its surface."""
        from . import health as H

        n = self._node(node)
        f = self.field(node)
        if f is None:
            raise _err(f"{node!r} does not output a field")
        box, old, cell, bend = None, 0, 0.0, None
        if n["type"] == "sculpt_layer":
            p, under = n["params"], self._upstream(node)
            low = self.field(under) if under else None
            if low is not None and json.loads(p.get("strokes") or "[]"):
                spec, _key, cell, state = self._stroke_state(node, low, self._body_of(low), p, p.get("frames", ""),
                                                             p["strokes"], self._onto(node))  # fmt: skip
                old = sum(isinstance(s, Stroke) and s.brush != "mask" and not s.remeasure for s in spec.strokes)
                bs = [g.bounds() for g in state.grids().values() if g.bounds() is not None]
                if bs and self._body_of(low) is None:  # a body's layer keeps its rest frames: look everywhere
                    box = np.min([b[0] for b in bs], 0), np.max([b[1] for b in bs], 0)
                    bend = low.distance
        return {**H.measure(f, cell, box, bend, max(1000, min(int(samples), 200_000))), "old_strokes": old}

    def sculpt_remeasure(self, layer: str) -> dict:
        """Bring a Sculpt Layer from before 2026-12-22 up to date (one undo step): its strokes replay leaving true
        distances behind, which can move what later strokes did by a fraction of a cell."""
        n = self._node(layer)
        if n["type"] != "sculpt_layer":
            raise _err(f"{layer!r} is not a Sculpt Layer node")
        strokes = json.loads(n["params"].get("strokes") or "[]")
        old = [d for d in strokes if "op" not in d and d.get("brush") != "mask" and not d.get("remeasure")]
        if old:
            for d in old:
                d["remeasure"] = True
                if d.get("brush") == "snake_hook":
                    d["old_pull"] = True  # it keeps the shape it was made with

            def change(g):
                g.set_param(layer, "strokes", json.dumps(strokes, separators=(",", ":")))
                g.set_param(layer, "gens", "")

            self._edit("Re-measure the sculpt layer", change)
        return {"layer": layer, "strokes": len(old)}

    def sculpt_marks(self, node: str, limit: int = 20000) -> dict:
        """Where a Sculpt Layer's mask and face sets are, for the view to draw: up to ``limit`` points on the
        surface {"points": [[x, y, z], ...], "mask": [0..1], "set": [ids], "hidden": [ids]}."""
        from .canvas import SPAN

        n = self._node(node)
        if n["type"] != "sculpt_layer":
            raise _err(f"{node!r} is not a Sculpt Layer node")
        under = self._upstream(node)
        f = self.field(under) if under else None
        if f is None:
            return {"points": [], "mask": [], "set": [], "hidden": []}
        p = n["params"]
        *_, state = self._stroke_state(node, f, self._body_of(f), p, p.get("frames", ""), p.get("strokes") or "[]",
                                         self._onto(node))
        keys = set(state.mask.blocks) | set(state.sets.blocks)
        pts, ms, ss = [], [], []
        cell = state.cell
        for k in sorted(keys):
            g0 = np.asarray(k, np.int64) * SPAN
            g1 = g0 + SPAN - 1
            m = state.mask.gather(g0, g1).reshape(-1)
            sv = np.rint(state.sets.gather(g0, g1)).reshape(-1)
            P = state.mask.points(g0, g1).reshape(-1, 3)
            live = (m > 0.05) | (sv > 0)
            if not live.any():
                continue
            P, m, sv = P[live], m[live], sv[live]
            near = np.abs(np.asarray(f.distance(P)).reshape(-1)) <= 1.0 * cell
            pts.append(P[near])
            ms.append(m[near])
            ss.append(sv[near])
        if not pts:
            return {"points": [], "mask": [], "set": [], "hidden": sorted(state.hidden)}
        P, m, sv = np.concatenate(pts), np.concatenate(ms), np.concatenate(ss)
        if len(P) > limit:
            pick = np.linspace(0, len(P) - 1, int(limit)).astype(np.int64)
            P, m, sv = P[pick], m[pick], sv[pick]
        return {"points": P.round(6).tolist(), "mask": m.round(3).tolist(), "set": sv.astype(int).tolist(),
                "hidden": sorted(state.hidden)}

    def sculpt_trim(self, node: str, shape: str, points: list, matrix: list, mode: str = "cut",
                    depth: float = 0.0) -> dict:
        """Trim the shown field with a screen gesture (one undo step): ``shape`` box, lasso, polyline or line,
        ``points`` in the view's NDC (-1..1), ``matrix`` the view's 4x4 world-to-clip matrix (rows first). ``mode``:
        cut (remove what is inside, through the whole field), add (join a slab ``depth`` thick, centred on the
        field), intersect (keep only what is inside); a line always cuts away the side to its left (Line Project).
        The gesture becomes a Field Outline (or Field Half Space) node and a Field Boolean after ``node``; the next
        sculpt stroke starts a new layer above it, so the trim keeps its place in the history."""
        from ..fields.commands import _insert_after
        from . import ops as OP

        if shape not in OP.SHAPES:
            raise _err(f"shape is one of {', '.join(OP.SHAPES)}")
        if mode not in ("cut", "add", "intersect"):
            raise _err("mode is cut, add or intersect")
        try:
            g = OP.parse({"op": "gesture", "shape": shape, "points": points, "matrix": matrix, "lo": [0, 0, 0],
                          "hi": [1, 1, 1]}).data  # fmt: skip
        except StrokeError as e:
            raise _err(str(e)) from None
        f = self.field(node)
        if f is None:
            raise _err(f"there is no field at {node!r} to trim")
        lo, hi = (np.asarray(v, np.float64) for v in f.bounds())
        c = (lo + hi) / 2
        diag = float(np.linalg.norm(hi - lo))
        M = np.asarray(g["matrix"], np.float64).reshape(4, 4)
        try:
            Mi = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            raise _err("the view matrix cannot be inverted") from None

        def ray(xy):
            a = Mi @ [xy[0], xy[1], -1.0, 1.0]
            b = Mi @ [xy[0], xy[1], 1.0, 1.0]
            a, b = a[:3] / a[3], b[:3] / b[3]
            return a, (b - a) / np.linalg.norm(b - a)

        cxy, _ = OP.project(M, c[None])
        o, v = ray(cxy[0])

        def at_plane(xy):
            a, dvec = ray(xy)
            t = float((c - a) @ v) / max(float(dvec @ v), 1e-12)
            return a + t * dvec

        u = at_plane(cxy[0] + [0.1, 0.0]) - c
        u -= (u @ v) * v
        u /= max(float(np.linalg.norm(u)), 1e-12)
        y = np.cross(v, u)
        pts = np.asarray(g["points"], np.float64)
        keep = np.r_[True, np.any(np.abs(np.diff(pts, axis=0)) > 1e-6, axis=1)]  # repeated points: no zero edges
        pts = pts[keep]
        if shape != "line" and len(pts) > 3 and np.allclose(pts[0], pts[-1], atol=1e-6):
            pts = pts[:-1]  # a lasso closed by hand: the outline closes itself
        if len(pts) < (2 if shape in ("line", "box") else 3):
            raise _err("the gesture needs more distinct points")
        W = np.array([at_plane(q) for q in pts])
        from ..core.field_nodes import _euler

        def outline_nodes(gr):
            if shape == "line":
                ln = W[1] - W[0]
                nrm = np.cross(v, ln)
                nrm /= max(float(np.linalg.norm(nrm)), 1e-12)
                mid = (pts[0] + pts[1]) / 2
                perp = np.array([-(pts[1] - pts[0])[1], (pts[1] - pts[0])[0]])
                left = at_plane(mid + 0.05 * perp / max(float(np.linalg.norm(perp)), 1e-12))
                sgn = 1.0 if float((left - W[0]) @ nrm) > 0 else -1.0
                z = -sgn * nrm
                x = ln / max(float(np.linalg.norm(ln)), 1e-12)
                R = np.stack([x, np.cross(z, x), z], 1)
                cut = gr.add_node("field_half_space", gr.unique_id(f"{node}_trim_plane", numbered=True), {})
                gr.set_param(cut, "center", [float(t) for t in W[0]])
                gr.set_param(cut, "rotation", _euler(R))
                return cut, "subtract"
            loc = np.stack([(W - c) @ u, (W - c) @ y], 1)
            if shape == "box":
                lo2, hi2 = loc.min(0), loc.max(0)
                loc = np.array([[lo2[0], lo2[1]], [hi2[0], lo2[1]], [hi2[0], hi2[1]], [lo2[0], hi2[1]]])
            thick = float(depth) if mode == "add" and depth > 0 else 2.2 * diag + 1e-3
            cut = gr.add_node("field_outline", gr.unique_id(f"{node}_trim_shape", numbered=True), {})
            gr.set_param(cut, "shape", "lasso")
            gr.set_param(cut, "points", json.dumps(loc.round(6).tolist(), separators=(",", ":")))
            gr.set_param(cut, "size", [1.0, 1.0, thick])
            gr.set_param(cut, "center", [float(t) for t in c])
            gr.set_param(cut, "rotation", _euler(np.stack([u, y, v], 1)))
            return cut, {"cut": "subtract", "add": "union", "intersect": "intersect"}[mode]

        out = {}

        def change(gr):
            cut, how = outline_nodes(gr)
            b = gr.add_node("field_boolean", gr.unique_id(f"{node}_trim", numbered=True), {})
            gr.set_param(b, "mode", how)
            _insert_after(gr, node, b, "a")
            gr.connect(cut, "field", b, "b")
            out.update(boolean=b, cutter=cut)

        self._edit(f"Sculpt: trim ({shape}, {mode if shape != 'line' else 'project'})", change)
        return out

    def sculpt_extract(self, node: str, mode: str = "extract", face_set: int = 0, thickness: float = 0.004,
                       depth: float = 0.0) -> dict:
        """A new part from a Sculpt Layer's mask (``face_set`` 0) or one face set: ``mode`` extract (a shell
        ``thickness`` thick over the area, outward, a new branch beside the layer), slice_out (the part under the
        area, ``depth`` deep along the surface's normals, 0 = half the field's size, as a new part) or slice (that
        part cut out of the layer's field, and also made a new part). One undo step."""
        from ..fields.commands import _insert_after

        if mode not in ("extract", "slice_out", "slice"):
            raise _err("mode is extract, slice_out or slice")
        n = self._node(node)
        if n["type"] != "sculpt_layer":
            raise _err(f"{node!r} is not a Sculpt Layer node")
        under = self._upstream(node)
        f = self.field(under) if under else None
        if f is None:
            raise _err(f"there is no field under {node!r}")
        p = n["params"]
        *_, state = self._stroke_state(node, f, self._body_of(f), p, p.get("frames", ""), p.get("strokes") or "[]",
                                         self._onto(node))
        marks = self.sculpt_marks(node, limit=10**9)
        P = np.asarray(marks["points"], np.float64).reshape(-1, 3)
        if face_set:
            keep = np.asarray(marks["set"]) == int(face_set)
        else:
            keep = np.asarray(marks["mask"]) >= 0.5
        P = P[keep]
        if not len(P):
            raise _err("nothing is masked" if not face_set else f"face set {face_set} is empty")
        spacing = 2.0 * state.cell
        P = P[np.sort(np.unique(np.floor(P / spacing).astype(np.int64), axis=0, return_index=True)[1])]
        e3 = np.eye(3) * (0.5 * state.cell)
        g = np.stack([np.asarray(f.distance(P + e3[a])) - np.asarray(f.distance(P - e3[a])) for a in range(3)], 1)
        nrm = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
        lo, hi = (np.asarray(v, np.float64) for v in f.bounds())
        reach = float(thickness) if mode == "extract" else -(float(depth) or 0.5 * float(np.linalg.norm(hi - lo)))
        # the region: balls stacked along each point's normal through the new part (outward for a shell, inward for
        # a slice), thinned to at most REGION_MAX balls by widening the spacing
        while True:
            steps = np.arange(0.0, abs(reach) + spacing, spacing) * np.sign(reach or 1.0)
            if len(P) * len(steps) <= REGION_MAX:  # never cut the region short: widen until it all fits
                break
            spacing *= 1.25
            P2 = np.floor(P / spacing).astype(np.int64)
            pick = np.sort(np.unique(P2, axis=0, return_index=True)[1])
            P, nrm = P[pick], nrm[pick]
        Q = (P[:, None, :] + steps[None, :, None] * nrm[:, None, :]).reshape(-1, 3)
        P = Q[np.sort(np.unique(np.floor(Q / spacing).astype(np.int64), axis=0, return_index=True)[1])]
        region = json.dumps(P.round(5).tolist(), separators=(",", ":"))
        out = {}

        def make(gr, m, name):
            nid = gr.add_node("sculpt_extract", gr.unique_id(f"{node}_{name}", numbered=True), {})
            gr.set_param(nid, "mode", m)
            gr.set_param(nid, "region", region)
            gr.set_param(nid, "spacing", float(spacing))
            gr.set_param(nid, "thickness", float(thickness))
            return nid

        def change(gr):
            if mode == "slice":
                rest = make(gr, "slice_rest", "slice")
                _insert_after(gr, node, rest, "field")
                piece = make(gr, "slice_out", "piece")
                gr.connect(node, "field", piece, "field")
                out.update(rest=rest, part=piece)
            else:
                part = make(gr, mode, "extract" if mode == "extract" else "piece")
                gr.connect(node, "field", part, "field")
                out["part"] = part

        self._edit(f"Sculpt: {mode.replace('_', ' ')}", change)
        return {**out, "points": len(P)}

    def _body_of(self, f):
        from ..core.sculpt_nodes import body_of

        return body_of(f)

    def _sculpt_preview(self, node: str, stroke: dict, layer: str | None = None, tissue: str | None = None,
                        driver: str | None = None, new_layer: bool = False,
                        project_onto: list[str] | None = None) -> tuple[dict, str, dict]:
        """The graph as it would be with ``stroke`` added (sculpt_stroke's arguments), for the view to show a
        stroke while it is drawn: (graph data, the node to show, the plan for _sculpt_dirty). Nothing is cooked into the scene or undo; the
        layer replays only this stroke (the state before it is remembered, layer.cook), so the last preview of a
        stroke is the same cook the finished stroke makes. Not a tool (the app calls it off the UI thread)."""
        from ..core import nodegraph as G

        plan = self._stroke_plan(node, stroke, layer, tissue, driver, new_layer, project_onto)
        g = G.Graph.fork(self.scene.graph)
        change, out = self._stroke_change(node, plan, None)
        change(g)
        shown = g.data.get("display") or out["layer"] or node
        return g.data, shown, plan

    def _stroke_plan(self, node, stroke, layer, tissue, driver, new_layer, project_onto=None) -> dict:
        """sculpt_stroke's checks and data: the target layer, its params, the field under it and the new strokes
        text (dabs moved into the layer's rest frames on a body)."""
        from ..core.sculpt_nodes import body_of
        from .body import Frames, joint_angle

        try:
            st = Stroke.from_dict(stroke)
        except StrokeError as e:
            raise _err(str(e)) from None
        if not len(st.dabs):
            raise _err("a stroke needs at least one dab")
        self._node(node)
        is_layer = self.scene.graph["nodes"][node]["type"] == "sculpt_layer"
        target = layer or (node if is_layer and not new_layer else None)
        if tissue is not None and tissue not in TARGETS:
            raise _err(f"tissue must be one of {', '.join(TARGETS)}")
        if target is None:  # a new layer after node: made in the same undo step as its first stroke
            p = {"tissue": tissue or "surface", "frames": "", "strokes": "[]", "driver": driver or ""}
            under = node
        else:
            n = self._node(target)
            if n["type"] != "sculpt_layer":
                raise _err(f"{target!r} is not a Sculpt Layer node")
            p = n["params"]
            under = self._upstream(target)
        f = self.field(under) if under else None
        if f is None:
            raise _err(f"there is no field under {target or node!r} to sculpt")
        body = body_of(f)
        wired = self._onto(target)
        onto = wired + [t for t in dict.fromkeys(project_onto or ()) if t not in wired]
        if st.brush == "project":
            if not onto:
                raise _err("the Project brush needs something to project onto: name other field nodes in project_onto "
                           "(Sculpt mode: Project Onto)")
            for t in onto:
                self._node(t)
                if t == (target or node) or self.field(t) is None:
                    raise _err(f"cannot project onto {t!r}: pick another node that outputs a field")
        strokes = json.loads(p.get("strokes") or "[]")
        # New strokes leave true distances behind (Stroke.remeasure). A layer from before that keeps adding its
        # strokes the way it always did, so it looks as it was saved; sculpt_remeasure brings it up to date.
        st.remeasure = st.remeasure or all(d.get("remeasure") for d in strokes if "op" not in d and
                                           d.get("brush") != "mask")
        data = st.to_dict()
        frames_text = p.get("frames", "")
        if body is not None:
            state = body.state
            tissue_now = p.get("tissue", "surface")
            tissue_now = "skin" if tissue_now == "surface" else tissue_now
            frames = Frames.from_dict(json.loads(frames_text)) if frames_text else Frames.capture(state, tissue_now)
            if not frames_text:
                frames_text = json.dumps(frames.to_dict(), separators=(",", ":"))
            if not frames.identity(state):
                q = frames.map(state, st.dabs[:, :3], to_rest=True)
                data["dabs"] = [[round(float(v), 6) for v in row] + [round(float(pr), 3)]
                                for row, pr in zip(q, st.dabs[:, 3], strict=True)]  # fmt: skip
            drv = p.get("driver", "")
            if drv:
                ang = joint_angle(state, drv)
                if ang > 1.0:
                    data["key"] = round(ang, 2)
        strokes.append(data)
        return {"target": target, "p": p, "f": f, "body": body, "data": data, "frames_text": frames_text,
                "text": json.dumps(strokes, separators=(",", ":")), "count": len(strokes), "brush": st.brush,
                "onto": onto}

    def _stroke_change(self, node: str, plan: dict, gens_text: str | None):
        """The graph change that adds a planned stroke (``gens_text`` None: the stored bricks are left as they
        are; they no longer match the strokes, so the layer replays). Returns (change, out)."""
        target, p, text, frames_text = plan["target"], plan["p"], plan["text"], plan["frames_text"]
        out = {"layer": target}

        def change(g):
            nid = target
            if nid is None:
                from ..fields.commands import _insert_after

                nid = g.add_node("sculpt_layer", g.unique_id(f"{node}_sculpt", numbered=True), {})
                g.set_param(nid, "tissue", p["tissue"])
                if p["driver"]:
                    g.set_param(nid, "driver", p["driver"])
                _insert_after(g, node, nid, "field")
                out["layer"] = nid
            have = self._onto(nid, g.data)
            for t in plan["onto"]:
                if t not in have:
                    g.connect(t, g.type_of(t).outputs[0].name, nid, "project onto")
            g.set_param(nid, "strokes", text)
            if frames_text != p.get("frames", ""):
                g.set_param(nid, "frames", frames_text)
            if gens_text is not None:
                g.set_param(nid, "gens", gens_text)

        return change, out

    def _stroke_gens(self, who: str, f, body, p: dict, frames_text: str, text: str, onto=()) -> str:
        """Replay the layer with its new stroke (only the new stroke: the state before it is remembered; a live
        stroke the view already made is remembered whole) and hold its brick generations, so the undo step and the
        saved scene keep them. Returns the node's new ``gens`` parameter."""
        from ..unified.gen import remember
        from . import layer as LY

        spec, key, cell, state = self._stroke_state(who, f, body, p, frames_text, text, onto)
        for g in state.all_gens():
            self._gens.setdefault(g.hash(), g)
            remember(g)
        return LY.stored_text(spec, key, cell, state)

    def _stroke_state(self, who: str, f, body, p: dict, frames_text: str, text: str, onto=()):
        """The layer's state (LayerGens) with strokes ``text``: (spec, base key, cell, state). ``onto``:
        the nodes its Project strokes go to."""
        from ..core.sculpt_nodes import body_state, plain_state
        from . import layer as LY

        pp = {"tissue": p.get("tissue", "surface"), "cell": p.get("cell", 0.0), "frames": frames_text,
              "gens": p.get("gens", "")}  # fmt: skip
        try:
            spec = LY.parse(text)
            fields = [t for t in (self.field(n) for n in onto) if t is not None]
            if body is None:
                state, key, cell = plain_state(f, pp, spec, fields)
            else:
                state, key, cell, _fr, _t = body_state(who, body, pp, spec, fields)
        except (StrokeError, ValueError) as e:
            raise _err(str(e)) from None
        return spec, key, cell, state

    def _sculpt_dirty(self, node: str, plan: dict, before) -> tuple[object, Any]:
        """After a preview cooked: the layer's brick generation for the stroke's key and the bricks (Morton keys,
        level 0) that differ from ``before`` (a generation of the same layer, or None: all of them). This is the
        dirty list a viewport that uploads bricks itself takes (generation + dirty keys)."""
        from .gens import _core

        *_, state = self._stroke_state(plan["target"] or node, plan["f"], plan["body"], plan["p"],
                                       plan["frames_text"], plan["text"], plan["onto"])  # fmt: skip
        work = state.work(plan["data"].get("key"))
        if before is None:
            return work, None
        return work, _core().sculpt_changed(work, before)


def dab_positions(points: np.ndarray, radius: float, spacing: float = 0.1) -> np.ndarray:
    """Even dabs along a stroke's path: one every ``spacing`` radii (Blender's spacing, as a fraction)."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    if len(p) < 2:
        return p
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    step = max(radius * max(spacing, 0.01), 1e-9)
    t = np.arange(0.0, s[-1] + 1e-12, step)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(3)], 1)


def stabilize(points: np.ndarray, rope: float) -> np.ndarray:
    """Lazy mouse: the stroke follows the pointer on a rope ``rope`` metres long, so hand jitter shorter than the
    rope never reaches the surface and corners round off (Blender's stabilize stroke). 0 = off."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    if rope <= 0 or len(p) < 2:
        return p
    out = [p[0]]
    cur = p[0].copy()
    for q in p[1:]:
        d = q - cur
        n = float(np.linalg.norm(d))
        if n > rope:
            cur = cur + d * (1.0 - rope / n)
            out.append(cur.copy())
    if len(out) == 1:
        out.append(cur.copy())
    return np.asarray(out)


def jitter(dabs: np.ndarray, radius: float, amount: float, seed: int = 0) -> np.ndarray:
    """Dabs moved at random by up to ``amount`` radii across the stroke (the same every replay: seeded)."""
    d = np.asarray(dabs, np.float64).reshape(-1, 3)
    if amount <= 0 or len(d) == 0:
        return d
    rng = np.random.default_rng(seed)
    off = rng.uniform(-1.0, 1.0, d.shape)
    if len(d) > 1:  # only across the stroke: take out the part along it
        t = np.gradient(d, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        off -= (off * t).sum(1, keepdims=True) * t
    return d + off * (amount * radius)

