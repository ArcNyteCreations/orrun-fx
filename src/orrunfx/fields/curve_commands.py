# SPDX-License-Identifier: GPL-3.0-or-later
"""Curve mode's commands: make a Field Spline or a Field NURBS Surface and edit its points (each edit is one undo
step). docs/CURVES.md."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import json

from . import curves as CV
from . import nurbs_surface as NS

CURVE_COMMANDS = ("curve_new", "curve_edit", "curve_points", "nurbs_new", "nurbs_edit", "nurbs_points")
CURVE_READS = ("curve_points", "nurbs_points")
CURVE_OPS = ("add", "extrude", "move", "subdivide", "delete", "cyclic", "handle", "reverse", "snap", "draw",
             "set", "type")  # fmt: skip


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class CurveCommands:
    if TYPE_CHECKING:
        scene: Any

        def field(self, node: str, frame: float = 0.0, graph: dict | None = None) -> Any: ...
        def geometry(self, node: str, frame: float = 0.0) -> Any: ...
        def _edit(self, label: str, change: Callable) -> Any: ...
        def _set_paint_stack(self, *a: Any, **k: Any) -> Any: ...

    def _curve_node(self, node: str) -> dict:
        n = self.scene.graph["nodes"].get(node)
        if n is None or n["type"] != "field_spline":
            raise _err(f"{node!r} is not a Field Spline")
        return n

    def curve_points(self, node: str) -> dict:
        """A Field Spline's control points (co, left and right handles, handle type, radius, tilt, weight), its type,
        whether it is closed, a NURBS curve's order and knots, and its length in metres."""
        from ..core.curve_nodes import curve_form, curve_points

        n = self._curve_node(node)
        p = {**n.get("params", {})}
        pts = curve_points(node, p.get("points", ""))
        cyc = bool(p.get("cyclic", False))
        kind = p.get("type", "bezier")
        order, knots = curve_form(node, p)
        try:
            length = CV.length(pts, cyc, kind, order, knots) if len(pts) > 1 else 0.0
        except ValueError as e:
            raise _err(f"{node}: {e}") from None
        return {"points": pts, "type": kind, "cyclic": cyc, "order": order, "knots": knots, "length": length}

    def curve_new(self, name: str = "curve", points: list | None = None, profile: str = "circle",
                  radius: float = 0.01) -> dict:
        """Add a Field Spline (shown in the viewport) through ``points`` ([[x, y, z], ...], at least two; auto
        handles), swept with a ``profile`` (circle, rect, custom) of ``radius``. One undo step."""
        try:
            pts = [CV.point(p) for p in (points or [[-0.15, 0, 0], [0.15, 0, 0]])]
        except (TypeError, ValueError) as e:  # (TypeError: ``points`` is no list)
            raise _err(str(e)) from None
        if len(pts) < 2:
            raise _err("a curve needs at least two points")
        text = json.dumps(CV.recalc(pts), separators=(",", ":"))
        out: dict = {}

        def change(g):
            nid = g.add_node("field_spline", g.unique_id(name, numbered=False),
                             {"points": text, "profile": profile, "radius": float(radius)})  # fmt: skip
            g.set_flag(nid, "display", True)
            out["node"] = nid

        self._edit(f"new curve {name}", change)
        return {**out, "points": len(pts)}

    def curve_edit(self, node: str, op: str, indices: list | None = None, co: list | None = None,
                   left: list | None = None, right: list | None = None, handle: str = "", end: int = -1,
                   target: str = "", offset: float = 0.0, samples: list | None = None, tolerance: float = 0.005,
                   radius: float | None = None, tilt: float | None = None, at: int | None = None,
                   kind: str = "", weight: float | None = None, factor: float | None = None) -> dict:
        """One Curve mode edit of a Field Spline (one undo step). ``op``:
        add (Pen click: a point at ``co``, before index ``at`` or at the end), extrude (a new point at ``co`` after
        ``end`` -1 or before ``end`` 0), move (point ``indices[0]`` to ``co``, or its ``left`` / ``right``
        handle), subdivide (split the segments between the selected ``indices``, shape kept), delete, cyclic
        (toggle closed), handle (set ``handle`` auto, vector, aligned or free on ``indices``), reverse (switch
        direction), snap (put ``indices``, or all, on ``target``'s surface, ``offset`` above it), draw (replace the
        points with a freehand stroke ``samples`` fitted within ``tolerance`` m), set (``radius``, ``tilt``
        and/or NURBS ``weight`` on ``indices``, or their own weights times ``factor``), type (``kind`` bezier, poly or nurbs)."""
        from ..core.curve_nodes import curve_form, curve_points

        if op not in CURVE_OPS:
            raise _err(f"op must be one of {', '.join(CURVE_OPS)}")
        n = self._curve_node(node)
        prm = dict(n.get("params", {}))
        pts = curve_points(node, prm.get("points", ""))
        cyc = bool(prm.get("cyclic", False))
        kind_now = prm.get("type", "bezier")
        sel = [int(i) for i in (indices or [])]
        if any(not -len(pts) <= i < len(pts) for i in sel):
            raise _err(f"indices must be 0..{len(pts) - 1}")
        sets: dict = {}
        try:
            if op == "add":
                if co is None:
                    raise _err("add needs co [x, y, z]")
                pts = CV.add(pts, co, at, cyc)
            elif op == "extrude":
                if co is None:
                    raise _err("extrude needs co [x, y, z]")
                pts = CV.extrude(pts, end, co, cyc)
            elif op == "move":
                if not sel:
                    raise _err("move needs indices [i]")
                pts = CV.move(pts, sel[0], co, left, right, cyc)
            elif op == "subdivide" and kind_now == "nurbs":
                if cyc:
                    raise _err("a closed NURBS curve can't be subdivided: open it first (C), then close it again")
                pts, new, order = CV.subdivide_nurbs(pts, sel or range(len(pts)), *curve_form(node, prm))
                sets.update(knots="custom", knot_vector=json.dumps(new, separators=(",", ":")), order=order)
            elif op == "subdivide":
                pts = CV.subdivide(pts, sel or list(range(len(pts))), cyc, kind_now)
            elif op == "delete":
                if not sel:
                    raise _err("delete needs indices")
                pts = CV.delete(pts, sel, cyc)
            elif op == "cyclic":
                sets["cyclic"] = not cyc
            elif op == "handle":
                pts = CV.set_handle(pts, sel or list(range(len(pts))), handle, cyc)
            elif op == "reverse":
                pts = CV.reverse(pts)
                if prm.get("knots") == "custom":
                    kv = [float(v) for v in curve_form(node, prm)[1]]
                    sets["knot_vector"] = json.dumps([kv[0] + kv[-1] - v for v in kv[::-1]], separators=(",", ":"))
            elif op == "snap":
                f = self.field(target) if target else None
                if f is None:
                    raise _err(f"snap needs a target field node, got {target!r}")
                keep = set(sel) if sel else None
                moved = CV.snap(pts, f, cyc, float(offset))
                pts = [m if keep is None or i in keep else p for i, (p, m) in enumerate(zip(pts, moved, strict=True))]
                pts = CV.recalc(pts, cyc)
            elif op == "draw":
                if not samples or len(samples) < 2:
                    raise _err("draw needs samples: the stroke's points [[x, y, z], ...]")
                pts = CV.fit(samples, float(tolerance), cyc)
            elif op == "set":
                pts = CV.set_values(pts, sel or list(range(len(pts))), radius, tilt, weight, factor)
            else:
                if kind not in CV.KINDS:
                    raise _err(f"type needs kind {', '.join(CV.KINDS)}")
                sets["type"] = kind
        except ValueError as e:
            raise _err(str(e)) from None
        if len(pts) > CV.MAX_POINTS:
            raise _err(f"a curve holds at most {CV.MAX_POINTS} points")
        text = json.dumps(pts, separators=(",", ":"))
        count = op in ("add", "extrude", "delete", "draw") or (op == "subdivide" and kind_now != "nurbs")
        if count and prm.get("knots") == "custom":
            sets.update(knots="endpoint", knot_vector="")  # knots of their own fit one number of points only

        def change(g):
            g.set_param(node, "points", text)
            for k, v in sets.items():
                g.set_param(node, k, v)

        self._edit(f"Curve: {op}", change)
        return {"node": node, "points": len(pts), **sets}

    # -- NURBS surfaces -------------------------------------------------------------------------------------------
    def _surface(self, node: str) -> dict:
        from ..core.nurbs_nodes import surface_of

        n = self.scene.graph["nodes"].get(node)
        if n is None or n["type"] != "field_nurbs_surface":
            raise _err(f"{node!r} is not a Field NURBS Surface")
        return surface_of(node, n.get("params", {}))

    def nurbs_points(self, node: str) -> dict:
        """A Field NURBS Surface's control net: ``points`` [[x, y, z, weight], ...] in rows of ``nv``, its size
        ``nu`` x ``nv``, orders and knots, and whether it closes on itself (then it can be solid)."""
        from splatchar.model import nurbs as NB

        s = self._surface(node)
        return {**s, "closed": NB.closes(s)}

    def nurbs_new(self, name: str = "surface", shape: str = "sheet") -> dict:
        """Add a Field NURBS Surface (shown in the viewport): ``shape`` sheet, tube, sphere or torus. One undo step."""
        if shape not in NS.SHAPES[:-1]:
            raise _err(f"shape must be one of {', '.join(NS.SHAPES[:-1])}")
        out: dict = {}

        def change(g):
            nid = g.add_node("field_nurbs_surface", g.unique_id(name, numbered=False), {"shape": shape})
            g.set_flag(nid, "display", True)
            out["node"] = nid

        self._edit(f"new NURBS {shape}", change)
        return out

    def nurbs_edit(self, node: str, op: str, indices: list | None = None, co: list | None = None,
                   by: list | None = None, weight: float | None = None, along: str = "u",
                   factor: float | None = None) -> dict:
        """One edit of a Field NURBS Surface's control points (one undo step; the surface keeps its own points from
        then on: shape custom). ``op``: move (``indices`` ``by`` [x, y, z], or the first of them to ``co`` and the
        others along with it), weight (``weight`` on ``indices``, above 1 pulls the surface closer; or
        their own weights times ``factor``, which keeps their ratios), insert (a new
        row of points after the row of ``indices[0]``, ``along`` u or v; the shape is kept exactly). Points lying on
        one another, as at a sphere's poles, move together."""
        s = self._surface(node)
        try:
            new = NS.edit(s, op, [int(i) for i in (indices or [])], co, by, weight, along, factor)
        except ValueError as e:
            raise _err(str(e)) from None
        text = json.dumps(new, separators=(",", ":"))

        def change(g):
            g.set_param(node, "net", text)
            g.set_param(node, "shape", "custom")

        self._edit(f"NURBS: {op}", change)
        return {"node": node, "nu": new["nu"], "nv": new["nv"]}
