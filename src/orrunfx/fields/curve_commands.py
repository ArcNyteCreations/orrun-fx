# SPDX-License-Identifier: GPL-3.0-or-later
"""Curve mode's commands: make a Field Spline and edit its points (each edit is one undo step). docs/CURVES.md."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import json

from . import curves as CV

CURVE_COMMANDS = ("curve_new", "curve_edit", "curve_points")
CURVE_READS = ("curve_points",)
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
        """A Field Spline's control points (co, left and right handles, handle type, radius, tilt), its type,
        whether it is closed, and its length in metres."""
        from ..core.curve_nodes import curve_points

        n = self._curve_node(node)
        p = {**n.get("params", {})}
        pts = curve_points(node, p.get("points", ""))
        cyc = bool(p.get("cyclic", False))
        kind = p.get("type", "bezier")
        return {"points": pts, "type": kind, "cyclic": cyc,
                "length": CV.length(pts, cyc, kind) if len(pts) > 1 else 0.0}  # fmt: skip

    def curve_new(self, name: str = "curve", points: list | None = None, profile: str = "circle",
                  radius: float = 0.01) -> dict:
        """Add a Field Spline (shown in the viewport) through ``points`` ([[x, y, z], ...], at least two; auto
        handles), swept with a ``profile`` (circle, rect, custom) of ``radius``. One undo step."""
        pts = [CV.point(p) for p in (points or [[-0.15, 0, 0], [0.15, 0, 0]])]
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
                   kind: str = "") -> dict:
        """One Curve mode edit of a Field Spline (one undo step). ``op``:
        add (Pen click: a point at ``co``, before index ``at`` or at the end), extrude (a new point at ``co`` after
        ``end`` -1 or before ``end`` 0), move (point ``indices[0]`` to ``co``, or its ``left`` / ``right``
        handle), subdivide (split the segments between the selected ``indices``, shape kept), delete, cyclic
        (toggle closed), handle (set ``handle`` auto, vector, aligned or free on ``indices``), reverse (switch
        direction), snap (put ``indices``, or all, on ``target``'s surface, ``offset`` above it), draw (replace the
        points with a freehand stroke ``samples`` fitted within ``tolerance`` m), set (``radius`` and/or ``tilt``
        on ``indices``), type (``kind`` bezier or poly)."""
        from ..core.curve_nodes import curve_points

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
                pts = CV.set_values(pts, sel or list(range(len(pts))), radius, tilt)
            else:
                if kind not in ("bezier", "poly"):
                    raise _err("type needs kind bezier or poly")
                sets["type"] = kind
        except ValueError as e:
            raise _err(str(e)) from None
        if len(pts) > CV.MAX_POINTS:
            raise _err(f"a curve holds at most {CV.MAX_POINTS} points")
        text = json.dumps(pts, separators=(",", ":"))

        def change(g):
            g.set_param(node, "points", text)
            for k, v in sets.items():
                g.set_param(node, k, v)

        self._edit(f"Curve: {op}", change)
        return {"node": node, "points": len(pts), **sets}
