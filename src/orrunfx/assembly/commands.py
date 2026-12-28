# SPDX-License-Identifier: GPL-3.0-or-later
"""The Parts workspace's commands (MCP group ``parts``): what its tools do, by script. Points are world points on the hull or
near it; each change is one undo step."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

PARTS_COMMANDS = ("parts_add", "parts_panel", "parts_split", "parts_bolt", "parts_bolt_ring", "parts_rib", "parts_ribs_behind", "parts_hinge",
                  "parts_open", "parts_set", "parts_lay_over", "parts_move", "parts_remove", "parts_mirror", "parts_list", "parts_check", "parts_fix",
                  "parts_ruler")  # fmt: skip
PARTS_READS = ("parts_list", "parts_check", "parts_ruler")


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _xyz(v, what: str) -> np.ndarray:
    try:
        x = np.asarray(v, float)
    except (TypeError, ValueError):
        x = np.zeros(0)
    if x.shape != (3,) or not np.all(np.isfinite(x)):
        raise _err(f"{what} must be a point [x, y, z]")
    return x


class PartsCommands:
    """Mixed into the Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any

        def field(self, node: str, frame: float = 0.0, graph: dict | None = None) -> Any: ...
        def _edit(self, label: str, change: Callable) -> Any: ...

    # -- the node ------------------------------------------------------------------------------------------------------
    def _parts_build(self, node: str):
        """The assembly on its hull as it is now (a copy: changing it changes nothing yet)."""
        from ..core import nodegraph as G
        from . import spec as S
        from .build import Build

        g: dict[str, Any] = self.scene.graph or {"nodes": {}, "links": []}
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        if g["nodes"][node]["type"] != "field_parts":
            raise _err(f"{node!r} holds no parts: parts_add puts a Field Parts node on a field")
        src = next((lk["from"] for lk in g["links"] if lk["to"] == node and lk["in"] == "field"), None)
        if src is None:
            raise _err(f"{node!r} has no base shape: wire a field into it")
        try:
            hull = self.field(src)
            if hull is None:
                raise _err(f"{src!r} makes no field")
            return Build(hull, S.parse(g["nodes"][node]["params"].get("parts", "{}")))
        except (S.AssemblyError, G.GraphError) as e:
            raise _err(str(e)) from None

    def _parts_edit(self, node: str, label: str, change: Callable) -> Any:
        """``change(build)`` on a copy, checked whole, then stored as one undo step."""
        from ..fields.model import FieldError
        from . import spec as S
        from .build import Build

        b = self._parts_build(node)
        try:
            out = change(b)
            text = S.dumps(b.a)
            Build(b.hull, S.parse(text)).pieces()  # what can't be built is refused here, and nothing changes
        except (S.AssemblyError, FieldError) as e:
            raise _err(str(e)) from None
        self._edit(label, lambda g: g.set_param(node, "parts", text))
        return out

    def parts_add(self, node: str) -> dict:
        """Start building by parts on ``node``'s field: puts a Field Parts node after it, or answers the one there. The
        field becomes the hull the parts follow; it is no longer shown itself once there is a part."""
        from ..fields.commands import _insert_after

        g: dict[str, Any] = self.scene.graph or {"nodes": {}, "links": []}
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        if g["nodes"][node]["type"] == "field_parts":
            return {"node": node, "added": False}
        there = next((lk["to"] for lk in g["links"] if lk["from"] == node and g["nodes"][lk["to"]]["type"] == "field_parts"), None)
        if there is not None:
            return {"node": there, "added": False}
        if self.field(node) is None:
            raise _err(f"{node!r} makes no field: parts need a field to follow")
        out: dict = {}

        def change(gr):
            out["node"] = gr.add_node("field_parts", gr.unique_id(f"{node}_parts"), {})
            _insert_after(gr, node, out["node"], "field")

        self._edit(f"build parts on {node}", change)
        return {**out, "added": True}

    # -- making parts --------------------------------------------------------------------------------------------------
    def parts_panel(self, node: str, start: list | None = None, end: list | None = None, corners: list | None = None, turn: float = 0.0,
                    snap: float = 0.03, step: float = 0.0, settings: dict | None = None) -> dict:
        """Draw a panel on the hull from corner ``start`` to corner ``end`` (or give all its ``corners``, counter-clockwise from
        outside). Its sides line up with the nearest panel and are pulled onto edges nearer than ``snap`` metres, so
        neighbours share a seam and keep the set gap; ``step`` rounds sizes, ``turn`` turns it (degrees). ``settings``: name,
        t (thickness, m), corner (radius), style (round, flat), edge (bevel), side (in, centre, out), material."""
        from . import edit as E

        def change(b):
            if corners is not None:
                pts = E.on_hull(b.hull, [_xyz(c, "a corner") for c in corners])
                n = E.normals(b.hull, E.on_hull(b.hull, pts.mean(0)))[0]
                if np.cross(pts - pts.mean(0), np.roll(pts, -1, 0) - pts.mean(0)).sum(0) @ n < 0:
                    pts = pts[::-1]
                return E.add_panel(b.a, pts, **(settings or {}))
            p, q = (E.on_hull(b.hull, _xyz(v, w))[0] for v, w in ((start, "start"), (end, "end")))
            fr = E.frame(b, p, turn=float(turn))
            return E.add_panel(b.a, E.rectangle(b, fr, E.snap(b, fr, p, snap, step), E.snap(b, fr, q, snap, step)), **(settings or {}))

        return {"part": self._parts_edit(node, "draw a panel", change)}

    def parts_split(self, node: str, part: str, at: list, turn: float = 0.0, way: list | None = None) -> dict:
        """Cut panel ``part`` in two through ``at``, along its first edge turned by ``turn`` degrees, or along the direction
        ``way``. The set gap opens between the two; bolts and holes stay where they are."""
        from . import edit as E

        def change(b):
            if part not in b.panels:
                raise _err(f"no panel {part!r}")
            p = _xyz(at, "at")
            pts = np.asarray(b.panels[part]["corners"], float)
            d = _xyz(way, "way") if way is not None else E.frame(b, p, pts[1] - pts[0], float(turn)).x
            return E.split(b, part, p, d)

        return {"parts": list(self._parts_edit(node, f"split {part}", change))}

    def parts_bolt(self, node: str, at: list, size: str = "M6", head: str = "countersunk", sink: float = 0.0, length: float = 0.0) -> dict:
        """Put a bolt through whatever is at ``at``: the panel and each rib behind it get their holes. ``size`` M3 to M12,
        ``head`` countersunk, socket or hex, ``sink`` how deep a socket or hex head sits in the panel (counterbore, m),
        ``length`` 0 for as long as it needs."""
        from . import edit as E

        def change(b):
            return E.add_bolt(b.a, E.on_hull(b.hull, _xyz(at, "at"))[0], size=size, head=head, sink=sink, length=length)

        key = self._parts_edit(node, "add a bolt", change)
        h = self._parts_build(node).held[key]
        return {"part": key, "holds": [k for k in (h["panel"], *h["under"], *h["ribs"]) if k]}

    def parts_bolt_ring(self, node: str, part: str, spacing: float = 0.085, count: int = 0, edges: list | None = None, size: str = "M6",
                        head: str = "countersunk", sink: float = 0.0) -> dict:
        """Bolts round panel ``part`` wherever a rib is behind its edge, ``spacing`` metres apart, or ``count`` along each
        edge. ``edges`` (numbers from 0): only along these, for part of the ring or a single row."""
        from . import edit as E

        if isinstance(spacing, bool) or not isinstance(spacing, (int, float)) or not 0.005 <= spacing <= 10:
            raise _err("spacing must be from 0.005 to 10 m")
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 500:
            raise _err("count must be from 0 to 500")

        def change(b):
            if part not in b.panels:
                raise _err(f"no panel {part!r}")
            if edges is not None and any(isinstance(e, bool) or not isinstance(e, int) or not 0 <= e < len(b.panels[part]["corners"]) for e in edges):
                raise _err(f"{part} has edges 0 to {len(b.panels[part]['corners']) - 1}")
            return E.ring(b, part, float(spacing), count, edges, size, head, sink)

        return {"parts": self._parts_edit(node, f"bolt {part} on", change)}

    def parts_rib(self, node: str, start: list, end: list, settings: dict | None = None) -> dict:
        """A rib behind the panels from ``start`` to ``end``. ``settings``: name, w (width, m), depth (m), material."""
        from . import edit as E

        def change(b):
            p = E.on_hull(b.hull, [_xyz(start, "start"), _xyz(end, "end")])
            return E.add_rib(b.a, p[0], p[1], **(settings or {}))

        return {"part": self._parts_edit(node, "add a rib", change)}

    def parts_ribs_behind(self, node: str, parts: list | None = None, w: float = 0.05, depth: float = 0.012, material: str = "steel") -> dict:
        """The frame in one go: a rib behind every edge of these panels (none given: all) that has none yet."""
        from . import edit as E

        def change(b):
            for k in parts or ():
                if k not in b.panels:
                    raise _err(f"no panel {k!r}")
            return E.ribs_behind(b, parts, w, depth, material)

        return {"parts": self._parts_edit(node, "ribs behind the panels", change)}

    def parts_hinge(self, node: str, part: str, edge: int | None = None, at: list | None = None, limit: float = 110.0, off: bool = False,
                    together: str | None = None) -> dict:
        """Hang panel ``part`` on one of its edges (by number, or the one nearest ``at``) so it opens up to ``limit`` degrees;
        ``off`` takes the hinge away. The hinge has to lie on a straight edge. The bolts that held the panel go.
        ``together``: another hinged panel that opens with it, as double doors do ("" for each on its own)."""
        from . import edit as E

        def change(b):
            if part not in b.panels:
                raise _err(f"no panel {part!r}")
            i = edge
            if off:
                i = None
            elif i is None:
                if at is None:
                    raise _err("give an edge, or a point at beside it")
                near = E.nearest_edge(b, E.on_hull(b.hull, _xyz(at, "at"))[0], [part])
                i = None if near is None else near[1]
            elif isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(b.panels[part]["corners"]):
                raise _err(f"{part} has edges 0 to {len(b.panels[part]['corners']) - 1}")
            E.set_hinge(b, part, i, limit)
            if together is not None and not off:
                E.together(b, part, together)
            return i

        return {"part": part, "edge": self._parts_edit(node, f"{'unhinge' if off else 'hinge'} {part}", change)}

    def parts_open(self, node: str, part: str, angle: float) -> dict:
        """Open a hinged panel to ``angle`` degrees (0 shuts it; at most its limit), and the one that opens together with it."""

        def change(b):
            p = b.panels.get(part)
            if p is None or p["hinge"] is None:
                raise _err(f"{part!r} is no panel on a hinge")
            p["open"] = float(np.clip(angle, 0.0, p["hinge"]["limit"]))
            pair = b.panels.get(p["hinge"]["with"])
            if pair is not None:
                pair["open"] = float(np.clip(angle, 0.0, pair["hinge"]["limit"]))
            return p["open"]

        return {"part": part, "open": self._parts_edit(node, f"open {part}", change)}

    # -- changing them -------------------------------------------------------------------------------------------------
    def parts_set(self, node: str, parts: list, values: dict) -> dict:
        """Change settings of some parts at once (parts_list shows them), or with no parts the assembly's own: gap (m) and fit
        (close, medium, free: how wide bolt holes are)."""
        from . import spec as S

        if not isinstance(values, dict) or not values:
            raise _err("values must be the settings to change, like {\"t\": 0.004}")

        def change(b):
            for x in [S.find(b.a, k)[1] for k in parts] if parts else [b.a]:
                for k, v in values.items():
                    if k in ("id", "version", "panels", "bolts", "ribs") or k not in x:
                        raise _err(f"no setting {k!r}")
                    x[k] = copy.deepcopy(v)

        self._parts_edit(node, f"change {', '.join(values)}", change)
        return {"parts": list(parts)}

    def parts_lay_over(self, node: str, part: str, clearance: float = 0.0) -> dict:
        """Lift panel ``part`` so that it lies on top of every panel its outline crosses, as overlapping hull plates or roof tiles
        do, ``clearance`` metres above them. Bolts through both hold both. parts_set lift 0 puts it back."""
        from . import edit as E

        if isinstance(clearance, bool) or not isinstance(clearance, (int, float)) or not 0 <= clearance <= 1:
            raise _err("clearance must be from 0 to 1 m")

        def change(b):
            if part not in b.panels:
                raise _err(f"no panel {part!r}")
            below = E.lay_over(b, part, float(clearance))
            if not below:
                raise _err(f"{part} crosses no other panel: draw it over the edge of one first")
            return below

        return {"part": part, "over": self._parts_edit(node, f"lay {part} over", change)}

    def parts_move(self, node: str, part: str, to: list, edge: int | None = None, alone: bool = False) -> dict:
        """Move a bolt (its holes go with it), a rib (its middle), or edge number ``edge`` of a panel to go through ``to``. A
        seam moves both panels, unless ``alone``."""
        from . import edit as E
        from . import spec as S

        def change(b):
            kind, x = S.find(b.a, part)
            p = E.on_hull(b.hull, _xyz(to, "to"))[0]
            if kind == "bolts":
                x["at"] = p.tolist()
            elif kind == "ribs":
                g = b.regions[part]
                by = ((p - np.asarray(x["a"], float)) @ g.m[0]) * g.m[0]
                ends = E.on_hull(b.hull, [np.asarray(x[k], float) + by for k in ("a", "b")])
                x["a"], x["b"] = ends[0].tolist(), ends[1].tolist()
            else:
                if isinstance(edge, bool) or not isinstance(edge, int) or not 0 <= edge < len(x["corners"]):
                    raise _err(f"say which edge of {part} to move: 0 to {len(x['corners']) - 1}")
                E.move_edge(b, part, edge, p, bool(alone))

        self._parts_edit(node, f"move {part}", change)
        return {"part": part}

    def parts_remove(self, node: str, parts: list) -> dict:
        """Delete parts. A panel takes its own bolts with it; holes close when their bolt goes."""
        from . import edit as E
        from . import spec as S

        def change(b):
            for k in parts:
                if k in b.panels:
                    gone = {i for i, h in b.held.items() if h["panel"] == k}
                    b.a["bolts"] = [x for x in b.a["bolts"] if x["id"] not in gone]
            for k in parts:
                if any(x["id"] == k for kind in ("panels", "bolts", "ribs") for x in b.a[kind]):
                    E.remove(b.a, k)
                elif k not in b.held:
                    S.find(b.a, k)  # says there is no such part

        self._parts_edit(node, "delete parts", change)
        return {"parts": list(parts)}

    def parts_mirror(self, node: str, parts: list, axis: str = "x", point: list | None = None, normal: list | None = None, across: str = "") -> dict:
        """Copies of parts on the other side of a plane: through ``point`` (default the origin) square to ``axis`` or
        ``normal``, or through the middle of another object ``across`` (a field node). A panel's bolts and hinge come along."""
        from . import edit as E

        if normal is not None:
            m = _xyz(normal, "normal")
        elif axis in ("x", "y", "z"):
            m = np.eye(3)["xyz".index(axis)]
        else:
            raise _err("axis must be x, y or z")
        if np.linalg.norm(m) < 1e-9:
            raise _err("normal must not be zero")
        p = np.zeros(3) if point is None else _xyz(point, "point")
        if across:
            f = self.field(across)
            if f is None:
                raise _err(f"{across!r} makes no field")
            p = np.mean(f.bounds(), 0)
        return {"parts": self._parts_edit(node, "mirror parts", lambda b: E.mirror(b, parts, p, m))}

    # -- reading and checking ------------------------------------------------------------------------------------------
    def parts_list(self, node: str) -> dict:
        """Every part with its settings, and what each bolt holds."""
        b = self._parts_build(node)
        held = b.held
        return {"gap": b.a["gap"], "fit": b.a["fit"], "panels": b.a["panels"], "ribs": b.a["ribs"],
                "bolts": [{**x, "holds": [k for k in (held[x["id"]]["panel"], *held[x["id"]]["under"], *held[x["id"]]["ribs"]) if k], "long": b.bolt_length(x)}
                          for x in b.a["bolts"]]}

    def parts_check(self, node: str, swing: bool = True) -> dict:
        """The fit check: the measured gap of each pair of neighbours, how far each hinge opens before it hits something, and
        what is wrong (bolts that hold nothing, thin panels, panels nothing holds, crowded edges), each with its fix."""
        from . import fit as F
        from . import spec as S

        try:
            return F.check(self._parts_build(node), bool(swing))
        except S.AssemblyError as e:
            raise _err(str(e)) from None

    def parts_fix(self, node: str, finding: dict | None = None) -> dict:
        """Put right one finding of parts_check, or without one everything that has a fix. Answers what is left."""
        from . import fit as F

        left: list = []

        def change(b):
            if finding is None:
                b.a, rest = F.repair_all(b.hull, b.a)
                left.extend(rest)
            else:
                F.repair(b, finding)

        self._parts_edit(node, "fix the fit", change)
        return {"left": [f["text"] for f in left]}

    def parts_ruler(self, start: list, end: list, third: list | None = None, node: str = "") -> dict:
        """Measure between any two points: the distance, along each axis, and along the hull when both lie on ``node``'s; with
        a ``third`` point, the angle at ``end``."""
        from . import edit as E

        b = self._parts_build(node) if node else None
        return E.ruler(b, _xyz(start, "start"), _xyz(end, "end"), None if third is None else _xyz(third, "third"))
