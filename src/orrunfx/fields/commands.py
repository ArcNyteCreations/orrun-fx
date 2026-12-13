# SPDX-License-Identifier: GPL-3.0-or-later
"""Field damage commands of the command API (MCP group ``fields``): shoot, cut, dent and scorch a part, list
and remove what was done (docs/FIELD_MODELING.md, FS1).

Edits live on a Field Damage node as data, so damage stays editable, is saved with the scene and plays back
by frame; each command is one undo step. The viewport tools and the simulations write the same edits.
"""

from __future__ import annotations

import numpy as np

FIELD_COMMANDS = ("field_shoot", "field_cut", "field_dent", "field_scorch", "field_damage_list",
                  "field_damage_remove", "field_damage_from_sim")  # fmt: skip


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _frame(frame) -> float | None:
    if frame is None:
        return None
    if isinstance(frame, bool) or not isinstance(frame, (int, float)) or not np.isfinite(frame):
        raise _err("frame must be a number (or left out: from the start)")
    return float(frame)


class FieldCommands:
    def _damage_node(self, node: str) -> list[dict]:
        from . import damage as D
        from .model import FieldError

        g = self.scene.graph or {"nodes": {}}
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        if g["nodes"][node]["type"] != "field_damage":
            raise _err(f"{node!r} is not a Field Damage node; add one after the part (create_node "
                       f"field_damage) and wire the part's field into it")
        try:
            return D.parse(g["nodes"][node]["params"].get("edits", "[]"))
        except FieldError as e:
            raise _err(f"{node!r}: {e}") from None

    def _damaged_field(self, node: str, frame: float | None):
        """The node's field as it is at ``frame`` (with its damage so far)."""
        from ..core import nodegraph as G
        from .model import FieldModel

        try:
            f = G.Graph(self.scene.graph).evaluate(node, frame=-1e12 if frame is None else frame,
                                                   fps=self.scene.settings.fps).get("field")
        except G.GraphError as e:
            raise _err(str(e)) from None
        if not isinstance(f, FieldModel):
            raise _err(f"node {node!r} does not output a field")
        return f

    def _add_edit(self, node: str, edits: list[dict], edit: dict) -> dict:
        from . import damage as D
        from .model import FieldError

        if len(edits) >= D.MAX_EDITS:
            raise _err(f"{node!r} already holds {D.MAX_EDITS} edits; remove some first")
        try:
            clean = D.check_edit(edit, len(edits))
        except FieldError as e:
            raise _err(str(e)) from None
        edits = [*edits, clean]
        self.set_node_param(node, "edits", D.dump(edits))
        return {"node": node, "index": len(edits) - 1, "edits": len(edits), "what": D.summary(clean)}

    def field_shoot(self, node: str, origin: list, direction: list, calibre: float = 0.009, through: bool = True,
                    depth: float = 0.0, frame: float | None = None) -> dict:
        """Shoot a bullet at a part: a round hole ``calibre`` wide (m) where the ray from ``origin`` along
        ``direction`` meets the Field Damage node's field, straight through the first wall it meets
        (``through``) or ``depth`` deep (default 4 calibres) with a round bottom. It appears from ``frame`` on
        (left out: from the start). Answers the entry and exit points; refuses a miss."""
        from . import damage as D
        from .model import FieldError

        edits = self._damage_node(node)
        if isinstance(calibre, bool) or not isinstance(calibre, (int, float)) or not 1e-4 <= calibre <= 1.0:
            raise _err("calibre must be from 0.0001 to 1 m")
        fr = _frame(frame)
        try:
            e = D.bullet(self._damaged_field(node, fr), D._vec(origin, "origin"), D._vec(direction, "direction"),
                         float(calibre), through=bool(through), depth=float(depth))
        except FieldError as err:
            raise _err(str(err)) from None
        entry, exit_ = e.pop("entry"), e.pop("exit")
        if fr is not None:
            e["frame"] = fr
        return {**self._add_edit(node, edits, e), "entry": entry, "exit": exit_}

    def field_cut(self, node: str, points: list, width: float = 0.004, tool: str = "blade",
                  frame: float | None = None) -> dict:
        """Cut a stroke into a part: material within ``width`` / 2 of the line through ``points`` ([[x, y, z],
        ...], at least 2) is taken away with round ends: a blade slash, a chisel or gouge cut, carving.
        ``tool`` names it (blade, chisel, gouge, carve). One undo step."""
        edits = self._damage_node(node)
        if tool not in ("blade", "chisel", "gouge", "carve"):
            raise _err("tool must be blade, chisel, gouge or carve")
        if isinstance(width, bool) or not isinstance(width, (int, float)) or not 1e-4 <= width <= 2.0:
            raise _err("width must be from 0.0001 to 2 m")
        e = {"kind": "cut", "tool": tool, "points": points, "radius": 0.5 * float(width)}
        fr = _frame(frame)
        if fr is not None:
            e["frame"] = fr
        return self._add_edit(node, edits, e)

    def field_dent(self, node: str, at: list, direction: list, radius: float = 0.05, depth: float = 0.01,
                   snap: bool = True, frame: float | None = None) -> dict:
        """Dent a part: push its surface in along ``direction`` (the blow's direction, into the part) by
        ``depth`` over ``radius``, with a small raised lip, as a hammer, a crash or a hit leaves on metal.
        ``snap`` moves ``at`` onto the surface along ``direction`` first. Depth is at most half the radius."""
        from . import damage as D
        from .model import FieldError

        edits = self._damage_node(node)
        fr = _frame(frame)
        try:
            at_, d = np.asarray(D._vec(at, "at")), np.asarray(D._vec(direction, "direction"))
            if np.linalg.norm(d) <= 0:
                raise FieldError("direction must not be zero")
            if snap:
                at_ = D.surface_point(self._damaged_field(node, fr), at_, d, 2.0 * float(radius))
        except (FieldError, TypeError, ValueError) as err:
            raise _err(str(err)) from None
        e = {"kind": "dent", "tool": "impact", "at": at_.tolist(), "direction": d.tolist(), "radius": radius,
             "depth": depth}
        if fr is not None:
            e["frame"] = fr
        return self._add_edit(node, edits, e)

    def field_scorch(self, node: str, at: list, radius: float = 0.05, strength: float = 1.0, tool: str = "torch",
                     frame: float | None = None) -> dict:
        """Burn or soot a patch of a part's surface (no change of shape): meshes made from it carry the
        ``scorch`` face attribute, 0 to 1. ``tool`` is torch or soot."""
        edits = self._damage_node(node)
        if tool not in ("torch", "soot"):
            raise _err("tool must be torch or soot")
        e = {"kind": "scorch", "tool": tool, "at": at, "radius": radius, "strength": strength}
        fr = _frame(frame)
        if fr is not None:
            e["frame"] = fr
        return self._add_edit(node, edits, e)

    def field_damage_list(self, node: str) -> dict:
        """The damage on a Field Damage node, in the order it was done: index, kind, tool, frame and a summary."""
        from . import damage as D

        edits = self._damage_node(node)
        return {"node": node, "edits": [{"index": i, "kind": e["kind"], "tool": e.get("tool", ""),
                                         "frame": e.get("frame"), "what": D.summary(e)} for i, e in enumerate(edits)]}

    def field_damage_remove(self, node: str, index: int | list | None = None) -> dict:
        """Remove damage from a Field Damage node: one index, a list of them, or (left out) all of it. One undo
        step."""
        from . import damage as D

        edits = self._damage_node(node)
        if index is None:
            drop = set(range(len(edits)))
        else:
            idx = index if isinstance(index, list) else [index]
            if not all(isinstance(i, int) and not isinstance(i, bool) for i in idx):
                raise _err("index must be a whole number or a list of them")
            bad = [i for i in idx if not -len(edits) <= i < len(edits)]
            if bad:
                raise _err(f"no edit {bad[0]}; {node!r} holds {len(edits)}")
            drop = {i % len(edits) for i in idx}
        keep = [e for i, e in enumerate(edits) if i not in drop]
        self.set_node_param(node, "edits", D.dump(keep))
        return {"node": node, "removed": len(edits) - len(keep), "edits": len(keep)}

    def field_damage_from_sim(self, node: str, seconds: float = 2.0, write: bool = True) -> dict:
        """Simulate the shot (a private copy; the scene does not move) for ``seconds`` and keep what it did to the
        parts of a Field Damage node's field that went to simulation with field_to_physical (a breakable named
        after each part, with or without a prefix): dents where they were hit (metals, and wood crushed), holes
        where a bullet (a body under 3 cm, over 80 m/s) hit, scorch where a piece burned, each from the frame
        it happened. ``write`` adds them to the node (one undo step); off, it only reports them."""
        from . import damage as D
        from .sim_damage import damage_from_sim

        edits = self._damage_node(node)
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds <= 60:
            raise _err("seconds must be above 0 and at most 60")
        base = self._damaged_field(node, None)
        names = [b.name for b in self.scene.breakables]
        parts, missing = {}, []
        for part in sorted(base.tags):
            hit = [n for n in names if n == part or n.endswith("_" + part)]
            if len(hit) == 1:
                parts[hit[0]] = part
            else:
                missing.append(part)
        if not parts:
            raise _err(f"no breakable in the scene comes from {node!r}'s parts ({', '.join(sorted(base.tags)) or 'none'})"
                       "; run field_to_physical on the part first")
        try:
            got = damage_from_sim(self.scene, parts, float(seconds), field_of=lambda _p: base)
        except (ValueError, KeyError) as e:
            raise _err(str(e)) from None
        new = []
        for part in sorted(got.edits):
            for e in got.edits[part]:
                try:
                    new.append(D.check_edit(e, len(edits) + len(new)))
                except Exception as err:  # noqa: BLE001 - a degenerate hit is reported, not fatal
                    got.skipped.append(f"{part}: {err}")
        if len(edits) + len(new) > D.MAX_EDITS:
            raise _err(f"{len(new)} new edits would pass {D.MAX_EDITS} on {node!r}; remove some first")
        if write and new:
            self.set_node_param(node, "edits", D.dump([*edits, *new]))
        kinds = {k: sum(1 for e in new if e["kind"] == k) for k in D.KINDS}
        return {"node": node, "written": bool(write and new), "parts": sorted(set(parts.values())),
                "not_simulated": missing, "hits": got.hits, "dents": kinds["dent"], "holes": kinds["cut"],
                "scorch": kinds["scorch"], "edits": len(edits) + (len(new) if write else 0),
                "notes": got.skipped[:20]}
