# SPDX-License-Identifier: GPL-3.0-or-later
"""Brick object commands (MCP group ``bricks``, docs/BRICK_EDITS.md): bake a field into a brick object, then CSG
and sculpt on the bricks each edit dirties. Every change is one undo step holding the copy-on-write generation it
made, so Undo gives back the exact pages and the undo history pays only for the pages each step changed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

BRICK_COMMANDS = ("bricks_from_field", "brick_edit", "brick_stroke", "brick_info", "list_bricks", "remove_bricks")
BRICK_READS = ("brick_info", "list_bricks")
MAX_RESOLUTION = 2048
MAX_DABS = 4096


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _vec3(v, what: str) -> tuple[float, float, float]:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise _err(f"{what} must be 3 numbers")
    try:
        x, y, z = (float(a) for a in v)
    except (TypeError, ValueError):
        raise _err(f"{what} must be 3 numbers") from None
    if not all(np.isfinite((x, y, z))):
        raise _err(f"{what} must be finite")
    return x, y, z


class BrickCommands:
    """Brick object commands; mixed into the Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any
        _gens: dict

        def field(self, node: str, frame: float = 0.0, graph: dict | None = None) -> Any: ...
        def _checkpoint(self, label: str) -> None: ...
        def _trim_undo(self) -> None: ...

    # -- reading ------------------------------------------------------------------------------------------
    def _brick(self, name: str) -> dict:
        for b in self.scene.bricks:
            if b["name"] == name:
                return b
        raise _err(f"no brick object named {name!r} (list_bricks shows them)")

    def brick_gen(self, name: str):
        """The live generation of brick object ``name``: what the renderer and viewport upload (``level(l)``
        bytes) and rebuild from after a lost device. Not a tool: Python callers only."""
        g = self._gens.get(self._brick(name)["store"])
        if g is None:
            raise _err(f"brick object {name!r}: its store is not loaded")
        return g

    def list_bricks(self) -> list[dict]:
        """The brick objects: name and content hash of the store each shows."""
        return [dict(b) for b in self.scene.bricks]

    def brick_info(self, name: str) -> dict:
        """A brick object's store: bricks per level (level 0 finest), cell size, bytes held, the top grid and
        its content hash."""
        g = self.brick_gen(name)
        return {"name": name, "store": g.hash(), "cell": g.cell, "levels": [g.count(lv) for lv in range(g.levels)],
                "bytes": int(g.nbytes()), "top0": list(g.top0), "top": list(g.top), "native": not hasattr(g, "grid")}

    # -- changing -----------------------------------------------------------------------------------------
    def _set_gen(self, name: str, gen, label: str, new: bool = False) -> None:
        """Make ``gen`` brick object ``name``'s store, as one undo step."""
        self._checkpoint(label)
        h = gen.hash()
        self._gens.setdefault(h, gen)
        if new:
            self.scene.bricks = [*self.scene.bricks, {"name": name, "store": h}]
        else:
            # an object with a store sequence: the edit changes its first frame's store, which is its store
            self.scene.bricks = [{**b, "store": h, **({"frames": [[b["frames"][0][0], h], *b["frames"][1:]]}
                                                       if b.get("frames") else {})}
                                 if b["name"] == name else dict(b) for b in self.scene.bricks]
        self._trim_undo()  # charge the step now that the live scene holds the new pages

    def bricks_from_field(self, node: str, name: str, resolution: int = 256, frame: float = 0.0) -> dict:
        """Bake field node ``node``'s shape into a new brick object ``name``, ``resolution`` cells along the
        field's longest side (16 to 2048). The object can then be edited and sculpted brick by brick."""
        from ..core import validate as V
        from . import gen as GN
        from .bricks import BrickStore

        try:
            V.check_name(name)
            V.check_int(resolution, "resolution", 16, MAX_RESOLUTION)
        except ValueError as e:
            raise _err(str(e)) from None
        if any(b["name"] == name for b in self.scene.bricks):
            raise _err(f"a brick object is already called {name!r}")
        f = self.field(node, frame=float(frame))
        if f is None:
            raise _err(f"node {node!r} does not output a field (or cannot cook)")
        lo, hi = f.bounds()
        ext = float(np.max(np.asarray(hi) - np.asarray(lo)))
        if not ext > 0:
            raise _err(f"node {node!r}: the field is empty (no size to make bricks over)")
        store = BrickStore.from_field(f, ext / resolution, name=name)
        gen = GN.new_gen(store)
        self._set_gen(name, gen, f"bricks from {node}", new=True)
        return self.brick_info(name)

    def _edit_args(self, op: str, blend: float, strength: float) -> tuple[str, float, float]:
        from . import gen as GN

        if op not in GN.EDIT_OPS:
            raise _err(f"op must be one of {', '.join(GN.EDIT_OPS)}, got {op!r}")
        try:
            blend, strength = float(blend), float(strength)
        except (TypeError, ValueError):
            raise _err("blend and strength are numbers (metres)") from None
        if not (np.isfinite(blend) and 0 <= blend <= 10) or not (np.isfinite(strength) and abs(strength) <= 10):
            raise _err("blend must be 0 to 10 m and strength -10 to 10 m")
        return op, blend, strength

    @staticmethod
    def _dirty(d: dict) -> dict:
        return {"changed": [len(x["changed"]) for x in d["levels"]], "added": [len(x["added"]) for x in d["levels"]],
                "removed": [len(x["removed"]) for x in d["levels"]], "top0": list(d["top0"]), "top": list(d["top"])}

    def brick_edit(self, name: str, brush: dict, op: str = "union", blend: float = 0.0, strength: float = 0.0) -> dict:
        """CSG or a sculpt dab on brick object ``name``, on the bricks the brush reaches. ``brush``:
        {"kind": "sphere", "centre", "radius"}, {"kind": "box", "centre", "half", "round"} or {"kind": "capsule",
        "a", "b", "radius"} (metres, world). ``op``: union, subtract, intersect (``blend`` > 0 blends smoothly over
        that many metres) or offset (a sculpt dab: ``strength`` metres, positive builds up, smooth falloff to the
        sphere or capsule radius). Returns the bricks changed, added and removed per level."""
        from . import gen as GN

        op, blend, strength = self._edit_args(op, blend, strength)
        try:
            brush = GN.check_brush(brush if isinstance(brush, dict) else {}, op)
        except (KeyError, TypeError, ValueError) as e:
            raise _err(f"brush: {e}") from None
        g = self.brick_gen(name)
        try:
            new, dirty = g.edit(brush, op, blend, strength)
        except ValueError as e:
            raise _err(str(e)) from None
        self._set_gen(name, new, f"{op} on {name}")
        return {"name": name, "store": new.hash(), **self._dirty(dirty)}

    def brick_stroke(self, name: str, points: list, radius: float, strength: float, spacing: float | None = None) -> dict:
        """A sculpt stroke on brick object ``name``: dabs of ``radius`` metres every ``spacing`` metres (default
        a quarter of the radius) along the polyline ``points``, each adding ``strength`` metres with a smooth
        falloff (positive builds up, negative carves). One undo step."""
        if not isinstance(points, (list, tuple)) or not points:
            raise _err("points must be a list of [x, y, z]")
        pts = np.array([_vec3(p, "each point") for p in points], np.float64)
        try:
            radius = float(radius)
            spacing = radius * 0.25 if spacing is None else float(spacing)
        except (TypeError, ValueError):
            raise _err("radius and spacing are numbers (metres)") from None
        if not (np.isfinite(radius) and radius > 0) or not (np.isfinite(spacing) and spacing > 0):
            raise _err("radius and spacing must be positive")
        _, _, strength = self._edit_args("offset", 0.0, strength)
        with np.errstate(over="ignore"):
            steps = np.ceil(np.linalg.norm(np.diff(pts, axis=0), axis=1) / spacing) if len(pts) > 1 else np.zeros(0)
        total = 1 + float(steps.sum())
        if not np.isfinite(total) or total > MAX_DABS:
            raise _err(f"the stroke needs {total:.0f} dabs (at most {MAX_DABS}); use a larger spacing")
        dabs = [pts[0]]
        for a, b, n in zip(pts[:-1], pts[1:], steps.astype(np.int64).tolist(), strict=True):
            dabs += [a + (b - a) * (i / n) for i in range(1, n + 1)]
        g0 = g = self.brick_gen(name)
        touched = [set() for _ in range(g.levels)]
        d: dict = {}
        for c in dabs:
            g, d = g.edit({"kind": "sphere", "centre": tuple(float(x) for x in c), "radius": radius}, "offset", 0.0,
                          strength)
            for lv, x in enumerate(d["levels"]):
                for k in ("changed", "added", "removed"):
                    touched[lv].update(x[k].tolist())
        levels = []  # the stroke's dirty list against the store it started from
        for lv, t in enumerate(touched):
            keys = np.fromiter(t, np.uint64, len(t))
            was, now = np.isin(keys, g0.keys(lv)), np.isin(keys, g.keys(lv))
            levels.append({"changed": keys[was & now], "added": keys[~was & now], "removed": keys[was & ~now]})
        self._set_gen(name, g, f"stroke on {name}")
        return {"name": name, "store": g.hash(), "dabs": len(dabs),
                **self._dirty({"levels": levels, "top0": d["top0"], "top": d["top"]})}

    def remove_bricks(self, name: str) -> list[dict]:
        """Remove brick object ``name`` (Undo brings it back)."""
        self._brick(name)
        self._checkpoint(f"remove {name}")
        self.scene.bricks = [dict(b) for b in self.scene.bricks if b["name"] != name]
        self._trim_undo()  # the step now holds the only copy of the object's pages
        return self.list_bricks()
