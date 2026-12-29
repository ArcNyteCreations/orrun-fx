# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's Object > Apply, Set Origin and Snap for shapes (docs/SCENE_OBJECTS.md).

A shape's place is its transform step; what is before that step is the shape itself. Apply puts a transform step marked
``applied`` in front of it, which holds what was applied: the step is a part of the shape from then on, and its ``origin``
is the point the shape is placed by. Set Origin adds the same step with nothing in it but the origin. The shape stays where
it is on screen in both, and so does what hangs on it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from . import attach as AT
from . import nodegraph as G
from . import scene_objects as SO

ORIGIN_COMMANDS = ("apply_transforms", "set_origins", "snap_objects")
APPLY = ("location", "rotation", "scale")
PLAIN = ("field_box", "field_sphere", "field_cylinder", "field_cone", "field_torus", "field_capsule")  # shapes whose lengths are their settings
ORIGINS = ("geometry", "world", "mass", "shape_to_origin")
SNAPS = ("grid", "world", "active")


class OriginCommands:
    """Mixed into Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any
        _several: Any
        _placed_before: Any
        _as_one: Any
        _edit: Any
        _shape: Any
        _carried: Any
        _kind_of: Any
        _is_land: Any
        _origin: Any
        _object_channels: Any
        _transform_node: Any
        _places: Any
        _middle: Any
        object_place: Any
        object_box: Any
        transform_objects: Any
        field: Any
        geometry: Any

    def _own_step(self, name: str, frame: float) -> tuple[str, str, str]:
        """(object, the end of its chain, its kind) of a shape whose place is a transform step, or why it has none."""
        from .commands import CommandError
        from .object_commands import MOVER, is_place

        label = SO.label(self.scene.graph, name)
        if name in self.scene.object_names():
            raise CommandError(f"{label} is moved by the simulation: its place is where it starts, and has no transform to apply")
        key, node = self._shape(name)
        carrier, node = self._carried(node)
        kind = self._kind_of(self.scene.graph, node)
        if carrier:
            raise CommandError(f"{label} is animated to a point. Take that off first")
        if kind not in MOVER or self._is_land(node):
            raise CommandError(f"{label} has no transform of its own")
        n = self.scene.graph["nodes"][node]
        if is_place(n) and n.get("expr"):
            raise CommandError(f"An expression drives where {label} is. Take it off first")
        return key, node, kind

    def _remade(self, g: G.Graph, node: str, kind: str, at: float, *, turn, size, origin, place, rest_turn, rest_size, before) -> str:
        """The object's place step taken apart: ``turn`` and ``size`` about the origin ``before`` go into an applied step whose
        origin is ``origin``; the place step keeps ``rest_turn`` and ``rest_size`` and puts that origin at ``place``."""
        from .object_commands import MOVER

        type_, wire = MOVER[kind]
        middle = g.nodes[node]["params"].get("center")
        end = self._transform_node(g, node, kind, before)
        if middle is not None and end != node and not np.allclose(g.nodes[node]["params"]["center"], middle):  # it put a plain shape in the middle of its own space
            origin, before = np.asarray(origin, float) - before, np.zeros(3)
        link = next(e for e in g.links if e["to"] == end and e["in"] == wire)
        src, still = link["from"], np.allclose(turn, 0.0) and np.allclose(size, 1.0)
        step = src if g.nodes[src]["type"] == type_ and g.nodes[src]["params"].get("applied") and still else None
        if step is None:
            x, y = g.nodes[end]["pos"]
            step = g.add_node(type_, g.unique_id(f"{src}_applied"), {"applied": True, "pivot": [float(v) for v in before]}, [x - 110.0, y + 60.0])
            if g.nodes[src].get("net"):
                g.edit_node(step)["net"] = g.nodes[src]["net"]
            if self._grown(g, src, float(size[0]), before):
                size = np.ones(3)
            g.connect(src, link["out"], step, wire)
            g.connect(step, g.type_of(step).outputs[0].name, end, wire)
            g.set_param(step, "rotate", [float(v) for v in turn])
            g.set_param(step, "scale", float(size[0]) if kind == "field" else [float(v) for v in size])
        g.set_param(step, "origin", [round(float(v), 9) for v in origin])
        if g.nodes[end].get("anim"):  # keys keep their numbers: they turn about the point they were made for
            return end
        g.set_param(end, "pivot", [round(float(v), 9) for v in origin])
        g.set_param(end, "translate", [round(float(v), 9) for v in np.asarray(place, float) - origin])
        g.set_param(end, "rotate", [round(float(v), 9) for v in rest_turn])
        g.set_param(end, "scale", round(float(rest_size[0]), 9) if kind == "field" else [round(float(v), 9) for v in rest_size])
        return end

    def _turns(self, node: str, was: dict, at: float) -> tuple[np.ndarray, ...]:
        """Of an object whose whole turn and size are ``was`` (from object_place): what its last place step adds to the steps
        before it, the turn and size that step is to show, and what undoes the steps before so that it can hold all of it."""
        from .field_nodes import _euler
        from .object_commands import _matrix

        r, s = np.array(was["rotation"]), np.array(was["scale"])
        R0, size = self._placed_before(node, at)
        s_end = s / size
        if np.allclose(R0, np.eye(3)):
            r_end, back = r, np.zeros(3)
        else:
            r_end, back = np.array(_euler(_matrix(r) @ R0.T)), np.array(_euler(R0.T))
        if self.scene.graph["nodes"][node].get("anim") or back.any() and not np.allclose(s_end, s_end[0]):
            return r_end, s_end, r_end, s_end, np.zeros(3), np.ones(3)  # keys keep their numbers; a stretch can't pass a turn
        return r_end, s_end, r, s, back, np.ones(3) / size

    @staticmethod
    def _grown(g: G.Graph, node: str, by: float, about) -> bool:
        """Put a scale into a plain shape's own size, so a 1 m cube at scale 2 reads 2 m once that is applied; False: it has no such size."""
        n, t = g.nodes[node], g.type_of(node)
        if n["type"] not in PLAIN or n.get("anim") or n.get("expr") or any(e["to"] == node for e in g.links) or sum(e["from"] == node for e in g.links) > 1 or abs(by - 1.0) < 1e-12:
            return False
        for k, spec in t.params.items():
            v = n["params"][k]
            if k == "center":
                g.set_param(node, k, [float(a + by * (x - a)) for a, x in zip(about, v, strict=True)])
            elif spec.unit == "m":
                g.set_param(node, k, [round(float(x) * by, 9) for x in v] if isinstance(v, (list, tuple)) else round(float(v) * by, 9))
        return True

    def _keep_children(self, key: str, before: np.ndarray | None, at: float) -> None:
        """What hangs on an object whose origin or axes changed stays where it is."""
        from ..scene import object_props as OP
        from .attach_commands import _nums

        after = self._places(at).place(key)
        if before is None or after is None or np.allclose(before, after, atol=1e-9):
            return
        for child in AT.children(self.scene.graph, key):
            p = dict((self.scene.graph.get("props") or {}).get(child) or {})

            def moved(row: dict) -> dict:
                if row.get("parent") != key or row.get("parent_part"):
                    return row
                st = AT._stage(row, 0.0)
                return {**row, "parent_inverse": _nums(np.linalg.inv(AT._taking(after, st.takes)) @ AT._taking(before, st.takes) @ st.matrix)}

            new = moved(p)
            if new.get("parent_later"):
                new["parent_later"] = [moved(r) for r in new["parent_later"]]
            self._edit("keep children", lambda g, child=child, new=new: OP.apply(g.data, child, "shape", {k: v for k, v in new.items() if k in AT.KEYS}))

    def apply_transforms(self, objects: list, what: list | str = "all", frame: float | None = None) -> dict:
        """Blender's Object > Apply: make the location, rotation or scale of shapes a part of the shapes themselves, so it reads
        0 (scale 1) while nothing moves on screen. ``what``: location, rotation, scale, a list of them, or all. Applying the
        location puts the origin at the world's. A shape with keys on its place is refused. One undo step."""
        from .commands import CommandError
        from .object_commands import _matrix

        asked = APPLY if isinstance(what, str) and what == "all" else [what] if isinstance(what, str) else what
        if not isinstance(asked, (list, tuple)) or not asked or not all(isinstance(w, str) and w in APPLY for w in asked):
            raise CommandError("what is location, rotation, scale, a list of them, or all")
        which = set(asked)
        at, keys = 0.0 if frame is None else float(frame), self._several(objects)
        todo = [self._own_step(k, at) for k in keys]
        for key, _node, _kind in todo:
            was, label = self.object_place(key, at), SO.label(self.scene.graph, key)
            if was["keyed"]:
                raise CommandError(f"{label} has keys on its {' and '.join(was['keyed'])}: there is no one transform to apply. Delete them first")
            if "rotation" in which and "scale" not in which and not np.allclose(was["scale"], was["scale"][0]) and not np.allclose(was["rotation"], 0.0):
                raise CommandError(f"{label} is stretched along one axis: apply its rotation and scale together")
        with self._as_one(f"apply {' and '.join(w for w in APPLY if w in which)} of {len(keys)} object{'' if len(keys) == 1 else 's'}"):
            for key, node, kind in todo:
                was, anchor = self.object_place(key, at), self._places(at).place(key)
                c, L = self._origin(node, at), np.array(was["location"])
                r_end, s_end, r, s, back, down = self._turns(node, was, at)
                turn, rest_turn = (r_end, np.zeros(3)) if "rotation" in which else (back, r)
                size, rest_size = (s_end, np.ones(3)) if "scale" in which else (down, s)
                origin, place = c, L
                if "location" in which:  # the point of the shape that is at the world's origin now
                    origin, place = c - np.linalg.solve(_matrix(rest_turn) * rest_size, L), np.zeros(3)
                self._edit("apply", lambda g, node=node, kind=kind, v=(turn, size, origin, place, rest_turn, rest_size, c): self._remade(
                    g, node, kind, at, turn=v[0], size=v[1], origin=v[2], place=v[3], rest_turn=v[4], rest_size=v[5], before=v[6]))
                self._keep_children(key, anchor, at)
        return {"objects": [self.object_place(k, at) for k, _n, _k in todo]}

    def _mass_middle(self, node: str, at: float) -> np.ndarray:
        """The middle of a solid's volume (a field: sampled inside its box), or of an open mesh's points."""
        f = self.field(node, at)
        if f is not None:
            lo, hi = (np.asarray(v, float) for v in f.bounds())
            n = 48
            axes = [lo[i] + (hi[i] - lo[i]) * (np.arange(n) + 0.5) / n for i in range(3)]
            p = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            inside = p[f.distance(p) <= 0.0]
            return inside.mean(0) if len(inside) else 0.5 * (lo + hi)
        g = self.geometry(node, frame=at)
        if g is None or not len(g.P):
            return self._middle(node, at)
        P = np.asarray(g.P, float)
        mid = P.mean(0)
        T = g.triangles()[0]
        if len(T):
            a, b, c = (P[T[:, i]] - mid for i in range(3))
            face = np.cross(b - a, c - a)
            v = np.einsum("ij,ij->i", a, np.cross(b, c))
            if np.linalg.norm(face.sum(0)) < 1e-5 * np.linalg.norm(face, axis=1).sum() and abs(v.sum()) > 1e-12:  # its faces close it in
                return mid + (v[:, None] * (a + b + c)).sum(0) / (4.0 * v.sum())
        return mid

    def set_origins(self, objects: list, to: str | list = "geometry", frame: float | None = None) -> dict:
        """Blender's Object > Set Origin: move the point shapes are placed, turned and scaled by, and leave the shapes where they
        are. ``to``: geometry (the middle of each one's box), mass (the middle of its volume), world (0, 0, 0), or a point
        [x, y, z]. shape_to_origin is the other way round: the origin stays and the shape's middle comes to it. One undo step."""
        from .commands import CommandError
        from .object_commands import _matrix, _vec

        if isinstance(to, str) and to not in ORIGINS:
            raise CommandError(f"to is {', '.join(ORIGINS)}, or a point [x, y, z]")
        at, keys = 0.0 if frame is None else float(frame), self._several(objects)
        todo = [self._own_step(k, at) for k in keys]
        with self._as_one(f"set origin of {len(keys)} object{'' if len(keys) == 1 else 's'}"):
            for key, node, kind in todo:
                was, where = self.object_place(key, at), self._places(at)
                anchor = where.place(key)
                if to in ("geometry", "mass", "shape_to_origin"):  # both are found on the shape before anything carries it
                    P = self._mass_middle(node, at) if to == "mass" else self._middle(node, at)
                else:
                    F = where.carried(key)
                    P = np.linalg.solve(F, [*(_vec(to, "to") if not isinstance(to, str) else np.zeros(3)), 1.0])[:3]
                c, (_r, _s, r, s, back, down) = self._origin(node, at), self._turns(node, was, at)
                origin = c + np.linalg.solve(_matrix(r) * s, P - np.array(was["location"]))
                P = np.array(was["location"]) if to == "shape_to_origin" else P
                self._edit("origin", lambda g, node=node, kind=kind, v=(origin, P, r, s, c, back, down): self._remade(
                    g, node, kind, at, turn=v[5], size=v[6], origin=v[0], place=v[1], rest_turn=v[2], rest_size=v[3], before=v[4]))
                self._keep_children(key, anchor, at)
        return {"objects": [self.object_place(k, at) for k, _n, _k in todo]}

    def snap_objects(self, objects: list, to: str = "grid", step: float = 1.0, frame: float | None = None) -> dict:
        """Blender's Object > Snap: move objects so that their origins are on the nearest point of a grid of ``step`` m (``to``
        grid), at the world's origin (world), or at the origin of the last of ``objects`` (active). One undo step."""
        from . import validate as V
        from .commands import CommandError, _check

        _check(V.check_choice, to, SNAPS, "to")
        _check(V.check_number, step, "step", 1e-6, 1e6)
        at, keys = 0.0 if frame is None else float(frame), self._several(objects)
        if to == "active" and len(keys) < 2:
            raise CommandError("Pick the objects to move first, then the one they go to")
        goal = np.zeros(3) if to == "world" else self._origin_of(keys[-1], at) if to == "active" else None
        with self._as_one(f"snap {len(keys)} object{'' if len(keys) == 1 else 's'}"):
            hung = {k: len(AT.children(self.scene.graph, k, deep=True)) for k in keys}
            for k in sorted(keys[:-1] if to == "active" else keys, key=lambda k: -hung[k]):  # a parent takes its children along: it goes first
                p = self._origin_of(k, at)
                by = (np.round(p / step) * step if goal is None else goal) - p
                if not np.allclose(by, 0.0, atol=1e-9):
                    self.transform_objects([k], move=[float(v) for v in by], frame=frame)
        return {"objects": [{"id": k, "location": [round(float(v), 9) + 0.0 for v in self._origin_of(k, at)]} for k in keys]}

    def _origin_of(self, key: str, at: float) -> np.ndarray:
        """Where an object's origin is in the world."""
        M = self._places(at).place(key)
        return M[:3, 3] if M is not None else np.add(*self.object_box(key, at)) / 2


__all__ = ["APPLY", "ORIGINS", "ORIGIN_COMMANDS", "SNAPS", "OriginCommands"]
