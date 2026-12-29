# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for attaching objects to each other, for groups, and for several objects at once (docs/ATTACH.md)."""

from __future__ import annotations

import copy
import fnmatch
import math
from contextlib import contextmanager
from typing import Any

import numpy as np

from . import attach as AT
from . import groups as GR
from . import instances as I
from . import nodegraph as G
from . import scene_objects as SO
from . import validate as V

ATTACH_COMMANDS = ("attach_object", "detach_object", "object_attachment", "character_joints", "add_empty",
                   "group_objects", "ungroup_objects", "set_group", "remove_group", "list_groups", "find_objects",
                   "transform_objects", "duplicate_objects", "remove_objects", "show_objects", "key_objects", "clear_transforms")
ATTACH_READS = ("object_attachment", "character_joints", "list_groups", "find_objects")
PIVOTS = ("middle", "own", "active")
FIND = ("all", "children", "all_children", "siblings", "parent", "group", "kind", "name")
MOST = 10_000  # objects in one call


class AttachCommands:
    """Mixed into Engine (core/commands.py)."""

    scene: Any
    motion: Any
    sim: Any
    _note_motion: Any
    _undo: Any
    _redo: Any
    _before: Any
    _any: Any
    _edit: Any
    _kind_of: Any
    _object_channels: Any
    _set_look: Any
    _origin_of: Any
    _chain: Any
    _shape: Any
    _middle: Any
    _transform_node: Any
    _origin: Any
    _transform_simulated: Any
    actor: Any
    add_shape: Any
    duplicate_object: Any
    key_object: Any
    list_objects: Any
    remove_object: Any
    remove_light: Any
    delete_node: Any
    _drop_children: Any
    _holds_with: Any
    _cables_among: Any
    _cable_holders: Any
    _let_cables_go: Any
    show_object: Any
    place_object: Any
    _map_proxies: Any
    field: Any
    geometry: Any
    move_simulated: Any
    transform_change: Any

    # -- helpers --------------------------------------------------------------------------------------
    @contextmanager
    def _as_one(self, label: str):
        """What is done inside becomes one undo step."""
        was, before = list(self._undo), self._before
        yield
        if before is not None and (len(self._undo) != len(was) or any(a is not b for a, b in zip(self._undo, was, strict=True))):
            self._undo[:] = [*was, (f"{self.actor}: {label}" if self.actor else label, before)]
            self._redo.clear()

    def _child(self, name: str) -> tuple[str, str]:
        """(id, kind) of something that can be attached or grouped: a shape, a simulated object, a camera or a lamp."""
        from ..camera import solve as S

        if isinstance(name, str) and name in S.cameras(self.scene):
            return name, "camera"
        if isinstance(name, str) and name not in self.scene.object_names() and not SO.end_of(self.scene.graph or G.empty(), name):
            lamp = name if name.startswith(AT.LIGHT) else AT.LIGHT + name
            if AT._light(self.scene, lamp) is not None:
                return lamp, "light"
        key = self._any(name)
        return key, "simulated" if key in self.scene.object_names() else "shape"

    def _several(self, objects) -> list[str]:
        from .commands import CommandError

        if isinstance(objects, str):
            objects = [objects]
        if not isinstance(objects, (list, tuple)) or not objects or len(objects) > MOST or not all(isinstance(o, str) for o in objects):
            raise CommandError("objects is a list of the objects' ids")
        return list(dict.fromkeys(self._child(o)[0] for o in objects))

    def _name(self, key: str) -> str:
        return key[len(AT.LIGHT):] if key.startswith(AT.LIGHT) else SO.label(self.scene.graph, key)

    def _places(self, frame: float) -> AT.Places:
        return AT.Places(self.scene.graph, self.scene, frame, self.motion)

    def _cooked_to(self, name: str, frame: float) -> bool:
        """Whether where ``name`` is at ``frame`` is known: it follows from keys, or that frame was simulated."""
        if frame <= 0.0 or AT.known_before(self.scene, self.scene.graph, name):
            return True
        if SO.end_of(self.scene.graph, name) is None and name in self.scene.object_names():
            if self.sim is not None and self.sim.frame == math.floor(frame) and self.sim.frame not in self.motion.frames:
                self._note_motion()
            return any(f >= math.floor(frame) and name in row for f, row in list(self.motion.frames.items()))
        return all(self._cooked_to(p, frame) for p in AT.needs(self.scene.graph, name))

    # -- attaching ------------------------------------------------------------------------------------
    def attach_object(self, objects: Any, to: str, part: str = "", keep: bool = True, frame: float = 0.0, from_here: bool = False,
                      takes: list | None = None, stretch: bool = False) -> dict:
        """Make objects move with another one: ``to`` is any object, and ``part`` one joint of a character (character_joints: "hand.L"),
        or 1 or 3 points of a shape's mesh ("12", "12, 40, 77"). They stay where they are at ``frame``; with ``keep`` false they
        jump onto what they are attached to. It holds for the whole shot, or with ``from_here`` from ``frame`` on: before that
        they stay on what they were on, so a cup can be picked up, handed on and put down (detach_object). ``stretch`` changes only the
        stretch of the shot that ``frame`` lies in, between two such changes. ``takes`` is
        [place, turn, scale], which of the three they follow. Shapes, meshes, empties, cameras, lamps, animated boxes, forces
        and gas sources can be attached. One undo step."""
        from .commands import CommandError, _check

        _check(V.check_number, frame, "frame", -1e6, 1e6)
        if takes is not None and (not isinstance(takes, (list, tuple)) or len(takes) != 3 or not all(isinstance(x, bool) for x in takes)
                                  or not any(takes)):  # fmt: skip
            raise CommandError("takes is [place, turn, scale], each true or false, and at least one is true")
        kids = self._several(objects)
        on = to if to in self.scene.object_names() else self._child(to)[0]
        type_ = self._part(on, part)
        stage = {"parent": on, "parent_type": type_, "parent_part": part if type_ != "OBJECT" else "", "parent_takes": list(takes or (True,) * 3)}
        moves, turns, scales = stage["parent_takes"]
        kids = [k for k in kids if k != on or len(kids) == 1]  # what they go on may be among what is picked
        for k in kids:
            self._can_hang(k, on, stage, frame, from_here)
        new = {}
        where = self._places(frame)
        there = where.place(on, type_, part)
        if there is None:
            raise CommandError(f"{self._name(on)} has no place to attach to" + (f" at {part!r}" if part else ""))
        there = AT._taking(there, (bool(moves), bool(turns), bool(scales)))
        if abs(np.linalg.det(there[:3, :3])) < 1e-12:
            raise CommandError(f"{self._name(on)} is scaled to nothing, so nothing can be attached to it")
        for k in kids:
            if keep:
                offset = np.linalg.inv(there) @ where.hung(k)
            else:
                own = self._own(k, frame)
                x, R, _ = AT.split(own)
                offset = np.linalg.inv(AT.rigid(x, R))
            new[k] = self._staged(k, {**stage, "parent_inverse": _nums(offset)}, frame, from_here, stretch)
        many = f"{len(kids)} objects" if len(kids) > 1 else self._name(kids[0])
        self._put_stages(f"attach {many} to {self._name(on)}", new, on)
        return {"attached": [self.object_attachment(k, frame) for k in kids]}

    def _own(self, key: str, frame: float) -> np.ndarray:
        """Where an object is by itself, before anything carries it."""
        where = self._places(frame)
        F = where.carried(key)
        at = where.place(key)
        if at is None:
            if key in self.scene.graph["nodes"]:  # a camera
                from .render_camera import camera_at

                cam = camera_at(self.scene, frame, key, self.motion)
                at = AT.camera_frame(cam) if cam else np.eye(4)
            else:
                at = np.eye(4)
        return np.linalg.inv(F) @ at

    def _part(self, on: str, part: str) -> str:
        """How a part is named: OBJECT (none), BONE or VERTEX; CommandError when there is no such part."""
        from .commands import CommandError

        if not isinstance(part, str):
            raise CommandError("part is a joint's name, or the numbers of 1 or 3 points")
        if not part:
            return "OBJECT"
        c = next((c for c in self.scene.characters if c.name == on), None)
        if c is not None:
            names = self.character_joints(on)["joints"]
            if part not in names:
                near = [n for n in names if part.lower() in n.lower()] or names
                raise CommandError(f"{on} has no joint {part!r}; try {near[:12]}")
            return "BONE"
        node = SO.end_of(self.scene.graph, on) or (on if on in self.scene.graph["nodes"] and on not in self.scene.object_names() else None)
        if node is None:
            raise CommandError(f"{self._name(on)} has no parts to attach to; leave part out")
        if self._kind_of(self.scene.graph, node) != "geometry":
            raise CommandError(f"{self._name(on)} is a field shape, which has no points; leave part out to attach to the whole of it")
        ids = AT.point_numbers(part)
        n = len(self.geometry(node).P)
        if not n:
            raise CommandError(f"{self._name(on)} has no points to attach to; leave part out to attach to the whole of it")
        if not ids or max(ids) >= n:
            raise CommandError(f"part is 1 or 3 different points of {self._name(on)}, numbers 0 to {n - 1}")
        return "VERTEX"

    def _can_hang(self, key: str, on: str, stage: dict, frame: float, from_here: bool) -> None:
        from .commands import CommandError

        data, name, kind = self.scene.graph, self._name(key), self._child(key)[1]
        if AT.loops(data, key, on):
            raise CommandError(f"{name} can't be attached to {'itself' if key == on else self._name(on) + ', which already moves with it'}")
        if kind == "shape":
            node = self._shape(key)[1]
            if self._kind_of(data, node) not in AT.MOVER:
                raise CommandError(f"{name} can't be moved as a whole, so it can't be attached")
            other = SO.end_of(data, on)
            if other is not None and node in SO.upstream(data, other):
                raise CommandError(f"{name} is already a part of {self._name(on)} and moves with it")
        path = AT.simulated_child(self.scene, key)
        if kind == "simulated" and not path:
            raise CommandError(f"{name} is moved by the simulation, so it can't hang on something. Attach a shape instead and turn on Collision, "
                               "or weld it to a rigid box")  # fmt: skip
        known = AT.known_before(self.scene, data, on)
        for c in AT.children(data, key, deep=True) if not known else ():  # what hangs on it goes along
            if AT.simulated_child(self.scene, c) or "collides" in SO.records(data).get(c, {}):
                raise CommandError(f"{self._name(c)} hangs on {name} and acts on the simulation, so {name} can only hang on what moves by keys, not on "
                                   f"{self._name(on)}")  # fmt: skip
        rides = path in ("forces", "gas_sources") and stage["parent_type"] == "OBJECT" and not from_here and any(b.name == on for b in self.scene.rigid_boxes)
        if rides and not all(stage["parent_takes"][:2]):
            raise CommandError(f"{name} acts on the simulation, so on a box that the simulation moves it follows both the place and the turn")
        if path and not known and not rides:
            raise CommandError(f"{name} acts on the simulation, so it can only hang on what moves by keys, not on {self._name(on)}")
        if "collides" in SO.records(data).get(key, {}) and not known:
            raise CommandError(f"things collide with {name}, so it can only hang on what moves by keys, not on {self._name(on)}. Turn its "
                               "Collision off first")  # fmt: skip
        if not self._cooked_to(on, frame):
            raise CommandError(f"where {self._name(on)} is at frame {frame:g} is not known yet: play or bake up to it first")

    def _staged(self, key: str, stage: dict, frame: float, from_here: bool, stretch: bool = False) -> dict:
        """The attach settings of an object with ``stage`` for the whole shot, or from ``frame`` on. What comes after goes on
        without a jump if it did before."""
        p = dict((self.scene.graph.get("props") or {}).get(key) or {})
        if stretch and p.get("parent_later"):
            was = AT.stages(p)
            now = AT._at(was, frame)
            start = -math.inf if now is None else now.frame
            rows = [{"frame": r["frame"], **stage} if r["frame"] == start else dict(r) for r in p["parent_later"]]
            self._go_on(key, was, stage, start, rows)
            if math.isinf(start):
                return {**{k: None for k in AT.KEYS}, **stage, "parent_later": rows}
            return {**{k: p.get(k) for k in AT.KEYS}, "parent_later": rows}
        if not from_here or frame <= 0.0:
            return {**{k: None for k in AT.KEYS}, **stage}
        later = [dict(r) for r in p.get("parent_later", ()) if r["frame"] != frame]
        base = {k: p.get(k) for k in AT.KEYS if k != "parent_later"}
        rows = sorted([*later, {"frame": float(frame), **stage}], key=lambda r: r["frame"])
        self._go_on(key, AT.stages(p), stage, frame, rows)
        return {**base, "parent_later": rows}

    def _go_on(self, key: str, was: list, stage: dict, start: float, rows: list[dict]) -> None:
        """The changes after ``start`` take over from the new ``stage`` where they did from the old one, up to the first that
        was a jump."""
        shift = None
        for r in rows:
            f = float(r["frame"])
            if f <= start:
                continue
            i = next(i for i, s in enumerate(was) if s.frame == f)
            where = self._places(f)
            before = self._by(where, was[i - 1])
            if not np.allclose(self._by(where, was[i]), before, atol=1e-6):
                return
            if shift is None:
                shift = np.linalg.inv(before) @ self._by(where, AT._stage(stage, start))
            r["parent_inverse"] = _nums(AT._stage(r, f).matrix @ shift)

    @staticmethod
    def _by(where: AT.Places, s: AT.Stage) -> np.ndarray:
        """``F`` at a frame by one stage, whichever holds there."""
        if not s.parent:
            return s.matrix
        on = where.place(s.parent, s.type, s.part)
        return AT.EYE if on is None else AT._taking(on, s.takes) @ s.matrix

    def _put_stages(self, label: str, new: dict[str, dict], on: str = "") -> None:
        from ..scene import object_props as OP
        from .commands import CommandError

        names = set(self.scene.object_names())

        def change(g: G.Graph) -> None:
            for k in [*new, on]:
                if k and k not in names and not k.startswith(AT.LIGHT):
                    if k in g.nodes and g.type_of(k).category != "camera":
                        SO.adopt(g, k)
            try:
                for k, values in new.items():
                    OP.apply(g.data, k, "shape", values)
            except OP.PropError as e:
                raise CommandError(str(e)) from None

        self._edit(label, change)

    def detach_object(self, objects: Any, keep: bool = True, frame: float = 0.0, from_here: bool = False,
                      stretch: bool = False) -> dict:
        """Let objects go from what they are attached to. They stay where they are at ``frame``; with ``keep`` false they go back to
        their own place. For the whole shot, or with ``from_here`` from ``frame`` on (put down), or with ``stretch`` only for the stretch of
        the shot that ``frame`` lies in. One undo step."""
        from .commands import CommandError, _check

        _check(V.check_number, frame, "frame", -1e6, 1e6)
        kids = [k for k in self._several(objects) if AT.stages((self.scene.graph.get("props") or {}).get(k))]
        if not kids:
            raise CommandError("none of these is attached to anything")
        for k in kids:
            for p in AT.parents_of(self.scene.graph, k):
                if not self._cooked_to(p, frame):
                    raise CommandError(f"where {self._name(p)} is at frame {frame:g} is not known yet: play or bake up to it first")
        many = f"{len(kids)} objects" if len(kids) > 1 else self._name(kids[0])
        label = f"let go of {many}"
        if stretch or from_here and frame > 0.0:
            where = self._places(frame)
            self._put_stages(label, {k: self._staged(k, {"parent_inverse": _nums(where.hung(k)) if keep else []}, frame, from_here, stretch)
                                     for k in kids})
        else:
            with self._as_one(label):
                self._let_go(kids, keep, frame)
        return {"detached": kids}

    def _let_go(self, kids: list[str], keep: bool, frame: float) -> None:
        """Take the attachment away. What was carried goes into the object's own settings where they can hold it, else it stays
        as an offset."""
        where = self._places(frame)
        F = {k: where.hung(k) for k in kids}
        rest = {k: None for k in AT.KEYS}
        self._put_stages("let go", {k: rest for k in kids})
        if not keep:
            return
        for k in kids:
            if np.allclose(F[k], np.eye(4), atol=1e-12):
                continue
            if not self._bake(k, F[k]):
                self._put_stages("let go", {k: {**rest, "parent_inverse": _nums(F[k])}})

    def _bake(self, key: str, F: np.ndarray) -> bool:
        """Move an object's own place by ``F``, keys and all; False when its settings can't say it."""
        from .commands import CommandError
        from .field_nodes import _euler
        from .object_commands import MOVER, _matrix, _near

        x, R, k = AT.split(F)
        even = np.allclose(F[:3, :3], k * R, atol=1e-9 * max(1.0, k))
        kind = self._child(key)[1]
        if kind == "light":
            from .lighting_commands import scene_look

            look = scene_look(self.scene)
            self._set_look(AT.carry_by(look, key, x, R), "let go")
            return True
        if kind == "simulated":
            n = self.scene.graph["nodes"].get(key)
            if n is None or n.get("anim") or n.get("expr") or key not in {o.name for o in (*self.scene.forces, *self.scene.gas_sources)}:
                return False
            if "rotation" not in n["params"] and not np.allclose(R, np.eye(3)):
                return False
            try:
                self._transform_simulated(key, x, R, np.ones(3), np.zeros(3))
            except CommandError:
                return False
            return True
        if kind != "shape" or not even:
            return False
        node = self._shape(key)[1]
        type_ = self._kind_of(self.scene.graph, node)
        n = self.scene.graph["nodes"][node]
        if n["type"] == MOVER[type_][0] and (n.get("expr") or any(c.split(".")[0] == "pivot" for c in n.get("anim", {}))):
            return False

        def change(g: G.Graph) -> None:
            end = self._transform_node(g, node, type_, self._origin(node, 0.0))
            anim = g.nodes[end].get("anim", {})
            piv = self._object_channels(g, end, "pivot", 0.0)
            new = {"translate": lambda v, _: x + k * R @ (piv + v) - piv, "rotate": lambda v, last: _near(_euler(R @ _matrix(v)), last), "scale": lambda v, _: v * k}
            for p, to in new.items():
                vector = isinstance(g.nodes[end]["params"][p], (list, tuple))
                chans = [f"{p}.{a}" for a in AT.AXES] if vector else [p]
                times = sorted({float(key[0]) for c in chans for key in anim.get(c, ())})
                how = {float(key[0]): str(key[2]) for c in chans for key in anim.get(c, ()) if len(key) > 2}
                was = {f: self._object_channels(g, end, p, f) for f in times} or {None: self._object_channels(g, end, p, 0.0)}
                last = next(iter(was.values()))
                for f, v in was.items():
                    last = [round(float(a), 9) for a in to(v, last)]
                    if f is None:
                        g.set_param(end, p, last if vector else last[0])
                    else:
                        for c, a in zip(chans, last if vector else last[:1], strict=True):
                            g.set_keyframe(end, c, f, a, how.get(f, "smooth"))

        self._edit("let go", change)
        return True

    def object_attachment(self, object: str, frame: float = 0.0) -> dict:
        """What an object is attached to at a frame: {id, to (None: nothing), part, takes, changes: [{frame, to, part}] for the whole shot,
        children: [what hangs on it], matrix: where it is, 4 rows of 4}."""
        key, _ = self._child(object)
        data = self.scene.graph or G.empty()
        st = AT.stages((data.get("props") or {}).get(key))
        now = AT.parent_at(data, key, frame)
        where = self._places(frame)
        at = where.carried(key) @ self._own(key, frame)
        return {"id": key, "to": now.parent if now else None, "part": now.part if now else "", "takes": list(now.takes) if now else [True] * 3,
                "changes": [{"frame": None if math.isinf(s.frame) else s.frame, "to": s.parent or None, "part": s.part} for s in st],
                "children": AT.children(data, key), "matrix": [[float(v) for v in row] for row in at]}  # fmt: skip

    def character_joints(self, character: str) -> dict:
        """The joints of a character that things can be attached to, from the hips out."""
        from .commands import CommandError

        c = next((c for c in self.scene.characters if c.name == character), None)
        if c is None:
            raise CommandError(f"no character {character!r}; there are {[c.name for c in self.scene.characters]}")
        from ..character import motion as CM

        try:
            return {"character": character, "joints": [str(j) for j in CM._limits(c).sk.joints]}
        except (ImportError, OSError, ValueError, KeyError) as e:
            raise CommandError(f"{character}'s joints can't be read: {e}") from None

    def add_empty(self, name: str = "Empty", at: list | None = None, size: float = 0.25, holds: list | None = None) -> dict:
        """Add an empty: a point with axes that no render shows, to attach things to and to key. ``at`` is where [m] (none: the
        middle of what it ``holds``, else the origin), ``holds`` the objects to attach to it, so that they move as one. One undo
        step."""
        from .object_commands import _vec

        kids = self._tops(self._several(holds)) if holds else []
        c = _vec(at, "at") if at is not None else self._shared_middle(kids, 0.0) if kids else np.zeros(3)
        with self._as_one(f"add {name}"):
            made = self.add_shape("empty", name, {"center": [float(v) for v in c], "size": size})
            if kids:
                self.attach_object(kids, made["id"])
        return {**made, "holds": kids}

    # -- groups ---------------------------------------------------------------------------------------
    def _group(self, name: str) -> str:
        from .commands import CommandError

        have = GR.names(self.scene.graph)
        if name not in have:
            raise CommandError(f"no group {name!r}; groups are {have}")
        return name

    @staticmethod
    def _group_name(text) -> str:
        from .commands import CommandError

        try:
            return GR.check_name(text)
        except ValueError as e:
            raise CommandError(str(e)) from None

    def _join(self, g: G.Graph, key: str, groups: list[str]) -> None:
        from ..scene.object_props import PropError
        from .commands import CommandError

        if key not in self.scene.object_names() and not key.startswith(AT.LIGHT) and key in g.nodes and g.type_of(key).category != "camera":
            SO.adopt(g, key)
        try:
            GR.join(g.data, key, groups)
        except PropError as e:
            raise CommandError(str(e)) from None

    def group_objects(self, objects: Any = None, name: str = "Group", move: bool = False, inside: str = "") -> dict:
        """Put objects in the group ``name``, made when there is none (with no objects: an empty one). They stay in the groups they
        are in, or leave those with ``move``. ``inside`` puts a new group in another one. One undo step."""
        from .commands import CommandError

        text = self._group_name(name)
        kids = self._several(objects) if objects else []
        if inside:
            self._group(inside)
            if inside == text or inside in GR.inside(self.scene.graph, text):
                raise CommandError(f"{text} can't lie in {inside}, which lies in it")

        def change(g: G.Graph) -> None:
            GR.put(g.data, text, **({"parent": inside} if inside else {}))
            for k in kids:
                self._join(g, k, [text] if move else [*GR.of(g.data, k), text])

        self._edit(f"group {text}", change)
        return {"name": text, "members": GR.members(self.scene.graph, text)}

    def ungroup_objects(self, objects: Any, name: str | None = None) -> dict:
        """Take objects out of the group ``name`` (none: out of every group). One undo step."""
        kids = self._several(objects)
        if name is not None:
            self._group(name)

        def change(g: G.Graph) -> None:
            for n in GR.names(g.data):
                if n not in GR.records(g.data):
                    GR.put(g.data, n)  # a group outlives its last member
            for k in kids:
                self._join(g, k, [n for n in GR.of(g.data, k) if name is not None and n != name])

        self._edit(f"take out of {name}" if name else "ungroup", change)
        return {"objects": kids, "groups": {k: GR.of(self.scene.graph, k) for k in kids}}

    def set_group(self, name: str, rename: str | None = None, view: bool | None = None, render: bool | None = None, pick: bool | None = None,
                  colour: list | None = None, inside: str | None = None) -> dict:
        """Change a group: its name, whether its objects show in the ``view`` and in a ``render`` and can be ``pick``ed (an object
        in several groups goes by any that lets it), its colour in the list ([red, green, blue], 0 to 1; []: none) and the group it lies
        ``inside`` ("": none). One undo step."""
        from .commands import CommandError

        self._group(name)
        new = name if rename is None else self._group_name(rename)
        if new != name and new in GR.names(self.scene.graph):
            raise CommandError(f"there is already a group {new!r}")
        values: dict[str, Any] = {k: v for k, v in (("view", view), ("render", render), ("pick", pick)) if v is not None}
        if not all(isinstance(v, bool) for v in values.values()):
            raise CommandError("view, render and pick are true or false")
        if colour is not None:
            values["colour"] = (list(colour) or None) if isinstance(colour, (list, tuple)) else colour
        if inside is not None:
            if inside and (self._group(inside) == name or inside in GR.inside(self.scene.graph, name)):
                raise CommandError(f"{name} can't lie in {inside}")
            values["parent"] = inside

        def change(g: G.Graph) -> None:
            GR.put(g.data, name, **values)
            if new != name:
                rec = {new if k == name else k: {**r, "parent": new} if r.get("parent") == name else r for k, r in GR.records(g.data).items()}
                mine = GR.members(g.data, name)
                GR.write(g.data, rec)
                for k in mine:
                    self._join(g, k, [new if n == name else n for n in GR.of(g.data, k)])
            GR.check(g.data)

        self._edit(f"group {new}", change)
        return next(r for r in self.list_groups()["groups"] if r["name"] == new)

    def remove_group(self, name: str, objects: bool = False) -> dict:
        """Delete a group. Its objects stay in the scene (and go to the group it lay in, if any), or are deleted with ``objects``. One
        undo step."""
        self._group(name)
        data = self.scene.graph
        up = GR.records(data).get(name, {}).get("parent", "")
        kids = GR.members(data, name)

        def change(g: G.Graph) -> None:
            for k in [] if objects else kids:
                self._join(g, k, [n for n in (up if n == name else n for n in GR.of(g.data, k)) if n])
            GR.write(g.data, {k: {a: b for a, b in ({**r, "parent": up} if r.get("parent") == name else r).items() if b != ""}
                              for k, r in GR.records(g.data).items() if k != name})  # fmt: skip

        with self._as_one(f"delete group {name}"):
            if objects:
                self._remove(kids)
            self._edit(f"delete group {name}", change)
        return {"deleted": name, "objects": kids if objects else []}

    def list_groups(self) -> dict:
        """Every group: {name, inside (the group it lies in, or None), objects, view, render, pick, colour}."""
        data = self.scene.graph or G.empty()
        rec = GR.records(data)
        return {"groups": [{"name": n, "inside": rec.get(n, {}).get("parent") or None, "objects": GR.members(data, n),
                            **{f: rec.get(n, {}).get(f, True) for f in GR.FLAGS}, "colour": rec.get(n, {}).get("colour")} for n in GR.names(data)]}  # fmt: skip

    def find_objects(self, what: str = "all", of: str = "", pattern: str = "") -> dict:
        """Objects to pick, as Blender's Select Grouped does. ``what``: all; children or all_children of ``of``; its siblings (the
        same parent); its parent; group (``of`` is a group, or an object: those that share a group with it); kind (as ``of``);
        name (``pattern`` with * and ?, against the names in the list)."""
        from .commands import CommandError, _check

        _check(V.check_choice, what, FIND, "what")
        data = self.scene.graph or G.empty()
        rows = {o["id"]: o for o in self.list_objects()["objects"]}
        if what == "all":
            return {"objects": list(rows)}
        if what == "name":
            if not isinstance(pattern, str) or not pattern:
                raise CommandError("pattern is a name, with * for any letters")
            return {"objects": [k for k, o in rows.items() if fnmatch.fnmatchcase(o["name"].lower(), pattern.lower())]}
        if what == "group" and of in GR.names(data):
            return {"objects": GR.members(data, of, deep=True)}
        key, _ = self._child(of)
        if what in ("children", "all_children"):
            return {"objects": AT.children(data, key, deep=what == "all_children")}
        up = AT.parents_of(data, key)
        if what == "parent":
            return {"objects": up}
        if what == "siblings":
            return {"objects": [k for k in AT.attached(data) if set(AT.parents_of(data, k)) & set(up)] if up else [key]}
        if what == "group":
            return {"objects": list(dict.fromkeys(k for n in GR.of(data, key) for k in GR.members(data, n)))}
        kind = (rows.get(key) or {}).get("kind")
        if kind == "simulated":
            t = type(self.scene.find(key))
            return {"objects": [k for k, o in rows.items() if o["kind"] == kind and type(self.scene.find(k)) is t]}
        return {"objects": [k for k, o in rows.items() if o["kind"] == kind]}

    # -- several at once --------------------------------------------------------------------------------
    def _tops(self, keys: list[str]) -> list[str]:
        """Without the ones that hang on another of them: those move along."""
        picked = set(keys)

        def carried(k: str, seen: set[str]) -> bool:
            for p in AT.parents_of(self.scene.graph, k):
                if p in seen:
                    continue
                if p in picked or carried(p, seen | {p}):
                    return True
            return False

        return [k for k in keys if not carried(k, {k})]

    def together(self, keys: list[str], tops: list[str], d, dR, s, P, frame: float) -> list:
        """Changes to the graph for those of ``keys`` that hang on another one of them in a part of the shot only, or take only a part of
        its move: they go the same way as what they hang on."""
        from ..scene import object_props as OP

        data, out = self.scene.graph, []
        going = {*tops, *(c for k in tops for c in AT.children(data, k, deep=True) if c in keys)}
        for k in keys:
            st = AT.stages((data.get("props") or {}).get(k))
            if k in tops or all(x.parent in going and all(x.takes) for x in st):
                continue
            up, seen = k, set()
            while up not in tops and up not in seen:
                seen.add(up)
                up = next((p for p in AT.parents_of(data, up) if p in going), up)
            c = np.asarray(P, float) if P is not None else np.add(*self.object_box(up, frame)) / 2
            D = np.eye(4)
            D[:3, :3] = np.asarray(dR, float) @ np.diag(np.asarray(s, float))
            D[:3, 3] = c + np.asarray(d, float) - D[:3, :3] @ c
            rows = []
            for x in st:
                M = x.matrix
                if not x.parent:
                    M = D @ M
                elif x.parent not in going or not all(x.takes):  # what it hangs on stays, or takes only a part of this along
                    at = self._places(frame if math.isinf(x.frame) else x.frame).place(x.parent, x.type, x.part)
                    if at is not None:
                        then = AT._taking(D @ at if x.parent in going else at, x.takes)
                        M = np.linalg.inv(then) @ D @ AT._taking(at, x.takes) @ M
                rows.append(_nums(M))
            values = {"parent_inverse": rows[0], "parent_later": [{**r, "parent_inverse": m} for r, m in
                                                                zip((data["props"][k].get("parent_later") or ()), rows[1:], strict=True)]}
            out.append(lambda g, k=k, values=values: OP.apply(g.data, k, "shape", values))
        return out

    def object_box(self, key: str, frame: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """(low, high) corner of an object at a frame; an empty, a camera or a lamp is a point. For the UI."""
        if key in self.scene.object_names():
            at = self._places(frame).place(key)
            box = next(((np.asarray(p.lo, float), np.asarray(p.hi, float)) for p in self._map_proxies() if p.name == key), None)
            now = self.motion.at(key, frame) if frame > 0 else None
            if box is not None:
                if at is not None and (AT.stages((self.scene.graph.get("props") or {}).get(key)) or any(b.name == key for b in self.scene.animated_boxes)):
                    now = at[:3, 3]
                shift = np.zeros(3) if now is None else np.asarray(now) - 0.5 * (box[0] + box[1])
                return box[0] + shift, box[1] + shift
            p = np.zeros(3) if at is None else at[:3, 3]
            return p, p
        if self._child(key)[1] == "shape":
            node = self._shape(key)[1]
            f = self.field(node, frame)
            if f is not None:
                box = f.bounds()
            else:
                geo = self.geometry(node, frame=frame)
                box = I.box_of(geo) if geo.count("point") else None  # (with the copies of a hung thing where they are)
            if box is not None and np.all(np.abs(np.asarray(box, float)) < 1e5):
                return np.asarray(box[0], float), np.asarray(box[1], float)
        p = (self._places(frame).carried(key) @ self._own(key, frame))[:3, 3]
        return p, p

    def _pivot_box(self, key: str, frame: float) -> tuple[np.ndarray, np.ndarray]:
        """An object's box, or its origin where one was set (Set Origin, Apply)."""
        if key not in self.scene.object_names() and self._child(key)[1] == "shape" and any(
                self.scene.graph["nodes"][k]["params"].get("applied") for k in self._chain(self._shape(key)[1])):
            p = self._origin_of(key, frame)
            return p, p
        return self.object_box(key, frame)

    def _shared_middle(self, keys: list[str], frame: float) -> np.ndarray:
        boxes = [self._pivot_box(k, frame) for k in keys]
        return 0.5 * (np.min([b[0] for b in boxes], 0) + np.max([b[1] for b in boxes], 0))

    def pivot_of(self, objects: list[str], pivot: Any, frame: float = 0.0) -> np.ndarray | None:
        """The point several objects turn about; None when each has its own. ``pivot``: middle, own, active (the last) or [x, y, z]."""
        from .commands import CommandError
        from .object_commands import _vec

        if isinstance(pivot, str):
            if pivot not in PIVOTS:
                raise CommandError(f"pivot is one of {', '.join(PIVOTS)}, or [x, y, z]")
            if pivot == "own":
                return None
            return self._shared_middle(objects[-1:] if pivot == "active" else objects, frame)
        return _vec(pivot, "pivot")

    def transform_objects(self, objects: list, move: list | None = None, turn: list | None = None, scale: Any = None,
                          pivot: Any = "middle", frame: float | None = None) -> dict:
        """transform_object for several objects as one: they turn and scale about their shared ``middle``, each about its ``own``, about
        the ``active`` one (the last of the list), or about a point [x, y, z]. What hangs on another one of them moves along
        with it, once. One undo step."""
        from .commands import CommandError
        from .object_commands import _matrix, _vec

        keys = self._several(objects)
        at = 0.0 if frame is None else float(frame)
        d = np.zeros(3) if move is None else _vec(move, "move")
        dR = np.eye(3) if turn is None else _matrix(_vec(turn, "turn"))
        s = np.ones(3) if scale is None else _vec(scale if isinstance(scale, (list, tuple)) else [scale] * 3, "scale")
        if np.any(np.abs(s) < 1e-6):
            raise CommandError("scale is not 0")
        P = self.pivot_of(keys, pivot, at)
        tops = self._tops(keys)
        still = [k for k in tops if self._child(k)[1] in ("camera", "light")]
        if still:
            raise CommandError(f"{self._name(still[0])} is not moved with the others: move cameras and lamps by their own settings")
        with self._as_one(f"{'scale' if not np.allclose(s, 1.0) else 'rotate' if not np.allclose(dR, np.eye(3)) else 'move'} {len(keys)} objects"):
            shapes = [k for k in tops if k not in self.scene.object_names()]
            along = self.together(keys, tops, d, dR, s, P, at)
            if shapes or along:
                changes = [*(self.transform_change(k, d, dR, s, P, at)[1] for k in shapes), *along]

                def change(g: G.Graph) -> None:
                    for c in changes:
                        c(g)

                self._edit("move", change)
            for k in tops:
                if k in self.scene.object_names():
                    self.move_simulated(k, d, dR, s, P, at)
        return {"moved": tops}

    def duplicate_objects(self, objects: list, move: list | None = None) -> dict:
        """Copies of several objects, with their own steps, by ``move`` [m] beside them. Copies hang on each other as the originals do, and stay in their
        groups. Returns {copies: {original: copy}}. One undo step."""
        from ..scene import object_props as OP

        keys = self._several(objects)
        keys += [k for k in self._holds_with(keys) if k not in keys]  # a rope copied with its posts brings the empties that tie it to them
        made: dict[str, str] = {}
        with self._as_one(f"duplicate {len(keys)} objects"):
            for k in keys:
                made[k] = self.duplicate_object(k)["id"]
            props = self.scene.graph.get("props") or {}
            fix = {}
            for new in made.values():
                p = props.get(new) or {}
                rows = [{**r, "parent": made.get(r.get("parent", ""), r.get("parent", ""))} for r in p.get("parent_later", ())]
                aims = [{**c, "target": made[c["target"]]} if c.get("target") in made else c for c in p.get("constraints", ())]
                values = {**({"constraints": aims} if aims != p.get("constraints", []) else {}), **({"parent": made[p["parent"]]} if p.get("parent") in made else {}), **({"parent_later": rows} if rows else {})}
                if values:
                    fix[new] = values

            wires = self._cables_among(made)

            def change(g: G.Graph) -> None:
                for k, v in fix.items():
                    OP.apply(g.data, k, "shape", v)
                wires(g)

            if fix or wires(None):
                self._edit("duplicate", change)
            if move is not None:
                self.transform_objects(list(made.values()), move=move)
        return {"copies": made}

    def _delete_nodes_letting_go(self, label: str, change) -> None:
        """A change that deletes nodes: what hangs on an object that goes with them stays where it is."""
        from .commands import _drop_props

        data, only = self.scene.graph, change

        def change(g: G.Graph) -> None:  # a camera has no record that would take its settings along
            had = set(g.nodes)
            only(g)
            _drop_props(g.data, [k for k in g.data.get("props") or {} if k in had and k not in g.nodes and k not in SO.records(g.data)])

        ups = {p for k in AT.attached(data) for p in AT.parents_of(data, k) if SO.end_of(data, p) or p in data["nodes"]}
        ups |= self._cable_holders()
        if ups:
            g = G.Graph(copy.deepcopy(data))
            change(g)
            gone = [p for p in ups if not SO.end_of(g.data, p) and p not in g.data["nodes"]]
            if gone:
                with self._as_one(label):
                    self._let_cables_go(set(gone))
                    for p in gone:
                        self._drop_children(p)
                    self._edit(label, change)
                return
        self._edit(label, change)

    def _remove(self, keys: list[str]) -> None:
        for k in keys:
            if k.startswith(AT.LIGHT):
                if AT._light(self.scene, k) is not None:
                    self.remove_light(k[len(AT.LIGHT):])
            elif AT.is_camera(self.scene.graph, k):
                self.delete_node(k)
            elif k in self.scene.object_names() or SO.end_of(self.scene.graph, k) or k in self.scene.graph["nodes"]:
                self.remove_object(k)

    def remove_objects(self, objects: list) -> dict:
        """Delete several objects. What hangs on a deleted one stays where it is. One undo step."""
        keys = self._several(objects)
        with self._as_one(f"delete {len(keys)} objects"):
            self._remove(keys)
        return {"deleted": keys}

    def show_objects(self, objects: list, view: bool | None = None, render: bool | None = None) -> dict:
        """Show or hide several objects in the view, and in the final render (None: as they are). One undo step."""
        keys = self._several(objects)
        with self._as_one(f"{'show' if view or render else 'hide'} {len(keys)} objects"):
            out = [self.show_object(k, view, render) for k in keys]
        return {"objects": out}

    def key_objects(self, objects: list, frame: float, what: str = "all") -> dict:
        """Key the places of several shapes at a frame: ``what`` is location, rotation, scale or all. One undo step."""
        keys = self._several(objects)
        with self._as_one(f"key {len(keys)} objects @ {frame:g}"):
            for k in keys:
                self.key_object(k, frame, what)
        return {"keyed": keys, "frame": float(frame)}

    def clear_transforms(self, objects: list, what: str, frame: float | None = None) -> dict:
        """Set the location or rotation of several shapes back to 0, or their scale to 1: ``what`` is location, rotation or
        scale. Keyed ones are keyed at ``frame``. One undo step."""
        from .commands import CommandError

        rest = {"location": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0], "scale": 1.0}
        if what not in rest:
            raise CommandError("what is location, rotation or scale")
        keys = self._several(objects)
        with self._as_one(f"clear {what} of {len(keys)} object{'' if len(keys) == 1 else 's'}"):
            return {"objects": [self.place_object(k, frame=frame, **{what: rest[what]}) for k in keys]}


def _nums(M: np.ndarray) -> list[float]:
    """A matrix as 16 numbers, short ones where rounding made them long; [] for one that changes nothing."""
    if np.allclose(M, np.eye(4), atol=1e-12):
        return []
    out = [round(float(v), 12) + 0.0 for v in M.reshape(-1)]
    out[12:] = [0.0, 0.0, 0.0, 1.0]
    return out


__all__ = ["ATTACH_COMMANDS", "ATTACH_READS", "AttachCommands", "FIND", "PIVOTS"]
