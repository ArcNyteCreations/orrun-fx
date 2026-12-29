# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for constraints: an object that aims at, travels along or trails behind something (docs/CONSTRAINTS.md)."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import attach as AT
from . import constraints as CN
from . import scene_objects as SO
from . import validate as V

CONSTRAINT_COMMANDS = ("add_constraint", "joint_objects", "set_constraint", "remove_constraint", "object_constraints")
CONSTRAINT_READS = ("object_constraints",)
CHEST = ("c_spine3", "spine3", "spine_03", "chest", "upperchest", "spine2", "spine_02", "neck", "c_neck", "head")


class ConstraintCommands:
    """Mixed into Engine (core/commands.py)."""

    scene: Any
    motion: Any
    _as_one: Any
    anim_set_key: Any
    character_joints: Any
    _bake: Any
    _child: Any
    _edit: Any
    _kind_of: Any
    _name: Any
    _own: Any
    _part: Any
    _places: Any
    _put_stages: Any
    _several: Any
    _shape: Any
    _write_channel: Any
    object_box: Any
    attach_object: Any

    def add_constraint(self, objects: Any, type: str, target: str = "", part: str = "", values: dict | None = None, frame: float = 0.0) -> dict:
        """Make objects aim at, travel along or trail behind something; keyed moves of what they follow are followed on every frame.
        ``type``: track_to (aims an axis at the target, stays upright), damped_track (the shortest turn to it), locked_track (turns only
        about one axis, as a turret), follow_path (along the curve that ``target`` is made from, in ``frames`` frames from ``frame``
        on), copy_location and copy_rotation (the target's, on the axes picked), copy_scale, copy_transforms (all three), limit_distance (from the target), floor (stays on one side of the
        target), limit_location, limit_rotation and limit_scale (between least and most, no target), lag (follows its own keys, parent or path late and softly), spring (swings past them and settles) or joint (joint_objects sets
        one up). ``target`` is any
        object or character; ``part`` one joint of a character ("c_head"; none: its chest), or 1 or 3 points of a mesh. ``values`` are more
        settings (object_constraints lists them). Lamps and cameras aim along their view; other things along -Y, their front.
        One undo step."""
        from .commands import CommandError, _check

        _check(V.check_number, frame, "frame", -1e6, 1e6)
        if type not in CN.TYPES:
            raise CommandError(f"type is one of {', '.join(CN.TYPES)}; got {type!r}")
        if values is not None and not isinstance(values, dict):
            raise CommandError("values is a {setting: value} map")
        on, part = self._aim(type, target, part)
        kids = [k for k in self._several(objects) if k != on or not on]
        if not kids:
            raise CommandError(f"{self._name(on)} can't follow itself")
        new, made = {}, []
        for k in kids:
            c: dict[str, Any] = {**self._starts(k, type, on, float(frame), values or {}), **(values or {}), "type": type}
            if on:
                c["target"] = on
            if part:
                c["part"] = part
            have = CN.rows(self.scene.graph, k)
            c["id"] = CN.fresh_id(have, type)
            new[k] = [*have, self._checked(c)]
            self._can_follow(k, on, new[k])
            made.append(c["id"])
        many = f"{len(kids)} objects" if len(kids) > 1 else self._name(kids[0])
        with self._as_one(f"{CN.LABELS[type]}: {many}"):
            for k, id_ in zip(kids, made, strict=True):  # keys left by one of that name that is gone
                self._forget_keys(k, id_)
            self._put_stages(CN.LABELS[type], {k: {CN.KEY: v} for k, v in new.items()}, on)
        return {"added": [{"object": k, "id": id_} for k, id_ in zip(kids, made, strict=True)]}

    def joint_objects(self, object: str, to: str, moves: str = "hinge", point: list | None = None, axis: list | None = None,
                      limits: list | None = None, limits_2: list | None = None, part: str = "", frame: float = 0.0) -> dict:  # fmt: skip
        """Joint an object onto another one: it goes along with ``to`` (as attach_object; ``part`` a character's joint) and moves on it as
        ``moves`` says: hinge (turns about ``axis``: a door, a lid, a wheel), slider (along it: a drawer), piston (along it and about it) or
        ball (any way: a hip, a tow bar). ``point`` [x, y, z] is where the joint is and ``axis`` which way, in the scene as it stands at
        ``frame``; left out, it is where the two meet, along the longest side of that. ``limits`` [lower, upper] in degrees, metres for a
        slider or piston; ``limits_2`` a piston's turn, or a ball's lean ([0, most]). Move it with set_constraint(object, id, {"value": 45},
        frame): value is the turn or the way along, value_2 a piston's turn, and value_2 and value_3 a ball's lean to either side. An
        object has one joint: another replaces it. To let the simulation move jointed parts, use add_joint. One undo step."""
        from .commands import CommandError, _check

        _check(V.check_number, frame, "frame", -1e6, 1e6)
        kinds = CN.FIELDS["joint"]["moves"][0]
        if moves not in kinds:
            raise CommandError(f"moves is one of {', '.join(kinds)}; got {moves!r}")
        for word, v, n in (("point", point, 3), ("axis", axis, 3), ("limits", limits, 2), ("limits_2", limits_2, 2)):
            if v is not None and (not isinstance(v, (list, tuple)) or len(v) != n):
                raise CommandError(f"{word} is a list of {n} numbers")
            for x in v or ():
                _check(V.check_number, x, word, -1e6, 1e6)
        key, _ = self._child(object)
        on = to if to in self.scene.object_names() else self._child(to)[0]
        if point is None or axis is None:
            a, b = self.object_box(key, frame), self.object_box(on, frame)
            lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
            at = 0.5 * (lo + hi)
            long = np.abs(hi - lo) if (hi > lo).any() else a[1] - a[0]
            point = [float(x) for x in at] if point is None else point
            axis = np.eye(3)[int(np.argmax(long))].tolist() if axis is None else axis
        if not np.linalg.norm(axis) > 1e-6:
            raise CommandError("axis can't be all 0")
        have = [c for c in CN.rows(self.scene.graph, key) if c["type"] != "joint"]
        gone = [c["id"] for c in CN.rows(self.scene.graph, key) if c["type"] == "joint"]
        with self._as_one(f"joint {self._name(key)} to {self._name(on)}"):
            if gone:
                self._put_stages("constraint", {key: {CN.KEY: have or None}})
                for id_ in gone:
                    self._forget_keys(key, id_)
            now = AT.parent_at(self.scene.graph, key, frame)
            if now is None or now.parent != on or now.part != part:
                self.attach_object([key], on, part=part, frame=frame)
            F = np.linalg.inv(self._places(frame).hung(key))
            c: dict[str, Any] = {"type": "joint", "id": CN.fresh_id(have, "joint"), "moves": moves, "anchor": [round(float(x), 6) for x in F[:3, :3] @ point + F[:3, 3]],
                 "axis": [round(float(x), 6) for x in np.asarray(CN._unit(F[:3, :3] @ np.asarray(axis, float)))]}  # fmt: skip
            if limits is not None or limits_2 is not None:
                c |= {"limited": True, "lower": -CN.BIG, "upper": CN.BIG}
            if limits is not None:
                c |= {"lower": float(limits[0]), "upper": float(limits[1])}
            if limits_2 is not None:
                c |= {"lower_2": float(limits_2[0]), "upper_2": float(limits_2[1])}
            rows = [self._checked(c), *have]  # first, so that what aims or trails does so from where the joint has it
            self._can_follow(key, "", rows)
            self._put_stages("joint", {key: {CN.KEY: rows}}, on)
        return {"object": key, "to": on, "id": c["id"], "point": [float(x) for x in point], "axis": [float(x) for x in axis]}

    def set_constraint(self, object: str, constraint: str, values: dict | None = None, frame: float | None = None, index: int | None = None) -> dict:
        """Change settings of one constraint (its id, from object_constraints). With ``frame``, the numbers in ``values`` are keyed there;
        influence, offset, offset_factor and a joint's value, value_2 and value_3 can be keyed. ``index`` moves it to that place in the order they work in (0: first).
        Returns object_constraints(object). One undo step."""
        from .commands import CommandError, _check

        key, have, i = self._constraint(object, constraint)
        c, given = have[i], dict(values or {})
        if set(given) & {"id", "type"}:
            raise CommandError("a constraint keeps its id and type: remove it and add another")
        if frame is not None:
            _check(V.check_number, frame, "frame", -1e6, 1e6)
            no = sorted(set(given) - set(CN.KEYED))
            if no or not given:
                raise CommandError(f"{', '.join(no) or 'nothing'} can't be keyed; {', '.join(CN.KEYED)} can")
            for s, v in given.items():
                _check(V.check_number, v, s, *{**CN.COMMON, **CN.FIELDS[c["type"]]}.get(s, (0, 0, -CN.BIG, CN.BIG))[2:4])
        elif no := [s for s in given if self._keys_of(key, constraint, s)]:
            raise CommandError(f"{no[0]} has keys, so give the frame to key it at (or delete them with anim_delete_key)")
        if "target" in given or "part" in given:
            to = given.get("target", c.get("target", ""))
            given["target"], given["part"] = self._aim(c["type"], to, given.get("part", c.get("part", "") if "target" not in given else ""))
            if "part" not in CN.FIELDS[c["type"]]:
                given.pop("part")
        given = CN.trade(c["type"], {k: CN.of(c, k) for k in CN.AXES.get(c["type"], ())}, given)
        now = self._checked({**c, **given})
        rows = [*have]
        rows[i] = c if frame is not None else now
        if index is not None:
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(rows):
                raise CommandError(f"index is 0 to {len(rows) - 1}")
            rows.insert(index, rows.pop(i))
        self._can_follow(key, now.get("target", ""), rows)
        with self._as_one(f"{CN.LABELS[c['type']]} of {self._name(key)}"):
            if rows != have:
                self._put_stages("constraint", {key: {CN.KEY: rows}}, now.get("target", ""))
            for s, v in given.items() if frame is not None else ():
                self._key_number(key, constraint, s, float(frame or 0.0), float(v))
        return self.object_constraints(key)

    def remove_constraint(self, object: str, constraint: str = "", keep: bool = False, frame: float = 0.0) -> dict:
        """Take one constraint off an object, or all of them (no ``constraint``). With ``keep`` it stays where they put it at ``frame``
        (Blender's Apply Constraint), else it goes back to its own place. One undo step."""
        from .commands import CommandError

        key, have, i = self._constraint(object, constraint)
        gone = have if not constraint else [have[i]]
        rest = [c for c in have if c not in gone]
        with self._as_one(f"remove {CN.LABELS[gone[0]['type']] if len(gone) == 1 else 'constraints'} from {self._name(key)}"):
            was = self._places(frame).carried(key) if keep else None
            self._put_stages("constraint", {key: {CN.KEY: rest or None}})
            for c in gone:
                self._forget_keys(key, c["id"])
            if was is not None:
                at = self._places(frame)
                D = np.linalg.inv(at.carried(key)) @ was
                if not np.allclose(D, np.eye(4), atol=1e-9) and not self._bake(key, D):
                    raise CommandError(f"{self._name(key)}'s own settings can't hold that place; remove the constraint without keep")
        return {"id": key, "removed": [c["id"] for c in gone]}

    def object_constraints(self, object: str) -> dict:
        """An object's constraints in the order they work: {id, constraints: [{id, type, label, values: every setting, keyed: [settings with
        keys], problem: why it does nothing, or ""}]}."""
        key, _ = self._child(object)
        out = []
        for c in CN.rows(self.scene.graph, key):
            values = {s: CN.of(c, s) for s in (*CN.FIELDS[c["type"]], *(s for s in CN.COMMON if s != "id"))}
            out.append({"id": c["id"], "type": c["type"], "label": CN.LABELS[c["type"]], "values": {s: list(v) if isinstance(v, tuple) else v for s, v in values.items()},
                        "keyed": [s for s in CN.KEYED if self._keys_of(key, c["id"], s)], "problem": self._problem(c)})
        return {"id": key, "constraints": out}

    # -- helpers --------------------------------------------------------------------------------------
    @staticmethod
    def _checked(c: dict) -> dict:
        from .commands import CommandError

        try:
            return CN.check_one(c)
        except CN.ConstraintError as e:
            raise CommandError(str(e)) from None

    def _constraint(self, object: str, id: str) -> tuple[str, list[dict], int]:
        from .commands import CommandError

        key, _ = self._child(object)
        have = CN.rows(self.scene.graph, key)
        if not have:
            raise CommandError(f"{self._name(key)} has no constraints")
        i = next((i for i, c in enumerate(have) if c["id"] == id), None)
        if i is None and id:
            raise CommandError(f"{self._name(key)} has no constraint {id!r}; it has {[c['id'] for c in have]}")
        return key, have, i or 0

    def _aim(self, type: str, target: str, part: str) -> tuple[str, str]:
        """(the target's id, its part) as they are kept; CommandError when that can't be aimed at."""
        from .commands import CommandError

        if "target" not in CN.FIELDS[type]:
            if target or part:
                raise CommandError(f"{type} takes no target: it " + ("keeps the object between the limits in values" if type in CN.LIMITS else "moves the object on what it is attached to; joint_objects does both" if type == "joint"
                                                                          else "trails the object's own keys, parent and earlier constraints"))
            return "", ""
        if not isinstance(target, str) or not target:
            raise CommandError(f"{type} needs a target: " + ("an object made from a curve (curve_new)" if type == "follow_path" else "any object or character"))
        on = target if target in self.scene.object_names() else self._child(target)[0]
        if type == "follow_path":
            if part:
                raise CommandError("follow_path follows the whole curve; leave part out")
            if CN.curve(self._places(0.0), on) is None:
                raise CommandError(f"{self._name(on)} is not made from a curve; draw one with curve_new, or Add > Curve")
            return on, ""
        if not part and any(c.name == on for c in self.scene.characters):
            joints = self.character_joints(on)["joints"]
            low = {j.lower(): j for j in joints}
            part = next((low[n] for n in CHEST if n in low), "")
        self._part(on, part)
        return on, part

    def _starts(self, key: str, type: str, on: str, frame: float, given: dict) -> dict:
        """What a new constraint starts with, where that depends on the object: lamps and cameras look along their -Z."""
        looks = self._child(key)[1] in ("camera", "light")
        if type in CN.TRACKS:
            out = {"track_axis": "-z"} if looks else {}
            if type == "track_to" and looks:
                out["up_axis"] = "y"
            if type == "locked_track" and looks:
                out["lock_axis"] = "y"
            return out
        if type != "follow_path":
            return {}
        line = CN.curve(self._places(0.0), on)
        out = {"start_frame": frame, "clamp": not (line is not None and line.closed)}
        if looks:
            return {**out, "follow_curve": False, "forward_axis": "-z", "up_axis": "y"}
        if "place_offset" not in given:  # it stands on the curve, not in it
            lo, _ = self.object_box(key, frame)
            at = self._places(frame).place(key)
            up = 0.0 if at is None else round(float(at[2, 3] - lo[2]), 6)
            if 0.0 < up < 1e5:
                out["place_offset"] = [0.0, 0.0, up]
        return out

    def _can_follow(self, key: str, on: str, rows: list[dict]) -> None:
        from .commands import CommandError

        data, name, kind = self.scene.graph, self._name(key), self._child(key)[1]
        if on and AT.loops(data, key, on):
            raise CommandError(f"{name} can't follow {'itself' if key == on else self._name(on) + ', which already follows it'}")
        if any(c.name == key for c in self.scene.characters):
            raise CommandError(f"{name} is a character: character_look_at turns its head and eyes, character_walk_to moves it")
        path = AT.simulated_child(self.scene, key)
        if kind == "simulated" and not path:
            raise CommandError(f"{name} is moved by the simulation, so it can't have constraints")
        if kind == "shape":
            node = self._shape(key)[1]
            if self._kind_of(data, node) not in AT.MOVER:
                raise CommandError(f"{name} can't be moved as a whole, so it can't have constraints")
            other = SO.end_of(data, on) if on else None
            if other is not None and node in SO.upstream(data, other):
                raise CommandError(f"{name} is already a part of {self._name(on)}")
        if on and not AT.known_before(self.scene, data, on):
            for c in (key, *AT.children(data, key, deep=True)):
                if AT.simulated_child(self.scene, c) or "collides" in SO.records(data).get(c, {}):
                    raise CommandError(f"{self._name(c)} acts on the simulation, so {name} can only follow what moves by keys, not {self._name(on)}")

    def _problem(self, c: dict) -> str:
        if "target" not in CN.FIELDS[c["type"]]:
            return ""
        on = c.get("target", "")
        if not on:
            return "It has no target"
        at = self._places(0.0)
        if c["type"] == "follow_path":
            if at.place(on) is None:
                return "Its curve is gone"
            return "" if CN.curve(at, on) is not None else f"{self._name(on)} is not made from a curve"
        part = c.get("part", "")
        return "" if at.place(on, at.kind(on, part), part) is not None else "Its target is gone"

    # -- keys -----------------------------------------------------------------------------------------
    def _keys_of(self, key: str, id: str, setting: str) -> bool:
        from ..anim import curve as C

        ch = ((self.scene.anim or {}).get("channels") or {}).get(CN.channel(key, id, setting))
        return ch is not None and bool(C.channel_parts(ch)[0])

    def _key_number(self, key: str, id: str, setting: str, frame: float, value: float) -> None:
        self.anim_set_key(CN.channel(key, id, setting), frame, value)

    def _forget_keys(self, key: str, id: str) -> None:
        for path in list((self.scene.anim or {}).get("channels") or {}):
            if path.startswith(f"{CN.OWNER}{key}/{id}."):
                self._write_channel("constraint", "scene", *path.split("/", 1), None, path, None)

    def _constraint_keys(self, was: str, now: str | None, copy: bool = False) -> None:
        """The keys of an object's constraints go by its name: they get the new one, or go (None), inside the undo step just made."""
        if was:
            self.scene.anim = CN.renamed(self.scene.anim, was, now, copy)


__all__ = ["CONSTRAINT_COMMANDS", "CONSTRAINT_READS", "ConstraintCommands"]
