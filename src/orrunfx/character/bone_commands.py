# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for the constraints on a character's bones (docs/POSING.md, "Bone constraints")."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ..core import constraints as CN
from ..rig import bone_constraints as BC
from . import constraints as CO
from .controls import bare

BONE_COMMANDS = ("add_bone_constraint", "set_bone_constraint", "remove_bone_constraint", "bone_constraints")
BONE_READS = ("bone_constraints",)
SNAP = 1e-3  # frames


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class BoneCommands:
    """Mixed into Engine with ControlCommands."""

    if TYPE_CHECKING:
        scene: Any
        motion: Any

        def _tools_on(self, name: str) -> Any: ...
        def _tools_state(self, c, lim, f: float) -> Any: ...
        def _tools_key(self, label: str, c, lim, frame: float, q, root, breakdown: bool = False, live: bool = False, **fields) -> int: ...
        def _tools_write(self, label: str, c, **fields) -> None: ...

    def bone_constraints(self, name: str, joint: str = "") -> dict[str, Any]:
        """The constraints on the bones of character ``name`` (or on one ``joint``), in the order they work: {id, joint, type, label,
        ``values`` of every setting, ``keyed`` settings, ``problem``: why it does nothing, or ""}. Also ``types``: every kind there is
        with its settings and what each takes."""
        c, _lim, _s = self._tools_on(name)
        out = []
        for j, x in CO.every(c.rig):
            if joint in ("", j):
                values = {s: BC.of(x, s) for s in (*BC.FIELDS[x["type"]], *(s for s in BC.COMMON if s != "id"))}
                out.append({"id": x["id"], "joint": j, "type": x["type"], "label": BC.LABELS[x["type"]],
                            "values": {s: list(v) if isinstance(v, tuple) else v for s, v in values.items()},
                            "keyed": [s for s in BC.KEYED if CO.channel(x["id"], s) in c.channels], "problem": self._bone_problem(c, x)})  # fmt: skip
        kinds = {t: {s: list(row[0]) if isinstance(row[0], tuple) else row[0] for s, row in f.items()} for t, f in BC.FIELDS.items()}
        return {"name": name, "constraints": out, "types": kinds}

    def add_bone_constraint(self, name: str, joint: str, type: str, target: str = "", bone: str = "", values: dict | None = None,
                            frame: float = 0.0) -> dict[str, Any]:  # fmt: skip
        """Put one of Blender's bone constraints on ``joint`` of character ``name``: copy_location, copy_rotation, copy_scale, copy_transforms,
        limit_location, limit_rotation, limit_scale, limit_distance, maintain_volume, transformation, damped_track, locked_track, track_to,
        stretch_to, clamp_to, follow_path, shrinkwrap, floor, pivot, child_of, armature, action, ik or spline_ik. It acts on top of the keyed
        pose, after the ones the bone has. ``bone`` is the joint it looks at: of this character, or of the character ``target``; without a
        bone ``target`` is an object of the scene. ``values`` are more settings (bone_constraints lists them). A bone's Y runs along it and X
        is the axis it bends about. Child Of and Limit Distance start so that nothing moves at ``frame``. One undo step."""
        c, lim, s = self._tools_on(name)
        if joint not in lim.sk.joints:
            raise _err(f"no joint {joint!r}; there is {', '.join(lim.sk.joints)}")
        if type not in BC.TYPES:
            raise _err(f"type is one of {', '.join(BC.TYPES)}; got {type!r}")
        if values is not None and not isinstance(values, dict):
            raise _err("values is a {setting: value} map")
        x: dict[str, Any] = {"type": type, "id": CO.fresh_id(c.rig, type), **self._bone_starts(lim, joint, type), **(values or {})}
        if type == "armature" and (target or bone) and not x.get("targets"):
            x["targets"] = [{"target": target, "bone": bone}]
        else:
            x |= ({"target": target} if target else {}) | ({"bone": bone} if bone else {})
        x = self._bone_checked(c, lim, joint, x)
        have = CO.rows(c.rig)
        rig = {**c.rig, CO.KEY: {**have, joint: [*have.get(joint, ()), x]}}
        self._bone_works(c, lim, rig)
        given = values or {}
        if (type == "child_of" and "inverse" not in given) or (type == "limit_distance" and "distance" not in given):
            x |= self._bone_fits(c, lim, joint, x, frame * s)
        self._tools_write(f"{BC.LABELS[type]} on {joint} of {name}", c, rig=rig)
        return {"name": name, "joint": joint, "id": x["id"], "problem": self._bone_problem(self._tools_on(name)[0], x)}

    def set_bone_constraint(self, name: str, constraint: str, values: dict | None = None, frame: float | None = None,
                            index: int | None = None, fit: bool = False) -> dict[str, Any]:  # fmt: skip
        """Change settings of one bone constraint of character ``name`` (its id, from bone_constraints). With ``frame`` the numbers in
        ``values`` are keyed there: influence, offset_factor and time can be. ``index`` moves it to that place in the order they work on its
        bone (0: first). ``fit``, for Child Of and Limit Distance: start again from where both are at ``frame``, so that nothing moves there.
        One undo step."""
        from ..anim import keys as K
        from ..anim.curve import channel_parts

        c, lim, s = self._tools_on(name)
        joint, x = self._bone_constraint(c, constraint)
        given = dict(values or {})
        if set(given) & {"id", "type"}:
            raise _err("a constraint keeps its id and type: remove it and add another")
        rows, channels = list(CO.rows(c.rig)[joint]), dict(c.channels)
        given = CN.trade(x["type"], {k: BC.of(x, k) for k in CN.AXES.get(x["type"], ())}, given)
        now = self._bone_checked(c, lim, joint, {**x, **given})
        if fit:
            if x["type"] not in ("child_of", "limit_distance") or given:
                raise _err("fit is for child_of and limit_distance, and takes no values")
            rows[rows.index(x)] = self._bone_checked(c, lim, joint, {**x, **self._bone_fits(c, lim, joint, x, float(frame or 0.0) * s)})
        elif frame is not None:
            if not given or set(given) - set(BC.KEYED):
                raise _err(f"{', '.join(sorted(set(given) - set(BC.KEYED))) or 'nothing'} can't be keyed; {', '.join(BC.KEYED)} can")
            f = float(frame) * s
            for k, v in given.items():
                p = CO.channel(constraint, k)
                old = [r for r in (channel_parts(channels[p])[0] if p in channels else ()) if abs(K.frame(r) - f) > SNAP]
                channels[p] = K.check(sorted([*old, K.make(f, float(v), "ease")], key=K.frame))
        else:
            if keyed := [k for k in given if CO.channel(constraint, k) in channels]:
                raise _err(f"{keyed[0]} has keys, so give the frame to key it at (or delete them with anim_delete_key)")
            rows[rows.index(x)] = now
        if index is not None:
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(rows):
                raise _err(f"index is 0 to {len(rows) - 1}")
            row = next(r for r in rows if r["id"] == constraint)
            rows.remove(row)
            rows.insert(index, row)
        rig = {**c.rig, CO.KEY: {**CO.rows(c.rig), joint: rows}}
        self._bone_works(c, lim, rig)
        self._tools_write(f"{BC.LABELS[x['type']]} on {joint} of {name}", c, rig=rig, channels=channels)
        return next(r for r in self.bone_constraints(name, joint)["constraints"] if r["id"] == constraint)

    def remove_bone_constraint(self, name: str, constraint: str, keep: bool = False, frame: float = 0.0) -> dict[str, Any]:
        """Take a bone constraint off character ``name``. With ``keep`` the pose it makes at ``frame`` is keyed first, as far as joint angles can
        hold it (Blender's Apply Constraint). One undo step."""
        from ..solvers.character import pose_dofs

        c, lim, s = self._tools_on(name)
        joint, x = self._bone_constraint(c, constraint)
        have = CO.rows(c.rig)
        rest = {**have, joint: [r for r in have[joint] if r is not x]}
        fields: dict[str, Any] = {
            "rig": {**c.rig, CO.KEY: {j: r for j, r in rest.items() if r}},
            "channels": {p: ch for p, ch in c.channels.items() if not p.startswith(CO.channel(constraint, ""))},
        }
        label = f"remove {BC.LABELS[x['type']]} from {joint} of {name}"
        if keep:
            f = float(frame) * s
            q, root = self._tools_state(c, lim, f)
            euler = _angles(lim, CO.constrained(c, lim, _world(lim, q), f / c.fps))
            self._tools_key(label, c, lim, f, np.asarray(pose_dofs(lim, euler), float).reshape(-1), root, **fields)
        else:
            self._tools_write(label, c, **fields)
        return {"name": name, "removed": constraint}

    # -- helpers -----------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _bone_constraint(c, id: str) -> tuple[str, dict]:
        got = next(((j, x) for j, x in CO.every(c.rig) if x["id"] == id), None)
        if got is None:
            raise _err(f"{c.name} has no bone constraint {id!r}; it has {', '.join(x['id'] for _j, x in CO.every(c.rig)) or 'none'}")
        return got

    def _bone_checked(self, c, lim, joint: str, x: dict) -> dict:
        from ..core import attach as AT
        from ..core import constraints as CN
        from . import follow as FO

        try:
            x = BC.checked(x)
        except BC.ConstraintError as e:
            raise _err(str(e)) from None
        data = self.scene.graph
        where = AT.Places(data, self.scene, 0.0, getattr(self, "motion", None)) if data is not None else None
        for on, bone in BC.looks_at(x):
            if on in ("", c.name):
                if bone and bone not in lim.sk.joints:
                    raise _err(f"no joint {bone!r}; there is {', '.join(lim.sk.joints)}")
                if bone == joint:
                    raise _err("a bone can't look at itself")
                continue
            if where is None or where.place(on, "BONE" if bone else "OBJECT", bone) is None:
                raise _err(f"no object {on!r} with a place in the scene")
            if AT.loops(data, c.name, on):
                raise _err(f"{on} hangs on {c.name} itself: let it go first")
            other = next((o for o in self.scene.characters if o.name == on), None)
            if other is not None and _waits_for(self.scene, other, c.name):
                raise _err(f"{on} follows {c.name} already: they can't both follow each other")
        if x["type"] in FO.CURVES and x.get("target") and (where is None or CN.curve(where, x["target"]) is None):
            raise _err(f"{x['target']} is not made from a curve; draw one with curve_new, or Add > Curve")
        return x

    @staticmethod
    def _bone_works(c, lim, rig: dict) -> None:
        B = CO.bones_of(lim, rig)
        try:
            CO.checked(CO.rows(rig))
            BC.order_of(B, {B.at[j]: cs for j, cs in CO.rows(rig).items()}, c.name)
        except ValueError as e:
            raise _err(str(e)) from None

    @staticmethod
    def _bone_starts(lim, joint: str, type: str) -> dict:
        """What a new one starts with, where Blender's own start isn't right for a bone of a body."""
        side = bool(bare(joint)[0])
        if type in ("track_to", "damped_track", "locked_track") and not side:  # a head looks at it, a chest turns to it: they face along Z
            return {"track_axis": "z"} | ({"up_axis": "y"} if type == "track_to" else {"lock_axis": "y"} if type == "locked_track" else {})
        if type == "track_to":
            return {"track_axis": "y", "up_axis": "z"}
        if type in ("ik", "spline_ik"):  # an arm, not the whole back
            return {"chain": 2 if side else 3}
        return {}

    def _bone_fits(self, c, lim, joint: str, x: dict, f: float) -> dict:
        """The settings with which it changes nothing at character frame ``f``."""
        from ..solvers.character import root_at, root_matrix

        import copy

        from .follow import refresh

        bare = copy.copy(c)
        object.__setattr__(bare, "rig", {**c.rig, CO.KEY: {joint: [x]}})
        scene = _Only(self.scene, bare)
        refresh(_Asks(self, scene))
        # as the body is just before this one works on it: what else holds or stretches it counts
        rest = {j: list(cs) for j, cs in CO.rows(c.rig).items()}
        mine = [y["id"] for y in rest.get(joint, [])]
        if x["id"] in mine:
            rest[joint] = rest[joint][: mine.index(x["id"])]
        before = copy.copy(c)
        object.__setattr__(before, "rig", {**c.rig, CO.KEY: {j: cs for j, cs in rest.items() if cs}})
        q, _root = self._tools_state(before, lim, f)
        M = root_matrix(root_at(c, f / c.fps))
        B = CO.bones_of(lim, c.rig)
        world = _world(lim, q)
        if CO.works(before):
            world = CO.constrained(before, lim, world, f / c.fps)
        M[:3, 3] += np.asarray(c.position, float)
        world = world @ np.linalg.inv(np.asarray(lim.bind, float)) @ B.rest
        if x.get("target", "") in ("", c.name):
            T = M @ world[B.at[x["bone"]]] if x.get("bone") else M
        else:
            got = CO.host(bare, lim, f).thing(x["target"], x.get("bone", ""))
            if got is None:
                return {}
            T = got.matrix
        if x["type"] == "limit_distance":
            return {"distance": float(np.linalg.norm((M @ world[B.at[joint]])[:3, 3] - T[:3, 3]))}
        # the evaluator takes the bone out of its skeleton's space and hangs it on the target
        return {"inverse": (np.linalg.inv(T) @ M).tolist()}

    def _bone_problem(self, c, x: dict) -> str:
        fields = BC.FIELDS[x["type"]]
        if x["type"] == "armature":
            return "" if x.get("targets") else "Add a bone to follow"
        if x["type"] == "action":
            return "" if x.get("motion") else "Choose a saved pose"
        if "target" in fields and x["type"] != "pivot" and not (x.get("target") or x.get("bone")):
            return "Choose a target"
        for on, bone in BC.looks_at(x):
            if on not in ("", c.name) and (f"{on}|{bone}" if bone else on) not in c.rig.get("tracks", {}):
                return f"{on} is gone"
        if x["type"] == "shrinkwrap" and x.get("target") not in c.rig.get("shapes", {}):
            return f"{x.get('target')} has no surface"
        return ""


class _Only:
    """A scene with one character in it that isn't kept."""

    def __init__(self, scene, c):
        self._scene, self.characters = scene, [c, *(o for o in scene.characters if o.name != c.name)]

    def __getattr__(self, k):
        return getattr(self._scene, k)


class _Asks:
    def __init__(self, engine, scene):
        self._engine, self.scene = engine, scene

    def __getattr__(self, k):
        return getattr(self._engine, k)


def _waits_for(scene, other, name: str) -> bool:
    """Whether what character ``other``'s rig looks at leads back to ``name``."""
    from .follow import followed

    seen, todo = set(), [other]
    while todo:
        o = todo.pop()
        for k in {n.split("|", 1)[0] for n in followed(o.rig, o.name)}:
            if k == name:
                return True
            if k not in seen:
                seen.add(k)
                todo += [x for x in scene.characters if x.name == k]
    return False


def _world(lim, q) -> np.ndarray:
    R, t = lim.world(np.asarray(q, float)[None])
    out = np.tile(np.eye(4), (R.shape[1], 1, 1))
    out[:, :3, :3], out[:, :3, 3] = R[0], t[0]
    return out


def _angles(lim, world: np.ndarray) -> dict[str, list[float]]:
    """The joints' own angles, {joint: [x, y, z] degrees}, nearest to the matrices."""
    from ..fields.core.gesture import _euler_xyz

    bind, out = np.asarray(lim.bind, float), {}
    for i, p in enumerate(int(p) for p in lim.parents):
        R, B = BC.turn_of(world[i]), bind[i, :3, :3]
        if p >= 0:
            R, B = BC.turn_of(world[p]).T @ R, bind[p, :3, :3].T @ B
        out[lim.sk.joints[i]] = [float(v) for v in _euler_xyz(B.T @ R)]
    return out


__all__ = ["BONE_COMMANDS", "BONE_READS", "BoneCommands"]
