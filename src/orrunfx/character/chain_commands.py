# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for what single bones are made of, and for tails, tentacles and backs bent by a few points (docs/POSING.md)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from . import bone_curves as BC
from . import bone_settings as BS
from . import constraints as CO

CHAIN_COMMANDS = ("bone_settings", "set_bone", "list_bone_curves", "add_bone_curve", "pull_bone_curve", "remove_bone_curve")
CHAIN_READS = ("bone_settings", "list_bone_curves")
SNAP = 1e-3  # frames


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _keyed(channels: dict, path: str, f: float, v: float) -> list:
    from ..anim import keys as K
    from ..anim.curve import channel_parts

    old = [r for r in (channel_parts(channels[path])[0] if path in channels else ()) if abs(K.frame(r) - f) > SNAP]
    return K.check(sorted([*old, K.make(f, float(v), "ease")], key=K.frame))


class ChainCommands:
    """Mixed into Engine with ControlCommands."""

    if TYPE_CHECKING:
        scene: Any

        def _tools_on(self, name: str) -> Any: ...
        def _tools_state(self, c, lim, f: float) -> Any: ...
        def _tools_write(self, label: str, c, **fields) -> None: ...

    # -- bones --------------------------------------------------------------------------------------------------------
    def bone_settings(self, name: str, joint: str, frame: float = 0.0) -> dict[str, Any]:
        """What the bone at ``joint`` of character ``name`` is made of, at ``frame``: ``rotation`` (it turns with the bone it hangs on), ``scale``
        (which of that one's sizes it takes), ``deform`` (it moves skin), its bendy settings, and which of them are ``keyed``."""
        c, lim, s = self._tools_on(name)
        if joint not in lim.sk.joints:
            raise _err(f"no joint {joint!r}; there is {', '.join(lim.sk.joints)}")
        now = BS.values_at(c, joint, float(frame) * s)
        return {"name": name, "joint": joint, "values": {k: round(v, 5) if isinstance(v, float) else v for k, v in now.items()},
                "keyed": [k for k in BS.BB.KEYED if f"{BS.CHANNEL}{joint}.{k}" in c.channels]}  # fmt: skip

    def set_bone(self, name: str, joint: str, values: dict, frame: float | None = None) -> dict[str, Any]:
        """Change what the bone at ``joint`` of character ``name`` is made of: ``rotation`` false: it doesn't turn with the bone it hangs on;
        ``scale`` "full", "fix_shear", "aligned", "average" or "none": which of that one's sizes it takes; ``deform`` false: it moves no
        skin. ``segments`` over 1 makes it a bendy bone: its skin follows a smooth curve from the bone before to the one after, shaped by
        ``ease_in``, ``ease_out`` (handle lengths, 1 is usual), ``roll_in``, ``roll_out`` (degrees), ``curve_in_x``, ``curve_in_z``,
        ``curve_out_x``, ``curve_out_z`` (metres). With ``frame`` the bendy numbers are keyed there. One undo step."""
        c, lim, s = self._tools_on(name)
        if joint not in lim.sk.joints:
            raise _err(f"no joint {joint!r}; there is {', '.join(lim.sk.joints)}")
        if not isinstance(values, dict) or not values or set(values) - set(BS.PLAIN):
            raise _err(f"values: some of {', '.join(BS.PLAIN)}")
        bones, channels = {j: dict(x) for j, x in c.rig.get(BS.KEY, {}).items()}, dict(c.channels)
        try:
            BS.checked({joint: values})
            if frame is not None:
                if bad := [k for k in values if k not in BS.BB.KEYED]:
                    raise _err(f"{bad[0]} can't be keyed; {', '.join(BS.BB.KEYED)} can")
                for k, v in values.items():
                    p = f"{BS.CHANNEL}{joint}.{k}"
                    channels[p] = _keyed(channels, p, float(frame) * s, v)
            else:
                if keyed := [k for k in values if f"{BS.CHANNEL}{joint}.{k}" in channels]:
                    raise _err(f"{keyed[0]} has keys, so give the frame to key it at (or delete them with anim_delete_key)")
                bones[joint] = {**bones.get(joint, {}), **values}
                if "deform" in values:  # a forearm's skin hangs on the twist joints inside it
                    B = CO.bones_of(lim, c.rig)
                    i = B.at[joint]
                    for k in BS._along(B, i, BS._next_to(B, i)[1])[1:]:
                        bones[B.names[k]] = {**bones.get(B.names[k], {}), "deform": values["deform"]}
            bones = BS.checked(bones)
        except ValueError as e:
            raise _err(str(e)) from None
        if all(not x.get("deform", True) for x in (bones.get(j, {}) for j in lim.sk.joints)):
            raise _err("one bone at least has to move the skin")
        self._tools_write(f"bone {joint} of {name}", c, rig={**c.rig, BS.KEY: bones}, channels=channels)
        return self.bone_settings(name, joint, float(frame or 0.0))

    # -- curves -------------------------------------------------------------------------------------------------------
    def list_bone_curves(self, name: str, frame: float = 0.0) -> dict[str, Any]:
        """The tails, tentacles and backs of character ``name`` that bend by points: each one's ``joints``, whether it stretches, and where its
        ``points`` are in the scene at ``frame``, the first nearest the body."""
        c, lim, s = self._tools_on(name)
        out = []
        for id, ln, M in self._bone_lines(c, lim, float(frame) * s):
            at = ln.handles(BC.pulls(c, id, float(frame) * s))
            keyed = sorted({int(p.split(".")[-2]) for p in c.channels if p.startswith(f"{BC.CHANNEL}{id}.")})
            out.append({"id": id, "joints": [lim.sk.joints[i] for i in ln.ids], "stretch": ln.stretch, "keyed": keyed,
                        "points": np.round(at @ M[:3, :3].T + M[:3, 3], 4).tolist()})  # fmt: skip
        return {"name": name, "frame": float(frame), "curves": out}

    def add_bone_curve(self, name: str, joint: str, points: int = 3, to: str = "", stretch: bool = False, id: str = "") -> dict[str, Any]:
        """Bend a run of bones of character ``name`` (a tail, a tentacle, a back, a long neck) by a few points on a smooth curve. ``joint`` is
        any joint of it: the run goes from where it leaves the body to its end; with ``to`` it goes from ``joint`` down to ``to``. The bones
        keep their lengths, or with ``stretch`` follow the curve to its end. The pose underneath stays: the points bend on top of it.
        Calling it again for the same ``id`` changes it. One undo step; answers as ``list_bone_curves``."""
        c, lim, _s = self._tools_on(name)
        for j in (joint, *([to] if to else [])):
            if j not in lim.sk.joints:
                raise _err(f"no joint {j!r}; there is {', '.join(lim.sk.joints)}")
        ids = BC.chain(lim, joint, to) if to else BC.line_through(lim, joint)
        if ids is None:
            raise _err(f"{to} doesn't hang on {joint}")
        turns = {int(j) for j in lim._dof_joint}
        if len([i for i in ids if i in turns]) < 2:
            raise _err(f"{joint} is not in a run of bones: a curve needs two that turn, one after the other")
        have = dict(c.rig.get(BC.KEY, {}))
        id = id or next((k for k, x in have.items() if BC.chain(lim, x["first"], x["last"]) == ids), "")
        if not id:
            base = "".join(ch if ch.isalnum() else "_" for ch in lim.sk.joints[ids[0]].lower()).strip("_") or "curve"
            id, n = base[:30], 2
            while id in have:
                id, n = f"{base[:30]}_{n}", n + 1
        for k, x in have.items():
            other = BC.chain(lim, x["first"], x["last"]) or []
            if k != id and set(other) & set(ids):
                raise _err(f"{k} already bends some of these bones; remove it first (remove_bone_curve)")
        have[id] = {"first": lim.sk.joints[ids[0]], "last": lim.sk.joints[ids[-1]], "points": points, "stretch": bool(stretch)}
        try:
            BC.checked(have)
        except ValueError as e:
            raise _err(str(e)) from None
        channels = {p: ch for p, ch in c.channels.items() if not (p.startswith(f"{BC.CHANNEL}{id}.") and int(p.split(".")[-2]) > points)}
        self._tools_write(f"bend {name} by points", c, rig={**c.rig, BC.KEY: have}, channels=channels)
        return next(x for x in self.list_bone_curves(name)["curves"] if x["id"] == id)

    def pull_bone_curve(self, name: str, curve: str, point: int, to: list | None = None, by: list | None = None, frame: float = 0.0) -> dict[str, Any]:
        """Key where a point of a curve of character ``name`` is at ``frame``: ``to`` [x, y, z] metres in the scene, or ``by`` that much from
        where it is. ``point`` counts from 1, the last at the chain's end; ``by`` null and ``to`` null put it back on the pose. One undo step."""
        c, lim, s = self._tools_on(name)
        f = float(frame) * s
        got = next(((ln, M) for id, ln, M in self._bone_lines(c, lim, f) if id == curve), None)
        if got is None:
            raise _err(f"{name} has no curve {curve!r}; it has {', '.join(c.rig.get(BC.KEY, {})) or 'none'} (add_bone_curve)")
        ln, M = got
        if isinstance(point, bool) or not isinstance(point, int) or not 1 <= point <= ln.points:
            raise _err(f"point: 1 to {ln.points}")
        pull = BC.pulls(c, curve, f)
        want = np.zeros(3)
        if to is not None or by is not None:
            try:
                v = np.asarray(to if to is not None else by, float).reshape(3)
            except (TypeError, ValueError):
                v = np.full(3, np.nan)
            if not np.isfinite(v).all() or np.abs(v).max() > 1e5:
                raise _err("to and by are three numbers, in meters")
            if to is not None:
                v = v - M[:3, 3] - M[:3, :3] @ ln.handles(pull)[point - 1]
            want = pull[point - 1] + ln.turn.T @ M[:3, :3].T @ v
        channels = dict(c.channels)
        for a in range(3):
            p = BC.channel(curve, point, "xyz"[a])
            channels[p] = _keyed(channels, p, f, round(float(want[a]), 6))
        self._tools_write(f"bend {name} by points", c, channels=channels)
        return next(x for x in self.list_bone_curves(name, frame)["curves"] if x["id"] == curve)

    def remove_bone_curve(self, name: str, curve: str) -> dict[str, Any]:
        """Take a curve and its keys off character ``name``; the bones go back to their pose. One undo step."""
        c, _lim, _s = self._tools_on(name)
        have = dict(c.rig.get(BC.KEY, {}))
        if have.pop(curve, None) is None:
            raise _err(f"{name} has no curve {curve!r}; it has {', '.join(have) or 'none'}")
        channels = {p: ch for p, ch in c.channels.items() if not p.startswith(f"{BC.CHANNEL}{curve}.")}
        self._tools_write(f"remove a curve from {name}", c, rig={**c.rig, BC.KEY: have}, channels=channels)
        return {"name": name, "removed": curve}

    def _bone_lines(self, c, lim, f: float) -> list:
        """[(id, its line on the pose of character frame ``f``, the body's place in the scene)]."""
        from ..solvers.character import root_at, root_matrix

        t = f / float(c.fps)
        M = root_matrix(root_at(c, t))
        M[:3, 3] += np.asarray(c.position, float)
        q, _root = self._tools_state(c, lim, f)
        R, at = lim.world(np.asarray(q, float).reshape(1, -1))
        world = np.tile(np.eye(4), (R.shape[1], 1, 1))
        world[:, :3, :3], world[:, :3, 3] = R[0], at[0]
        world = CO.stretched(c, lim, world, f, M)
        lines: dict = {}
        BC.bent(c, lim, world, f, CO.bones_of(lim, c.rig), lines)
        return [(id, ln, M) for id, ln in lines.items()]
