# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for the posing controls (docs/RIG_MODE.md): turn one joint, shape a hand, roll a foot, say how a limb travels between
keys, and lock, group, hide and dress the controls. The Pose page and the turn rings in the view send these."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from . import controls as CT
from . import rig_settings as RS

CONTROL_COMMANDS = ("list_controls", "pose_joint", "pose_hand", "pose_foot", "limb_travel", "rig_setup")
CONTROL_READS = ("list_controls",)


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def _number(what: str, v, lo: float, hi: float) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        x = float("nan")
    if not lo <= x <= hi:
        raise _err(f"{what}: {lo:g} to {hi:g}, got {v!r}")
    return x


class ControlCommands:
    """Mixed into Engine beside AnimTools."""

    if TYPE_CHECKING:

        def _tools_on(self, name: str) -> Any: ...
        def _tools_state(self, c, lim, f: float) -> Any: ...
        def _tools_key(
            self, label: str, c, lim, frame: float, q, root, breakdown: bool = False, live: bool = False, **fields
        ) -> int: ...
        def _tools_write(self, label: str, c, **fields) -> None: ...

    # -- reads ----------------------------------------------------------------------------------------------------
    def list_controls(self, name: str, frame: float = 0.0) -> dict[str, Any]:
        """The posing controls of character ``name`` in plain words, by ``group`` (Body, Head, Left arm, Left hand...): each
        control's ``joint``, ``label``, and per degree of freedom its ``label``, what its low and high ends mean, its ``angle`` at
        ``frame``, the ``range`` a body like this has and whether it is ``locked``. Also the ``hands`` as they are (curl of each
        finger and spread, 0 to 1), the ``feet`` (degrees rolled from heel to toe), the ready ``hand_shapes``, how each limb
        ``travels``, and the rig's own setup."""
        c, lim, s = self._tools_on(name)
        f = _number("frame", frame, 0.0, 1e6) * s
        q, _root = self._tools_state(c, lim, f)
        locks, groups = c.rig.get("locks", {}), {}
        for ct in CT.controls(lim):
            row = {"joint": ct.joint, "label": ct.label, "turns": []}
            for k, j, d in CT.on_card(lim, ct.turns) if ct.turns == ct.joint else []:
                what, low, high = CT.turn_words(j, d)
                row["turns"].append({"joint": j, "dof": d, "label": what, "low": low, "high": high, "angle": round(float(q[k]), 4),
                                     "range": [round(float(lim.box_lo[k]), 2), round(float(lim.box_hi[k]), 2)], "locked": d in locks.get(j, ())})  # fmt: skip
            groups.setdefault(ct.group, []).append(row)
        for g, js in c.rig.get("groups", {}).items():
            groups[g] = [{"joint": j, "label": CT.label(j)} for j in js]
        return {"name": name, "frame": float(frame), "groups": groups, "hidden": c.rig.get("hidden", []),
                "hands": {s: CT.read_hand(lim, q, s) for s in "lr" if CT.has_hand(lim, s)},
                "feet": {s: round(CT.read_roll(lim, q, s), 2) for s in "lr" if CT.has_foot(lim, s)},
                "hand_shapes": list(CT.SHAPES), "travels": {k: RS.way_at(c.rig, k, f) for k in RS.limbs(lim)}, "limits": c.limits, "rig": c.rig}  # fmt: skip

    # -- posing ---------------------------------------------------------------------------------------------------
    def pose_joint(
        self, name: str, joint: str, angles: dict, frame: float = 0.0, order: str = "", live: bool = False
    ) -> dict[str, Any]:
        """Turn one ``joint`` of character ``name`` at ``frame`` and key the pose. ``angles`` are {degree of freedom: degrees}, as
        list_controls names them; what is left out stays. Or {"X", "Y", "Z": degrees} for a joint that turns every way (hips, back,
        neck, head, shoulders, hips' joints), applied in ``order`` (default the rig's own, else "XYZ") about its parent's axes at
        rest. Typed angles are kept as typed, unless the character's limits are set to stop poses. One undo step."""
        c, lim, s = self._tools_on(name)
        f = _number("frame", frame, 0.0, 1e6) * s
        if not isinstance(angles, dict) or not angles:
            raise _err("angles: {degree of freedom: degrees}")
        have = {d: k for k, d in CT.dofs_at(lim, joint)}
        if not have:
            raise _err(f"no joint {joint!r} that turns; there is {', '.join(dict.fromkeys(j for j, _d in lim.dofs))}")
        q, root = self._tools_state(c, lim, f)
        if set(angles) <= {"X", "Y", "Z"}:
            if len(have) != 3:
                raise _err(f"{CT.label(joint)} turns only by {', '.join(have)}")
            o = order or c.rig.get("order", {}).get(joint, "XYZ")
            if o not in CT.ORDERS:
                raise _err(f"order: one of {', '.join(CT.ORDERS)}, got {o!r}")
            now = CT.read_xyz(lim, q, joint, o)
            q = CT.set_xyz(
                lim, q, joint, [_number(a, angles.get(a, now[i]), -1e5, 1e5) for i, a in enumerate("XYZ")], o
            )
        else:
            for d, x in angles.items():
                if d not in have:
                    raise _err(f"{CT.label(joint)} has no {d!r}; it has {', '.join(have)}")
                q[have[d]] = _number(d, x, -720.0, 720.0)
        return self._control_key(f"turn {CT.label(joint).lower()} of {name}", c, lim, f, q, root, live, frame)

    def pose_hand(self, name: str, side: str, shape: str = "", curl: Any = None, spread: float | None = None, frame: float = 0.0,
                  live: bool = False) -> dict[str, Any]:  # fmt: skip
        """Shape a whole hand of character ``name`` (``side`` "l" or "r") at ``frame`` and key the pose: a ready ``shape``
        (list_controls' hand_shapes: Relaxed, Flat, Fist, Point, Grip...), then ``curl`` 0 (flat) to 1 (a closed fist), one number
        or {"thumb", "index", "middle", "ring", "pinky": number}, and ``spread`` 0 (together) to 1. One undo step."""
        c, lim, s = self._tools_on(name)
        f = _number("frame", frame, 0.0, 1e6) * s
        if side not in ("l", "r") or not CT.has_hand(lim, side):
            raise _err(f"side: 'l' or 'r', of a body with fingers; got {side!r}")
        if shape and shape not in CT.SHAPES:
            raise _err(f"shape: one of {', '.join(CT.SHAPES)}, got {shape!r}")
        if isinstance(curl, dict):
            if set(curl) - set(CT.HAND):
                raise _err(f"curl: {', '.join(CT.HAND)}, got {', '.join(map(str, curl))}")
            curl = {k: _number(f"curl {k}", v, -0.5, 1.3) for k, v in curl.items()}
        elif curl is not None:
            curl = _number("curl", curl, -0.5, 1.3)
        q, root = self._tools_state(c, lim, f)
        if shape:
            q = CT.hand_shape(lim, q, side, shape)
        q = CT.set_hand(lim, q, side, curl, None if spread is None else _number("spread", spread, -0.5, 1.5))
        out = self._control_key(f"shape {CT.SIDES[side].lower()} hand of {name}", c, lim, f, q, root, live, frame)
        return {**out, "hand": CT.read_hand(lim, q, side)}

    def pose_foot(self, name: str, side: str, roll: float, frame: float = 0.0, live: bool = False) -> dict[str, Any]:
        """Roll a foot of character ``name`` (``side`` "l" or "r") from heel to toe at ``frame`` and key the pose: ``roll`` degrees,
        below 0 the toes come up round the heel, above 0 the heel comes up while the ball of the foot and the toes stay where they
        stand. Knee and hip give way; answers how far the foot got. One undo step."""
        c, lim, s = self._tools_on(name)
        f = _number("frame", frame, 0.0, 1e6) * s
        if side not in ("l", "r") or not CT.has_foot(lim, side):
            raise _err(f"side: 'l' or 'r', of a body with feet; got {side!r}")
        q, root = self._tools_state(c, lim, f)
        q = CT.set_roll(lim, q, side, _number("roll", roll, *CT.ROLL))
        out = self._control_key(f"roll {CT.SIDES[side].lower()} foot of {name}", c, lim, f, q, root, live, frame)
        return {**out, "roll": round(CT.read_roll(lim, q, side), 2)}

    def _control_key(self, label: str, c, lim, f: float, q, root, live: bool, frame: float) -> dict[str, Any]:
        if not lim.allowed(q):
            q = np.asarray(lim.project(q), float).reshape(-1)
        n = self._tools_key(label, c, lim, f, q, root, live=bool(live))
        return {"name": c.name, "frame": float(frame), "keys": n, "pose": lim.as_pose(q)}

    # -- setting the rig up ---------------------------------------------------------------------------------------
    def limb_travel(self, name: str, limb: str, way: str, frame: float = 0.0) -> dict[str, Any]:
        """How an arm or leg of character ``name`` ("l_arm", "r_arm", "l_leg", "r_leg") goes from key to key, from ``frame`` on:
        "turn" (every joint turns, the hand swings in an arc with the body) or "drag" (the hand or foot goes straight there and
        does not move with the body: a hand on a table, a foot on a pedal; Blender's IK). The pose at ``frame`` is keyed as it
        is, so nothing moves there. One undo step."""
        c, lim, s = self._tools_on(name)
        f = _number("frame", frame, 0.0, 1e6) * s
        have = RS.limbs(lim)
        if limb not in have:
            raise _err(f"limb: one of {', '.join(have) or 'none on this body'}, got {limb!r}")
        if way not in RS.WAYS:
            raise _err(f"way: 'turn' or 'drag', got {way!r}")
        rows = [r for r in c.rig.get("limbs", {}).get(limb, []) if r[0] < f - 1e-3]
        rig = {**c.rig, "limbs": {**c.rig.get("limbs", {}), limb: [*rows, [f, way]]}}
        if c.keys:
            q, root = self._tools_state(c, lim, f)
            self._tools_key(f"{way} {limb} of {name}", c, lim, f, q, root, rig=rig)
        else:
            self._tools_write(f"{way} {limb} of {name}", c, rig=rig)
        return {"name": name, "limb": limb, "way": way, "frame": float(frame)}

    def rig_setup(self, name: str, locks: dict | None = None, order: dict | None = None, groups: dict | None = None,
                  hidden: list | None = None, look: dict | None = None, limits: str = "") -> dict[str, Any]:  # fmt: skip
        """Set the controls of character ``name`` up; what is left out stays. ``locks`` {joint: [degree of freedom, ...]} that no
        drag turns ([] unlocks), ``order`` {joint: "XYZ"...} for typed X, Y, Z angles, ``groups`` {name: [joint, ...]} of your own
        ([] removes one), ``hidden`` [group, ...] not shown, ``look`` {joint: {"shape", "size", "colour"}} of a control ({}: as
        usual), ``limits`` "warn" (past what a body can do is shown in red, nothing is changed), "stop" (poses are kept inside) or
        "off". One undo step."""
        c, lim, _s = self._tools_on(name)
        turns = {j: {d for k, d in CT.dofs_at(lim, j)} for j in dict.fromkeys(j for j, _d in lim.dofs)}
        for what, given in (("locks", locks), ("order", order), ("look", look)):
            for j in given or {}:
                if j not in (turns if what != "look" else lim.sk.joints):
                    raise _err(f"{what}: no joint {j!r}" + (" that turns" if what != "look" else ""))
        for j, ds in (locks or {}).items():
            if set(ds) - turns[j]:
                raise _err(f"locks: {CT.label(j)} has {', '.join(sorted(turns[j]))}")
        for g, js in (groups or {}).items():
            if g in CT.GROUPS:
                raise _err(f"groups: {g!r} is one of the body's own groups")
            if bad := [j for j in js if j not in lim.sk.joints]:
                raise _err(f"groups: no joint {bad[0]!r}")
        rig = dict(c.rig)
        for k, given in (("locks", locks), ("order", order), ("groups", groups), ("look", look)):
            if given is not None:
                rig[k] = {j: v for j, v in {**rig.get(k, {}), **given}.items() if v}
        if hidden is not None:
            rig["hidden"] = list(hidden)
        fields: dict[str, Any] = {"rig": rig}
        if limits:
            fields["limits"] = limits
        self._tools_write(f"set up the rig of {name}", c, **fields)
        return {"name": name, "rig": c.rig, "limits": c.limits}
