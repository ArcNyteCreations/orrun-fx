# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for the posing controls (docs/POSING.md): turn one joint, shape a hand, roll a foot, say what leads a limb
(its hand or its joints), and lock, group, hide and dress the controls. The Pose page and the turn rings in the view send these."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from . import constraints as CO
from . import controls as CT
from . import rig_settings as RS
from .bone_commands import BONE_COMMANDS, BONE_READS, BoneCommands
from .creature_commands import CREATURE_COMMANDS, CREATURE_READS, CreatureCommands
from .chain_commands import CHAIN_COMMANDS, CHAIN_READS, ChainCommands
from .driver_commands import DRIVER_COMMANDS, DRIVER_READS, DriverCommands
from .weight_commands import WEIGHT_COMMANDS, WEIGHT_READS, WeightCommands

CONTROL_COMMANDS = ("list_controls", "pose_joint", "pose_hand", "pose_foot", "limb_ik", "limb_aim", "rig_setup", "character_breathing", "breathing_at",
                    *BONE_COMMANDS, *WEIGHT_COMMANDS, *DRIVER_COMMANDS, *CREATURE_COMMANDS, *CHAIN_COMMANDS)  # fmt: skip
SNAP = 1e-3  # frames
CONTROL_READS = ("list_controls", "breathing_at", *BONE_READS, *WEIGHT_READS, *DRIVER_READS, *CHAIN_READS, *CREATURE_READS)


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


class ControlCommands(BoneCommands, WeightCommands, DriverCommands, CreatureCommands, ChainCommands):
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
        finger and spread, 0 to 1), the ``feet`` (degrees rolled from heel to toe), the ready ``hand_shapes``, per arm and leg how much its hand or
        foot leads it (``led``: 0 by its joints, FK; 1 by its hand, IK), what that ``follows`` and where the ``aim`` of its elbow or
        knee is, and the rig's own setup."""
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
                "hand_shapes": list(CT.SHAPES), "limbs": self._limbs(c, lim, f, q, _root), "limits": c.limits,
                "rig": {k: v for k, v in c.rig.items() if k not in ("tracks", "shapes", "weights", "skin_shapes")}}  # fmt: skip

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
        q0 = q.copy()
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
        from .travel import kept

        q = kept(c, lim, f, q0, q, root, joint=joint)  # hands and feet that lead their limb stay while the body turns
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
    def _limbs(self, c, lim, f: float, q, root) -> dict[str, dict]:
        from ..solvers.character import root_matrix
        from . import travel as T

        out = {}
        M = root_matrix(root)
        for limb, js in RS.limbs(lim).items():
            aim = M[:3, :3] @ T.aim_point(lim, q, js, RS.aim_of(c.rig, limb)) + M[:3, 3] + np.asarray(c.position, float)
            out[limb] = {"led": round(T.led_at(c, limb, f), 4), "follows": RS.follow_at(c.rig, limb, f), "aim": [round(float(x), 5) for x in aim],
                         "stretch": float(c.rig.get("limbs", {}).get(limb, {}).get("stretch", 1.0)), "length": round(CO.stretch_at(c, limb, f), 4)}  # fmt: skip
        return out

    def _limb(self, lim, limb: str) -> tuple[str, str, str]:
        have = RS.limbs(lim)
        if limb not in have:
            raise _err(f"limb: one of {', '.join(have) or 'none on this body'}, got {limb!r}")
        return have[limb]

    def limb_ik(self, name: str, limb: str, led: float | None = None, follows: str | None = None, frame: float = 0.0,
                ease: bool = False, stretch: float | None = None, length: float | None = None) -> dict[str, Any]:  # fmt: skip
        """What leads an arm or leg of character ``name`` ("l_arm", "r_arm", "l_leg", "r_leg"; an animal's front
        legs "l_foreleg", "r_foreleg") from ``frame`` on. ``led`` 0: its joints
        (FK; from key to key every joint turns, the hand swings in an arc and moves with the body). 1: its hand or foot (IK; it goes
        straight from key to key and stays where it is while the body moves, a hand on a table, a foot on a pedal). In between: that
        much of each; ``ease`` goes there gradually from the key before instead of at ``frame``. ``follows``: what a leading hand goes
        along with: "world", a joint ("root", "c_spine3", "c_head", "r_wrist"...) or "object:<name>" of the scene. ``stretch`` (1 to 10):
        how many times its length the limb may become when its hand is led out of reach; 1, a real arm, is the usual. ``length`` keys how many
        times its length it is at ``frame`` (needs ``stretch``). The pose at ``frame`` is keyed as it is, so nothing moves there. One undo step."""
        from ..anim import keys as K
        from ..anim.curve import channel_parts
        from . import follow as FO
        from . import travel as T

        c, lim, s = self._tools_on(name)
        f = _number("frame", frame, 0.0, 1e6) * s
        self._limb(lim, limb)
        q, root = self._tools_state(c, lim, f)
        rig = dict(c.rig)
        fields: dict[str, Any] = {"rig": rig}
        if led is not None:
            v, p = _number("led", led, 0.0, 1.0), T.CHANNEL + limb
            old = c.channels.get(p)
            rows = [x for x in (channel_parts(old)[0] if old else ()) if abs(K.frame(x) - f) > SNAP]
            if not any(K.frame(x) < f for x in rows) and f > SNAP:
                rows.append(K.make(0.0, T.led_at(c, limb, 0.0), "constant"))
            if ease:  # the key before lets go gradually
                last = max((x for x in rows if K.frame(x) < f), key=K.frame, default=None)
                rows = [K.make(K.frame(x), K.value(x), "ease") if x is last else x for x in rows]
            fields["channels"] = {**c.channels, p: K.check(sorted([*rows, K.make(f, v, "constant")], key=K.frame))}
        if stretch is not None:
            rig["limbs"] = {**rig.get("limbs", {}), limb: {**rig.get("limbs", {}).get(limb, {}), "stretch": _number("stretch", stretch, 1.0, 10.0)}}
        if length is not None:
            most, p = rig.get("limbs", {}).get(limb, {}).get("stretch", 1.0), CO.STRETCH + limb
            v = _number("length", length, 0.1, 10.0)
            if v > most:
                raise _err(f"length: this limb stretches to {most:g} times its length; set stretch first")
            old = [x for x in (channel_parts(c.channels[p])[0] if p in c.channels else ()) if abs(K.frame(x) - f) > SNAP]
            channels = fields.get("channels", c.channels)
            fields["channels"] = {**channels, p: K.check(sorted([*old, K.make(f, v, "ease")], key=K.frame))}
        if follows is not None:
            try:
                FO.check(self.scene, c, lim, limb, str(follows))
            except ValueError as e:
                raise _err(f"follows: {e}") from None
            one = dict(rig.get("limbs", {}).get(limb, {}))
            one["follow"] = [*(r for r in one.get("follow", ()) if r[0] < f - SNAP), [f, str(follows)]]
            rig["limbs"] = {**rig.get("limbs", {}), limb: one}
        what = f"{limb} of {name} " + ("led by its hand" if (T.led_at(c, limb, f) if led is None else led) >= 0.5 else "led by its joints")
        if c.keys:
            self._tools_key(what, c, lim, f, q, root, **fields)
        else:
            self._tools_write(what, c, **fields)
        return {"name": name, "frame": float(frame), "limb": limb, **self._limbs(c, lim, f, q, root)[limb]}

    def limb_aim(self, name: str, limb: str, to: list | None = None, turn: float | None = None, frame: float = 0.0,
                 live: bool = False) -> dict[str, Any]:  # fmt: skip
        """Point the elbow or knee of a limb of character ``name`` at ``frame`` and key the pose: the hand or foot stays where it is and
        as it faces. ``to`` [x, y, z] metres in the scene (the aim control then sits that far out), or ``turn`` degrees round the line
        from shoulder to hand. One undo step."""
        from ..solvers.character import root_matrix
        from . import travel as T

        c, lim, s = self._tools_on(name)
        f = _number("frame", frame, 0.0, 1e6) * s
        js = self._limb(lim, limb)
        if (to is None) == (turn is None):
            raise _err("give to or turn")
        q, root = self._tools_state(c, lim, f)
        rig, far = dict(c.rig), RS.aim_of(c.rig, limb)
        if to is not None:
            if len(to) != 3:
                raise _err("to: [x, y, z]")
            M = root_matrix(root)
            p = M[:3, :3].T @ (np.array([_number("to", x, -1e5, 1e5) for x in to]) - np.asarray(c.position, float) - M[:3, 3])
        else:
            d, way = T.bend(lim, q, js)
            p = lim.world(q[None])[1][0, lim.sk.index(js[0])] + CT.about(way, _number("turn", turn, -360.0, 360.0)) @ d
        q, far1 = T.aimed(lim, q, js, p)
        if to is not None and abs(far1 - far) > 1e-3:
            rig["limbs"] = {**rig.get("limbs", {}), limb: {**rig.get("limbs", {}).get(limb, {}), "aim": round(far1, 4)}}
        if not lim.allowed(q):
            q = np.asarray(lim.project(q), float).reshape(-1)
        part = "elbow" if limb.endswith("arm") else "knee"
        n = self._tools_key(f"aim the {part} of the {RS.limb_word(limb, RS.limbs(lim))} of {name}", c, lim, f, q, root, live=bool(live), rig=rig)
        return {"name": name, "frame": float(frame), "keys": n, "limb": limb, **self._limbs(c, lim, f, q, root)[limb]}

    def rig_setup(self, name: str, locks: dict | None = None, order: dict | None = None, groups: dict | None = None,
                  hidden: list | None = None, look: dict | None = None, limits: str = "",
                  weight_locks: list | None = None, ik: dict | None = None, solo: str | None = None) -> dict[str, Any]:  # fmt: skip
        """Set the controls of character ``name`` up; what is left out stays. ``locks`` {joint: [degree of freedom, ...]} that no
        drag turns ([] unlocks), ``order`` {joint: "XYZ"...} for typed X, Y, Z angles, ``groups`` {name: [joint, ...]} of your own
        ([] removes one), ``hidden`` [group, ...] not shown, ``solo`` one of your groups whose controls alone are shown ("" ends it), ``look`` {joint: {"shape", "size", "colour"}} of a control ({}: as
        usual), ``limits`` "warn" (past what a body can do is shown in red, nothing is changed), "stop" (poses are kept inside) or
        "off", ``weight_locks`` [joint, ...] whose skin weights no painting changes, ``ik`` {joint: {"stiffness" 0 to 0.99, "stretch" 0 to 1,
        "limits" false to bend past its range}}: how a bone gives way in the chain of an Inverse Kinematics constraint. One undo step."""
        c, lim, _s = self._tools_on(name)
        turns = {j: {d for k, d in CT.dofs_at(lim, j)} for j in dict.fromkeys(j for j, _d in lim.dofs)}
        for what, given in (("locks", locks), ("order", order), ("look", look), ("ik", ik)):
            for j in given or {}:
                if j not in (turns if what not in ("look", "ik") else lim.sk.joints):
                    raise _err(f"{what}: no joint {j!r}" + (" that turns" if what not in ("look", "ik") else ""))
        for j, ds in (locks or {}).items():
            if set(ds) - turns[j]:
                raise _err(f"locks: {CT.label(j)} has {', '.join(sorted(turns[j]))}")
        for g, js in (groups or {}).items():
            if g in CT.GROUPS:
                raise _err(f"groups: {g!r} is one of the body's own groups")
            if bad := [j for j in js if j not in lim.sk.joints]:
                raise _err(f"groups: no joint {bad[0]!r}")
        rig = dict(c.rig)
        for k, given in (("locks", locks), ("order", order), ("groups", groups), ("look", look), ("ik", ik)):
            if given is not None:
                rig[k] = {j: v for j, v in {**rig.get(k, {}), **given}.items() if v}
        if hidden is not None:
            rig["hidden"] = list(hidden)
        if solo is not None:
            if solo and solo not in rig.get("groups", {}):
                raise _err(f"solo: no group {solo!r} of your own; there is {', '.join(rig.get('groups', {})) or 'none'}")
            rig["solo"] = solo
        if weight_locks is not None:
            if bad := [j for j in weight_locks if j not in lim.sk.joints]:
                raise _err(f"weight_locks: no joint {bad[0]!r}")
            rig["weight_locks"] = list(weight_locks)
        fields: dict[str, Any] = {"rig": rig}
        if limits:
            fields["limits"] = limits
        self._tools_write(f"set up the rig of {name}", c, **fields)
        return {"name": name, "rig": {k: v for k, v in c.rig.items() if k not in ("tracks", "shapes", "weights", "skin_shapes")}, "limits": c.limits}

    # -- breathing (character/breath.py) ----------------------------------------------------------------------------
    def breathing_at(self, name: str, frame: float = 0.0) -> dict[str, Any]:
        """How character ``name`` breathes at ``frame``: whether it is ``on``, the ``effort`` that shows then (0 asleep, 0.25 calm, 0.5
        working, 0.75 winded, 1 gasping) and its ``word``, ``breaths`` a minute, ``litres`` in the lungs over the usual rest, whether
        they are ``speaking``; its settings, with each of effort, speed, depth and chest as set at that frame, and the frames each is
        ``keyed`` at."""
        from ..anim.curve import channel_parts
        from ..anim.keys import frame as key_frame
        from . import breath as B

        c, lim, s = self._tools_on(name)
        t = _number("frame", frame, 0.0, 1e6) * s / float(c.fps)
        now = {k: usual for k, (usual, _lo, _hi) in B.PLAIN.items()} | dict.fromkeys(B.SWITCHES, False) | c.rig.get("breath", {})
        now |= {k: round(B.dial(c, k, t), 4) for k in B.DIALS}
        now["holds"] = [[a / s, b / s, k] for a, b, k in now.get("holds", ())]
        now["sighs"] = [x / s for x in now.get("sighs", ())]
        keyed = {k: [key_frame(x) / s for x in channel_parts(c.channels[B.CHANNEL + k])[0]] for k in B.DIALS if B.CHANNEL + k in c.channels}
        out = {"name": name, "frame": float(frame), "on": now.pop("on"), "settings": now, "keyed": keyed}
        tr = B.track(c, B.height(lim.ch))
        if tr is not None:
            litres, _e = tr.litres(t)
            e = tr.effort(t)
            out |= {"effort": round(e, 3), "word": B.word(e), "breaths": round(B.rate(e) * B.dial(c, "speed", t), 1),
                    "litres": round(litres, 3), "speaking": tr.speaking(t) > 0.5}  # fmt: skip
        return out

    def character_breathing(self, name: str, on: bool | None = None, effort: float | None = None, speed: float | None = None,
                            depth: float | None = None, chest: float | None = None, frame: float = 0.0, key: bool = False,
                            unkey: list | None = None, uneven: float | None = None, body: float | None = None,
                            face: float | None = None, running: bool | None = None, tiring: float | None = None,
                            hands: bool | None = None, holds: list | None = None, sighs: list | None = None) -> dict[str, Any]:  # fmt: skip
        """Make character ``name`` breathe on top of any pose or motion: ribs, belly, collarbones, back, muscles, fat and clothes move,
        and hard breathing opens the mouth and the nostrils. What is left out stays; changing anything switches it ``on`` unless you say
        false. ``effort``: 0 asleep, 0.25 calm, 0.5 working, 0.75 winded, 1 gasping. ``speed`` (0.25 to 4 times), ``depth`` (0 to 3 times),
        ``chest`` (-1 all belly, 0 as people do, 1 all chest). ``key`` keys these four at ``frame`` instead of setting them for the whole
        shot; one that has keys always gets a key; ``unkey`` ["effort", ...] takes its keys off. ``uneven`` 0 to 1: how much one breath
        differs from the next. ``body``, ``face`` (0 to 3 times): how much shows there. ``running``: how hard they have been running
        raises the effort, and rest lowers it again; ``tiring`` makes that quicker (1 as in life: about a minute). ``hands``: the hands
        rest on something and stay there. ``holds`` [[start frame, end frame, "full" or "empty"], ...] where the breath is held, ``sighs``
        [frame, ...]. Breathing gives way to speech: in before a line, out while it is said. One undo step."""
        from ..anim import keys as K
        from ..anim.curve import channel_parts
        from . import breath as B

        c, _lim, s = self._tools_on(name)
        f = _number("frame", frame, 0.0, 1e6) * s
        b, channels = dict(c.rig.get("breath", {})), dict(c.channels)
        for k in unkey or ():
            if k not in B.DIALS:
                raise _err(f"unkey: one of {', '.join(B.DIALS)}, got {k!r}")
            if B.CHANNEL + k in channels:
                b[k] = B.dial(c, k, f / float(c.fps))
                del channels[B.CHANNEL + k]
        for k, v in (("effort", effort), ("speed", speed), ("depth", depth), ("chest", chest)):
            if v is None:
                continue
            _usual, lo, hi = B.DIALS[k]
            v, p = _number(k, v, lo, hi), B.CHANNEL + k
            if key or p in channels:
                old = channels.get(p)
                keep = [x for x in (channel_parts(old)[0] if old else ()) if abs(K.frame(x) - f) > 1e-6]
                new = K.check(sorted([*keep, K.make(f, v, "ease")], key=K.frame))
                channels[p] = dict(old, keys=new) if isinstance(old, dict) else new
            else:
                b[k] = v
        for k, v in (("uneven", uneven), ("body", body), ("face", face), ("tiring", tiring), ("running", running), ("hands", hands), ("sighs", None if sighs is None else [_number("sighs", x, 0, 1e6) * s for x in sighs])):  # fmt: skip
            if v is not None:
                b[k] = v
        if holds is not None:
            if not all(isinstance(h, list | tuple) and len(h) == 3 for h in holds):
                raise _err("holds: [[start frame, end frame, 'full' or 'empty'], ...]")
            b["holds"] = [[_number("holds", h[0], 0, 1e6) * s, _number("holds", h[1], 0, 1e6) * s, h[2]] for h in holds]
        b["on"] = True if on is None else bool(on)
        self._tools_write(f"{'breathing' if b['on'] else 'no breathing'}: {name}", c, rig={**c.rig, "breath": b}, channels=channels)
        return self.breathing_at(name, frame)
