# SPDX-License-Identifier: GPL-3.0-or-later
"""``pose_*``, ``physics_*`` and the character part of ``anim_*``: the animator's tools as commands
(docs/plans/animation-tools.md). Mixed into the Engine (core/commands.py); the app's Pose tool calls the same ones.

Frames are the scene's everywhere (sub-frames allowed); positions are world metres, as the view shows them. Every edit
is one undo step, and inside ``run_script`` the whole script is.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any

import numpy as np

TOOL_COMMANDS = ("pose_drag", "pose_key", "pose_pin", "anim_tween", "anim_inbetween", "anim_bake", "anim_layer",
                 "anim_edit_keys", "physics_ghost", "physics_accept", "anim_contacts", "anim_score")  # fmt: skip
TOOL_READS = ("physics_ghost", "anim_contacts", "anim_score")
TWEEN_MODES = ("tween", "blend_previous", "blend_next", "push_pull", "ease")
SNAP = 1e-3  # frames: a key this close is the same key


def _three(v) -> tuple[float, float, float]:
    return float(v[0]), float(v[1]), float(v[2])


def _four(v) -> tuple[float, float, float, float] | None:
    return None if v is None else (float(v[0]), float(v[1]), float(v[2]), float(v[3]))


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


def held_joints(c, lim, f: float, q, root) -> list[str]:
    """What a drag at character frame ``f`` holds unless told otherwise: the feet that stand (none in mid-jump), and what
    pose_pin says."""
    from .core.rig import fullbody as FB

    from .motion import feet_down

    down = feet_down(c, lim, q, root)
    names = dict.fromkeys(j for j in FB.planted(lim, q) if j in down)
    for x in c.contacts:
        if x["joint"] in lim.sk.joints and x["start"] - SNAP <= f <= x["end"] + SNAP:
            if x["state"] == "hold":
                names.setdefault(x["joint"], None)
            else:
                names.pop(x["joint"], None)
    return list(names)


def tween_pose(c, lim, f: float, amount: float, mode: str = "tween", joints: list[str] | None = None):
    """(q, root) of character ``c`` at its frame ``f`` between the keys on either side, as anim_tween keys it and the Pose
    tool's slider shows it. ValueError when there is no key on one side."""
    from ..solvers.character import pose_at, pose_dofs, root_at

    def state(g):
        return pose_dofs(lim, pose_at(c, g / c.fps, lim)), np.array(root_at(c, g / c.fps) or (0.0,) * 4, float)

    frames = [k.time * c.fps for k in c.keys]
    before, after = [x for x in frames if x < f - SNAP], [x for x in frames if x > f + SNAP]
    if not before or not after:
        raise ValueError("needs a key before it and one after it")
    a, b, w = max(before), min(after), amount
    (q, r), (qa, ra), (qb, rb) = state(f), state(a), state(b)
    x = (f - a) / (b - a)
    if mode in ("tween", "ease"):
        u = w * w * (3.0 - 2.0 * w) if mode == "ease" and 0.0 <= w <= 1.0 else w
        q1, r1 = qa + u * (qb - qa), ra + u * (rb - ra)
    elif mode == "push_pull":
        qm, rm = qa + x * (qb - qa), ra + x * (rb - ra)
        q1, r1 = qm + (1.0 + w) * (q - qm), rm + (1.0 + w) * (r - rm)
    else:
        qt, rt = (qa, ra) if mode == "blend_previous" else (qb, rb)
        q1, r1 = q + w * (qt - q), r + w * (rt - r)
    if joints is not None:
        keep = ~np.isin(lim._dof_joint, [lim.sk.index(j) for j in joints])
        q1[keep], r1 = q[keep], r
    if not lim.allowed(q1):
        q1 = np.asarray(lim.project(q1), float).reshape(-1)
    if joints is None:  # bending joints part of the way sinks or lifts feet that stand at both keys
        from .motion import plant

        q1, r1 = plant(c, lim, f, (a, qa, ra), (b, qb, rb), q1, r1)
    return q1, r1


def _finite(name: str, v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise _err(f"{name}: a finite number, got {v!r}")
    return float(v)


def _marked(ch, frame: float, kind: str | None):
    """A channel with its key at ``frame`` marked (anim.keys.mark)."""
    from ..anim import keys as K

    ks = [K.mark(k, kind) if abs(K.frame(k) - frame) < SNAP else k for k in (ch["keys"] if isinstance(ch, dict) else ch)]
    return dict(ch, keys=ks) if isinstance(ch, dict) else ks


REST = "pose"  # the channel that stands for a character's rest-pose keys, which hold no joint and so no channel


def _pose_sets(chans: dict, rest: list[float]) -> dict[float, frozenset]:
    """{frame: what is keyed there (joints, "root")} of a character's channels, muscles left out."""
    from ..anim import keys as K

    out: dict[float, set] = {round(f, 3): set() for f in rest}
    for t, ch in chans.items():
        head = t.rpartition(".")[0]
        if t.startswith("muscle:") or not head:
            continue
        for k in ch["keys"] if isinstance(ch, dict) else ch:
            out.setdefault(round(K.frame(k), 3), set()).add(t)
    return {f: frozenset(v) for f, v in out.items()}


def _one_kind(ks: list, given: list) -> list:
    """The keys ``ks`` of a channel, where those filled in for a pose at rest take the curve type all the ``given`` have."""
    from ..anim import keys as K

    kinds = {K.interp(k) for k in given}
    if len(kinds) != 1 or kinds == {"bezier"}:
        return ks
    kind, mine = kinds.pop(), {round(K.frame(k), 3) for k in given}
    return [k if round(K.frame(k), 3) in mine else K.make(K.frame(k), K.value(k), kind) for k in ks]


def _breaks_poses(chans: dict, rest: list[float], new: dict) -> bool:
    """Would the edit split a whole-pose key (some of its channels moved, others not)? Such keys only play per joint."""
    from ..anim import keys as K

    was = _pose_sets(chans, rest)
    then = _pose_sets({**chans, **{t: ks for t, ks in new.items() if t != REST}},
                      [K.frame(k) for k in new[REST]] if REST in new else rest)  # fmt: skip
    whole = set(was.values())
    if any(had - then[f] for f, had in was.items() if f in then):  # part of a pose went, the rest stayed
        return True
    return any(v not in whole for f, v in then.items() if was.get(f) != v)


def _merged(old, full, new: list) -> list:
    """The edit ``old`` -> ``new`` of a channel made on ``full``, the same channel with keys filled in."""
    from ..anim import keys as K

    def keys(ch):
        return [] if ch is None else (ch["keys"] if isinstance(ch, dict) else ch)

    had = [K.frame(k) for k in keys(old)]
    now = [K.frame(k) for k in new]
    stay = [k for k in keys(full) if all(abs(K.frame(k) - f) > SNAP for f in had) and all(abs(K.frame(k) - f) > SNAP for f in now)]
    return sorted([*stay, *new], key=K.frame)


def _point(name: str, v) -> np.ndarray:
    try:
        p = np.asarray(v, float).reshape(-1)
    except (TypeError, ValueError):
        p = np.zeros(0)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise _err(f"{name}: [x, y, z] in metres, got {v!r}")
    return p


class AnimTools:
    """Whole-body posing, in-betweens, layers, the physics ghost and motion scores."""

    if TYPE_CHECKING:
        scene: Any

        def _find(self, name: str) -> Any: ...
        def _checkpoint(self, label: str) -> None: ...
        def _invalidate(self) -> None: ...
        def _rig_character(self, name: str) -> Any: ...
        def _anim_owner(self, path: str) -> tuple[str, str, str, Any]: ...
        def _fps_scale(self, kind, obj) -> float: ...
        def _check_character_value(self, path: str, target: str, value: Any) -> None: ...
        def set_keyframes_many(self, edits: list) -> dict: ...
        def _channel_now(self, kind, target, obj, path) -> Any: ...
        def _write_channel(self, label: str, kind, owner, target, obj, path, ch) -> None: ...
        _undo: list

    # ------------------------------------------------------------------ helpers
    def _tools_on(self, name: str):
        """(character, limits, character frames per scene frame)."""
        from .commands import _rig_limits

        self._rig_character(name)
        c = self._find(name)
        lim = _rig_limits(c.package, c.limits)
        return c, lim, float(c.fps) / float(self.scene.settings.fps)

    def _tools_span(self, c, start, end, s: float) -> tuple[float | None, float | None]:
        a = None if start is None else _finite("start", start) * s
        b = None if end is None else _finite("end", end) * s
        ks = [k.time * c.fps for k in c.keys]
        lo, hi = (a if a is not None else min(ks, default=0.0)), (b if b is not None else max(ks, default=0.0))
        if hi - lo < 1.0:
            raise _err(f"{c.name}: needs two keys, or a start and a later end (got frames {lo / s:g} to {hi / s:g})")
        return a, b

    def _tools_write(self, label: str, c, **fields) -> None:
        """Set fields of a character as one undo step, checked first."""
        from ..scene.scene import character_from_dict

        try:
            fresh = character_from_dict({**{f.name: getattr(c, f.name) for f in dataclasses.fields(c)}, **fields})
        except (KeyError, TypeError, ValueError) as e:
            raise _err(f"{c.name}: {e}") from None
        self._checkpoint(label)
        for n in ("keys", "channels", "layers", "contacts", "live", "speech", "hairstyle", "outfit", "armor", "package", "tier", "flesh", "activation", "limits", "rig"):
            if n in fields:
                setattr(c, n, getattr(fresh, n))
        self._tools_done(c)

    def _tools_done(self, c) -> None:
        """An edit is in: work its live in-betweens out now, so whoever shows the pose next (the window) need not wait."""
        from .motion import warm

        self._invalidate()
        warm(c)

    def _tools_key(self, label: str, c, lim, frame: float, q, root, breakdown: bool = False, live: bool = False,
                   **fields) -> int:  # fmt: skip
        """Key the whole pose ``q`` and ``root`` (as they should play) at character frame ``frame``, as a breakdown
        when asked; ``live`` makes the frames to the keys on either side live."""
        from .core.rig import control

        from ..anim.layers import check_spans
        from ..scene.scene import PoseKey
        from .commands import _key_pose
        from .motion import under_layers

        t = frame / c.fps
        euler = _key_pose(lim, q, c.blend in ("channels", "curves"))
        if c.layers:
            euler = {**{j: [0.0, 0.0, 0.0] for ly in c.layers for p in ly["channels"] if not p.startswith("root.")
                        and (j := p.rpartition(".")[0]) in lim.sk.joints}, **control.euler_of(lim, q), **euler}  # fmt: skip
        try:
            euler, root = under_layers(c, frame, euler, root)
        except ValueError as e:
            raise _err(str(e)) from None
        keys = [k for k in c.keys if abs(k.time - t) * c.fps > SNAP]
        if root is not None and any(abs(x) > 1e-9 for x in root) and not any(k.root is not None for k in c.keys):
            # the first key that moves the body: the others say it stood where it was
            keys = [dataclasses.replace(k, root=(0.0, 0.0, 0.0, 0.0)) for k in keys]
        elif root is not None and not any(k.root is not None for k in c.keys):
            root = None
        new = PoseKey(t, {j: _three(v) for j, v in euler.items()}, _four(root))
        keys = sorted([*keys, new], key=lambda k: k.time)
        self._tools_write(label, c, keys=keys, **fields)
        if breakdown:
            c.channels = {p: _marked(ch, frame, "breakdown") if not p.startswith("muscle:") else ch for p, ch in c.channels.items()}
        if live:
            fs = sorted(k.time * c.fps for k in c.keys)
            i = min(range(len(fs)), key=lambda i: abs(fs[i] - frame))
            near = [(a, b) for a, b in zip(fs[max(i - 1, 0):], fs[max(i - 1, 0) + 1 : i + 2], strict=False) if b - a >= 2.0]
            c.live = check_spans([*(x for x in c.live if (x["start"], x["end"]) not in near),
                                  *({"start": a, "end": b} for a, b in near)])  # fmt: skip
            self._tools_done(c)
        return len(keys)

    def _tools_state(self, c, lim, f: float):
        """(q, root (4,)) that play at character frame ``f``."""
        from ..solvers.character import pose_at, pose_dofs, root_at

        t = f / c.fps
        return np.array(pose_dofs(lim, pose_at(c, t, lim)), float), np.array(root_at(c, t) or (0.0,) * 4, float)

    def _tools_pins(self, c, lim, f: float, q, root, pins):
        """The pins of a drag, in the skeleton's frame: named joints where they are, or the planted feet; and what the
        animator holds at this frame."""
        from .core.rig import fullbody as FB

        names: dict[str, np.ndarray | None] = {}
        if pins is None:
            names.update(dict.fromkeys(held_joints(c, lim, f, q, root)))
        else:
            items = pins.items() if isinstance(pins, dict) else ((j, None) for j in pins)
            for j, p in items:
                names[str(j)] = None if p is None else _point(f"pins[{j!r}]", p)
            for x in c.contacts:
                if x["joint"] in lim.sk.joints and x["state"] == "hold" and x["start"] - SNAP <= f <= x["end"] + SNAP:
                    names.setdefault(x["joint"], None)
        out = []
        for j, p in names.items():
            if j not in lim.sk.joints:
                raise _err(f"pins: no joint {j!r}; joints: {', '.join(lim.sk.joints)}")
            pin = FB.pin_here(lim, q, j)
            if p is not None:
                pin = FB.Pin(j, tuple(self._tools_in(c, root, p)), pin.facing)
            out.append(pin)
        return out

    @staticmethod
    def _tools_in(c, root, p) -> np.ndarray:
        """A world point in the skeleton's frame."""
        from .motion import turn

        return turn(root[3]).T @ (np.asarray(p, float) - np.asarray(c.position, float) - root[:3])

    # ------------------------------------------------------------------ posing
    def pose_drag(self, name: str, joint: str, to: list[float], frame: float = 0.0, pins: Any = None,
                  relative: bool = False, balance: bool = True, key: bool = True, live: bool = False) -> dict[str, Any]:  # fmt: skip
        """Pull ``joint`` of character ``name`` to world point ``to`` ([x, y, z] metres; ``relative``: by that much)
        at ``frame``, the whole body following inside its anatomical limits, and key the pose. ``pins``: joints that
        stay put, a list or {joint: [x, y, z]}; default the feet standing on the ground ([] lets go of everything).
        ``balance`` keeps the weight over the feet as far as the reach allows. Out of reach, the body leans as far as
        it can and the pins hold. ``key`` False only answers the pose; ``live`` also makes the frames to the keys on
        either side live (anim_inbetween). Answers the distance left (m), how far a pin
        moved (m), the pose, the root and what was held. One undo step."""
        from .core.rig import fullbody as FB
        from .core.rig.freedom import locked

        from .motion import turn
        from .rig_settings import locked_at

        c, lim, s = self._tools_on(name)
        f = _finite("frame", frame) * s
        if f < 0:
            raise _err("frame: 0 or later")
        if joint not in lim.sk.joints:
            raise _err(f"no joint {joint!r}; joints: {', '.join(lim.sk.joints)}")
        q, root = self._tools_state(c, lim, f)
        held = [p for p in self._tools_pins(c, lim, f, q, root, pins) if p.joint != joint]
        target = _point("to", to)
        if relative:
            _, t = lim.world(q[None])
            here = turn(root[3]) @ t[0, lim.sk.index(joint)] + root[:3] + np.asarray(c.position, float)
            target = target + here
        # feet that merely stand may go onto their toes in a deep crouch; what was asked to stay, stays flat
        firm = {str(j) for j in pins or ()} | {x["joint"] for x in c.contacts
                                               if x["state"] == "hold" and x["start"] - SNAP <= f <= x["end"] + SNAP}  # fmt: skip
        r = FB.pull(locked(lim, q, locked_at(c.rig, lim)), q, joint, self._tools_in(c, root, target), held, firm=firm, balance=bool(balance))
        root = root + [*(turn(root[3]) @ r.shift), 0.0]
        out = {"name": name, "frame": float(frame), "joint": joint, "left": round(r.error, 5),
               "pin_moved": round(r.pin_error, 5), "pose": lim.as_pose(r.q), "root": [round(float(x), 6) for x in root],
               "held": [p.joint for p in r.pins], "allowed": r.allowed}  # fmt: skip
        if key:
            out["keys"] = self._tools_key(f"drag {name} {joint}", c, lim, f, r.q, root, live=bool(live))
        return out

    def pose_key(self, name: str, frame: float, pose: dict | None = None, root: list[float] | None = None,
                 live: bool = False) -> dict[str, Any]:  # fmt: skip
        """Key character ``name`` at ``frame`` so that ``pose`` plays there ({joint: {dof: degrees}}, as pose_drag
        answers; default the pose it already has) with the body at ``root`` ([x, y, z, yaw]: metres and degrees on top
        of its position; default where it is). Layers are allowed for: what plays is what was given. The pose is first
        brought inside the body's limits. ``live`` also makes the frames to the keys on either side live
        (anim_inbetween). One undo step."""
        c, lim, s = self._tools_on(name)
        f = _finite("frame", frame) * s
        if f < 0:
            raise _err("frame: 0 or later")
        q, r = self._tools_state(c, lim, f)
        if pose is not None:
            try:
                q = lim.vector(pose)
            except (KeyError, TypeError, ValueError) as e:
                raise _err(f"pose: {e}") from None
            if not lim.allowed(q):
                q = np.asarray(lim.project(q), float).reshape(-1)
        if root is not None:
            if len(root) != 4:
                raise _err("root: [x, y, z, yaw]")
            r = np.array([_finite("root", x) for x in root])
        n = self._tools_key(f"key {name} @ {float(frame):g}", c, lim, f, q, r, live=bool(live))
        return {"name": name, "frame": float(frame), "keys": n, "pose": lim.as_pose(q), "root": [float(x) for x in r]}

    def pose_pin(self, name: str, joint: str, start: float, end: float, state: str = "hold") -> dict[str, Any]:
        """Say what ``joint`` of character ``name`` does from frame ``start`` to ``end``: "hold" (planted: a foot, a
        hand on a table), "free" (in the air even if it looks planted) or "auto" (forget what was said there). Drags,
        live in-betweens, the physics ghost and the scores follow it. One undo step."""
        c, lim, s = self._tools_on(name)
        if joint not in lim.sk.joints:
            raise _err(f"no joint {joint!r}; joints: {', '.join(lim.sk.joints)}")
        if state not in ("hold", "free", "auto"):
            raise _err("state: 'hold', 'free' or 'auto'")
        a, b = _finite("start", start) * s, _finite("end", end) * s
        if b <= a:
            raise _err("end: after start")
        out = []
        for x in c.contacts:  # what was said there before gives way, the rest of its span stays
            if x["joint"] != joint or x["end"] <= a or x["start"] >= b:
                out.append(x)
                continue
            if x["start"] < a:
                out.append({**x, "end": a})
            if x["end"] > b:
                out.append({**x, "start": b})
        if state != "auto":
            out.append({"joint": joint, "start": a, "end": b, "state": state})
        self._tools_write(f"{state} {name} {joint}", c, contacts=out)
        return {"name": name, "contacts": [{**x, "start": x["start"] / s, "end": x["end"] / s} for x in c.contacts]}

    # ------------------------------------------------------------------ in-betweens
    def anim_tween(self, name: str, frame: float, amount: float = 0.5, mode: str = "tween",
                   joints: list[str] | None = None) -> dict[str, Any]:  # fmt: skip
        """Key character ``name`` at ``frame`` between its neighbouring keys. ``mode``: "tween" puts the pose
        ``amount`` of the way from the key before to the key after (0..1, past either end overshoots, e.g. -0.1 or
        1.1), "ease" the same with a soft start and stop, "blend_previous" / "blend_next" move the pose there now
        toward that key by ``amount``, "push_pull" exaggerates (above 0) or calms (below 0) how far it is from the
        straight in-between. ``joints``: only these; without it, feet that stand in one spot at both keys stay on it.
        Poses stay inside the limits. The key is a breakdown: in the Dope Sheet it keeps its place between its
        neighbours when they are retimed. One undo step."""
        c, lim, s = self._tools_on(name)
        f, w = _finite("frame", frame) * s, _finite("amount", amount)
        if mode not in TWEEN_MODES:
            raise _err(f"mode: one of {', '.join(TWEEN_MODES)}")
        unknown = [j for j in joints or [] if j not in lim.sk.joints]
        if unknown:
            raise _err(f"no joint {unknown[0]!r}; joints: {', '.join(lim.sk.joints)}")
        try:
            q1, r1 = tween_pose(c, lim, f, w, mode, joints)
        except ValueError as e:
            raise _err(f"frame {float(frame):g} {e}") from None
        n = self._tools_key(f"{mode} {name} @ {float(frame):g}", c, lim, f, q1, r1, breakdown=True)
        return {"name": name, "frame": float(frame), "mode": mode, "amount": w, "keys": n, "pose": lim.as_pose(q1)}

    def anim_inbetween(self, name: str, start: float | None = None, end: float | None = None, on: bool = True) -> dict[str, Any]:
        """Make the frames between character ``name``'s keys from ``start`` to ``end`` live (default all of them), or
        with ``on`` False give them back to the keys' own curves. Live frames are worked out from the keys and follow
        every change of them: feet that stand at both keys stay put, feet that move take a step, poses stay inside
        the limits. The keys themselves are never changed; anim_bake turns the frames into keys. One undo step."""
        c, lim, s = self._tools_on(name)
        a, b = self._tools_span(c, start, end, s)
        ks = sorted(k.time * c.fps for k in c.keys)
        lo, hi = ks[0] if a is None else a, ks[-1] if b is None else b
        pairs = [(x, y) for x, y in zip(ks, ks[1:], strict=False) if x >= lo - SNAP and y <= hi + SNAP and y - x >= 2.0]
        if on and not pairs:
            raise _err("no two neighbouring keys at least 2 frames apart in that range")
        if not pairs:  # off, for a range inside one span: that span
            pairs = [(lo, hi)]
        live = [x for x in c.live if all(x["end"] <= a + SNAP or x["start"] >= b - SNAP for a, b in pairs)]
        if on:
            live += [{"start": x, "end": y} for x, y in pairs]
        self._tools_write(f"{'live' if on else 'keyed'} in-betweens {name}", c, live=live)
        return {"name": name, "live": [[x["start"] / s, x["end"] / s] for x in c.live]}

    def anim_bake(self, name: str, start: float | None = None, end: float | None = None, every: int = 1) -> dict[str, Any]:
        """Turn what plays on character ``name`` from ``start`` to ``end`` (default the first to the last key, of its
        poses and of the layers that play) into ordinary pose keys, one every ``every`` frames: live in-betweens and
        layers go into the keys, so they can be changed by hand. Muted layers stay as they are; layers that play bake
        over the whole motion only. One undo step."""
        from ..scene.scene import PoseKey
        from .commands import _key_poses
        from .motion import frame_range, sample
        from ..anim import layers as AL

        c, lim, s = self._tools_on(name)
        if int(every) < 1:
            raise _err("every: 1 or more frames")
        ends = [*(k.time * c.fps for k in c.keys), *(AL.reach(c.layers) or ())]
        if start is None and len(ends) > 1:
            start = min(ends) / s
        if end is None and len(ends) > 1:
            end = max(ends) / s
        a, b = self._tools_span(c, start, end, s)
        fr = frame_range(c, a, b)
        whole = fr[0] <= min(ends) + SNAP and fr[-1] >= max(ends) - SNAP
        if not whole and any(not ly.get("mute") for ly in c.layers):
            raise _err("layers bake over the whole motion only: leave start and end out, or remove the layers first")
        inner = np.arange(math.ceil(fr[0] / s - 1e-6), math.floor(fr[-1] / s + 1e-6) + 1, int(every)) * s
        fr = np.array([fr[0], *(f for f in inner if fr[0] + SNAP < f < fr[-1] - SNAP), fr[-1]])
        tr = sample(c, fr, lim)
        moves = bool(tr.root.any()) or any(k.root is not None for k in c.keys)
        eulers = _key_poses(lim, tr.q, c.blend in ("channels", "curves"))
        keys = [k for k in c.keys if not fr[0] - SNAP <= k.time * c.fps <= fr[-1] + SNAP]
        keys += [PoseKey(float(f) / c.fps, {j: _three(v) for j, v in e.items()}, _four(r) if moves else None)
                 for f, e, r in zip(fr, eulers, tr.root, strict=True)]  # fmt: skip
        parts = [(x["start"], min(x["end"], fr[0])) for x in c.live] + [(max(x["start"], fr[-1]), x["end"]) for x in c.live]
        live = [{"start": x, "end": y} for x, y in parts if y - x >= AL.SHORTEST]  # what was not baked stays live
        self._tools_write(f"bake {name}", c, keys=sorted(keys, key=lambda k: k.time), live=live,
                          layers=[ly for ly in c.layers if ly.get("mute")])  # fmt: skip
        return {"name": name, "keys": len(c.keys), "baked": len(fr)}

    # ------------------------------------------------------------------ many keys at once
    def anim_edit_keys(self, edits: dict[str, list], blend: str | None = None) -> dict[str, Any]:
        """Replace the keys of many channels at once, of nodes and characters together: what the Dope Sheet and Curves
        send when keys are moved, stretched, copied, retyped or deleted. ``edits``: {path: [[frame, value,
        interpolation], ...]} with paths as anim_channels lists them ("box1/position.z", "Hero/l_lowarm.rx",
        "Hero/root.z", "Hero/muscle:biceps_brachii.L"); [] removes a channel. A key dict may mark a breakdown
        ({"f", "v", "i", "k": "breakdown"}). Moving part of a character's whole-pose key turns its keys into per-joint
        ones that play the same (blend "channels"). ``blend`` "curves" makes the characters edited play their curves as
        drawn, handles included. One undo step."""
        from ..anim import curve as C
        from ..anim import keys as K
        from .commands import _per_joint, _rig_limits

        if not isinstance(edits, dict) or not edits:
            raise _err("edits: {path: [[frame, value, interpolation], ...]}")
        if blend not in (None, "curves"):
            raise _err("blend: 'curves', or leave it out")
        nodes, chars, others = [], {}, []
        for path, ks in edits.items():
            kind, owner, target, obj = self._anim_owner(path)
            try:
                ks = K.check(ks)
            except (K.KeyError_, TypeError, ValueError) as e:
                raise _err(f"{path}: {e}") from None
            if kind == "node":
                param, _, comp = target.rpartition(".")
                one = {"param": param, "component": comp} if param and comp in ("x", "y", "z") else {"param": target}
                nodes.append({"node": owner, **one, "keys": ks})
            elif kind == "character":
                if any(K.frame(k) < -SNAP for k in ks):
                    raise _err(f"{path}: a key cannot go before frame 0")
                if target != REST:
                    for k in ks:
                        self._check_character_value(path, target, K.value(k))
                chars.setdefault(owner, {})[target] = K.scale_time(ks, self._fps_scale(kind, obj))
            else:
                others.append((kind, owner, target, obj, path, ks))
        fresh = {}
        for owner, new in chars.items():
            c = self._find(owner)
            chans, how = dict(c.channels), blend or c.blend
            rest = [k.time * c.fps for k in c.keys if not k.pose and k.root is None]
            if c.blend == "euler" and _breaks_poses(chans, rest, new):
                raise _err(f"{owner} has an older shot's in-betweens (blend 'euler'), where part of a pose key cannot be "
                           "edited alone: edit whole poses, or set its blend to 'limits' first")  # fmt: skip
            if c.blend == "limits" and (blend or _breaks_poses(chans, rest, new)):
                keys = [{"time": k.time, "pose": {j: list(v) for j, v in k.pose.items()},
                         **({} if k.root is None else {"root": list(k.root)})} for k in c.keys]  # fmt: skip
                full = dataclasses.replace(c)
                full.live = []
                full.keys = [type(c.keys[0])(k["time"], {j: tuple(v) for j, v in k["pose"].items()},
                                             tuple(k["root"]) if "root" in k else None)
                             for k in _per_joint(_rig_limits(c.package, c.limits), keys)]  # fmt: skip
                chans, how = dict(full.channels), blend or "channels"
                new = {t: _one_kind(_merged(c.channels.get(t), chans.get(t), ks), ks) for t, ks in new.items()}
                rest = []
            elif REST in new:
                rest = [K.frame(k) for k in new[REST]]
            for t, ks in new.items():
                if t == REST:
                    continue
                if ks:
                    chans[t] = dict(chans[t], keys=ks) if isinstance(chans.get(t), dict) else ks
                    try:
                        C.check_channel(chans[t])
                    except (C.CurveError, K.KeyError_) as e:
                        raise _err(f"{owner}/{t}: {e}") from None
                else:
                    chans.pop(t, None)
            fresh[owner] = (chans, how, rest)
        last = self._undo[-1] if self._undo else None
        if nodes:
            self.set_keyframes_many(nodes)
        if fresh:
            n = sum(len(x) for x in chars.values()) + len(nodes)
            if not nodes or not self._undo or self._undo[-1] is last:  # one step for nodes and characters together
                self._checkpoint(f"edit keys in {n} channel{'s' if n != 1 else ''}")
            for owner, (chans, how, rest) in fresh.items():
                self._edit_character_keys(self._find(owner), chans, how, rest)
                self._tools_done(self._find(owner))
        for kind, owner, target, obj, path, ks in others:  # rig poses, and channels of the scene itself
            old = self._channel_now(kind, target, obj, path)
            ch = None if not ks else dict(old, keys=ks) if isinstance(old, dict) else ks
            self._write_channel(f"edit keys {path}", kind, owner, target, obj, path, ch)
        self._merge_steps(last)
        return {"channels": len(edits), "blend": {o: x[1] for o, x in fresh.items()}}

    def _merge_steps(self, last) -> int | None:
        """What was done since the undo step ``last`` (None: there was none) is one step; its number."""
        i = 0 if last is None else next((k + 1 for k in range(len(self._undo) - 1, -1, -1) if self._undo[k] is last), len(self._undo))
        del self._undo[i + 1 :]
        return i if i < len(self._undo) else None

    @staticmethod
    def _edit_character_keys(c, chans: dict, how: str, rest: list[float]) -> None:
        from ..scene.scene import PoseKey

        # one change of the keys, so live in-betweens see where each one went
        trial = dataclasses.replace(c)
        trial.live, trial.keys, trial.muscles = [], [], {}
        trial.channels = chans
        full = [k for k in trial.keys if k.pose or k.root is not None]
        there = [k.time for k in full]
        full += [PoseKey(f / c.fps, {}, None) for f in rest if all(abs(f / c.fps - t) * c.fps > SNAP for t in there)]
        live, contacts = c.live, c.contacts
        old = sorted(k.time * c.fps for k in c.keys)
        c.live, c.contacts = [], []
        c.keys, c.muscles = [], {}
        c.blend = how
        c.channels = chans
        c.keys = sorted(full, key=lambda k: k.time)
        from ..anim import layers as AL

        now = sorted(k.time * c.fps for k in c.keys)
        c.live, c.contacts = AL.follow(live, old, now), AL.follow_contacts(contacts, old, now)

    # ------------------------------------------------------------------ layers
    def anim_layer(self, name: str, layer: str, weight: float | None = None, mute: bool | None = None,
                   mode: str | None = None, channels: dict | None = None, remove: bool = False) -> dict[str, Any]:  # fmt: skip
        """Make, change or ``remove`` animation layer ``layer`` of character ``name``. A layer plays on top of the
        keys without changing them: ``mode`` "add" or "replace", ``weight`` fades it, ``mute`` turns it off.
        ``channels`` {"upperarm.L.rx": [[frame, value, interpolation], ...], "root.z": ...} replaces what it holds.
        Answers all the character's layers. One undo step."""
        from ..anim import store as AS

        c, lim, s = self._tools_on(name)
        layers = [dict(ly) for ly in c.layers]
        ly = next((x for x in layers if x["name"] == layer), None)
        if remove:
            if ly is None:
                raise _err(f"{name} has no layer {layer!r}; layers: {[x['name'] for x in layers]}")
            layers.remove(ly)
        else:
            if ly is None:
                ly = {"name": str(layer), "mode": "add", "weight": 1.0, "mute": False, "channels": {}}
                layers.append(ly)
            if weight is not None:
                ly["weight"] = _finite("weight", weight)
            if mute is not None:
                ly["mute"] = bool(mute)
            if mode is not None:
                ly["mode"] = mode
            if channels is not None:
                for p in channels:
                    head, _, comp = str(p).rpartition(".")
                    if not ((head in lim.sk.joints and comp in ("rx", "ry", "rz"))
                            or (head == "root" and comp in ("x", "y", "z", "yaw"))):  # fmt: skip
                        raise _err(f"channels: {p!r} is not <joint>.rx|ry|rz or root.x|y|z|yaw")
                try:
                    st = AS.check({"channels": {f"c/{p}": ch for p, ch in channels.items()}, "layers": []})
                    st = AS.rescale_fps(st, 1.0, s)
                except (TypeError, ValueError, KeyError) as e:
                    raise _err(f"channels: {e}") from None
                ly["channels"] = {p[2:]: ch for p, ch in st["channels"].items()}
        self._tools_write(f"layer {layer} {name}", c, layers=layers)
        return {"name": name, "layers": [{k: v for k, v in x.items() if k != "channels"} | {"channels": sorted(x["channels"])}
                                         for x in c.layers]}  # fmt: skip

    # ------------------------------------------------------------------ physics and scores
    def physics_ghost(self, name: str, start: float | None = None, end: float | None = None) -> dict[str, Any]:
        """Where character ``name``'s weight would really go, without changing anything. In the air the centre of mass
        can only follow a ballistic path between take-off and landing; on the ground the push has to come from under
        the feet. Answers ``spans`` ({start, end, kind "air" | "ground", state "ok" | "off" | "open", off metres};
        "open" = take-off or landing is outside the range), per frame the motion's and the ghost's centre of mass
        (world), and which feet stand when. physics_accept puts the ghost's motion on a layer."""
        from .motion import ghost, runs

        c, lim, s = self._tools_on(name)
        a, b = self._tools_span(c, start, end, s)
        g = ghost(c, a, b, lim, poses=False)
        at = np.asarray(c.position, float)
        fr = g.track.frames / s
        return {"name": name, "frames": fr.tolist(), "com": (g.track.com + at).round(5).tolist(),
                "ghost_com": (g.com + at).round(5).tolist(),
                "spans": [{**x, "start": x["start"] / s, "end": x["end"] / s, "off": round(x["off"], 5)} for x in g.spans],
                "contacts": {j: [[float(fr[i]), float(fr[k])] for i, k in runs(m)] for j, m in g.contacts.items()}}  # fmt: skip

    def physics_accept(self, name: str, start: float | None = None, end: float | None = None,
                       weight: float = 1.0) -> dict[str, Any]:  # fmt: skip
        """Put the physics ghost's correction on character ``name``'s layer "physics", at ``weight`` 0..1. Over part of
        the motion it fades out towards the rest, which keeps what was accepted there before. The keys stay as they are: fade, mute or remove the layer with anim_layer. Nothing to
        correct: nothing changes (``accepted`` False). One undo step."""
        from .motion import PHYSICS, ghost_layer

        c, lim, s = self._tools_on(name)
        w = _finite("weight", weight)
        if not 0.0 <= w <= 1.0:
            raise _err("weight: 0 to 1")
        a, b = self._tools_span(c, start, end, s)
        ly, g = ghost_layer(c, a, b, w, lim)
        spans = [{**x, "start": x["start"] / s, "end": x["end"] / s, "off": round(x["off"], 5)} for x in g.spans]
        if ly is not None:
            self._tools_write(f"accept physics {name}", c, layers=[*(x for x in c.layers if x["name"] != PHYSICS), ly])
        return {"name": name, "accepted": ly is not None, "weight": w, "spans": spans,
                "moved": round(float(g.off.max()), 5)}  # fmt: skip

    def anim_contacts(self, name: str, start: float | None = None, end: float | None = None) -> dict[str, Any]:
        """When each foot of character ``name`` (and each joint held with pose_pin) stands: {joint: [[first, last
        frame], ...]}, and what the animator has said about it."""
        from .motion import contacts_of, runs, sample, whole_frames

        c, lim, s = self._tools_on(name)
        a, b = self._tools_span(c, start, end, s)
        tr = sample(c, whole_frames(c, a, b), lim)
        fr = tr.frames / s
        return {"name": name, "contacts": {j: [[float(fr[i]), float(fr[k])] for i, k in runs(m)]
                                           for j, m in contacts_of(c, lim, tr).items()},
                "said": [{**x, "start": x["start"] / s, "end": x["end"] / s} for x in c.contacts]}  # fmt: skip

    def anim_score(self, name: str, start: float | None = None, end: float | None = None) -> dict[str, Any]:
        """Numbers to check character ``name``'s motion by, lower is better: ``foot_slide_mm`` per foot while it
        stands, ``flight_error_cm`` (how far the weight strays from a ballistic path in the air), ``balance_error_cm``
        (how far outside the feet the push would have to come from), ``limit_breaks`` (frames with a joint past its
        limit) and ``jerk`` (m/s^3 of the weight: jitter and pops). Also the contacts and the physics spans."""
        from .motion import score

        c, lim, s = self._tools_on(name)
        a, b = self._tools_span(c, start, end, s)
        out = score(c, a, b, lim)
        out["frames"] = [x / s for x in out["frames"]]
        out["contacts"] = {j: [[x / s, y / s] for x, y in v] for j, v in out["contacts"].items()}
        out["spans"] = [{**x, "start": x["start"] / s, "end": x["end"] / s} for x in out["spans"]]
        return {"name": name, **out}


__all__ = ["TOOL_COMMANDS", "TOOL_READS", "TWEEN_MODES", "AnimTools", "held_joints", "tween_pose"]
