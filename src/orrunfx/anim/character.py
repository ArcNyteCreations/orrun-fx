# SPDX-License-Identifier: GPL-3.0-or-later
"""Character pose keys <-> animation channels (plan D9).

From scene format 21 a character's animation lives in its ``channels`` (store channels in frames, without the
owner prefix): ``<joint>.rx|ry|rz`` (XYZ Euler degrees), ``root.x|y|z|yaw`` and ``muscle:<name>`` (activation).
``Character.keys`` (whole-pose :class:`PoseKey` in seconds) and ``Character.muscles`` (seconds) stay as the view the
``char_rig_*`` commands, the solver and the UI read and write; the two are kept in step both ways:

* keys -> channels: every joint a key names gets a key on its three Euler channels at ``time * fps`` with ``ease``
  interpolation (flat-tangent Hermite = the old smoothstep in-between), the root ``linear``; muscle keys keep their
  interpolation. A channel key whose frame and value did not change keeps its interpolation, handles and easing, so
  an old command never drops handles set through the new ``anim_*`` commands.
* channels -> keys: one pose key per frame any rotation or root channel has a key on; a joint is in that key when its
  channels have a key there (so sparse keys stay sparse and old blend modes play exactly as before).

Pure functions on plain data; no character core.
"""

from __future__ import annotations

from . import curve as C
from . import keys as K

EULER = ("rx", "ry", "rz")
ROOT = ("x", "y", "z", "yaw")
MUSCLE = "muscle:"
POSE_INTERP = "ease"
ROOT_INTERP = "linear"


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def _carry(old: list, new: list, view_interp: bool) -> list:
    """``new`` keys, each keeping the handles and easing of an ``old`` key on the same frame with the same value (so a
    round trip through the pose-key view keeps them). The interpolation is the old key's too where the view has none
    (pose keys) or shows a Bezier/easing key as "smooth" (muscle keys); an interpolation the view changed is taken."""
    if not old:
        return new
    by = {}
    for k in old:
        by.setdefault(round(K.frame(k), 6), k)
    out = []
    for k in new:
        o = by.get(round(K.frame(k), 6))
        if o is not None and _close(float(K.value(o)), float(K.value(k))):
            keep = not view_interp or (K.interp(o) not in K.CLASSIC and K.interp(k) == "smooth")
            out.append(K.make(K.frame(k), K.value(k), K.interp(o) if keep else K.interp(k), **K.extras(o)))
        else:
            out.append(k)
    return out


def view_path(p: str) -> bool:
    """Whether channel ``p`` is one the pose/muscle key view carries (Euler, root, muscle)."""
    if p.startswith(MUSCLE):
        return True
    head, _, comp = p.rpartition(".")
    return (head == "root" and comp in ROOT) or (bool(head) and comp in EULER)


def _pose_key_parts(k) -> tuple[float, dict, tuple | None]:
    if isinstance(k, dict):
        return float(k["time"]), dict(k.get("pose", {})), k.get("root")
    return float(k.time), dict(k.pose), getattr(k, "root", None)


def keys_to_channels(keys, muscles: dict | None, fps: float, old: dict | None = None) -> dict:
    """Channels (frames) from pose keys and muscle keys (seconds)."""
    fps = float(fps)
    out: dict[str, list] = {}
    for k in sorted(keys or [], key=lambda k: _pose_key_parts(k)[0]):
        t, pose, root = _pose_key_parts(k)
        f = t * fps
        for j, v in pose.items():
            for c, x in zip(EULER, v, strict=False):
                out.setdefault(f"{j}.{c}", []).append(K.make(f, float(x), POSE_INTERP))
        if root is not None:
            for c, x in zip(ROOT, root, strict=True):
                out.setdefault(f"root.{c}", []).append(K.make(f, float(x), ROOT_INTERP))
    for m, ks in (muscles or {}).items():
        out[f"{MUSCLE}{m}"] = K.scale_time(K.check(ks), fps)
    old = old or {}
    res: dict = {}
    for p, ch in old.items():  # channels the view can't show (slides, plain scalars) stay as they are
        if not view_path(p):
            res[p] = ch
    for p, ks in sorted(out.items()):
        o = old.get(p)
        new = _carry(K.check(_keys_of(o)), K.check(ks), p.startswith(MUSCLE))
        # a channel's extrapolation and modifiers stay with it
        res[p] = dict(o, keys=new) if isinstance(o, dict) else new
    return dict(sorted(res.items()))


def _keys_of(ch) -> list:
    if ch is None:
        return []
    return ch.get("keys", []) if isinstance(ch, dict) else ch


def channels_to_keys(channels: dict, fps: float) -> tuple[list[dict], dict[str, list]]:
    """(pose keys as dicts in seconds, muscle keys in seconds) from channels (frames)."""
    fps = float(fps)
    frames: dict[float, dict] = {}
    roots: dict[float, list] = {}
    muscles: dict[str, list] = {}
    for p, ch in channels.items():
        ks = _keys_of(ch)
        if p.startswith(MUSCLE):
            muscles[p[len(MUSCLE) :]] = [_plain_key(k) for k in K.scale_time(ks, 1.0 / fps)]
            continue
        head, _, comp = p.rpartition(".")
        if head == "root" and comp in ROOT:
            for k in ks:
                roots.setdefault(K.frame(k), [None] * 4)[ROOT.index(comp)] = float(K.value(k))
        elif head and comp in EULER:
            for k in ks:
                frames.setdefault(K.frame(k), {}).setdefault(head, [None] * 3)[EULER.index(comp)] = float(K.value(k))

    def fill(f, prefix, comps, vals):
        # a component with no key at this frame takes its own channel's value there (0 with no channel), so keying
        # one Euler angle never zeroes the other two
        return [float(C.value_at(channels[f"{prefix}.{c}"], f)) if v is None and f"{prefix}.{c}" in channels
                else (0.0 if v is None else v) for c, v in zip(comps, vals, strict=True)]  # fmt: skip

    for f, joints in frames.items():
        for j, vals in joints.items():
            joints[j] = fill(f, j, EULER, vals)
    for f, vals in roots.items():
        roots[f] = fill(f, "root", ROOT, vals)
    out = []
    for f in sorted(set(frames) | set(roots)):
        d = {"time": f / fps, "pose": {j: v for j, v in sorted(frames.get(f, {}).items())}}
        if f in roots:
            d["root"] = roots[f]
        out.append(d)
    return out, muscles


def _plain_key(k):
    """A muscle key for the seconds view: the list form (the view never carries handles; channels do)."""
    f, v, it = K.parts(k)
    return [f, v, it if it in ("constant", "linear", "smooth", "ease") else "smooth"]


def same_view(keys, muscles, channels: dict, fps: float) -> bool:
    """Whether pose/muscle keys (seconds) are what ``channels`` give (to 1e-9), i.e. the channels may stay."""
    vk, vm = channels_to_keys(channels, fps)
    ks = sorted((_pose_key_parts(k) for k in keys or []), key=lambda x: x[0])
    if len(ks) != len(vk):
        return False
    for (t, pose, root), v in zip(ks, vk, strict=True):
        if not _close(t, v["time"]) or set(pose) != set(v["pose"]):
            return False
        for j, e in pose.items():
            e = list(e) + [0.0] * (3 - len(e))
            if not all(_close(float(a), b) for a, b in zip(e, v["pose"][j], strict=True)):
                return False
        if (root is None) != ("root" not in v):
            return False
        if root is not None and not all(_close(float(a), b) for a, b in zip(root, v["root"], strict=True)):
            return False
    mm = muscles or {}
    if set(mm) != set(vm):
        return False
    for m, ks2 in mm.items():
        a, b = K.check(ks2), vm[m]
        if len(a) != len(b) or any(not _close(K.frame(x), K.frame(y)) or not _close(float(K.value(x)), float(K.value(y)))
                                   or K.interp(x) != K.interp(y) for x, y in zip(a, b, strict=True)):  # fmt: skip
            return False
    return True


def frames(t_seconds: float, fps: float) -> float:
    return float(t_seconds) * float(fps)


__all__ = ["channels_to_keys", "frames", "keys_to_channels", "same_view"]
