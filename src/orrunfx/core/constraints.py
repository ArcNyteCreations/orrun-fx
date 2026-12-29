# SPDX-License-Identifier: GPL-3.0-or-later
"""Objects that aim at, travel along or trail behind something (docs/CONSTRAINTS.md): Blender's Track To, Damped Track, Locked
Track, Follow Path, Copy Location, Rotation, Scale and Transforms, Limit Distance, Location, Rotation and Scale, and Floor, in world space, and Lag, Spring and Joint (a hinge, slider, piston or ball on what carries it) of ours.

An object's constraints are a list in its small settings (``graph["props"][name]["constraints"]``), worked from first to last on
where the object is after what it hangs on (core/attach.py ``Places.hung``). Each turns, moves or scales the whole object without
bending it, so a shape, a lamp, a camera, a force or a keyed box takes it the same way, in the view, in renders and in simulations.

Some numbers can be keyed (:data:`KEYED`): as channels ``constraint:<object>/<id>.<setting>`` of the scene's own store.

Lag and Spring step from whole frame to whole frame from frame 0, or from a time so long ago that it is forgotten: a frame is the
same whether it was played to or jumped to. Matrices are 4x4, for column vectors."""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import numpy as np

from ..anim import modifiers as M
from ..anim.curve_path import Path, frames

if TYPE_CHECKING:
    from .attach import Places

KEY = "constraints"
OWNER = "constraint:"
SIDES = ("x", "y", "z", "-x", "-y", "-z")
PLAIN = ("x", "y", "z")
EASES = ("linear", "ease", "ease_in", "ease_out")
BIG = 1e6
_TARGET = {"target": ("text", "", 0, 256), "part": ("text", "", 0, 256)}
# setting: (kind, default, least, most), as in anim/modifiers.py, and "text"
COMMON: dict[str, tuple] = {"id": ("text", "", 1, 64), "mute": ("yes", False, 0, 1), "influence": ("number", 1.0, 0.0, 1.0)}
_XYZ = {f"use_{a}": ("yes", True, 0, 1) for a in PLAIN} | {f"invert_{a}": ("yes", False, 0, 1) for a in PLAIN}
_LIMITS = {k: v for a in PLAIN for side in ("min", "max") for k, v in ((f"use_{side}_{a}", ("yes", False, 0, 1)), (f"{side}_{a}", ("number", 0.0, -BIG, BIG)))}
FIELDS: dict[str, dict[str, tuple]] = {
    "copy_location": {**_TARGET, **_XYZ, "add_own": ("yes", False, 0, 1)},
    "copy_rotation": {**_TARGET, **_XYZ, "add_own": ("yes", False, 0, 1)},
    "copy_scale": {**_TARGET, "power": ("number", 1.0, -100.0, 100.0), "add_own": ("yes", False, 0, 1)},
    "copy_transforms": {**_TARGET},
    "limit_distance": {**_TARGET, "distance": ("number", 1.0, 0.0, BIG), "clamp_region": (("inside", "outside", "on_surface"), "inside", 0, 0)},
    "limit_location": _LIMITS,
    "limit_rotation": _LIMITS,
    "limit_scale": {"use_min": ("yes", False, 0, 1), "least": ("number", 1.0, 1e-6, BIG), "use_max": ("yes", False, 0, 1), "most": ("number", 1.0, 1e-6, BIG)},
    "floor": {**_TARGET, "side": (SIDES, "z", 0, 0), "gap": ("number", 0.0, -BIG, BIG)},
    "track_to": {**_TARGET, "track_axis": (SIDES, "-y", 0, 0), "up_axis": (PLAIN, "z", 0, 0), "target_z": ("yes", False, 0, 1)},
    "damped_track": {**_TARGET, "track_axis": (SIDES, "-y", 0, 0)},
    "locked_track": {**_TARGET, "track_axis": (SIDES, "-y", 0, 0), "lock_axis": (PLAIN, "z", 0, 0)},
    "follow_path": {"target": _TARGET["target"], "start_frame": ("number", 0.0, -BIG, BIG), "frames": ("number", 100.0, 1e-3, BIG),
                    "ease": (EASES, "linear", 0, 0), "clamp": ("yes", True, 0, 1), "offset": ("number", 0.0, -BIG, BIG),
                    "fixed_position": ("yes", False, 0, 1), "offset_factor": ("number", 0.0, -BIG, BIG),
                    "follow_curve": ("yes", True, 0, 1), "forward_axis": (SIDES, "-y", 0, 0), "up_axis": (PLAIN, "z", 0, 0),
                    "curve_radius": ("yes", False, 0, 1), "place_offset": ("numbers", (0.0, 0.0, 0.0), 0, 0)},
    "lag": {"frames": ("number", 6.0, 0.0, 1e4), "place": ("yes", True, 0, 1), "turn": ("yes", True, 0, 1)},
    "spring": {"frames": ("number", 12.0, 0.1, 1e4), "damping": ("number", 0.2, 0.01, 1.0), "place": ("yes", True, 0, 1),
               "turn": ("yes", True, 0, 1)},
    "joint": {"moves": (("hinge", "slider", "piston", "ball"), "hinge", 0, 0), "value": ("number", 0.0, -BIG, BIG),
              "value_2": ("number", 0.0, -BIG, BIG), "value_3": ("number", 0.0, -BIG, BIG),
              "limited": ("yes", False, 0, 1), "lower": ("number", 0.0, -BIG, BIG), "upper": ("number", 90.0, -BIG, BIG),
              "lower_2": ("number", -45.0, -BIG, BIG), "upper_2": ("number", 45.0, -BIG, BIG),
              "anchor": ("numbers", (0.0, 0.0, 0.0), 0, 0), "axis": ("numbers", (0.0, 0.0, 1.0), 0, 0)},
}  # fmt: skip
TYPES = tuple(FIELDS)
LABELS = {"copy_location": "Copy Location", "copy_rotation": "Copy Rotation", "copy_scale": "Copy Scale", "copy_transforms": "Copy Transforms", "limit_distance": "Limit Distance",
          "limit_location": "Limit Location", "limit_rotation": "Limit Rotation", "limit_scale": "Limit Scale", "floor": "Floor", "track_to": "Track To", "damped_track": "Damped Track", "locked_track": "Locked Track", "follow_path": "Follow Path",
          "lag": "Lag", "spring": "Spring", "joint": "Joint"}  # fmt: skip
TRACKS = ("track_to", "damped_track", "locked_track")
COPIES = ("copy_location", "copy_rotation", "copy_scale", "copy_transforms", "limit_distance", "floor")
LIMITS = ("limit_location", "limit_rotation", "limit_scale")
KEYED = ("influence", "offset", "offset_factor", "value", "value_2", "value_3")
MOST = 32  # constraints on one object
BLOCK = 240  # frames: a trail starts at a whole number of these, so the frames after share it
_KEPT = 256
_trails: OrderedDict = OrderedDict()
_curves: OrderedDict = OrderedDict()
_lock = threading.Lock()


class ConstraintError(ValueError):
    """A constraint that cannot work; the message says why."""


# -- what is kept in a scene ---------------------------------------------------------------------------------------------
def of(c: dict, name: str) -> Any:
    """A constraint's setting, or its default."""
    v = c.get(name)
    return v if v is not None else (FIELDS[c["type"]].get(name) or COMMON[name])[1]


def rows(data: dict | None, name: str) -> list[dict]:
    """An object's constraints, in the order they work."""
    return (((data or {}).get("props") or {}).get(name) or {}).get(KEY) or []


def aimless(rows_: list[dict], gone) -> list[dict]:
    """Constraints without the targets that are deleted."""
    return [{a: b for a, b in c.items() if a not in ("target", "part")} if c.get("target") in gone else c for c in rows_]


def working(data: dict | None, name: str) -> bool:
    return any(not c.get("mute") for c in rows(data, name))


def held(data: dict | None) -> list[str]:
    """The objects with a constraint that is switched on."""
    return [k for k in (data or {}).get("props") or {} if working(data, k)]


def targets(data: dict | None, name: str) -> list[str]:
    """What an object's constraints look at or travel along."""
    return list(dict.fromkeys(c["target"] for c in rows(data, name) if c.get("target") and not c.get("mute")))


def channel(name: str, id: str, setting: str) -> str:
    return f"{OWNER}{name}/{id}.{setting}"


def check_one(c) -> dict:
    """A checked copy of a constraint, without settings that say nothing."""
    if not isinstance(c, dict) or c.get("type") not in FIELDS:
        raise ConstraintError(f"a constraint is a dict with type one of {', '.join(TYPES)}; got {c!r}")
    fields = {**FIELDS[c["type"]], **COMMON}
    out: dict[str, Any] = {"type": c["type"]}
    for k, v in c.items():
        if k == "type" or v is None:
            continue
        if k not in fields:
            raise ConstraintError(f"{c['type']}: no setting {k!r}; it has {', '.join(fields)}")
        what, (kind, default, lo, hi) = f"{c['type']}: {k}", fields[k]
        if kind == "text":
            if not isinstance(v, str) or not lo <= len(v) <= hi:
                raise ConstraintError(f"{what} is text of at most {hi} characters; got {v!r}")
        else:
            try:
                v = M.checked(what, v, kind, default, lo, hi)
            except M.ModifierError as e:
                raise ConstraintError(str(e)) from None
        if k == "id" or v != (list(default) if isinstance(default, tuple) else default):
            out[k] = v
    if not re.fullmatch(r"[a-z0-9_]+", out.get("id", "")):
        raise ConstraintError(f"{c['type']}: id is small letters, digits and _; got {out.get('id')!r}")
    if len(of(out, "place_offset") if c["type"] == "follow_path" else (0, 0, 0)) != 3:
        raise ConstraintError("follow_path: place_offset is [side, along, up] in meters")
    if c["type"] in ("limit_location", "limit_rotation"):
        for a in PLAIN:
            if of(out, f"use_min_{a}") and of(out, f"use_max_{a}") and of(out, f"min_{a}") > of(out, f"max_{a}"):
                raise ConstraintError(f"{c['type']}: min_{a} can't be above max_{a}")
    if c["type"] == "limit_scale" and of(out, "use_min") and of(out, "use_max") and of(out, "least") > of(out, "most"):
        raise ConstraintError("limit_scale: least can't be above most")
    if c["type"] == "joint":
        if len(of(out, "anchor")) != 3 or len(of(out, "axis")) != 3 or not np.linalg.norm(of(out, "axis")) > 1e-6:
            raise ConstraintError("joint: anchor is [x, y, z] in meters and axis a direction [x, y, z], not all 0")
        if of(out, "lower") > of(out, "upper") or of(out, "lower_2") > of(out, "upper_2"):
            raise ConstraintError("joint: lower can't be above upper")
    pair = AXES.get(c["type"])
    if pair and of(out, pair[0])[-1] == of(out, pair[1])[-1]:
        said = [w.replace("_", " ").title() for w in (c["type"], *pair)]
        raise ConstraintError(f"{said[0]}: {said[1]} and {said[2]} can't be the same axis")
    return out


AXES = {"track_to": ("track_axis", "up_axis"), "locked_track": ("track_axis", "lock_axis"), "follow_path": ("forward_axis", "up_axis")}


def trade(type: str, now: dict, given: dict) -> dict:
    """``given`` (new settings over ``now``, every one of them there), where one axis was set to the letter of the other: the other takes
    the letter it had. Track Z with Up Z was refused, and the way there led over a third axis (testers, round ten)."""
    pair = AXES.get(type)
    if pair is None or (pair[0] in given) == (pair[1] in given):
        return given
    a, b = pair if pair[0] in given else pair[::-1]
    new, was, other = str(given[a]), str(now[a]), str(now[b])
    if new[-1:] != other[-1] or was[-1] == other[-1]:
        return given
    return {**given, b: other[:-1] + was[-1]}


def check(v) -> list[dict]:
    """A checked copy of an object's constraints."""
    if not isinstance(v, (list, tuple)) or len(v) > MOST:
        raise ConstraintError(f"constraints are a list of at most {MOST}")
    out = [check_one(c) for c in v]
    if len({c["id"] for c in out}) != len(out):
        raise ConstraintError("each constraint of an object has its own id")
    return out


def fresh_id(have: list[dict], type_: str) -> str:
    ids, n = {c["id"] for c in have}, 1
    while (k := type_ if n == 1 else f"{type_}_{n}") in ids:
        n += 1
    return k


def renamed(anim: dict | None, was: str, now: str | None, copy: bool = False) -> dict | None:
    """The scene's animation with the keys of ``was``'s constraints under ``now`` (None: without them; ``copy``: under both)."""
    head = f"{OWNER}{was}/"
    if anim is None or not any(p.startswith(head) for p, _ in keyed(anim, muted=True)):
        return anim

    def moved(chans: dict) -> dict:
        mine = {p: ch for p, ch in chans.items() if p.startswith(head)}
        out = {p: ch for p, ch in chans.items() if copy or p not in mine}
        if now is not None:
            out.update({f"{OWNER}{now}/{p.split('/', 1)[1]}": ch for p, ch in mine.items()})
        return out

    new = {**anim, "channels": moved(anim.get("channels") or {})}
    if anim.get("layers"):
        new["layers"] = [{**ly, "channels": moved(ly.get("channels") or {})} for ly in anim["layers"]]
    return new


def keyed(anim: dict | None, muted: bool = False) -> list[tuple[str, dict]]:
    """Every (path, channel) of the scene's animation: its own, then those of its layers (``muted``: the muted ones too)."""
    anim = anim or {}
    rows = [anim, *(ly for ly in anim.get("layers") or () if muted or not ly.get("mute"))]
    return [r for d in rows for r in (d.get("channels") or {}).items()]


def without(anim: dict | None) -> dict | None:
    """The scene's animation without the constraints' keys (None when nothing else is in it)."""
    if not anim or not any(p.startswith(OWNER) for d in (anim, *(anim.get("layers") or ())) for p in d.get("channels") or ()):
        return anim
    keep = lambda d: {p: ch for p, ch in (d.get("channels") or {}).items() if not p.startswith(OWNER)}  # noqa: E731
    out = {**anim, "channels": keep(anim), "layers": [{**ly, "channels": keep(ly)} for ly in anim.get("layers") or ()]}
    return out if out["channels"] or any(ly["channels"] for ly in out["layers"]) else None


# -- turns ---------------------------------------------------------------------------------------------------------------------
def _axis(a: str) -> np.ndarray:
    v = np.zeros(3)
    v["xyz".index(a[-1])] = -1.0 if a[0] == "-" else 1.0
    return v


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else None


def _basis(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.stack([a, b, np.cross(b, a)], 1)


def _across(v: np.ndarray, by: np.ndarray) -> np.ndarray | None:
    """The part of ``v`` across the unit ``by``, as a unit; None when they are in line."""
    w = v - by * float(v @ by)
    return w / np.linalg.norm(w) if np.linalg.norm(w) > 1e-6 * max(float(np.linalg.norm(v)), 1e-12) else None


def _held(Mt: np.ndarray, first: str, second: str | None = None) -> np.ndarray:
    """How an object is turned, read off the axis that is to be aimed: its scale may be uneven, or lean."""
    second = second or PLAIN[("xyz".index(first[-1]) + 1) % 3]
    e, f = _axis(first), _axis(second)
    a, A = _unit(Mt[:3, :3] @ e), Mt[:3, :3]
    b = _across(A @ f, a) if a is not None else None
    if a is None or b is None:
        from .attach import split

        return split(Mt)[1]
    return _basis(a, b) @ _basis(e, f).T


def _between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest turn that takes the unit ``a`` to the unit ``b``."""
    c, v = float(a @ b), np.cross(a, b)
    if c < -1.0 + 1e-12:
        n = _across(np.eye(3)[int(np.argmin(np.abs(a)))], a)
        assert n is not None
        return 2.0 * np.outer(n, n) - np.eye(3)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def _about(axis: np.ndarray, angle: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(axis * angle).as_matrix()


def _share(R: np.ndarray, w: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return R if w >= 1.0 else Rotation.from_rotvec(Rotation.from_matrix(R).as_rotvec() * w).as_matrix()


# -- each kind: (new place, turn to add, size to add) or None ---------------------------------------------------------------------
Change = tuple[np.ndarray, np.ndarray, float]


def _track(at: Places, c: dict, Mt: np.ndarray) -> Change | None:
    there = at.place(c.get("target", ""), at.kind(c.get("target", ""), c.get("part", "")), c.get("part", ""))
    if there is None:
        return None
    p, e = Mt[:3, 3], _axis(of(c, "track_axis"))
    v = _unit(there[:3, 3] - p)
    if v is None:
        return None
    if c["type"] == "damped_track":
        return p, _between(_held(Mt, of(c, "track_axis")) @ e, v), 1.0
    if c["type"] == "locked_track":
        R = _held(Mt, of(c, "lock_axis"), of(c, "track_axis")[-1])
        lock = R @ _axis(of(c, "lock_axis"))
        a, b = R @ e, _across(v, lock)
        if b is None:  # the target is straight along the locked axis: no turn about it helps
            return None
        return p, _about(lock, math.atan2(float(np.cross(a, b) @ lock), float(a @ b))), 1.0
    R, f = _held(Mt, of(c, "track_axis"), of(c, "up_axis")), _axis(of(c, "up_axis"))
    up = _unit(there[:3, 2]) if of(c, "target_z") else None
    w = _across(np.array([0.0, 0.0, 1.0]) if up is None else up, v)
    if w is None:  # straight up or down: its own up, or whatever is left
        w = _across(R @ f, v)
        if w is None:
            w = _across(R @ e, v)
        assert w is not None
    return p, _basis(v, w) @ _basis(e, f).T @ R.T, 1.0


def _copy(at: Places, c: dict, Mt: np.ndarray) -> Change | None:
    """The Copy constraints, Limit Distance and Floor: what depends on where the target is. Scale is one number, the size of the whole."""
    from ..rig.bone_constraints import from_euler, to_euler
    from .attach import split

    there = at.place(c.get("target", ""), at.kind(c.get("target", ""), c.get("part", "")), c.get("part", ""))
    if there is None:
        return None
    p, q, still = Mt[:3, 3], there[:3, 3], np.eye(3)
    if c["type"] == "limit_distance":
        far, how = float(of(c, "distance")), of(c, "clamp_region")
        v = p - q
        d = float(np.linalg.norm(v))
        if d < 1e-12 or far <= 0.0 or (how == "inside" and d <= far) or (how == "outside" and d >= far):
            return None
        return q + v * (far / d), still, 1.0
    if c["type"] == "floor":
        k, up = "xyz".index(of(c, "side")[-1]), of(c, "side")[0] != "-"
        level, to = q[k] + of(c, "gap") * (1.0 if up else -1.0), p.copy()
        to[k] = max(p[k], level) if up else min(p[k], level)
        return to, still, 1.0
    if c["type"] == "copy_scale":
        own, k = split(Mt)[2], split(there)[2] ** float(of(c, "power"))
        return p, still, k if of(c, "add_own") else k / own
    if c["type"] == "copy_transforms":
        return q, split(there)[1] @ split(Mt)[1].T, split(there)[2] / split(Mt)[2]
    use, flip = ([bool(of(c, f"{w}_{a}")) for a in PLAIN] for w in ("use", "invert"))
    if c["type"] == "copy_location":
        return np.where(use, np.where(flip, -q, q) + (p if of(c, "add_own") else 0.0), p), still, 1.0
    own = split(Mt)[1]
    e0 = to_euler(own)
    e = to_euler(split(there)[1], near=e0)
    e = np.where(use, np.where(flip, -e, e) + (e0 if of(c, "add_own") else 0.0), e0)
    return p, from_euler(e) @ own.T, 1.0


def _limit(c: dict, Mt: np.ndarray) -> Change:
    from ..rig.bone_constraints import from_euler, to_euler
    from .attach import split

    if c["type"] == "limit_scale":
        k = own = split(Mt)[2]
        k = max(k, of(c, "least")) if of(c, "use_min") else k
        k = min(k, of(c, "most")) if of(c, "use_max") else k
        return Mt[:3, 3], np.eye(3), k / own

    def held_in(v: np.ndarray) -> np.ndarray:
        for i, a in enumerate(PLAIN):
            if of(c, f"use_min_{a}"):
                v[i] = max(v[i], of(c, f"min_{a}"))
            if of(c, f"use_max_{a}"):
                v[i] = min(v[i], of(c, f"max_{a}"))
        return v

    if c["type"] == "limit_location":
        return held_in(Mt[:3, 3].copy()), np.eye(3), 1.0
    own = split(Mt)[1]
    return Mt[:3, 3], from_euler(np.radians(held_in(np.degrees(to_euler(own))))) @ own.T, 1.0


def along(c: dict, frame: float, offset: float, factor: float) -> float:
    """How far along the curve something is at a frame: 0 at its start, 1 at its end."""
    if of(c, "fixed_position"):
        u = factor
    else:
        u = (frame - float(of(c, "start_frame")) - offset) / float(of(c, "frames"))
    if of(c, "clamp"):
        u = min(max(u, 0.0), 1.0)
    laps, x = (0.0, u) if 0.0 <= u <= 1.0 else (math.floor(u), u - math.floor(u))
    ease = "linear" if of(c, "fixed_position") else of(c, "ease")
    if ease == "ease":
        x = x * x * (3.0 - 2.0 * x)
    elif ease == "ease_in":
        x = x * x
    elif ease == "ease_out":
        x = x * (2.0 - x)
    return laps + x


def _follow(at: Places, c: dict, name: str) -> Change | None:
    got = curve(at, c.get("target", ""))
    if got is None:
        return None
    u = along(c, at.frame, at.number(name, c, "offset"), at.number(name, c, "offset_factor"))
    if not got.closed:  # past the end of an open curve it starts again
        u = u if 0.0 <= u <= 1.0 else u - math.floor(u)
    metres = u * got.length
    P = frames(got.at(metres))
    side, on, up = (float(x) for x in of(c, "place_offset"))
    turn = np.eye(3)
    if of(c, "follow_curve"):  # its forward axis goes along the curve, its up axis upward; its own turn stays on top
        turn = P @ _basis(_axis("x"), _axis("z")) @ _basis(_axis(of(c, "forward_axis")), _axis(of(c, "up_axis"))).T
    k = max(float(got.value("radius", metres, 1.0)), 1e-6) if of(c, "curve_radius") else 1.0
    return got.at(metres).place + P @ np.array([on, -side, up]) * k, turn, k


def joined(c: dict, values) -> tuple[np.ndarray, np.ndarray]:
    """(turn (3, 3), way (3,)) of a joint at its three ``values`` (degrees; metres along a slider or piston), about its anchor and in the
    axes of what carries the object. Inside its limits when it has them."""
    a, b, d = (float(v) for v in values)
    kind, axis = of(c, "moves"), np.asarray(of(c, "axis"), float)
    axis = axis / np.linalg.norm(axis)
    if of(c, "limited"):
        a = min(max(a, of(c, "lower")), of(c, "upper"))
        if kind == "piston":
            b = min(max(b, of(c, "lower_2")), of(c, "upper_2"))
        elif kind == "ball" and (lean := math.hypot(b, d)) > (most := max(of(c, "upper_2"), 0.0)):
            b, d = b * most / lean, d * most / lean
    if kind == "slider":
        return np.eye(3), a * axis
    if kind == "piston":
        return _about(axis, math.radians(b)), a * axis
    turn = _about(axis, math.radians(a))
    if kind == "ball" and (lean := math.hypot(b, d)) > 1e-9:  # twist about its axis, then a lean to either side
        side = np.eye(3)[int(np.argmin(np.abs(axis)))]
        u = np.cross(axis, side)
        u /= np.linalg.norm(u)
        turn = _about((b * u + d * np.cross(axis, u)) / lean, math.radians(lean)) @ turn
    return turn, np.zeros(3)


def _join(at: Places, c: dict, F: np.ndarray, Mt: np.ndarray, name: str) -> Change:
    turn, way = joined(c, [at.number(name, c, k) for k in ("value", "value_2", "value_3")])
    size = float(np.cbrt(abs(np.linalg.det(F[:3, :3])))) or 1.0
    R = F[:3, :3] / size
    pivot = F[:3, :3] @ np.asarray(of(c, "anchor"), float) + F[:3, 3]
    T = R @ turn @ R.T
    return T @ (Mt[:3, 3] - pivot) + pivot + F[:3, :3] @ way, T, 1.0


# -- trailing: Lag and Spring ----------------------------------------------------------------------------------------------------
def _quat(R: np.ndarray, near: np.ndarray | None = None) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(R).as_quat()
    return -q if near is not None and float(q @ near) < 0.0 else q


def _goal(at: Places, name: str, i: int) -> np.ndarray | None:
    """Where an object is before its ``i``-th constraint."""
    own = at.own(name)
    return None if own is None else apply(at, name, at.hung(name), stop=i) @ own


def _trail(at: Places, c: dict, Mt: np.ndarray, name: str, i: int) -> Change | None:
    from .attach import split

    if at.frame <= 0.0 or float(of(c, "frames")) <= 1e-6:
        return None
    w, z = M.pace(c)
    last = math.floor(at.frame + 1e-9)
    first = max(0, math.floor((last - M.memory(c)) / BLOCK) * BLOCK)
    sig = signature(at, name)
    key = (sig, name, i, first)
    keep = at.trails if sig is None else _trails  # what the simulation moves may still change: only for this one time
    with _lock:
        run = list(keep.get(key, ()))
    step = M.spring_step(w, z, 1.0)
    for f in range(first + len(run), last + 1):
        G = Mt if f == at.frame else _goal(at.at(float(f)), name, i)
        if G is None:
            return None
        x, R, _ = split(G)
        if not run:
            q = _quat(R)
            run.append((x, 0.0 * x, q, 0.0 * q, x, q))
            continue
        p, v, a, u, x0, q0 = run[-1]
        q = _quat(R, q0)
        p, v = M.advance(p, v, x0, x, w, z, 1.0, step)
        a, u = M.advance(a, u, q0, q, w, z, 1.0, step)
        run.append((p, v, a, u, x, q))
    with _lock:
        if len(run) > len(keep.get(key, ())):
            keep[key] = run
        if keep is _trails:
            _trails.move_to_end(key)
            while len(_trails) > _KEPT:
                _trails.popitem(last=False)
    p, v, a, u, x0, q0 = run[last - first]
    x, R, _ = split(Mt)
    h = at.frame - last
    if h > 1e-9:
        p, v = M.advance(p, v, x0, x, w, z, h)
        a, u = M.advance(a, u, q0, _quat(R, q0), w, z, h)
    from scipy.spatial.transform import Rotation

    turned = Rotation.from_quat(a).as_matrix() @ R.T if of(c, "turn") and np.linalg.norm(a) > 1e-9 else np.eye(3)
    return (p if of(c, "place") else x), turned, 1.0


def signature(at: Places, name: str) -> str | None:
    """A name for everything that says where an object is at every frame, or None when that can't be told from keys alone."""
    if name in at.signs:
        return at.signs[name]
    at.signs[name] = got = _sign(at, name)
    return got


def _sign(at: Places, name: str) -> str | None:
    from . import attach as AT
    from . import scene_objects as SO

    if at.scene is None or not AT.known_before(at.scene, at.data, name):
        return None
    todo, seen, kept = [name], set(), []
    said: list[Any] = [at.fps]
    anim = getattr(at.scene, "anim", None) or {}
    chans = keyed(anim, muted=True)
    if any(r[0].startswith(OWNER) for ly in anim.get("layers") or () for r in (ly.get("channels") or {}).items()):
        said.append([{a: b for a, b in ly.items() if a != "channels"} for ly in anim["layers"]])  # weight, mode, mute
    while todo:
        k = todo.pop()
        if k in seen:
            continue
        seen.add(k)
        p = (at.data.get("props") or {}).get(k) or {}
        said.append([k, {a: p[a] for a in (*AT.KEYS, KEY) if a in p}, [r for r in chans if r[0].startswith(f"{OWNER}{k}/")]])
        todo += AT.needs(at.data, k)
        end = SO.end_of(at.data, k) or (k if k in at.data["nodes"] else None)
        for n in sorted(SO.upstream(at.data, end) | {end}) if end else ():
            row = at.data["nodes"][n]
            if row.get("expr"):  # it may read anything
                return None
            if row["type"].startswith("camera_") and (row["params"].get("follow") or row["params"].get("object") or row["params"].get("to_object")):
                return None
            said.append([n, {a: b for a, b in row.items() if a != "pos"}, sorted([e["from"], e["out"], e["in"]] for e in at.data["links"] if e["to"] == n)])
        if k.startswith(AT.LIGHT):
            said.append(AT._light(at.scene, k))
        for kind in ("characters", "animated_boxes", "forces", "gas_sources"):
            for o in getattr(at.scene, kind, ()) or ():
                if o.name != k:
                    continue
                d = dict(vars(o))
                for a in ("keys", "channels", "layers") if kind == "characters" else ():  # long; an edit makes new ones
                    if a in d:
                        v = d.pop(a)
                        kept.append(v)
                        said.append([a, id(v), len(v or ())])
                said.append([kind, d])
    if kept:
        with _lock:  # held on to, so that their ids stay theirs
            _alive[tuple(id(v) for v in kept)] = kept
            while len(_alive) > _KEPT:
                _alive.popitem(last=False)
                _trails.clear()
    return hashlib.sha1(json.dumps(said, sort_keys=True, default=_plain).encode()).hexdigest()


_alive: OrderedDict = OrderedDict()


def _plain(v):
    return v.tolist() if isinstance(v, np.ndarray) else vars(v) if hasattr(v, "__dict__") else str(v)


# -- curves --------------------------------------------------------------------------------------------------------------------------
def curve(at: Places, name: str) -> Path | None:
    """The curve an object is made from, where it is at this frame; None when it has none."""
    from . import attach as AT
    from . import scene_objects as SO

    end = SO.end_of(at.data, name) or (name if name in at.data["nodes"] and not AT.is_camera(at.data, name) else None)
    if end is None:
        return None
    if name in at.paths:
        return at.paths[name]
    at.paths[name] = None  # (a curve that is carried by what travels along it)
    got = _own_curve(at.data, end, at.frame, at.fps)
    if got is not None:
        node, line = got
        F = at.carried(name) @ AT.moved_after(at.data, node, end, at.frame, at.fps)
        if not np.allclose(F, np.eye(4), atol=1e-12):
            line = Path.of(line.points @ F[:3, :3].T + F[:3, 3], line.closed, **line._values)
        at.paths[name] = line
    return at.paths[name]


def _own_curve(data: dict, end: str, frame: float, fps: float) -> tuple[str, Path] | None:
    """(the node that makes it, the curve) nearest an object's end, before what comes after that node."""
    from . import attach as AT
    from . import nodegraph as G
    from . import scene_objects as SO

    g = G.Graph({k: v for k, v in data.items() if k != "props"})
    up = sorted(SO.upstream(data, end) | {end})
    said = [end, fps, frame if any(g.time_dependent(k) for k in up) else None,
            [[k, {a: b for a, b in data["nodes"][k].items() if a != "pos"}] for k in up], [e for e in data["links"] if e["to"] in up]]  # fmt: skip
    key = hashlib.sha1(json.dumps(said, sort_keys=True, default=_plain).encode()).hexdigest()
    with _lock:
        if key in _curves:
            _curves.move_to_end(key)
            return _curves[key]
    got, cache = None, {}
    for node in AT.chain(data, end):
        try:
            out = g.evaluate(node, cache, frame, fps)
        except G.GraphError:
            continue
        line = next((p for v in out.values() if (p := line_of(v)) is not None), None)
        if line is not None:
            got = node, line
            break
    with _lock:
        _curves[key] = got
        while len(_curves) > _KEPT:
            _curves.popitem(last=False)
    return got


def line_of(v) -> Path | None:
    """The first curve in what a node makes: an open line or a lone closed one of a geometry, or the line a field shape was swept
    along."""
    try:
        if hasattr(v, "prim_closed") and v.count("prim"):
            opened = np.flatnonzero(~np.asarray(v.prim_closed, bool))
            if not len(opened) and v.count("prim") > 1:
                return None  # a mesh
            i = int(opened[0]) if len(opened) else 0
            ids = v.vertex_point[v.prim_start[i] : v.prim_start[i + 1]]
            per = {k: np.asarray(v.attrib("point", k), float).reshape(len(v.P), -1)[ids, 0] for k in ("tilt", "radius") if v.has_attrib("point", k)}
            return Path.of(np.asarray(v.P, float)[ids], bool(v.prim_closed[i]), **per)
        n = v.nodes.get(v.root) if hasattr(v, "nodes") and hasattr(v, "root") else None
        if n and n.get("kind") == "sweep":
            return Path.of(n["points"], bool(n.get("cyclic")), tilt=n.get("tilts"), radius=n.get("radii"))
        if n and n.get("kind") == "polyline":
            return Path.of(n["points"], bool(n.get("closed")))
    except ValueError:  # its points are all in one place
        pass
    return None


# -- all of them ----------------------------------------------------------------------------------------------------------------------
def apply(at: Places, name: str, F: np.ndarray, stop: int | None = None) -> np.ndarray:
    """``F``, what carries an object, with its constraints (up to number ``stop``) on it."""
    own = at.own(name)
    if own is None:
        return F
    for i, c in enumerate(rows(at.data, name)[:stop]):
        w = 0.0 if c.get("mute") else min(max(at.number(name, c, "influence"), 0.0), 1.0)
        if w <= 0.0:
            continue
        Mt = F @ own
        kind = c["type"]
        got = _track(at, c, Mt) if kind in TRACKS else _copy(at, c, Mt) if kind in COPIES else _limit(c, Mt) if kind in LIMITS else _join(at, c, F, Mt, name) if kind == "joint" else _follow(at, c, name) if kind == "follow_path" else _trail(at, c, Mt, name, i)
        if got is None:
            continue
        to, turn, size = got
        p = Mt[:3, 3]
        D = np.eye(4)
        D[:3, :3] = (1.0 + (size - 1.0) * w) * _share(turn, w)
        D[:3, 3] = p + (to - p) * w - D[:3, :3] @ p
        F = D @ F
    return F


def settles(c: dict) -> float:
    """Frames until a Lag or Spring stands still after what it trails does (to a thousandth of the way)."""
    if c["type"] not in ("lag", "spring"):
        return 0.0
    w, z = M.pace(c)
    return 9.0 / (w * z)


__all__ = ["FIELDS", "KEY", "KEYED", "LABELS", "TYPES", "ConstraintError", "apply", "check", "check_one", "curve", "fresh_id", "held", "renamed", "rows",
           "targets", "working"]
