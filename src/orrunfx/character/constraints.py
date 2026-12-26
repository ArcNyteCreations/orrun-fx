# SPDX-License-Identifier: GPL-3.0-or-later
"""Constraints on the bones of a character (docs/POSING.md, "Bone constraints"): where a scene keeps them, and what they do to a pose.

``Character.rig["constraints"]`` is ``{joint: [constraint, ...]}`` in the order they work, each as rig/bone_constraints.py describes it. They
act last: on the pose as it plays, with the breath on it and the arms clear of the armor. What they make is not a set of joint angles
(a bone may move off its joint or stretch), so it goes along as the joints' own matrices, ``pose[WORLD]``, which ``world_from_spec`` gives
back as they are. ``Character.rig["limbs"][limb]["stretch"]`` works here too: how many times its length an arm or leg may become.

For its constraints a bone has Blender's axes: Y runs along the bone, X is the axis it bends about, whatever way the skeleton was made."""

from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np

from ..rig import bone_constraints as BC
from .core.skinning import WORLD

KEY = "constraints"
CHANNEL = "constraint:"
STRETCH = "stretch:"  # a channel per limb: how many times its length it is, however near its hand is
_BONES: OrderedDict = OrderedDict()
KEPT = 16
SHAPES: OrderedDict = OrderedDict()  # what curves and surfaces bones go along: {what they say: Path or (points, triangles)}, at rest


def rows(rig: dict) -> dict[str, list[dict]]:
    return rig.get(KEY) or {}


def every(rig: dict) -> list[tuple[str, dict]]:
    return [(j, c) for j, cs in rows(rig).items() for c in cs]


def channel(id: str, setting: str) -> str:
    return f"{CHANNEL}{id}.{setting}"


def works(c) -> bool:
    """Whether anything here changes this character's pose."""
    from .bone_settings import takes

    if c.rig.get("curves") or takes(c.rig):
        return True
    return any(not x.get("mute") for _j, x in every(c.rig)) or any(one.get("stretch", 1.0) > 1.0 for one in (c.rig.get("limbs") or {}).values())


def checked(v) -> dict[str, list[dict]]:
    out, seen = {}, set()
    for j, cs in v.items():
        if not isinstance(cs, list | tuple) or len(cs) > BC.MOST:
            raise ValueError(f"constraints of {j} are a list of at most {BC.MOST}")
        out[str(j)] = [BC.checked(c) for c in cs]
        for c in out[str(j)]:
            if not c.get("id") or c["id"] in seen:
                raise ValueError(f"constraints of {j}: each has an id of its own; got {c.get('id')!r}")
            seen.add(c["id"])
    return {j: cs for j, cs in out.items() if cs}


def fresh_id(rig: dict, kind: str) -> str:
    have, n = {c["id"] for _j, c in every(rig)}, 1
    while (k := kind if n == 1 else f"{kind}_{n}") in have:
        n += 1
    return k


# -- the skeleton, with Blender's axes -------------------------------------------------------------------------------------------
def bones_of(lim, rig: dict | None = None) -> BC.Bones:
    """The skeleton as constraints see it. ``rig["ik"]``: {joint: {"stiffness", "stretch", "limits"}} of its bones."""
    from .bone_settings import takes

    ik, own = (rig or {}).get("ik") or {}, takes(rig)
    key = (hashlib.sha1(np.asarray(lim.bind).tobytes()).hexdigest(), tuple(lim.sk.joints), repr(sorted(ik.items())), repr(sorted(own.items())), id(type(lim)))
    got = _BONES.pop(key, None)
    if got is None:
        got = _bones(lim, ik)
        got.takes = {got.at[j]: x for j, x in own.items() if j in got.at}
    _BONES[key] = got
    while len(_BONES) > KEPT:
        _BONES.popitem(last=False)
    return got


def _bones(lim, ik: dict) -> BC.Bones:
    from .core.rig.fullbody import _forward
    from .rig_settings import limbs

    names, parents = [str(j) for j in lim.sk.joints], [int(p) for p in lim.parents]
    rest = np.tile(np.eye(4), (len(names), 1, 1))
    _R, at, ax = _forward(lim)(np.zeros(lim.D))
    bind = np.asarray(lim.bind, float)
    kids: list[list[int]] = [[] for _ in names]
    for i, p in enumerate(parents):
        if p >= 0:
            kids[p].append(i)
    goes, long = np.zeros((len(names), 3)), np.zeros(len(names))
    end = {lim.sk.index(a): lim.sk.index(b) for js in limbs(lim).values() for a, b in zip(js, js[1:], strict=False)}
    turns = {int(j) for j in lim._dof_joint}
    for i, j in list(end.items()):  # an animal's shin goes to its raised heel, not to the paw
        while (up := parents[j]) != i:
            j = up
            end[i] = j if j in turns else end[i]
    many = np.ones(len(names), int)  # bones that hang on each, itself too: a forearm goes to the hand, not to a joint that only twists it
    for i in reversed(range(len(names))):
        if parents[i] >= 0:
            many[parents[i]] += many[i]
    for i, ks in enumerate(kids):  # (parents come first)
        d = {k: v for k in ks if np.linalg.norm(v := bind[k, :3, 3] - bind[i, :3, 3]) > 1e-4}
        if d and (names[i][:2] == "c_" or names[i] == "root"):  # the trunk goes on up the back
            far = max(d.values(), key=lambda v: v[2] - np.hypot(v[0], v[1]))
        elif i in end:
            far = bind[end[i], :3, 3] - bind[i, :3, 3]
        elif d:
            far = d[max(d, key=lambda k: (many[k], np.linalg.norm(d[k])))]
        else:
            far = 0.5 * long[parents[i]] * goes[parents[i]] if parents[i] >= 0 else np.array([0.0, 0.0, 0.1])
        long[i] = np.linalg.norm(far)
        goes[i] = far / max(long[i], 1e-9)
    hinges, stiff, give = {}, {}, {}
    for i in range(len(names)):
        ds = [int(k) for k in np.flatnonzero(lim._dof_joint == i)]
        y = goes[i]
        bends = [k for k in ds if abs(ax[k] @ y) < 0.8]
        x = ax[max(bends, key=lambda k: lim.range_hi[k] - lim.range_lo[k])] if bends else np.array([1.0, 0.0, 0.0])
        x = x - y * (x @ y)
        if np.linalg.norm(x) < 0.1:
            x = np.cross(y, [0.0, 1.0, 0.0])
        x = x / np.linalg.norm(x)
        rest[i, :3, :3], rest[i, :3, 3] = np.stack([x, y, np.cross(x, y)], 1), bind[i, :3, 3]
        own = ik.get(names[i], {})
        if own.get("limits", True) and ds:
            hinges[i] = [(rest[i, :3, :3].T @ ax[k], float(lim.range_lo[k]), float(lim.range_hi[k])) for k in ds]
        if own.get("stiffness"):
            stiff[i] = float(own["stiffness"])
        if own.get("stretch"):
            give[i] = float(own["stretch"])
    return BC.Bones(names, parents, rest, long, np.tile([0.0, 1.0, 0.0], (len(names), 1)), hinges, stiff, give)


# -- what they do to a pose --------------------------------------------------------------------------------------------------------
def held(c, ch, pose: dict, t: float, root=None) -> dict:
    """``pose`` of time ``t`` with the constraints (and a stretching arm or leg) on it. ``root``: where the body stands, when that isn't
    where its keys have it."""
    if not works(c):
        return pose
    from ..solvers.character import rig_limits
    from .core.skinning import world_from_spec

    lim = rig_limits(c.package, c.limits)
    if lim is None or list(lim.sk.joints) != list(ch.skeleton.joints):
        return pose
    try:
        world = constrained(c, lim, world_from_spec(ch, pose), t, root)
    except BC.Loop:  # a file made by hand: the commands refuse them
        return pose
    return {**pose, WORLD: world}


def constrained(c, lim, world: np.ndarray, t: float, root=None) -> np.ndarray:
    """(J, 4, 4) matrices of the joints, in the skeleton's space, with the constraints on them."""
    from ..solvers.character import root_at, root_matrix
    from . import bone_curves

    f, M = t * float(c.fps), root_matrix(root_at(c, t) if root is None else root)
    M[:3, 3] += np.asarray(c.position, float)
    world = stretched(c, lim, np.asarray(world, float), f, M)
    B = bones_of(lim, c.rig)
    world = bone_curves.bent(c, lim, world, f, B)
    cons = {B.at[j]: cs for j, cs in rows(c.rig).items() if j in B.at and any(not x.get("mute") for x in cs)}
    if not cons and not B.takes:
        return world
    to = np.linalg.inv(np.asarray(lim.bind, float)) @ B.rest  # from a joint's own axes to its bone's
    was = world @ to
    local = np.empty_like(was)
    for i, p in enumerate(B.parents):
        hold = B.rest[i] if p < 0 else was[p] @ np.linalg.inv(B.rest[p]) @ B.rest[i]
        local[i] = np.linalg.inv(hold) @ was[i]
    return BC.Pose(B, local, cons, M, host(c, lim, f), c.name).matrix @ np.linalg.inv(to)


def host(c, lim, f: float) -> BC.Host:
    from ..anim.curve import value_at
    from .drivers import value
    from .follow import shape_at, track_at

    def thing(name: str, bone: str):
        at = track_at(c.rig, f"{name}|{bone}" if bone else name, f)
        return None if at is None else BC.Thing(at)

    def number(_own: str, x: dict, setting: str) -> float:
        if (v := value(c, channel(x["id"], setting), f)) is not None:
            return v
        ch = c.channels.get(channel(x["id"], setting))
        return float(value_at(ch, f)) if ch else float(BC.of(x, setting))

    def motion(name: str, bone: str, frame: float):
        return _library(c, lim, name, bone, frame)

    return BC.Host(thing, lambda n: shape_at(c.rig, n, f, "curve"), lambda n: shape_at(c.rig, n, f, "surface"), motion, number)


def _library(c, lim, name: str, bone: str, frame: float) -> np.ndarray | None:
    """A bone's own pose ``frame`` hundredths of the way from rest to a pose saved for this body."""
    from scipy.spatial.transform import Rotation

    from .commands import _read_library
    from .core.skinning import euler_xyz

    try:
        got = _read_library(c.package).get(name)
    except (OSError, ValueError):
        return None
    if got is None:
        return None
    B, i = bones_of(lim, c.rig), lim.sk.index(bone)
    turn = Rotation.from_matrix(euler_xyz(np.asarray(got.get(bone, (0.0, 0.0, 0.0)), float))).as_rotvec() * frame / 100.0
    A = np.asarray(lim.bind, float)[i, :3, :3].T @ B.rest[i, :3, :3]
    out = np.eye(4)
    out[:3, :3] = A.T @ Rotation.from_rotvec(turn).as_matrix() @ A
    return out


# -- arms and legs that stretch --------------------------------------------------------------------------------------------------------
def stretch_at(c, limb: str, f: float) -> float:
    """How many times its length ``limb`` is keyed to be at character frame ``f``."""
    from ..anim.curve import value_at
    from .drivers import value

    v = value(c, STRETCH + limb, f)
    if v is None:
        ch = c.channels.get(STRETCH + limb)
        v = float(value_at(ch, f)) if ch else 1.0
    return max(v, 0.1)


def stretched(c, lim, world: np.ndarray, f: float, M: np.ndarray) -> np.ndarray:
    """``world`` with the limbs that may stretch as long as they are keyed, or as their leading hand needs."""
    from . import travel as T
    from .rig_settings import limbs

    out = world
    for limb, js in limbs(lim).items():
        most = float((c.rig.get("limbs") or {}).get(limb, {}).get("stretch", 1.0))
        if most <= 1.0:
            continue
        s, e, h = (lim.sk.index(j) for j in js)
        k = stretch_at(c, limb, f)
        led = T.led_at(c, limb, f)
        if led > 0.0 and (goal := T.goal_at(c, lim, limb, f)) is not None:
            goal = (np.linalg.inv(M) @ np.append(goal, 1.0))[:3]
            now, want = out[h, :3, 3] - out[s, :3, 3], goal - out[s, :3, 3]
            far = float(np.linalg.norm(now))
            if np.linalg.norm(want) > far + 1e-4:
                k = max(k, 1.0 + led * (float(np.linalg.norm(want)) / far - 1.0))
        k = min(k, most)
        if abs(k - 1.0) > 1e-6:
            out = longer(lim, out, (s, e, h), k)
    return out


def longer(lim, world: np.ndarray, ids, k: float) -> np.ndarray:
    """The matrices with a limb's two bones ``k`` times as long; what hangs on them keeps its size."""
    s, _e, h = ids
    way = {h}
    while (up := int(lim.parents[min(way)])) not in (s, -1):  # (parents come first)
        way.add(up)
    out = world.copy()
    for i in range(len(world)):
        j = i
        while j >= 0 and j not in way:
            j = int(lim.parents[j])
        if j >= 0:
            out[i, :3, 3] += (k - 1.0) * (world[j, :3, 3] - world[s, :3, 3])
    return out


__all__ = ["CHANNEL", "KEY", "STRETCH", "WORLD", "bones_of", "channel", "checked", "constrained", "every", "fresh_id", "held", "longer", "rows", "works"]
