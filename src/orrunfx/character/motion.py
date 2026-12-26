# SPDX-License-Identifier: GPL-3.0-or-later
"""What plays on top of a character's keys, and what its motion does (docs/plans/animation-tools.md T3-T5).

* live in-betweens: a span between keys whose frames are worked out from them: the keys' own curves, with feet that
  stand at both ends held, feet that move stepping through the air, and every pose inside the body's limits;
* layers: applied last, on the pose the keys and live spans give, then brought back inside the limits;
* contacts: which feet stand when, from height and speed, or as the animator says;
* the physics ghost: where the weight would go. In the air the centre of mass can only follow a ballistic path; on
  the ground the push has to come from under the feet;
* scores: numbers an agent can check a motion by.

Everything is a pure function of the character: the same keys give the same frames, at any sub-frame time. Frames are
the character's own (``c.fps``). World positions leave out the character's ``position``.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import dataclasses
import math
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from ..anim import curve as C
from ..anim import keys as K
from ..anim import layers as AL

G = 9.81
SAME_SPOT = 0.03  # metres: a foot whose two keys are this close stays; farther, it takes a step
STEP_LIFT = 0.2  # a step's height as a share of its length
STEP_LIFT_MIN, STEP_LIFT_MAX = 0.05, 0.18  # metres
STEP_CLEAR = 0.15  # share of a step's time the foot goes straight up before it travels (and down at the end)
CONTACT_HEIGHT = 0.015  # a standing foot is this close to the floor, as a share of the body's height
CONTACT_SPEED = 0.45  # leg lengths a second: a foot moving faster is not standing (as in retarget.contacts)
FLIGHT_MIN = 2  # frames without a contact before it counts as leaving the ground
OFF_FLIGHT = 0.02  # metres the centre of mass may stray from its ballistic path
OFF_BALANCE = 0.04  # metres the push may come from outside the feet
TOUCH = 2e-3  # metres: a smaller correction leaves the pose alone
LIVE_KEPT = 2048  # spans kept worked out (about 40 kB each)
VERSIONS_KEPT = 8  # versions of one character's keys told apart without looking at the poses again
BODIES_KEPT = 256  # characters whose versions are kept
FADE = 8  # frames over which a correction accepted on part of a motion fades into the rest
SETTLE = 0.02  # the ghost's pose is done when a step gains less than this share of what is left
GHOST_ITERS = 30
CALM = tuple(math.comb(8, i) / 256.0 for i in range(9))  # frames either side that even out the ghost on the ground
LEAN_MOST = 0.3  # body heights the ghost moves the weight over standing feet at most
PHYSICS = "physics"  # the layer an accepted ghost goes to
ROOT = ("x", "y", "z", "yaw")
EULER = ("rx", "ry", "rz")


def _limits(c):
    from ..solvers.character import rig_limits

    lim = rig_limits(c.package, c.limits)
    if lim is None:
        raise ValueError(f"{c.name!r}: its package cannot be read ({c.package})")
    return lim


def _readable(c):
    """The body's limits, or None when its package is not there: the keys then play without live in-betweens."""
    from ..solvers.character import rig_limits

    return rig_limits(c.package, c.limits)


def _dofs(lim, euler: dict) -> np.ndarray:
    from ..solvers.character import pose_dofs

    return pose_dofs(lim, euler)


def turn(yaw: float) -> np.ndarray:
    a = math.radians(yaw)
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


# ------------------------------------------------------------------ what plays
_LIVE: OrderedDict = OrderedDict()  # a span of one version of the keys
_SOLVED: OrderedDict = OrderedDict()  # what a span came to, by the poses it was worked out from
_VERSIONS: OrderedDict[str, list[tuple]] = OrderedDict()  # by character
_COUNT = itertools.count()
_LIVE_LOCK = threading.RLock()


def _span_at(c, f: float) -> dict | None:
    return next((s for s in c.live if s["start"] <= f <= s["end"] and s["end"] - s["start"] >= AL.SHORTEST), None)


def version(c) -> int:
    """A number for what the character's keys say now; the same keys always get the same one while it is kept."""
    now = (c.channels, c.contacts, [k.time for k in c.keys])
    with _LIVE_LOCK:
        mine = _VERSIONS.setdefault(c.name, [])
        _VERSIONS.move_to_end(c.name)
        while len(_VERSIONS) > BODIES_KEPT:
            _VERSIONS.popitem(last=False)
        for i, (was, n) in enumerate(mine):
            if was == now:
                mine.insert(0, mine.pop(i))
                return n
        mine.insert(0, (copy.deepcopy(now), next(_COUNT)))
        del mine[VERSIONS_KEPT:]
        return mine[0][1]


def _kept(store: OrderedDict, key, make):
    """``store[key]``, made when it is not there; the oldest ones go."""
    out = store.pop(key, None)
    if out is None:
        out = make()
    store[key] = out
    while len(store) > LIVE_KEPT:
        store.popitem(last=False)
    return out


def _body_of(c, lim) -> tuple:
    path = os.path.abspath(c.package)
    return path, os.path.getmtime(path) if os.path.exists(path) else id(lim)


def _live_span(c, span: dict, lim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(frames, q (N, D), root (N, 4)) of a live span, worked out once per version of the keys."""
    with _LIVE_LOCK:
        key = (*_body_of(c, lim), span["start"], span["end"], float(c.fps), c.blend, version(c))
        return _kept(_LIVE, key, lambda: inbetween(c, span, lim))


def warm(c) -> None:
    """Work out every live span an edit changed."""
    for span in c.live[-LIVE_KEPT:]:
        if span["end"] - span["start"] >= AL.SHORTEST:
            _live_span(c, span, _limits(c))


def _live_at(c, f: float, lim) -> tuple[np.ndarray, np.ndarray] | None:
    span = _span_at(c, f)
    if span is None:
        return None
    fr, Q, R = _live_span(c, span, lim)
    i = min(max(int(np.searchsorted(fr, f, side="right")) - 1, 0), len(fr) - 2)
    w = (f - fr[i]) / (fr[i + 1] - fr[i])
    return (1.0 - w) * Q[i] + w * Q[i + 1], (1.0 - w) * R[i] + w * R[i + 1]


def played_pose(c, t: float, lim=None) -> dict[str, np.ndarray]:
    """The pose that plays at ``t`` seconds: keys, live in-betweens, then layers."""
    from .core.rig import control

    from ..solvers.character import _dof_joint_names, base_pose_at

    f = float(t) * float(c.fps)
    out = base_pose_at(c, t, lim)
    lim = _readable(c) if lim is None else lim
    span = _span_at(c, f) if lim is not None else None
    heads = {p.rpartition(".")[0] for p in AL.targets(c.layers) if p.rpartition(".")[2] in EULER}
    travels = bool(c.rig.get("limbs")) and lim is not None
    if span is None and not heads and not travels:
        return out
    if span is not None:
        got = _live_at(c, f, lim)
        assert got is not None
        e = control.euler_of(lim, got[0])
        out = {**out, **{j: np.asarray(e.get(j, (0.0, 0.0, 0.0)), float) for j in _dof_joint_names(lim)}}
    if travels:
        from .travel import carried

        out = carried(c, f, lim, out)
    if heads:
        for j in sorted(heads):
            v = np.array(out.get(j, np.zeros(3)), float)
            for i, comp in enumerate(EULER):
                a, b = AL.affine(c.layers, f"{j}.{comp}", f)
                v[i] = a * v[i] + b
            out[j] = v
        if lim is None:
            return out
        q = _dofs(lim, out)
        if not lim.allowed(q):
            e = control.euler_of(lim, np.asarray(lim.project(q), float).reshape(-1))
            out = {**out, **{j: np.asarray(e.get(j, (0.0, 0.0, 0.0)), float) for j in _dof_joint_names(lim)}}
    return out


def played_root(c, t: float, lim=None) -> tuple[float, float, float, float] | None:
    from ..solvers.character import base_root_at

    f = float(t) * float(c.fps)
    root = base_root_at(c, t)
    lim = _readable(c) if lim is None and _span_at(c, f) is not None else lim
    if lim is not None and _span_at(c, f) is not None:
        got = _live_at(c, f, lim)
        assert got is not None
        if root is not None or got[1].any():
            r = got[1]
            root = (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
    moved = [p for p in AL.targets(c.layers) if p.startswith("root.")]
    if moved:
        r = list(root or (0.0,) * 4)
        for i, comp in enumerate(ROOT):
            a, b = AL.affine(c.layers, f"root.{comp}", f)
            r[i] = a * r[i] + b
        root = (r[0], r[1], r[2], r[3])
    return root


def without_layers(c):
    """The character as its keys and live in-betweens alone play: what a command that writes keys from what it reads has
    to read, or the layers would count twice."""
    return dataclasses.replace(c, layers=[]) if c.layers else c


def under_layers(c, f: float, euler: dict, root) -> tuple[dict, list | None]:
    """The keys that play as ``euler`` and ``root`` at frame ``f`` through the character's layers: an edit made on the
    pose on screen is stored without counting the layers twice. Raises when a layer covers the keys completely."""
    if not c.layers:
        return euler, None if root is None else list(root)

    def back(target, v):
        a, b = AL.affine(c.layers, target, f)
        if abs(a) < AL.LOCKED:
            raise ValueError(f"a replacing layer covers {target} here: lower its weight or mute it to edit the keys")
        return (v - b) / a

    e = {j: [back(f"{j}.{x}", float(v)) for x, v in zip(EULER, vs, strict=True)] for j, vs in euler.items()}
    if root is None and not any(p.startswith("root.") for p in AL.targets(c.layers)):
        return e, None
    return e, [back(f"root.{x}", float(v)) for x, v in zip(ROOT, (0.0,) * 4 if root is None else root, strict=True)]


# ------------------------------------------------------------------ sampling
@dataclass
class Track:
    """A motion sampled at ``frames``: poses, roots, and where every joint and the centre of mass are."""

    frames: np.ndarray
    fps: float
    q: np.ndarray  # (N, D) degrees
    root: np.ndarray  # (N, 4)
    joints: np.ndarray  # (N, J, 3) world
    turns: np.ndarray  # (N, J, 3, 3) world
    com: np.ndarray  # (N, 3) world


def track(lim, frames, fps: float, Q, root) -> Track:
    from .core.rig import fullbody as FB

    Q, root = np.asarray(Q, float), np.asarray(root, float)
    R, t = lim.world(Q)
    com = FB.body_mass(lim).centre(R, t)
    Y = np.stack([turn(a) for a in root[:, 3]])
    return Track(np.asarray(frames, float), float(fps), Q, root,
                 np.einsum("nab,njb->nja", Y, t) + root[:, None, :3], np.einsum("nab,njbc->njac", Y, R),
                 np.einsum("nab,nb->na", Y, com) + root[:, :3])  # fmt: skip


def frame_range(c, start=None, end=None) -> np.ndarray:
    """Whole frames from ``start`` to ``end`` (default the first and last key)."""
    ks = [k.time * c.fps for k in c.keys]
    a = (min(ks) if ks else 0.0) if start is None else float(start)
    b = (max(ks) if ks else a) if end is None else float(end)
    n = round(b - a)
    if n < 1:
        raise ValueError("the motion needs at least two keys, or a start and a later end")
    return a + np.arange(n + 1) * ((b - a) / n)


def whole_frames(c, start=None, end=None) -> np.ndarray:
    """The scene frames that cover ``start`` to ``end`` (default the keys): evenly spaced, for speeds and forces."""
    fr = frame_range(c, start, end)
    return np.arange(math.floor(fr[0] + 1e-6), math.ceil(fr[-1] - 1e-6) + 1, dtype=float)


def sample(c, frames, lim=None, base: bool = False) -> Track:
    """The motion as it plays (``base``: the keys alone)."""
    from ..solvers.character import base_pose_at, base_root_at, pose_at, root_at, warm_pose_dofs

    lim = _limits(c) if lim is None else lim
    pose, root = (base_pose_at, base_root_at) if base else (pose_at, root_at)
    warm_pose_dofs(lim, [k.pose for k in c.keys])
    Q = warm_pose_dofs(lim, [pose(c, f / c.fps, lim) for f in frames])  # in one batch
    R = [root(c, f / c.fps) or (0.0,) * 4 for f in frames]
    return track(lim, frames, c.fps, Q, R)


# ------------------------------------------------------------------ contacts
@dataclass
class Foot:
    joint: str
    ids: list[int]  # the ankle and what is below it, to the tip
    leg: float  # metres


def feet(lim) -> list[Foot]:
    from .core.rig import fullbody as FB

    return [Foot(lim.sk.joints[b.effector], [*b.joints[b.joints.index(b.effector) :]], b.length)
            for b in FB.limbs(lim) if b.kind == "leg"]  # fmt: skip


def _clearance(lim, tr: Track, foot: Foot) -> np.ndarray:
    """(N, K) each of the foot's joints above where it is when the body stands."""
    return tr.joints[:, foot.ids, 2] - lim.bind[foot.ids, 2, 3]


def floor_of(lim, tr: Track, c=None) -> float:
    """The height the feet stand at: the lowest that two of the poses keyed on character ``c`` in the range share
    (between keys a foot may dip through the floor, and one sunk pose is no floor), else the lowest there is; with no
    ``c``, over every frame."""
    fs = feet(lim)
    if not fs:
        return 0.0
    low = np.min([_clearance(lim, tr, f).min(1) for f in fs], 0)
    if c is not None:
        keyed = np.array([k.time * c.fps for k in c.keys])
        at = np.abs(tr.frames[:, None] - keyed[None]).min(1) < 0.51 if len(keyed) else np.zeros(len(low), bool)
        if at.any():
            low = low[at]
    near = CONTACT_HEIGHT * (float(np.ptp(lim.bind[:, 2, 3])) or 1.0)
    count = ((low[None] >= low[:, None] - 1e-9) & (low[None] <= low[:, None] + near)).sum(1)  # from each height up
    return float((low[count >= 2] if (count >= 2).any() else low).min())


_FLOORS: dict[tuple, float] = {}


def feet_down(c, lim, q, root) -> set[str]:
    """The feet that are at the floor the character's keys stand on, in the pose ``q`` at ``root``."""
    n = (version(c), c.package, float(c.fps), c.blend, repr(c.live), repr(c.layers))
    if n not in _FLOORS:
        ks = sorted({k.time * c.fps for k in c.keys})
        if len(_FLOORS) >= BODIES_KEPT:
            _FLOORS.clear()
        _FLOORS[n] = floor_of(lim, sample(c, ks if len(ks) > 1 else [*(ks or [0.0]), (ks or [0.0])[0] + 1.0], lim), c)
    tr = track(lim, np.array([0.0]), c.fps, np.asarray(q, float)[None], np.asarray(root, float)[None])
    near = 2.0 * CONTACT_HEIGHT * (float(np.ptp(lim.bind[:, 2, 3])) or 1.0)
    return {f.joint for f in feet(lim) if _clearance(lim, tr, f).min() - _FLOORS[n] <= near}


def airborne(c, lim, tr: Track, stand: dict) -> np.ndarray:
    """(N,) True where nothing carries the body: no foot near the floor (a foot that slides along it still carries),
    nothing held, or the animator says so."""
    floor, height = floor_of(lim, tr, c), float(np.ptp(lim.bind[:, 2, 3])) or 1.0
    carried = np.any(list(stand.values()), 0) if stand else np.zeros(len(tr.frames), bool)
    for f in feet(lim):
        near = _clearance(lim, tr, f).min(1) - floor <= CONTACT_HEIGHT * height
        for x in c.contacts:
            if x["joint"] == f.joint and x["state"] == "free":
                near &= (tr.frames < x["start"] - 1e-6) | (tr.frames > x["end"] + 1e-6)
        carried = carried | near
    return ~carried


def contacts_of(c, lim, tr: Track) -> dict[str, np.ndarray]:
    """{joint: (N,) standing}: each foot low and slow (its heel may be up), then the animator's own word."""
    floor = floor_of(lim, tr, c)
    height = float(np.ptp(lim.bind[:, 2, 3])) or 1.0
    out = {}
    for f in feet(lim):
        low = _clearance(lim, tr, f) - floor <= CONTACT_HEIGHT * height
        p = tr.joints[:, f.ids]
        v = np.linalg.norm(np.diff(p, axis=0), axis=2) / np.diff(tr.frames)[:, None] * tr.fps
        speed = np.minimum(np.concatenate([v[:1], v]), np.concatenate([v, v[-1:]])) if len(v) else np.zeros(low.shape)
        out[f.joint] = (low & (speed < CONTACT_SPEED * f.leg)).any(1)
    for x in c.contacts:
        if x["joint"] not in lim.sk.joints:  # said about another body: this one has no such joint
            continue
        on = (tr.frames >= x["start"] - 1e-6) & (tr.frames <= x["end"] + 1e-6)
        out.setdefault(x["joint"], np.zeros(len(tr.frames), bool))[on] = x["state"] == "hold"
    return out


def runs(mask) -> list[tuple[int, int]]:
    """(first, last) of each run of True."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.flatnonzero(m[1:] != m[:-1])
    return [(int(a), int(b) - 1) for a, b in zip(d[::2], d[1::2], strict=True)]


# ------------------------------------------------------------------ live in-betweens
def _slerp(A: np.ndarray, B: np.ndarray, w: float) -> np.ndarray:
    D = A.T @ B
    ang = math.acos(min(1.0, max(-1.0, (np.trace(D) - 1.0) / 2.0)))
    if ang < 1e-9:
        return A
    ax = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
    n = np.linalg.norm(ax)
    if n < 1e-9:  # half a turn: no single way round, switch in the middle
        return A if w < 0.5 else B
    x, y, z = ax / n
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    a = w * ang
    return A @ (np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * K @ K)


def _ease(w: float) -> float:
    w = min(1.0, max(0.0, w))
    return w * w * (3.0 - 2.0 * w)


def _smooth_root(c, fr: np.ndarray, root: np.ndarray) -> np.ndarray:
    """(N, 4) the body's path over a live span: through both keys, without the corners straight lines have there. It
    comes to rest at a key where the path turns back and at the first and last keys; elsewhere it passes through at the
    speed its neighbours give."""
    keys = sorted(k.time * c.fps for k in c.keys)
    a, b = float(fr[0]), float(fr[-1])
    before, after = [k for k in keys if k < a - 1e-3], [k for k in keys if k > b + 1e-3]
    from ..solvers.character import base_root_at

    def at(f):
        return np.array(base_root_at(c, f / c.fps) or (0.0,) * 4, float)

    ra, rb = root[0], root[-1]

    def speed(f0, r0, f1, r1, f2, r2):
        s0, s1 = (r1 - r0) / (f1 - f0), (r2 - r1) / (f2 - f1)
        same = s0 * s1 > 0
        v = (r2 - r0) / (f2 - f0)
        top = 3.0 * np.minimum(np.abs(s0), np.abs(s1))  # no overshoot (Fritsch-Carlson)
        return np.where(same, np.clip(v, -top, top), 0.0)

    va = speed(before[-1], at(before[-1]), a, ra, b, rb) if before else np.zeros(4)
    vb = speed(a, ra, b, rb, after[0], at(after[0])) if after else np.zeros(4)
    h = b - a
    u = ((fr - a) / h)[:, None]
    return ((2 * u**3 - 3 * u**2 + 1) * ra + (u**3 - 2 * u**2 + u) * h * va
            + (3 * u**2 - 2 * u**3) * rb + (u**3 - u**2) * h * vb)  # fmt: skip


def inbetween(c, span: dict, lim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The frames of a live span: (frames, q, root). Its two ends are exactly the keys' own pose. Only what goes into
    a span decides what comes out, so an edit works out again just the spans its poses reach."""
    fr = frame_range(c, span["start"], span["end"])
    tr = sample(c, fr, lim, base=True)
    Q, R = tr.q.copy(), _smooth_root(c, fr, tr.root)
    said = {x["joint"]: x["state"] for x in c.contacts
            if x["start"] <= span["start"] and x["end"] >= span["end"] and x["joint"] in lim.sk.joints}  # fmt: skip
    part = tuple(sorted((x["joint"], x["state"], x["start"], x["end"]) for x in c.contacts if x["joint"] in lim.sk.joints
                        and x["joint"] not in said and x["start"] < span["end"] and x["end"] > span["start"]))  # fmt: skip
    poses = hashlib.sha1(b"".join(np.ascontiguousarray(x).tobytes() for x in (fr, Q, R))).digest()
    key = (*_body_of(c, lim), float(c.fps), tuple(sorted(said.items())), part, poses)
    with _LIVE_LOCK:
        Q, R = _kept(_SOLVED, key, lambda: _solve_span(c, lim, fr, Q, R, said, part))
    return fr, Q, R


def plant(c, lim, f: float, a, b, q: np.ndarray, root: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The pose (``q``, ``root``) at frame ``f`` with every foot that stands in the same spot at the keys on either side,
    ``a`` and ``b`` (each (frame, q, root)), put back there; contacts marked free are let go."""
    from .core.rig import fullbody as FB

    ends = track(lim, np.array([a[0], b[0]]), c.fps, np.stack([a[1], b[1]]), np.stack([a[2], b[2]]))
    floor, height = floor_of(lim, ends), float(np.ptp(lim.bind[:, 2, 3])) or 1.0
    free = {x["joint"] for x in c.contacts if x["state"] == "free" and x["start"] - 1e-6 <= f <= x["end"] + 1e-6}
    back, pins = turn(-root[3]), []
    for foot in feet(lim):
        j = lim.sk.index(foot.joint)
        low = (_clearance(lim, ends, foot).min(1) - floor <= 0.03 * height).all()
        if low and foot.joint not in free and np.linalg.norm(ends.joints[1, j] - ends.joints[0, j]) <= SAME_SPOT:
            at = back @ (ends.joints[0, j] - root[:3])
            pins.append(FB.Pin(foot.joint, tuple(at), back @ _slerp(ends.turns[0, j], ends.turns[1, j], 0.5)))
    if not pins:
        return q, root
    r = FB.drag(lim, q, None, pins=pins, balance=False)
    return r.q, root + [*(turn(root[3]) @ r.shift), 0.0]


def _solve_span(c, lim, fr, Q, R, said: dict, part: tuple = ()) -> tuple[np.ndarray, np.ndarray]:
    """The poses ``Q`` and path ``R`` with the feet that stand at both ends held or stepping, inside the limits. ``part``:
    (joint, state, start, end) said about some of the frames only."""
    from .core.rig import fullbody as FB

    ends = track(lim, fr[[0, -1]], c.fps, Q[[0, -1]], R[[0, -1]])
    floor = floor_of(lim, ends)
    height = float(np.ptp(lim.bind[:, 2, 3])) or 1.0
    standing = {f.joint for f in feet(lim) if (_clearance(lim, ends, f).min(1) - floor <= 0.03 * height).all()}
    held = sorted((standing | {j for j, s in said.items() if s == "hold"}) - {j for j, s in said.items() if s == "free"},
                  key=lim.sk.index)  # fmt: skip
    if not (held or part) or len(fr) < 3:
        return Q, R
    ball = {f.joint: f.ids[1] for f in feet(lim) if len(f.ids) > 2}
    move = np.linalg.norm(ends.joints[1] - ends.joints[0], axis=1)
    # a heel that lifts between the keys is no step: the ball of that foot is what stays
    held = [lim.sk.joints[ball[j]] if j in ball and move[ball[j]] < 0.5 * move[lim.sk.index(j)] else j for j in held]
    at = {j: (ends.joints[0, lim.sk.index(j)], ends.joints[1, lim.sk.index(j)],
              ends.turns[0, lim.sk.index(j)], ends.turns[1, lim.sk.index(j)]) for j in held}  # fmt: skip
    movers = [j for j in held if np.linalg.norm(at[j][1] - at[j][0]) > SAME_SPOT]
    # feet take their steps in turn; four or more go in pairs, opposite corners together
    groups = [movers] if len(movers) < 2 else [movers[::2], movers[1::2]]
    window = {j: (i / len(groups), (i + 1) / len(groups)) for i, g in enumerate(groups) for j in g}
    paths: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # {joint: (N, 3) places, (N, 3, 3) turns}
    for j in held:
        pa, pb, Ra, Rb = at[j]
        P, T = np.zeros((len(fr), 3)), np.zeros((len(fr), 3, 3))
        for n, w in enumerate((fr - fr[0]) / (fr[-1] - fr[0])):
            a, b = window.get(j, (0.0, 1.0))
            u = min(1.0, max(0.0, (w - a) / (b - a)))
            s = _ease((u - STEP_CLEAR) / (1.0 - 2.0 * STEP_CLEAR)) if j in window else _ease(u)
            p = pa + s * (pb - pa)
            if j in window:
                d = float(np.linalg.norm(pb - pa))
                p = p + [0.0, 0.0, min(max(STEP_LIFT * d, STEP_LIFT_MIN), STEP_LIFT_MAX) * math.sin(math.pi * u) ** 0.75]
            P[n], T[n] = p, _slerp(Ra, Rb, s)
        paths[j] = P, T
    if part:
        _said_in_part(lim, fr, track(lim, fr, c.fps, Q, R), part, paths, ball)
    for n in range(1, len(fr) - 1):
        back = turn(-R[n, 3])
        pins = [FB.Pin(j, tuple(back @ (P[n] - R[n, :3])), back @ T[n]) for j, (P, T) in paths.items()]
        r = FB.drag(lim, Q[n], None, pins=pins, balance=False)
        if r.pin_error > FB.PIN_TOL:  # a joint in the way: let the heels up before letting the feet slide
            free = FB._heels_free(lim, Q[n], pins)
            r2 = FB.drag(lim, Q[n], None, pins=free, balance=False) if free else r
            r = r2 if r2.pin_error < r.pin_error else r
        Q[n] = r.q
        R[n, :3] += turn(R[n, 3]) @ r.shift
    return Q, R


def _said_in_part(lim, fr, raw: Track, part: tuple, paths: dict, ball: dict) -> None:
    """Bend the ``paths`` of a span to what was said about some of its frames: a held joint stays where it is when the
    hold begins (or where the key after it has it, when the hold runs on to that key) and joins its path again by the end
    of the span; a joint let go leaves its path for where the keys alone have it, and comes back."""
    t0, t1 = float(fr[0]), float(fr[-1])
    for joint, state, start, end in part:
        name = next((p for p in (joint, lim.sk.joints[ball[joint]] if joint in ball else joint) if p in paths), joint)
        j = lim.sk.index(name)
        if name not in paths:
            if state == "free":
                continue
            paths[name] = raw.joints[:, j].copy(), raw.turns[:, j].copy()
        P, T = paths[name]
        a, b = max(start, t0), min(end, t1)
        on = np.flatnonzero((fr >= a - 1e-6) & (fr <= b + 1e-6))
        if not len(on):
            continue
        if state == "free":
            for n in on:
                w = math.sin(math.pi * (fr[n] - a) / max(b - a, 1e-6)) ** 2
                P[n], T[n] = P[n] + w * (raw.joints[n, j] - P[n]), _slerp(T[n], raw.turns[n, j], w)
            continue
        stay = len(fr) - 1 if end >= t1 - 1e-6 else int(on[0])
        P0, T0, first, last = P[stay].copy(), T[stay].copy(), P[on[0]].copy(), P[on[-1]].copy()
        for n in range(1, len(fr) - 1):
            if n < on[0] and stay != on[0]:  # on its way to where it will be held
                w = _ease((fr[n] - t0) / (fr[on[0]] - t0))
                P[n], T[n] = P[n] + w * (P0 - first), _slerp(T[n], T0, w)
            elif on[0] <= n <= on[-1]:
                P[n], T[n] = P0, T0
            elif n > on[-1]:
                w = 1.0 - _ease((fr[n] - fr[on[-1]]) / (t1 - fr[on[-1]]))
                P[n], T[n] = P[n] + w * (P0 - last), _slerp(T[n], T0, w)


# ------------------------------------------------------------------ the physics ghost
@dataclass
class Ghost:
    track: Track  # the motion as it plays
    q: np.ndarray  # (N, D) the ghost's poses
    root: np.ndarray  # (N, 4)
    com: np.ndarray  # (N, 3) where its centre of mass goes
    off: np.ndarray  # (N,) metres between the motion and the ghost
    spans: list[dict] = field(default_factory=list)  # {start, end, kind "air" | "ground", state "ok" | "off" | "open"}
    contacts: dict[str, np.ndarray] = field(default_factory=dict)


def ghost(c, start=None, end=None, lim=None, poses: bool = True) -> Ghost:
    """Where the weight would go. ``poses`` False works out only the paths and the states (quick, for the bar)."""
    lim = _limits(c) if lim is None else lim
    tr = sample(c, whole_frames(c, start, end), lim)
    stand = contacts_of(c, lim, tr)
    air = [(a, b) for a, b in runs(airborne(c, lim, tr, stand)) if b - a + 1 >= FLIGHT_MIN]
    N, dt = len(tr.frames), float(tr.frames[1] - tr.frames[0]) / tr.fps
    shift = np.zeros((N, 3))
    spans = []
    flying = np.zeros(N, bool)
    for a, b in air:
        flying[a : b + 1] = True
        i, j = a - 1, b + 1
        d = {"start": float(tr.frames[a]), "end": float(tr.frames[b]), "kind": "air"}
        if i < 0 or j >= N:  # the take-off or the landing is outside: no path to hold it to
            spans.append({**d, "state": "open", "off": 0.0})
            continue
        s = (np.arange(i, j + 1) - i) * dt
        T = s[-1]
        path = tr.com[i] + (tr.com[j] - tr.com[i]) * (s / T)[:, None]
        path[:, 2] += 0.5 * G * s * (T - s)
        shift[i : j + 1] = path - tr.com[i : j + 1]
        worst = float(np.max(np.linalg.norm(shift[i : j + 1], axis=1)))
        spans.append({**d, "state": "off" if worst > OFF_FLIGHT else "ok", "off": worst})
    floor = floor_of(lim, tr, c)
    for a, b in runs(~flying):
        e = _balance(lim, tr, stand, a, b, floor, dt)
        worst = float(np.linalg.norm(e, axis=1).max())
        fixed = _carried(e, tr.com[a : b + 1, 2] - floor, dt, a > 0, b < N - 1) if worst > OFF_BALANCE else 0.0 * e
        shift[a : b + 1, :2] += fixed
        spans.append({"start": float(tr.frames[a]), "end": float(tr.frames[b]), "kind": "ground",
                      "state": "off" if worst > OFF_BALANCE else "ok", "off": worst})  # fmt: skip
    spans.sort(key=lambda x: x["start"])
    g = Ghost(tr, tr.q.copy(), tr.root.copy(), tr.com + shift, np.linalg.norm(shift, axis=1), spans, stand)
    if poses:
        for n in np.flatnonzero(g.off > TOUCH):
            g.q[n], g.root[n] = ghost_pose(g, int(n), lim, after=bool(n > 0 and g.off[int(n) - 1] > TOUCH))
        _calm(g, lim)
    return g


def _calm(g: Ghost, lim) -> None:
    """Even out what the ghost changes from frame to frame on the ground (each frame was worked out by itself, and a
    leg has more than one way to reach its foot), then put the standing feet back on their spots."""
    from .core.rig import fullbody as FB

    dq, dr = g.q - g.track.q, g.root[:, :3] - g.track.root[:, :3]
    fr = g.track.frames
    for x in g.spans:
        i = np.flatnonzero((fr >= x["start"]) & (fr <= x["end"]))
        if x["kind"] != "ground" or len(i) < 3 or g.off[i].max() <= TOUCH:
            continue
        for d in (dq, dr):
            pad = np.pad(d[i], ((len(CALM) // 2,) * 2, (0, 0)), mode="edge")
            d[i] = sum(w * pad[k : k + len(i)] for k, w in enumerate(CALM))
        for n in i:
            q, root = g.track.q[n] + dq[n], g.track.root[n]
            pins = [FB.pin_here(lim, g.track.q[n], j) for j, m in g.contacts.items() if m[n]]
            shift = turn(-root[3]) @ dr[n]
            if pins:  # as seen from the moved body, so putting the feet back does not undo the move
                pins = [dataclasses.replace(p, point=tuple(np.asarray(p.point) - shift)) for p in pins]
                r = FB.drag(lim, q, None, pins=pins, balance=False, iters=GHOST_ITERS)
                q, shift = r.q, shift + r.shift
            elif not lim.allowed(q):
                q = np.asarray(lim.project(q), float).reshape(-1)
            g.q[n] = q
            g.root[n, :3] = root[:3] + turn(root[3]) @ shift


def ghost_pose(g: Ghost, n: int, lim, after: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(q, root) of the ghost at its frame ``n``: the motion's pose with its weight where it would go, the feet kept
    where the motion has them. ``after``: lean on from the ghost's pose a frame earlier, so the frames stay together."""
    from .core.rig import fullbody as FB

    q, root = g.track.q[n], g.track.root[n].copy()
    if g.off[n] <= TOUCH:
        return q, root
    f = g.track.frames[n]
    if any(x["kind"] == "air" and x["start"] <= f <= x["end"] for x in g.spans):
        root[:3] += g.com[n] - g.track.com[n]
        return q, root
    # a foot on its way to the next step keeps its path too: let go, it would swing with the hips and snap back
    on = {f.joint for f in feet(lim)} | {j for j, m in g.contacts.items() if m[n]}
    pins = [FB.pin_here(lim, q, j) for j in sorted(on, key=lim.sk.index)]
    stands = {j for j, m in g.contacts.items() if m[n]}
    pins = [p if p.joint in stands else dataclasses.replace(p, facing=None) for p in pins]
    by = g.com[n] - g.track.com[n]  # no body on its feet leans further than this: a wilder ask shows as far as it goes
    by = by * min(1.0, LEAN_MOST * (float(np.ptp(lim.bind[:, 2, 3])) or 1.0) / float(g.off[n]))
    com = turn(-root[3]) @ (g.track.com[n] + by - root[:3])
    q0, start = q, None
    if after:
        q0 = q + g.q[n - 1] - g.track.q[n - 1]
        start = turn(-root[3]) @ (g.root[n - 1, :3] - g.track.root[n - 1, :3])
    r = FB.drag(lim, q0, None, pins=pins, com=com, home=q, start=start, tol=TOUCH, settle=SETTLE, iters=GHOST_ITERS)
    root[:3] += turn(root[3]) @ r.shift
    return r.q, root


def _balance(lim, tr: Track, stand: dict, a: int, b: int, floor: float, dt: float) -> np.ndarray:
    """(n, 2) how far outside the standing feet the ground's push would have to come from, per frame."""
    from .core.rig import fullbody as FB

    com = tr.com[a : b + 1]
    n = len(com)
    acc = np.zeros((n, 3))
    if n >= 3:
        acc[1:-1] = (com[2:] - 2.0 * com[1:-1] + com[:-2]) / dt**2
        acc[0], acc[-1] = acc[1], acc[-2]
    if n >= 5:  # the push the body feels, not the noise of single frames
        pad = np.concatenate([acc[:1], acc, acc[-1:]])
        acc = 0.25 * pad[:-2] + 0.5 * pad[1:-1] + 0.25 * pad[2:]
    out = np.zeros((n, 2))
    by = {f.joint: f.ids for f in feet(lim)}
    for i in range(n):
        ids = [k for j, m in stand.items() if m[a + i] for k in by.get(j, [lim.sk.index(j)])]
        if not ids:
            continue
        poly = FB.hull(tr.joints[a + i, ids, :2])
        push = com[i, :2] - (com[i, 2] - floor) * acc[i, :2] / max(G + acc[i, 2], 0.3 * G)
        out[i] = FB.nearest_support(poly, push) - push
    return out


def _carried(e: np.ndarray, height: np.ndarray, dt: float, before: bool, after: bool) -> np.ndarray:
    """How far the centre of mass has to move for the push to move by ``e``: the push leads the weight by
    ``height / g`` times its acceleration, so the shift ``d`` solves ``d - height / g * d'' = e``. Moving the weight by
    ``e`` itself would only add new accelerations. Nothing moves at a take-off or a landing (``before``, ``after``);
    at the ends of the motion the shift is held."""
    n = len(e)
    k = np.maximum(height, 0.05) / (G * dt * dt)
    A = np.diag(1.0 + 2.0 * k)
    i = np.arange(n - 1)
    A[i, i + 1] = -k[:-1]
    A[i + 1, i] = -k[1:]
    rhs = e.copy()
    for end, fixed in ((0, before), (n - 1, after)):
        if fixed:
            A[end] = 0.0
            A[end, end], rhs[end] = 1.0, 0.0
        else:
            A[end, end] -= k[end]
    return np.linalg.solve(A, rhs)


def ghost_layer(c, start=None, end=None, weight: float = 1.0, lim=None) -> tuple[dict | None, Ghost]:
    """The ghost as an additive layer over everything else that plays (None: nothing to correct)."""
    from .core.rig import control

    lim = _limits(c) if lim is None else lim
    under = dataclasses.replace(c, layers=[ly for ly in c.layers if ly["name"] != PHYSICS])
    g = ghost(under, start, end, lim)
    ch: dict[str, np.ndarray] = {}
    moved = g.root[:, :3] - g.track.root[:, :3]
    for i in range(3):
        if np.abs(moved[:, i]).max() > 1e-7:
            ch[f"root.{ROOT[i]}"] = moved[:, i]
    ea, eb = control.euler_of_many(lim, g.track.q), control.euler_of_many(lim, g.q)
    zero = [0.0, 0.0, 0.0]
    for j in sorted({j for e in (*ea, *eb) for j in e}):
        d = np.array([np.subtract(y.get(j, zero), x.get(j, zero)) for x, y in zip(ea, eb, strict=True)])
        d = (d + 180.0) % 360.0 - 180.0
        for i in range(3):
            if np.abs(d[:, i]).max() > 1e-6:
                ch[f"{j}.{EULER[i]}"] = d[:, i]
    if not ch:
        return None, g
    fr = g.track.frames
    old = next((ly for ly in c.layers if ly["name"] == PHYSICS and not ly.get("mute")), None)
    ends = [*(k.time * c.fps for k in c.keys), *(AL.reach(c.layers) or ())]
    u = np.ones(len(fr))  # a part of the motion: the correction fades out where the rest goes on without it
    if fr[0] > min(ends, default=fr[0]) + 1e-3:
        u = np.minimum(u, [_ease((f - fr[0]) / FADE) for f in fr])
    if fr[-1] < max(ends, default=fr[-1]) - 1e-3:
        u = np.minimum(u, [_ease((fr[-1] - f) / FADE) for f in fr])
    channels = {}
    keep = float(old["weight"]) / weight if old is not None and weight > 0.0 and (u < 1.0).any() else 0.0
    for p in sorted({*ch, *(old["channels"] if old is not None and keep else ())}):
        vs, rest = u * ch.get(p, np.zeros(len(fr))), []
        if old is not None and keep and p in old["channels"]:  # what was accepted elsewhere before stays
            was = old["channels"][p]
            vs = vs + (1.0 - u) * keep * np.array([float(C.sample(was, float(f))[0]) for f in fr])
            rest = [[K.frame(k), keep * K.value(k), "linear"] for k in C.channel_parts(was)[0]
                    if not fr[0] - 1e-3 <= K.frame(k) <= fr[-1] + 1e-3]  # fmt: skip
        channels[p] = sorted([*rest, *([float(f), float(v), "linear"] for f, v in zip(fr, vs, strict=True))])
    return {"name": PHYSICS, "mode": "add", "weight": float(weight), "mute": False, "channels": channels}, g


# ------------------------------------------------------------------ scores
def score(c, start=None, end=None, lim=None) -> dict:
    """Numbers to judge a motion by; lower is better for all of them."""
    lim = _limits(c) if lim is None else lim
    g = ghost(c, start, end, lim, poses=False)
    tr = g.track
    slide = {}
    for f in feet(lim):
        worst = 0.0
        for a, b in runs(g.contacts[f.joint]):
            # the part of the foot that moves least is the part it stands on (a heel may lift)
            p = tr.joints[a : b + 1][:, f.ids, :2]
            worst = max(worst, float(np.linalg.norm(p - p[:1], axis=2).max(0).min()))
        slide[f.joint] = round(worst * 1000.0, 2)
    dt = float(tr.frames[1] - tr.frames[0]) / tr.fps
    jerk = np.diff(tr.com, 3, axis=0) / dt**3 if len(tr.com) > 3 else np.zeros((1, 3))
    over = np.asarray(lim.values(tr.q)).max(1)
    worst = {k: max((s["off"] for s in g.spans if s["kind"] == k and s["state"] != "open"), default=0.0)
             for k in ("air", "ground")}  # fmt: skip
    return {"frames": [float(tr.frames[0]), float(tr.frames[-1])], "foot_slide_mm": slide,
            "worst_slide_mm": max(slide.values(), default=0.0), "flight_error_cm": round(worst["air"] * 100.0, 2),
            "balance_error_cm": round(worst["ground"] * 100.0, 2), "limit_breaks": int((over > 1.0 + 1e-4).sum()),
            "jerk": round(float(np.sqrt((jerk**2).sum(1).mean())), 2),
            "contacts": {j: [[float(tr.frames[a]), float(tr.frames[b])] for a, b in runs(m)] for j, m in
                         g.contacts.items()}, "spans": g.spans}  # fmt: skip
