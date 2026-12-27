# SPDX-License-Identifier: GPL-3.0-or-later
"""Arms and legs led by their hand or foot (IK) or by their joints (FK), docs/POSING.md "Hand or joints".

Every key holds a whole pose, so both ways play exactly the keys at the keys and switching never moves anything at the frame it is done.
They differ in what happens when the body moves and between the keys. Led by its joints, each joint turns from its key to the next: the
hand swings in an arc on the body it hangs from. Led by its hand, the hand goes straight from where the one key has it to where the next
has it, with the way it faces, and stays where it is while the body moves: a hand on a table, a foot on a pedal. The elbow or knee
points at its aim meanwhile, which goes from key to key the same way.

``ik:l_arm`` (a character channel, 0 to 1) says how much of each there is. What a led hand goes along with is in ``Character.rig["limbs"]``
(rig_settings.py): the world, a part of the body, the other hand, or an object of the scene."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .core.rig.fullbody import _forward
from .rig_settings import OBJECT, aim_of, follow_at, limbs

CHANNEL = "ik:"
SNAP = 1e-3  # frames
_ENDS: OrderedDict = OrderedDict()  # (body, keys, limb, key frame) -> where the hand or foot is there, how it faces, where the elbow points
KEPT = 1024
STRAIGHT = 0.06  # an elbow this far off the line from shoulder to hand (of the limb's length) or less asks its hinge which way it points
HINGE = 0.05
CLOSE = 1e-9  # squared metres: 0.03 mm
AIMS = 0.1  # metres that an elbow a radian off its aim counts as


def led_at(c, limb: str, f: float) -> float:
    """How much ``limb`` is led by its hand or foot at character frame ``f``: 0 by its joints, 1 by its hand."""
    from ..anim.curve import value_at
    from .drivers import value

    v = value(c, CHANNEL + limb, f)
    if v is None:
        ch = c.channels.get(CHANNEL + limb)
        v = float(value_at(ch, f)) if ch else 0.0
    return min(max(v, 0.0), 1.0)


def ever_led(c) -> bool:
    from .drivers import moves

    return any(p.startswith(CHANNEL) for p in c.channels) or bool(moves(c, CHANNEL))


# -- one limb ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Limb:
    """What of a body's degrees of freedom moves one of its limbs."""

    ids: tuple[int, int, int]  # shoulder, elbow, wrist (hip, knee, ankle; an animal's hip, knee, paw)
    turn: list[int]  # the shoulder's
    hinge: int  # the elbow's, or -1
    sign: float  # which way of it bends
    along: list[int]  # what bends between the elbow and the end: an animal's raised heel or wrist
    face: int  # the joint whose turn is the way the hand or foot faces
    palm: list[int]  # what turns it without moving it: a wrist and the forearm's twist, an ankle and the joint under it
    chain: list[int]  # the joints from the root to there


def _limb_of(lim, joints) -> _Limb:
    memo = lim.__dict__.setdefault("_led", {})
    if joints not in memo:
        i, j, end = (lim.sk.index(x) for x in joints)
        _R, t, ax = _forward(lim)(np.zeros(lim.D))
        of = lambda n: [int(k) for k in np.flatnonzero(lim._dof_joint == n)]  # noqa: E731
        bone = (t[end] - t[j]) / max(float(np.linalg.norm(t[end] - t[j])), 1e-9)
        twist = [k for k in of(j) if abs(ax[k] @ bone) > 0.9]
        hinges = [k for k in of(j) if k not in twist]
        hinge = max(hinges, key=lambda k: lim.range_hi[k] - lim.range_lo[k], default=-1)
        own, face = of(end), end
        if joints[-1].endswith("talocrural"):  # a foot's sideways joint sits right under its ankle
            for k in np.flatnonzero(np.asarray(lim.parents) == end):
                if of(k) and np.linalg.norm(t[k] - t[end]) < 0.35 * np.linalg.norm(t[end] - t[j]):
                    own, face = own + of(k), int(k)
        sign = 1.0 if hinge < 0 or lim.range_hi[hinge] >= -lim.range_lo[hinge] else -1.0
        up, along = int(lim.parents[end]), []
        while up not in (j, -1):
            along, up = [*of(up), *along], int(lim.parents[up])
        memo[joints] = _Limb((i, j, end), of(i), hinge, sign, along, face, [*twist, *own], sorted({face, *(int(k) for k in lim._anc[face])}))
    return memo[joints]


def _unit(v) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _bend(L: _Limb, t, ax) -> tuple[np.ndarray, np.ndarray]:
    s, e, h = (t[i] for i in L.ids)
    way = _unit(h - s)
    off = (e - s) / max(float(np.linalg.norm(e - s) + np.linalg.norm(h - e)), 1e-9)
    off = off - way * (off @ way)
    if L.hinge >= 0 and (straight := 1.0 - float(np.linalg.norm(off)) / STRAIGHT) > 0:
        goes = _unit(np.cross(L.sign * ax[L.hinge], h - e))  # where bending takes the hand: the elbow points the other way
        off = off - HINGE * straight * (goes - way * (goes @ way))
    return _unit(off), way


def bend(lim, q, joints) -> tuple[np.ndarray, np.ndarray]:
    """(the way the elbow or knee points, square to the limb; the limb's own direction), unit vectors in the skeleton's space. A straight
    limb points where its hinge would take it."""
    _R, t, ax = _forward(lim)(q)
    return _bend(_limb_of(lim, joints), t, ax)


def aim_point(lim, q, joints, far: float) -> np.ndarray:
    """Where the aim of the elbow or knee sits: ``far`` forearms out from it, the way it points (skeleton space)."""
    _R, t, ax = _forward(lim)(q)
    L = _limb_of(lim, joints)
    e, h = t[L.ids[1]], t[L.ids[2]]
    return e + _bend(L, t, ax)[0] * far * float(np.linalg.norm(h - e))


def hand_at(lim, q, joints) -> np.ndarray:
    """(4, 4) where a limb's hand or foot is and how it faces, in the skeleton's space."""
    R, t, _ax = _forward(lim)(q)
    L = _limb_of(lim, joints)
    return _rigid(R[L.face], t[L.ids[2]])


def aimed(lim, q, joints, point) -> tuple[np.ndarray, float]:
    """(``q`` with its elbow or knee pointing at ``point`` and the hand or foot where and as it was; how many forearms out that is)."""
    E = hand_at(lim, q, joints)
    q = reach(lim, q, joints, E[:3, 3], E[:3, :3], point)
    L = _limb_of(lim, joints)
    _R, t, ax = _forward(lim)(q)
    _s, e, h = (t[i] for i in L.ids)
    return q, float(np.clip((np.asarray(point, float) - e) @ _bend(L, t, ax)[0] / max(float(np.linalg.norm(h - e)), 1e-9), 0.05, 20.0))


def reach(lim, q, joints, to, facing=None, aim=None) -> np.ndarray:
    """``q`` with a limb's end at ``to``, turned as ``facing`` (3x3), its elbow or knee pointing at ``aim``, all in the skeleton's space;
    out of reach, as near as the straight limb gets. Inside the ranges of its joints, or as far past them as ``q`` already is."""
    from .controls import _vector

    q, to, fk = np.array(q, float), np.asarray(to, float), _forward(lim)
    L = _limb_of(lim, joints)
    i, _j, _end = L.ids
    ks = [*L.turn, *([L.hinge] if L.hinge >= 0 else []), *L.along]
    lo, hi = np.minimum(lim.range_lo, q), np.maximum(lim.range_hi, q)
    _R, t, ax = fk(q, L.chain)
    s, e, h = (t[x] for x in L.ids)
    a, b = float(np.linalg.norm(e - s)), float(np.linalg.norm(h - e))
    if L.hinge >= 0:  # bent as much as the distance asks for, to begin with
        far = float(np.clip(np.linalg.norm(to - s), abs(a - b) + 1e-3, a + b - 1e-4))
        now = np.arccos(np.clip((e - s) @ (h - e) / (a * b), -1, 1))
        now *= np.sign(L.sign * ax[L.hinge] @ np.cross(e - s, h - e)) or 1.0  # a straight leg's knee may lie behind its line
        want = np.arccos(np.clip((far * far - a * a - b * b) / (2 * a * b), -1, 1))
        q[L.hinge] = np.clip(q[L.hinge] + L.sign * np.degrees(want - now), lo[L.hinge], hi[L.hinge])
    turned = facing is not None and bool(L.along)  # with a joint more than it takes, the whole leg sees to it that the paw stays flat
    lever = 0.25 * (a + b)

    def off(q, aim):
        R, t, ax = fk(q, L.chain)
        s, h = t[i], t[L.ids[2]]
        r, J = to - h, np.array([np.cross(ax[k], h - t[int(lim._dof_joint[k])]) for k in ks]).T
        if aim is not None:
            d, way = _bend(L, t, ax)
            p = aim - s - way * ((aim - s) @ way)
            if np.linalg.norm(p) > 1e-4:  # on the line itself it says nothing
                r = np.r_[r, AIMS * np.arctan2(np.cross(d, p) @ way, d @ p)]
                J = np.vstack([J, [AIMS * (ax[k] @ way) if k in L.turn else 0.0 for k in ks]])
        if turned:
            r = np.r_[r, lever * _vector(np.asarray(facing) @ R[L.face].T)]
            J = np.vstack([J, lever * ax[ks].T])
        return r, J

    def go(q, aim):
        r, J = off(q, aim)
        damp = 1e-4
        for _ in range(40):
            size = float(r @ r)
            if size < CLOSE:
                break
            free, step = np.ones(len(ks), bool), np.zeros(len(ks))
            for _again in range(3):  # what is at the end of its range and pushed on sits this step out
                A = J[:, free]
                step[:] = 0.0
                step[free] = np.degrees(np.linalg.solve(A.T @ A + damp * np.eye(A.shape[1]), A.T @ r))
                out = free & (((q[ks] >= hi[ks] - 1e-9) & (step > 0)) | ((q[ks] <= lo[ks] + 1e-9) & (step < 0)))
                if not out.any() or out.sum() == free.sum():
                    break
                free &= ~out
            new = q.copy()
            new[ks] = np.clip(q[ks] + np.clip(step, -30, 30), lo[ks], hi[ks])
            r1, J1 = off(new, aim)
            if len(r1) == len(r) and float(r1 @ r1) >= size * (1 - 1e-3):
                damp *= 10.0
                if damp > 1e-1:
                    break
                continue
            q, r, J, damp = new, r1, J1, max(damp / 6, 1e-7)
        return q

    if aim is not None:
        q = go(q, np.asarray(aim, float))
    if turned:
        ks = [*ks, *(k for k in L.palm if k not in ks)]
        q = go(q, None)
        turned, ks = False, ks[: len(ks) - len(L.palm)]
    if facing is not None:  # (the forearm's twist can shift the wrist a hair)
        q = faced(lim, q, joints, facing)
    return go(q, None)  # at the end of a range the elbow gives way, not the hand


def faced(lim, q, joints, facing) -> np.ndarray:
    """``q`` with a hand or foot turned as ``facing``, as near as its joints can: it stays where it is."""
    from .controls import _vector

    L, fk = _limb_of(lim, joints), _forward(lim)
    ks, q = L.palm, np.array(q, float)
    if not ks:
        return q
    lo, hi = np.minimum(lim.range_lo[ks], q[ks]), np.maximum(lim.range_hi[ks], q[ks])
    for _ in range(12):
        R, _t, ax = fk(q, L.chain)
        w = _vector(np.asarray(facing) @ R[L.face].T)
        if np.linalg.norm(w) < 1e-5:
            break
        A = ax[ks].T
        step = np.linalg.solve(A.T @ A + 1e-3 * np.eye(len(ks)), A.T @ w)
        new = np.clip(q[ks] + np.degrees(step), lo, hi)
        if np.abs(new - q[ks]).max() < 1e-3:
            break
        q[ks] = new
    return q


# -- what a hand goes along with --------------------------------------------------------------------------------------
def _rigid(R, p) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = R, p
    return m


def _back(m) -> np.ndarray:
    return _rigid(m[:3, :3].T, -m[:3, :3].T @ m[:3, 3])


def _space(c, lim, follow: str, f: float, root, q) -> np.ndarray:
    """(4, 4) place of what is followed at character frame ``f``, in the scene less the character's position; ``root`` (4, 4) and
    pose ``q`` say how the body stands."""
    if follow.startswith(OBJECT):
        from .follow import track_at

        got = track_at(c.rig, follow[len(OBJECT) :], f, sized=False)
        got = np.eye(4) if got is None else got
        got[:3, 3] -= np.asarray(c.position, float)
        return got
    if follow in lim.sk.joints:
        R, t, _ax = _forward(lim)(q)
        j = lim.sk.index(follow)
        return root @ _rigid(R[j], t[j])
    return np.eye(4)


def _keys(c, joints) -> list[float]:
    """The frames of the keys that say something about ``joints`` (all of them for whole poses)."""
    own = [k.time * c.fps for k in c.keys if c.blend in ("limits", "euler") or any(j in k.pose for j in joints)]
    return sorted(own)


def _root(c, f: float) -> np.ndarray:
    """(4, 4) of the body at frame ``f``, before layers."""
    from ..solvers.character import root_matrix
    from .motion import played_root, without_layers

    return root_matrix(played_root(without_layers(c), f / c.fps) or (0.0,) * 4)


def _end(c, lim, limb: str, joints, f: float, follow: str):
    """(place and facing (4, 4) of the limb's end, place of its elbow's aim) as the keys have them at frame ``f``, seen from what the
    limb follows."""
    import json

    from ..solvers.character import base_pose_at, pose_dofs
    from .motion import _body_of, version

    far = aim_of(c.rig, limb)
    track = c.rig.get("tracks", {}).get(follow[len(OBJECT) :], ()) if follow.startswith(OBJECT) else ()
    seen = json.dumps(track[min(int(f), len(track) - 1) :][:2]) if track else ""  # past its end it stays where it was last
    key = (_body_of(c, lim), version(c), c.blend, limb, round(f, 4), follow, far, seen, tuple(c.position) if seen else ())
    got = _ENDS.pop(key, None)
    if got is None:
        q = np.asarray(pose_dofs(lim, base_pose_at(c, f / c.fps, lim)), float).reshape(-1)
        root = _root(c, f)
        S = _back(_space(c, lim, follow, f, root, q)) @ root
        got = S @ hand_at(lim, q, joints), S[:3, :3] @ aim_point(lim, q, joints, far) + S[:3, 3]
    _ENDS[key] = got
    while len(_ENDS) > KEPT:
        _ENDS.popitem(last=False)
    return got


def in_turn(rig: dict, lim, f: float) -> list[tuple[str, tuple[str, str, str], str]]:
    """(limb, its joints, what it follows at ``f``), one that follows the other's hand after it."""
    rows = [(limb, js, follow_at(rig, limb, f)) for limb, js in limbs(lim).items()]
    ends = {js[-1] for _l, js, _w in rows}
    return sorted(rows, key=lambda r: r[2] in ends)


def _on_its_way(c, lim, limb: str, joints, f: float, q, root):
    """(place and facing (4, 4) of a led limb's end, place of its elbow's aim) between the keys, in the skeleton's space with the body at
    ``root`` (4, 4) in pose ``q`` (a function that gives it); None where the keys' own pose says it all."""
    from .motion import _ease, _slerp

    frames = _keys(c, joints)
    before, after = [x for x in frames if x < f - SNAP], [x for x in frames if x > f + SNAP]
    if any(abs(x - f) <= SNAP for x in frames) or not frames:
        return None
    a = before[-1] if before else after[0]
    b = after[0] if after else a
    follow = follow_at(c.rig, limb, a)
    if a == b and not follow.startswith(OBJECT):
        return None  # past the keys the body stands still, and so does all of it
    (Ea, pa), (Eb, pb) = _end(c, lim, limb, joints, a, follow), _end(c, lim, limb, joints, b, follow)
    w = _ease((f - a) / (b - a)) if b > a else 0.0
    S = _back(root) @ _space(c, lim, follow, f, root, q())
    E = S @ _rigid(_slerp(Ea[:3, :3], Eb[:3, :3], w), (1.0 - w) * Ea[:3, 3] + w * Eb[:3, 3])
    return E, S[:3, :3] @ ((1.0 - w) * pa + w * pb) + S[:3, 3]


def goal_at(c, lim, limb: str, f: float) -> np.ndarray | None:
    """Where in the scene a led hand or foot wants to be at frame ``f``, whether the limb gets there or not; None at the keys."""
    from ..solvers.character import base_pose_at, pose_dofs

    root = _root(c, f)
    q = lambda: np.asarray(pose_dofs(lim, base_pose_at(c, f / c.fps, lim)), float).reshape(-1)  # noqa: E731
    got = _on_its_way(c, lim, limb, limbs(lim)[limb], f, q, root)
    return None if got is None else (root @ got[0])[:3, 3] + np.asarray(c.position, float)


def carried(c, f: float, lim, euler: dict) -> dict:
    """``euler`` (what plays at frame ``f``) with every limb that is led by its hand or foot on its way there."""
    from ..solvers.character import pose_dofs
    from .core.rig import control

    q, moved, root = None, [], None
    whole = lambda: q if q is not None else np.asarray(pose_dofs(lim, euler), float).reshape(-1)  # noqa: E731
    for limb, joints, _now in in_turn(c.rig, lim, f):
        led = led_at(c, limb, f)
        if led <= 0.0:
            continue
        root = _root(c, f) if root is None else root
        got = _on_its_way(c, lim, limb, joints, f, whole, root)
        if got is None:
            continue
        q, (E, aim) = whole(), got
        q = q + led * (reach(lim, q, joints, E[:3, 3], E[:3, :3], aim) - q)
        moved += joints
    if q is None:
        return euler
    e = control.euler_of(lim, q)
    return {**euler, **{j: np.asarray(e.get(j, (0.0, 0.0, 0.0)), float) for j in moved}}


def kept(c, lim, f: float, q0, q1, root0=None, root1=None, joint: str | None = None, but=(), also=()) -> np.ndarray:
    """``q1`` with the limbs that are led by their hand or foot at frame ``f`` put back to where pose ``q0`` had them, or along with what
    they follow. ``joint``: what was turned; a limb it belongs to moves as asked. ``but``: limbs that are
    let go; ``also``: limbs held in the world though their joints lead them. The roots are [x, y, z, yaw]."""
    from ..solvers.character import root_matrix

    rows = []
    for limb, js, follow in in_turn(c.rig, lim, f):
        led = led_at(c, limb, f) >= 0.5
        follow = follow if led else ""
        moves = joint is None or below(lim, js[0], joint) or (follow in lim.sk.joints and (follow == joint or below(lim, follow, joint)))
        if (led or limb in also) and limb not in but and joint not in js and moves:
            rows.append((limb, js, follow))
    q1 = np.asarray(q1, float)
    if not rows:
        return q1
    q0 = np.asarray(q0, float)
    A, B = root_matrix(root0), root_matrix(root1 if root1 is not None else root0)
    for limb, js, follow in rows:
        M = _back(B) @ _space(c, lim, follow, f, B, q1) @ _back(_space(c, lim, follow, f, A, q0)) @ A
        E = M @ hand_at(lim, q0, js)
        aim = M[:3, :3] @ aim_point(lim, q0, js, aim_of(c.rig, limb)) + M[:3, 3]
        q1 = reach(lim, q1, js, E[:3, 3], E[:3, :3], aim)
    return q1


def below(lim, joint: str, above: str) -> bool:
    j, a = lim.sk.index(joint), lim.sk.index(above)
    while j >= 0:
        j = int(lim.parents[j])
        if j == a:
            return True
    return False


__all__ = ["CHANNEL", "aim_point", "aimed", "below", "bend", "carried", "ever_led", "faced", "hand_at", "in_turn", "kept", "led_at", "reach"]
