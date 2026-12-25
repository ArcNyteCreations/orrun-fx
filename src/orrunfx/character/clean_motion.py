# SPDX-License-Identifier: GPL-3.0-or-later
"""A captured motion made clean and easy to work on (docs/plans/motion-cleanup.md M3): without its shake, on few whole-pose keys, the
feet standing where they stood and every joint inside its limit. Frames are the character's own."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..anim import clean as CL
from . import motion as CM

FADE = 4  # frames over which a foot that is put back joins its path
FOOT = 0.004  # metres a standing foot may stray through having fewer keys
SOFT = 1.0 / 12.0  # seconds of smoothing under which a foot is seen to stand
CALM = 1.0 / 12.0  # seconds over which the hips follow feet that are put back
ROUNDS = 6  # looks for frames past a joint's limit
STAYS = 0.01  # metres: a part of a foot that moves less than this in a step stands
SURE = 3  # frames a foot stands at least


@dataclass
class Clean:
    frames: np.ndarray
    names: list[str]
    E: np.ndarray  # (N, joints, 3) degrees, R = Rz Ry Rx
    root: np.ndarray  # (N, 4)
    fit: CL.Fit | None = None  # over the columns of ``table``

    @property
    def table(self) -> np.ndarray:
        return np.hstack([self.E.reshape(len(self.E), -1), self.root])


def taken(c, lim, frames) -> Clean:
    """What the character's keys play at ``frames``, live in-betweens too, its layers left out."""
    from ..solvers.character import _dof_joint_names, pose_at, root_at

    bare = CM.without_layers(c)
    poses = [pose_at(bare, f / c.fps, lim) for f in frames]
    names = list(dict.fromkeys([*_dof_joint_names(lim), *sorted({j for p in poses for j in p})]))
    E = np.array([[np.asarray(p.get(j, (0.0, 0.0, 0.0)), float)[:3] for j in names] for p in poses])
    root = np.array([root_at(bare, f / c.fps) or (0.0,) * 4 for f in frames], float)
    return Clean(np.asarray(frames, float), names, _unflipped(E), np.c_[root[:, :3], CL.unwrap(root[:, 3])])


def _unflipped(E: np.ndarray) -> np.ndarray:
    return np.stack([CL.unflip(E[:, j]) for j in range(E.shape[1])], 1) if E.shape[1] else E


def dofs(lim, m: Clean, E=None) -> np.ndarray:
    from ..solvers.character import warm_pose_dofs

    return np.asarray(warm_pose_dofs(lim, [dict(zip(m.names, row, strict=True)) for row in (m.E if E is None else E)]), float)


def track(c, lim, m: Clean) -> CM.Track:
    return CM.track(lim, m.frames, c.fps, dofs(lim, m), m.root)


def _quats(E: np.ndarray) -> np.ndarray:
    """(N, J, 4), each the nearest way to say it to the frame before."""
    from scipy.spatial.transform import Rotation

    q = Rotation.from_euler("xyz", E.reshape(-1, 3), degrees=True).as_quat().reshape(*E.shape[:2], 4)
    turn = np.cumprod(np.where((q[1:] * q[:-1]).sum(-1) < 0.0, -1.0, 1.0), axis=0)
    q[1:] *= turn[..., None]
    return q


def _eulers(q: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return _unflipped(Rotation.from_quat(q.reshape(-1, 4)).as_euler("xyz", degrees=True).reshape(*q.shape[:2], 3))


def as_one(lim, m: Clean, strength: float = 1.5) -> Clean:
    """Without what each joint does by itself while the body moves as one (clean.together)."""
    Q = _inside(lim, CL.together(dofs(lim, m), strength))
    return _posed(lim, m, Q, m.root)


def steady(m: Clean, fps: float, method: str = "gaussian", sigma: float = 2.0, cutoff: float = 3.0, order: int = 4) -> Clean:
    """Without the shake. Turns are evened out as turns, so nothing goes wrong near a joint's awkward angles."""
    q = _quats(m.E)
    Y = np.hstack([q.reshape(len(q), -1), m.root])
    at = lambda t: np.stack([np.interp(t, m.frames, y) for y in Y.T], 1)  # noqa: E731
    span = (float(m.frames[0]), float(m.frames[-1]))
    if method == "gaussian":
        S = CL.gaussian(at, m.frames, span, sigma, max(1, int(np.ceil(3.0 * sigma))))
    else:
        S = CL.butterworth(at, m.frames, span, fps, cutoff, order)
    q = S[:, :-4].reshape(q.shape)
    q = q / np.maximum(np.linalg.norm(q, axis=2, keepdims=True), 1e-12)
    return Clean(m.frames, m.names, _eulers(q), S[:, -4:])


def _stands(c, lim, m: Clean, at: np.ndarray) -> list[tuple[int, int, int, np.ndarray]]:
    """(joint, first row, last row, where) of every part of a foot that stands: in each step the part that moves least (the toes,
    under a heel that lifts), and the others that stay as well. When is read from a softer copy of the motion, in which what is
    left of the shake makes no steps; where from the joints' own places ``at``."""
    out = []
    tr = track(c, lim, steady(m, float(c.fps), sigma=SOFT * float(c.fps)))
    on = CM.contacts_of(c, lim, tr)
    for f in CM.feet(lim):
        ids = [j for n, j in enumerate(f.ids) if all(np.linalg.norm(lim.bind[j, :3, 3] - lim.bind[k, :3, 3]) > 0.01 for k in f.ids[:n])]
        steps: list[tuple[int, int]] = []
        for a, b in CM.runs(on[f.joint]):
            if steps and a - steps[-1][1] <= FADE and np.linalg.norm(tr.joints[a, ids] - tr.joints[steps[-1][1], ids], axis=1).min() < STAYS:
                a = steps.pop()[0]  # it never left
            steps.append((a, b))
        for a, b in steps:
            if b - a + 1 < SURE:
                continue
            p = tr.joints[a : b + 1][:, ids]
            far = np.linalg.norm(p - np.median(p, axis=0), axis=2).max(0)
            out += [(j, a, b, np.median(at[a : b + 1, j], axis=0)) for j, d in zip(ids, far, strict=True) if d <= max(STAYS, far.min())]
    return out


def planted(c, lim, m: Clean) -> tuple[Clean, list]:
    """The motion with every foot that stands kept on its spot, and those stands."""
    from scipy.ndimage import gaussian_filter1d
    from splatchar.rig import fullbody as FB

    tr = track(c, lim, m)
    stands = _stands(c, lim, m, tr.joints)
    N = len(m.frames)
    goals: dict[int, dict[int, np.ndarray]] = {}  # row -> joint -> where
    for j, a, b, where in stands:
        for i in range(max(0, a - FADE), min(N, b + FADE + 1)):
            if a <= i <= b:
                goals.setdefault(i, {})[j] = where
                continue
            end = a if i < a else b
            w = 1.0 - abs(i - end) / (FADE + 1.0)
            w = w * w * (3.0 - 2.0 * w)
            goals.setdefault(i, {}).setdefault(j, tr.joints[i, j] + w * (where - tr.joints[end, j]))
    Q, root = tr.q.copy(), m.root.copy()

    def solve(i: int, hips: bool):
        back = CM.turn(-root[i, 3])
        pins = [FB.Pin(lim.sk.joints[j], tuple(back @ (p - root[i, :3]))) for j, p in goals[i].items()]
        r = FB.drag(lim, tr.q[i], None, pins=pins, balance=False, move_root=hips)
        return r.q, CM.turn(root[i, 3]) @ r.shift

    moved = np.zeros((N, 3))
    for i in goals:  # how far the hips would come along ...
        moved[i] = solve(i, True)[1]
    root[:, :3] += gaussian_filter1d(moved, CALM * float(c.fps), axis=0, mode="nearest")  # ... which they do without a jolt
    for i in goals:  # and the legs do the rest
        Q[i] = solve(i, False)[0]
    Q = _inside(lim, Q)
    return _posed(lim, m, Q, root), stands


def _posed(lim, m: Clean, Q: np.ndarray, root: np.ndarray) -> Clean:
    """``m`` with other angles of its degrees of freedom; joints that have none stay as they are."""
    from ..solvers.character import _dof_joint_names
    from .commands import _key_poses

    E = m.E.copy()
    at = [m.names.index(j) for j in _dof_joint_names(lim)]
    poses = _key_poses(lim, Q, True)
    E[:, at] = [[p[m.names[k]] for k in at] for p in poses]
    return Clean(m.frames, m.names, _unflipped(E), root)


def joined(lim, m: Clean, was: Clean, ends: tuple[bool, bool]) -> Clean:
    """``m`` going over into ``was`` at the ends that are asked for, where a motion goes on that is not cleaned up."""
    N = len(m.frames)
    i = np.arange(N)
    w = np.ones(N)
    n = min(FADE + 1, N // 2)
    if ends[0]:
        w = np.minimum(w, i / n)
    if ends[1]:
        w = np.minimum(w, (N - 1 - i) / n)
    w = w * w * (3.0 - 2.0 * w)
    q, p = _quats(m.E), _quats(was.E)
    p *= np.where((q * p).sum(-1, keepdims=True) < 0.0, -1.0, 1.0)
    q = p + w[:, None, None] * (q - p)
    E = _eulers(q / np.maximum(np.linalg.norm(q, axis=2, keepdims=True), 1e-12))
    return Clean(m.frames, m.names, E, was.root + w[:, None] * (m.root - was.root))


def _inside(lim, Q: np.ndarray) -> np.ndarray:
    off = ~np.atleast_1d(lim.allowed(Q))
    if off.any():
        Q = Q.copy()
        Q[off] = np.asarray(lim.project(Q[off]), float).reshape(-1, Q.shape[1])
    return Q


def _joints_at(lim, names: list[str], table: np.ndarray, want: list[int]) -> np.ndarray:
    """(N, len(want), 3) where joints are in the world, straight from a table of angles."""
    from splatchar.rig.control import _euler_rotations

    order, _ = lim._chain(want)
    N, col = len(table), {j: i for i, j in enumerate(names)}
    R, t = {}, {}
    for j in order:
        L = np.broadcast_to(lim.rest_local[j, :3, :3], (N, 3, 3))
        if (i := col.get(lim.sk.joints[j])) is not None:
            L = L @ _euler_rotations(table[:, 3 * i : 3 * i + 3])
        p, x = lim.parents[j], lim.rest_local[j, :3, 3]
        R[j], t[j] = (L, np.broadcast_to(x, (N, 3))) if p < 0 else (R[p] @ L, t[p] + R[p] @ x)
    Y = np.stack([CM.turn(a) for a in table[:, -1]])
    return np.stack([np.einsum("nab,nb->na", Y, t[j]) + table[:, -4:-1] for j in want], 1)


def lighter(lim, m: Clean, stands: list, allowed: float, allowed_move: float, count: int | None = None) -> Clean:
    """On few whole-pose keys: no joint further than ``allowed`` degrees and the hips no further than ``allowed_move`` metres from
    the motion on any frame, and feet that stand kept there; or at most ``count`` keys."""
    Y = m.table
    size = np.full(Y.shape[1], float(allowed))
    size[-4:-1] = float(allowed_move)
    if count is not None:
        return Clean(m.frames, m.names, m.E, m.root, CL.fewer_by_count(m.frames, Y, count, size / max(allowed, 1e-9)))
    want = sorted({j for j, *_ in stands})
    true: Any = _joints_at(lim, m.names, Y, want) if want else None
    on = np.zeros((len(Y), len(want)), bool)
    for j, a, b, _ in stands:
        on[a : b + 1, want.index(j)] = True

    def judge(now, rows):
        """Feet that stand stay, and no joint goes past its limit."""
        off = np.zeros(len(now))
        if want and on[rows].any():
            off = np.where(on[rows], np.linalg.norm(_joints_at(lim, m.names, now, want) - true[rows], axis=2) / FOOT, 0.0).max(1)
        near = np.flatnonzero(off <= 1.0)
        if len(near) == len(off):
            past = ~np.atleast_1d(lim.allowed(near_by(now[:, :-4], rows)))
            off = np.where(past, np.maximum(off, 2.0), off)
        return off

    keep: set[int] = set()
    fit = None
    near_by = _dofs_near(lim, m)
    for _ in range(ROUNDS):
        fit = CL.fewer(m.frames, Y, size, judge, sorted(keep))
        now = CL.curve_of(m.frames, fit)[:, :-4].reshape(m.E.shape)
        past = set(np.flatnonzero(~np.atleast_1d(lim.allowed(dofs(lim, m, now)))).tolist()) - keep
        if not past:
            break
        keep |= past  # (a frame just past a limit that the quick look let through)
    return Clean(m.frames, m.names, m.E, m.root, fit)


def _dofs_near(lim, m: Clean):
    """(angles (n, 3 joints), which rows) -> degrees of freedom, for angles near the motion's own: worked out along the slope there,
    a hundred times quicker than from nothing."""
    from scipy.spatial.transform import Rotation as Rot
    from splatchar.rig.control import _dof_rotations

    Q, h = dofs(lim, m), 0.01
    E = m.E.reshape(len(m.E), -1)
    slope = []  # (dof columns, angle columns, (N, dofs, 3))
    for i, name in enumerate(m.names):
        ks = np.flatnonzero(lim._dof_joint == lim.sk.index(name)) if name in lim.sk.joints else []
        if not len(ks):
            continue
        own = _dof_rotations(lim, ks, Q[:, ks])
        A = np.stack([Rot.from_matrix(_dof_rotations(lim, ks, Q[:, ks] + h * np.eye(len(ks))[k]) @ own.transpose(0, 2, 1)).as_rotvec() for k in range(len(ks))], 2)
        turn: Any = lambda e: Rot.from_euler("xyz", e, degrees=True)  # noqa: E731
        back = turn(m.E[:, i]).inv()
        B = np.stack([(turn(m.E[:, i] + h * np.eye(3)[k]) * back).as_rotvec() for k in range(3)], 2)
        slope.append((ks, np.arange(3 * i, 3 * i + 3), np.linalg.pinv(A, rcond=1e-3) @ B))

    def near_by(now, rows):
        out, d = Q[rows].copy(), now - E[rows]
        for ks, cols, J in slope:
            out[:, ks] += np.einsum("nab,nb->na", J[rows], d[:, cols])
        return out

    return near_by


def channels(m: Clean, moves: bool) -> dict[str, list]:
    """{"joint.rx": keys, ..., "root.x": ...} of a motion on few keys."""
    assert m.fit is not None
    out = {f"{j}.r{a}": CL.keys_of(m.frames, m.fit, 3 * i + k) for i, j in enumerate(m.names) for k, a in enumerate("xyz")}
    if moves:
        n = 3 * len(m.names)
        out |= {f"root.{a}": CL.keys_of(m.frames, m.fit, n + k) for k, a in enumerate(("x", "y", "z", "yaw"))}
    return out
