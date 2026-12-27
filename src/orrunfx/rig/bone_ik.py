# SPDX-License-Identifier: GPL-3.0-or-later
"""Chains of bones that reach for a target or lie along a curve: the Inverse Kinematics and Spline IK constraints
(rig/bone_constraints.py). Two bones are solved exactly, in the plane they already bend in; longer chains step by step, changing the pose
no more than it takes. Everything is in the world."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from . import bone_constraints as BC

if TYPE_CHECKING:
    from .bone_constraints import Pose

NEAR = 1e-5  # [m] a chain has arrived
BENT = math.radians(2.0)  # a straight chain starts this much bent, the way its hinge or pole says


def _turned(M: np.ndarray, R: np.ndarray, at: np.ndarray) -> np.ndarray:
    out = M.copy()
    out[:3, :3] = R @ M[:3, :3]
    out[:3, 3] = at + R @ (M[:3, 3] - at)
    return out


class Chain:
    """The bones ``ids`` (first one first) as they stand, and the point ``end`` that rides on the last."""

    def __init__(self, s: Pose, ids: list[int], tail: bool, end: np.ndarray | None = None):
        self.s, self.ids = s, ids
        self.M = [s.space @ s.matrix[k] for k in ids]
        k = ids[-1]
        self.end = (
            self.M[-1][:3, 3] + self.M[-1][:3, :3] @ (s.b.along[k] * s.b.lengths[k]) if end is None else end.copy()
        )

    def points(self) -> np.ndarray:
        return np.array([m[:3, 3] for m in self.M] + [self.end])

    def turn(self, n: int, R: np.ndarray) -> None:
        at = self.M[n][:3, 3].copy()
        for k in range(n, len(self.M)):
            self.M[k] = _turned(self.M[k], R, at)
        self.end = at + R @ (self.end - at)

    def hinge(self, n: int) -> np.ndarray | None:
        """The way bone ``n`` bends when it turns about one axis, in the world."""
        got = self.s.b.hinges.get(self.ids[n])
        if not got:
            return None
        k = self.ids[n]
        held = self.s.space @ self.s.held[k]
        return BC.unit(held[:3, :3] @ np.asarray(got[0][0], float))


def _elbow(ch: Chain, goal: np.ndarray, pole: np.ndarray | None) -> None:
    """Two bones: the one angle between them that makes the reach right, then the whole limb aimed."""
    a, b, e = ch.points()
    la, lb, far = np.linalg.norm(b - a), np.linalg.norm(e - b), np.linalg.norm(goal - a)
    n = np.cross(b - a, e - b)
    if np.linalg.norm(n) < 1e-6 * la * lb:
        h = ch.hinge(1)
        if h is None:
            to = (pole if pole is not None else a + np.array([0.0, -1.0, 0.0])) - a
            h = np.cross(to, e - a)
            if np.linalg.norm(h) < 1e-9:
                h = np.cross(np.eye(3)[int(np.argmin(np.abs(e - a)))], e - a)
        n = h
    n = BC.unit(n)
    far = min(max(far, abs(la - lb) + 1e-9), la + lb)
    want = math.acos(min(max((far * far - la * la - lb * lb) / (2 * la * lb), -1.0), 1.0))  # 0: straight
    now = math.atan2(float(np.cross(b - a, e - b) @ n), float((b - a) @ (e - b)))
    ch.turn(1, BC.about(n, want - now))
    if np.linalg.norm(goal - a) > 1e-9:
        ch.turn(0, BC.between(ch.end - a, goal - a))


def _steps(ch: Chain, goal: np.ndarray, most: int, pole: np.ndarray | None) -> None:
    """A longer chain, by damped least squares on every joint at once: the smallest change that gets there."""
    p, N = ch.points(), len(ch.M)
    root, reach = p[0], float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    if np.linalg.norm(goal - root) >= reach - 1e-9:  # out of reach: straight at it
        for n in range(N):
            q = ch.points()
            ch.turn(n, BC.between(q[n + 1] - q[n], goal - q[n]))
        return
    if np.linalg.norm(ch.end - root) > reach * (1 - 1e-6):  # straight: a chain has to be a little bent to fold
        axis = np.cross(
            (pole - root) if pole is not None else np.eye(3)[int(np.argmin(np.abs(p[-1] - root)))], p[-1] - root
        )
        for n in range(1, N):
            h = ch.hinge(n)
            ch.turn(n, BC.about(axis if h is None else h, BENT))
    soft = np.repeat([1.0 / (1.0 + 9.0 * ch.s.b.stiffness.get(k, 0.0)) for k in ch.ids], 3)
    damp = (0.02 * reach) ** 2
    for _ in range(most):
        q = ch.points()
        miss = goal - q[-1]
        far = float(np.linalg.norm(miss))
        if far < NEAR * 0.1:
            break
        J = np.zeros((3, 3 * N))
        for n in range(N):
            r = q[-1] - q[n]
            C = np.array([[0, r[2], -r[1]], [-r[2], 0, r[0]], [r[1], -r[0], 0]])
            h = ch.hinge(n) if n else None
            J[:, 3 * n : 3 * n + 3] = C if h is None else np.outer(C @ h, h)
        step = miss * min(1.0, 0.25 * reach / far)
        x = soft * (
            J.T
            @ np.linalg.solve(
                (J * soft) @ J.T + damp * min(1.0, far / (0.05 * reach)) * np.eye(3) + 1e-12 * np.eye(3), step
            )
        )
        big = float(np.abs(x).max())
        x = x * min(1.0, 0.3 / max(big, 1e-12))
        for n in range(N):
            v = x[3 * n : 3 * n + 3]
            a = float(np.linalg.norm(v))
            if a > 1e-12:
                ch.turn(n, BC.about(v / a, a))


def _to_pole(ch: Chain, pole: np.ndarray, angle: float) -> None:
    """The bend of the chain swung round to face the pole."""
    q = ch.points()
    line = ch.end - q[0]
    if np.linalg.norm(line) < 1e-9:
        return
    a = BC.unit(line)
    off = (q[1:-1] - q[0]) - np.outer((q[1:-1] - q[0]) @ a, a)
    bend = off[int(np.argmax(np.linalg.norm(off, axis=1)))]
    to = (pole - q[0]) - a * float((pole - q[0]) @ a)
    if np.linalg.norm(bend) < 1e-7 or np.linalg.norm(to) < 1e-9:
        return
    ch.turn(0, BC.about(a, math.atan2(float(np.cross(bend, to) @ a), float(bend @ to)) + math.radians(angle)))


def solve(s: Pose, i: int, c: dict) -> dict[int, np.ndarray] | None:
    """{bone: world matrix} of the chain that ends in bone ``i``, reaching for the constraint's target."""
    of = BC.of
    t = s.thing(c.get("target", ""), c.get("bone", ""))
    if t is None:
        return None
    count, tail = int(of(c, "chain")), bool(of(c, "tail"))
    ids = s.b.chain(i, count if tail or count == 0 else count + 1)
    last = s.space @ s.matrix[i]
    goal, end = t.matrix[:3, 3].copy(), None
    if of(c, "turn") and tail:  # the last bone faces as the target does; the others bring it there
        R = BC.blend(
            BC.build((0, 0, 0), BC.turn_of(last), (1, 1, 1)),
            BC.build((0, 0, 0), BC.turn_of(t.matrix), (1, 1, 1)),
            float(of(c, "turn_weight")),
        )
        last = BC.build(last[:3, 3], R[:3, :3], BC.sizes(last))
        goal = goal - last[:3, :3] @ (s.b.along[i] * s.b.lengths[i])
        tail = False
    if not tail:
        ids = ids[:-1]
        end = last[:3, 3].copy()
    if not ids:
        return {i: last}
    ch = Chain(s, ids, True, end)
    if c.get("distance") is not None:  # anywhere at that distance from it
        d, how = ch.end - goal, of(c, "limit")
        far = float(np.linalg.norm(d))
        if (how == "inside" and far <= c["distance"]) or (how == "outside" and far >= c["distance"]):
            goal = ch.end.copy()
        elif far > 1e-12:
            goal = goal + d * (float(c["distance"]) / far)
    if of(c, "position"):
        goal = ch.end + (goal - ch.end) * float(of(c, "weight"))
        p = s.thing(c.get("pole", ""), c.get("pole_bone", "")) if c.get("pole") or c.get("pole_bone") else None
        at = p.matrix[:3, 3] if p is not None else None
        if len(ids) == 1:
            ch.turn(0, BC.between(ch.end - ch.M[0][:3, 3], goal - ch.M[0][:3, 3]))
        elif len(ids) == 2 and not any(s.b.stiffness.get(k) for k in ids):
            _elbow(ch, goal, at)
        else:
            _steps(ch, goal, int(of(c, "iterations")), at)
        if at is not None and len(ids) > 1:
            _to_pole(ch, at, float(of(c, "pole_angle")))
        if of(c, "stretch"):
            _stretch(ch, goal)
    out = dict(zip(ids, ch.M, strict=True))
    if not tail:
        last = last.copy()
        if not of(c, "turn"):  # it rides on the bone before it
            last = ch.M[-1] @ np.linalg.inv(s.space @ s.matrix[ids[-1]]) @ last
        last[:3, 3] = ch.end
        out[i] = last
    return out


def _stretch(ch: Chain, goal: np.ndarray) -> None:
    """Out of reach: bones that may stretch make up the rest, each by its share."""
    give = np.array([ch.s.b.ik_stretch.get(k, 0.0) for k in ch.ids])
    q = ch.points()
    miss = float((goal - q[-1]) @ BC.unit(goal - q[0]))
    if give.sum() <= 0 or miss < 1e-7:
        return
    d = np.diff(q, axis=0)
    L = np.linalg.norm(d, axis=1)
    more = 1.0 + give * miss / max(float((give * L).sum()), 1e-12)
    at = q[0].copy()
    for n, k in enumerate(ch.ids):
        ch.M[n] = ch.M[n].copy()
        ch.M[n][:3, 3] = at
        ch.M[n][:3, int(np.argmax(np.abs(ch.s.b.along[k])))] *= more[n]
        at = at + d[n] * more[n]
    ch.end = at


def along_curve(s: Pose, i: int, c: dict) -> dict[int, np.ndarray] | None:
    """{bone: world matrix} of the chain that ends in bone ``i``, laid along the constraint's curve."""
    of = BC.of
    path = s.host.curve(of(c, "target"))
    if path is None:
        return None
    ids = s.b.chain(i, int(of(c, "chain")))
    was = {k: s.space @ s.matrix[k] for k in ids}
    scale = float(np.cbrt(abs(np.linalg.det(s.space[:3, :3]))))
    L = np.array([s.b.lengths[k] for k in ids]) * scale
    if L.sum() < 1e-12:
        return None
    ends = np.arange(1, len(ids) + 1) / len(ids) if of(c, "even") else np.cumsum(L) / L.sum()
    mode, thick = of(c, "length_mode"), of(c, "thickness")
    out: dict[int, np.ndarray] = {}
    head, u = path.at(0.0).place, 0.0
    for n, k in enumerate(ids):
        long = L[n] * (BC.sizes(was[k])[int(np.argmax(np.abs(s.b.along[k])))] / scale if mode == "original" else 1.0)
        if mode == "fit_curve":
            u1 = float(ends[n]) * path.length
        else:
            u1 = _far_enough(path, head, u, long)
        tip = path.at(u1).place
        d = tip - head
        far = float(np.linalg.norm(d))
        k_along = int(np.argmax(np.abs(s.b.along[k])))
        side = 1.0 if s.b.along[k][k_along] > 0 else -1.0
        base = was[k]
        if n:  # turned along with the bone before it, so a twist runs smoothly down the chain
            up = ids[n - 1]
            base = BC.build((0, 0, 0), BC.turn_of(out[up]) @ BC.turn_of(was[up]).T @ BC.turn_of(base), (1, 1, 1))
        R = BC.between(base[:3, k_along] * side, d) @ BC.turn_of(base) if far > 1e-12 else BC.turn_of(base)
        by = far / L[n] if mode == "fit_curve" else long / L[n]
        z = np.full(3, scale)
        z[k_along] *= by
        w = {"none": 1.0, "original": 1.0, "inverse": 1.0 / max(by, 1e-9), "volume": math.sqrt(BC.bulged(c, by))}[thick]
        own = BC.sizes(was[k]) / scale
        for a in range(3):
            if a != k_along:
                z[a] *= w * (
                    own[a]
                    if thick == "original" or (of(c, "original_scale") and thick in ("inverse", "volume"))
                    else 1.0
                )
                if of(c, "curve_radius"):
                    z[a] *= float(path.value("radius", u, 1.0))
        out[k] = BC.build(head, R, z)
        if of(
            c, "chain_offset"
        ):  # the chain starts where it was posed, and a bone moved off the one before it stays that far off
            at = was[k][:3, 3]
            if n:
                up, on = ids[n - 1], s.reach[k][:3, 3]
                at = (
                    out[up][:3, :3] @ on
                    + out[up][:3, 3]
                    + BC.turn_of(out[up]) @ BC.turn_of(was[up]).T @ (at - was[up][:3, :3] @ on - was[up][:3, 3])
                )
            out[k][:3, 3] = at
        head = head + BC.unit(d) * (L[n] * by) if far > 1e-12 else head
        u = u1
    return out


def _far_enough(path, head: np.ndarray, u: float, long: float) -> float:
    """How far along the curve, after ``u``, it is first ``long`` away from ``head`` (past its end it goes straight on)."""
    lo = u
    for m in [x for x in path.at_point if x > u + 1e-12]:
        if np.linalg.norm(path.at(m).place - head) >= long:
            hi = m
            break
        lo = m
    else:
        hi = lo + 2.0 * long
        if path.closed:
            return path.length
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if np.linalg.norm(path.at(mid).place - head) >= long:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)
