# SPDX-License-Identifier: GPL-3.0-or-later
"""Whole-body posing: drag one point and the whole body follows, inside its anatomical limits.

``control.solve`` moves the one or two joints above a goal. Here every joint between the root and a goal or a pin
may turn, and the root itself may shift, so pulling a hand down bends the spine and the knees while the feet stay put.
Works on any skeleton: nothing is learned, nothing is named.

Damped least squares over the joints' degrees of freedom and the root's shift, minimising, strongest first:

- **pins**: points (and facings) that stay where they are: planted feet, a hand on a table;
- **the drag**: the pulled point at its target (it gives way before a pin does);
- **balance**: the centre of mass over the area the planted feet cover;
- **posture**: stay near the starting pose; the limb pulled bends first, the trunk and hips follow.

Every pose returned is inside the limits (``JointLimits``) if the starting pose was, and holds its pins at least as
well as ``PIN_TOL`` whenever the starting pose did. Positions are in the skeleton's frame; the root's shift is
returned apart, for the scene's root track.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ITERS = 40
TOL = 5e-4  # metres: a drag this close is done
PIN_TOL = 1.5e-3  # metres: a pin this close holds
W_PIN = 4000.0  # squared-error weights, the drag's is 1
W_FACE = 400.0  # a pinned facing, measured FACE_ARM from the joint
FACE_ARM = 0.1  # metres
W_BALANCE = 0.01
W_COM = 25.0  # a centre of mass asked for by name
PULL = 0.25  # metres: a drag farther than this pulls no harder (a target out of reach never drags a foot along)
POSTURE = 0.008  # metres of error one radian of turn is worth (the pulled limb)
TRUNK = 3.0  # joints outside the pulled limb and the pinned limbs resist this much more
ROOT = 2.0  # one metre of root shift counts as this many radians of trunk
DAMP = 0.01  # metres per radian
MAX_TURN = np.radians(20.0)  # per iteration
MAX_SHIFT = 0.15  # metres of root per iteration
FREEZE = 3  # iterations a joint pressed on a limit sits out
RESTORE = 3  # corrections that bring the pins back after a step
NEAR = 0.05  # a limit this close to reached is looked at by a sliding solve
SLIDES = 12  # changes of the set of limits a sliding step leans on
SCALES = 5  # times a joint's step is halved before it is dropped
UNLOCK = 8.0  # degrees a straight pinned limb's joints are eased off the end of their range
UNLOCK_COM = 0.05  # metres of the centre of mass's move at which they are
UNLOCK_FULL = 0.15  # metres of drag at which they are eased all the way
LIFT = 0.01  # metres a flat-footed drag may miss by before the heels may lift
STAGE = 0.05  # metres of a pull taken at a time
STAGES = 30
PLANT = 0.03  # a leg's end this close to the lowest one, as a share of the body's height, is planted


@dataclass
class Pin:
    """Hold ``joint`` at ``point`` (skeleton frame), and with ``facing`` (3x3) also turned that way."""

    joint: str
    point: tuple[float, float, float]
    facing: np.ndarray | None = None


@dataclass
class BodyMass:
    joints: np.ndarray  # (S,)
    mass: np.ndarray  # (S,) kg
    local: np.ndarray  # (S, 3) centre in the joint's bind frame

    @property
    def total(self) -> float:
        return float(self.mass.sum())

    def centre(self, R: np.ndarray, t: np.ndarray) -> np.ndarray:
        """(N, 3) centre of mass of posed skeletons (R (N, J, 3, 3), t (N, J, 3))."""
        c = np.einsum("nsab,sb->nsa", R[:, self.joints], self.local) + t[:, self.joints]
        return np.einsum("s,nsa->na", self.mass, c) / self.mass.sum()


@dataclass
class Result:
    q: np.ndarray  # (D,) degrees
    shift: np.ndarray  # (3,) the root's move, metres, skeleton frame
    error: float  # metres left to the drag's target
    pin_error: float  # the worst pin's, metres
    allowed: bool
    iterations: int
    moved: list[str] = field(default_factory=list)
    pins: list[Pin] = field(default_factory=list)  # what was held (a deep crouch holds the ball of the foot)


def body_mass(lim) -> BodyMass:
    """The segments' masses from the body's own anatomy (kept on the limits object)."""
    memo = lim.__dict__.get("_body_mass")
    if memo is None:
        from .activation import segment_masses

        memo = lim.__dict__["_body_mass"] = BodyMass(*segment_masses(lim.ch))
    return memo


def limbs(lim) -> list:
    """The body's legs and arms (``retarget.limbs_of``), kept on the limits object."""
    memo = lim.__dict__.get("_limbs")
    if memo is None:
        from .retarget import limbs_of

        memo = lim.__dict__["_limbs"] = limbs_of(list(lim.sk.joints), lim.parents, lim.bind[:, :3, 3])
    return memo


def pin_here(lim, q, joint: str, facing: bool = True) -> Pin:
    """A pin that holds ``joint`` where pose ``q`` has it."""
    j = lim.sk.index(joint)
    R, t = lim.world(np.asarray(q, float)[None], joints=[j])
    return Pin(joint, tuple(t[0, j]), R[0, j].copy() if facing else None)


def planted(lim, q, floor: float | None = None) -> list[str]:
    """The legs' effectors that stand on the ground in pose ``q``: within ``PLANT`` of the body's height of the
    lowest leg tip, or of ``floor`` (skeleton frame) when given."""
    legs = [b for b in limbs(lim) if b.kind == "leg"]
    if not legs:
        return []
    _, t = lim.world(np.asarray(q, float)[None])
    low = np.array([min(t[0, b.effector, 2] - _lift(lim, b), t[0, b.tip, 2] - lim.bind[b.tip, 2, 3]) for b in legs])
    # heights above where each leg's end rests, so an ankle and a paw compare
    base = low.min() if floor is None else floor
    height = float(np.ptp(lim.bind[:, 2, 3])) or 1.0
    return [lim.sk.joints[b.effector] for b, z in zip(legs, low, strict=True) if z - base <= PLANT * height]


def _lift(lim, limb) -> float:
    return float(lim.bind[limb.effector, 2, 3])


def support(lim, q, feet: list[str]) -> np.ndarray:
    """(K, 2) ground points the planted ``feet`` cover: each one's joint and everything below it."""
    _, t = lim.world(np.asarray(q, float)[None])
    ids = [j for f in feet for j in range(lim.J) if lim.sk.index(f) in lim._anc[j] or j == lim.sk.index(f)]
    return t[0, sorted(set(ids)), :2]


def hull(points: np.ndarray) -> np.ndarray:
    """The convex hull of ground points, counter-clockwise (a point or a segment stays one)."""
    pts = sorted({(float(x), float(y)) for x, y in np.asarray(points, float)})
    if len(pts) <= 2:
        return np.array(pts, float).reshape(-1, 2)

    def half(ps):
        out: list = []
        for p in ps:
            while len(out) >= 2:
                (ax, ay), (bx, by) = out[-2], out[-1]
                if (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax) > 1e-12:
                    break
                out.pop()
            out.append(p)
        return out

    return np.array(half(pts)[:-1] + half(pts[::-1])[:-1], float)


def nearest_support(poly: np.ndarray, p: np.ndarray) -> np.ndarray:
    """The point of a hull nearest to ``p`` (``p`` itself when it is inside)."""
    p = np.asarray(p, float)[:2]
    if len(poly) == 1:
        return poly[0].copy()
    a, b = poly, np.roll(poly, -1, 0)
    e = b - a
    side = e[:, 0] * (p[1] - a[:, 1]) - e[:, 1] * (p[0] - a[:, 0])
    if len(poly) >= 3 and (side >= 0).all():
        return p.copy()
    s = np.clip(((p - a) * e).sum(1) / np.maximum((e * e).sum(1), 1e-18), 0.0, 1.0)
    c = a + s[:, None] * e
    return c[int(np.argmin(((c - p) ** 2).sum(1)))].copy()


def _forward(lim):
    """Forward kinematics of one pose, several times quicker than ``JointLimits.world`` (which is built for batches):
    ``f(q) -> rotations (J, 3, 3), positions (J, 3), world axis of each degree of freedom (D, 3)``. ``f(q, joints)``
    fills in only those (a chain from the root, in order)."""
    from .collar import arms, raised
    f = lim.__dict__.get("_forward_one")
    if f is not None:
        return f
    axis = np.array(lim._dof_axis, float).reshape(-1, 3)
    axis = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-12)
    K = np.zeros((lim.D, 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = axis[:, 2], -axis[:, 1], axis[:, 0]
    K2 = K @ K
    rest_R, rest_t = lim.rest_local[:, :3, :3], lim.rest_local[:, :3, 3]
    of = [[int(k) for k in np.flatnonzero(lim._dof_joint == j)] for j in range(lim.J)]
    parents = [int(p) for p in lim.parents]

    def f(q, only=None):
        a = np.radians(np.asarray(q, float))
        turn = np.eye(3) + np.sin(a)[:, None, None] * K + (1.0 - np.cos(a))[:, None, None] * K2
        R, t, ax = np.empty((lim.J, 3, 3)), np.empty((lim.J, 3)), np.empty((lim.D, 3))
        before = {}  # what a collarbone that rises with its arm puts in front of the two
        for arm in arms(lim.sk):
            if only is not None and arm.u not in only:
                continue
            own = np.array(rest_R)
            for j in (arm.c, arm.u):
                for k in of[j]:
                    own[j] = own[j] @ turn[k]
            up = raised(lim.sk, own)
            if up is not own:
                before |= {j: up[j] @ own[j].T for j in (arm.c, arm.u)}
        for j in range(lim.J) if only is None else only:
            p = parents[j]
            if p < 0:
                r, t[j] = rest_R[j], rest_t[j]
            else:
                r, t[j] = R[p] @ (before[j] @ rest_R[j] if j in before else rest_R[j]), t[p] + R[p] @ rest_t[j]
            for k in of[j]:
                ax[k] = r @ axis[k]
                r = r @ turn[k]
            R[j] = r
        return R, t, ax

    lim.__dict__["_forward_one"] = f
    return f


class _Problem:
    """The points a solve watches, and their positions and Jacobian at a pose."""

    def __init__(self, lim, drag: str | None, offset, pins: list[Pin], balance: bool):
        self.lim = lim
        self.joints, self.local, self.weight = [], [], []
        if drag is not None:
            self._point(lim.sk.index(drag), offset, 1.0)
        for p in pins:
            j = lim.sk.index(p.joint)
            self._point(j, (0.0, 0.0, 0.0), W_PIN)
            if p.facing is not None:
                for a in np.eye(3)[:2]:
                    self._point(j, a * FACE_ARM, W_FACE)
        self.joints = np.array(self.joints, np.int64)
        self.local = np.array(self.local, float).reshape(-1, 3)
        self.weight = np.array(self.weight, float)
        self.mass = body_mass(lim) if balance else None
        above = np.array([[k == j or k in lim._anc[j] for k in range(lim.J)] for j in self.joints], bool)
        self.dof_moves = above[:, lim._dof_joint] if len(above) else np.zeros((0, lim.D), bool)  # (P, D)
        self.free = np.flatnonzero(self.dof_moves.any(0))
        self.fk = _forward(lim)
        if balance:
            self.seg_below = np.array([[lim._dof_joint[k] == j or lim._dof_joint[k] in lim._anc[j]
                                        for k in range(lim.D)] for j in self.mass.joints], bool)  # fmt: skip

    def _point(self, j, local, w):
        self.joints.append(int(j))
        self.local.append(np.asarray(local, float))
        self.weight.append(w)

    def at(self, q, shift):
        """Rotations, positions, the watched points and the centre of mass at a pose; and the world axis of every
        degree of freedom, for :meth:`jacobian`."""
        R, t, ax = self.fk(q)
        t = t + shift
        P = np.einsum("pab,pb->pa", R[self.joints], self.local) + t[self.joints]
        com = None
        if self.mass is not None:
            m = self.mass
            com = m.mass @ (np.einsum("sab,sb->sa", R[m.joints], m.local) + t[m.joints]) / m.total
        return R, t, P, com, ax

    def jacobian(self, R, t, P, ax):
        """(3P, F + 3) metres per radian of each free degree of freedom, then per metre of root; and the centre of
        mass's (3, F + 3) when balance is on."""
        ax = ax[self.free]
        at = t[self.lim._dof_joint[self.free]]
        J = np.cross(ax[None], P[:, None] - at[None]) * self.dof_moves[:, self.free, None]  # (P, F, 3)
        J = np.concatenate([J, np.broadcast_to(np.eye(3), (len(P), 3, 3))], 1)
        J = J.transpose(0, 2, 1).reshape(-1, len(ax) + 3)
        Jc = None
        if self.mass is not None:
            m = self.mass
            c = np.einsum("sab,sb->sa", R[m.joints], m.local) + t[m.joints]
            below = self.seg_below[:, self.free] * (m.mass / m.total)[:, None]  # (S, F)
            arm = below.T @ c - below.sum(0)[:, None] * at
            Jc = np.concatenate([np.cross(ax, arm), np.eye(3)]).T
        return J, Jc


def drag(lim, q0, joint: str | None, target=None, pins: list[Pin] | None = None, *, offset=(0.0, 0.0, 0.0),
         com=None, balance: bool = True, move_root: bool = True, home=None, start=None, iters: int = ITERS,
         tol: float = TOL, settle: float = 0.0, slide: bool = False) -> Result:  # fmt: skip
    """Pull ``joint`` (its point ``offset``) to ``target`` from pose ``q0``, the ``pins`` held (default: the feet
    that stand on the ground, where they are). ``joint=None`` only restores the pins. ``com``: where the centre of mass
    should be (skeleton frame, with the shift), in place of balance. ``home``: the pose to stay near (default ``q0``:
    give the pose at the start of a drag while its moves warm-start from one another), and ``start`` the root's shift
    already made. ``settle``: stop, the pins held, at a step that gains less than this share of what is left.
    ``slide``: go along a limit that is reached instead of stopping at it; finds poses the plain solve crawls
    towards, at several times the cost of a step.
    Without a pin the root stays, or the whole body would just slide along."""
    q = np.array(lim.vector(q0) if isinstance(q0, dict) else q0, float)
    shift = np.zeros(3) if start is None else np.array(start, float)
    lim, q = lim.steer(q)
    if pins is None:
        pins = [pin_here(lim, q, f) for f in planted(lim, q)]
        pins = [Pin(p.joint, tuple(np.asarray(p.point) + shift), p.facing) for p in pins]
    if joint is None and not pins and com is None:
        return Result(q, shift, 0.0, 0.0, bool(lim.allowed(q)), 0)
    move_root = move_root and (bool(pins) or com is not None)
    home = q.copy() if home is None else np.asarray(home, float)
    began = home
    if joint is not None:
        j = lim.sk.index(joint)
        R, t = lim.world(home[None], joints=[j])
        away = float(np.linalg.norm(R[0, j] @ np.asarray(offset, float) + t[0, j] - np.asarray(target, float)))
        home = _unlocked(lim, home, away, pins)
    elif com is not None:
        R, t = lim.world(home[None])
        away = float(np.linalg.norm(body_mass(lim).centre(R, t)[0] - np.asarray(com, float)))
        home = _unlocked(lim, home, UNLOCK_FULL / UNLOCK_COM * away, pins)
    legs = {lim.sk.joints[j] for b in limbs(lim) if b.kind == "leg" for j in b.joints[b.joints.index(b.effector) :]}
    feet = [p.joint for p in pins if p.joint in legs]
    pr = _Problem(lim, joint, offset, pins, com is not None or (balance and bool(feet)))
    want = None if com is None else np.asarray(com, float)
    nd = 1 if joint is not None else 0
    goal = []
    if nd:
        goal.append(np.asarray(target, float))
    for p in pins:
        goal.append(np.asarray(p.point, float))
        if p.facing is not None:
            goal += [np.asarray(p.point, float) + np.asarray(p.facing)[:, a] * FACE_ARM for a in range(2)]
    goal = np.array(goal).reshape(-1, 3)
    at_pin = np.flatnonzero(pr.weight == W_PIN)
    poly = None
    if pr.mass is not None and want is None:
        # the ground under the feet where they are pinned, not where the pose of the moment has them
        _, t = lim.world(q[None])
        pts = []
        for p in pins:
            if p.joint in feet:
                own = support(lim, q, [p.joint]) - t[0, lim.sk.index(p.joint), :2]
                pts.append(own + np.asarray(p.point)[:2])
        poly = hull(np.concatenate(pts))
    F = len(pr.free)
    stiff = _stiffness(lim, pr.free, joint, pins)
    soft = stiff / POSTURE
    cols = lim.columns_of({int(j) for j in lim._dof_joint[pr.free]}) if F else None
    spans = lim.spans()
    fj = lim._dof_joint[pr.free]
    w3 = np.repeat(pr.weight, 3)
    frozen = np.zeros(F, int)
    lam = DAMP

    def judge(P, cm, q, shift):
        d = float(np.linalg.norm(P[0] - goal[0])) if nd else 0.0
        pe = float(np.linalg.norm(P[at_pin] - goal[at_pin], axis=1).max()) if len(at_pin) else 0.0
        sq = ((P - goal) ** 2).sum(1)
        if d > PULL:
            sq[0] = PULL * (2.0 * d - PULL)
        c = float((sq * pr.weight).sum())
        dev = np.radians(q - home)[pr.free]
        c += float(((stiff[:F] * dev) ** 2).sum() + ((stiff[F:] * shift) ** 2).sum())
        if poly is not None:
            c += W_BALANCE * float(((cm[:2] - nearest_support(poly, cm)) ** 2).sum())
        if want is not None:
            off = float(np.linalg.norm(cm - want))
            c += W_COM * off**2
            d = max(d, off)
        return d, pe, c

    R, t, P, cm, ax = pr.at(q, shift)
    d, pe, c = judge(P, cm, q, shift)
    hold = max(PIN_TOL, pe)  # a start that already misses a pin may not get worse
    best = (d, pe, c, q.copy(), shift.copy())
    if d > 10 * tol:
        # start a straight limb folding (see _unlocked); the first steps put the pins right again
        straight = (np.abs(home - began) > 1.0) & (np.abs(q - began) < 0.5)
        if straight.any():
            q1 = np.where(straight, 0.5 * (q + home), q)
            if lim.allowed(q1):
                q = q1
                R, t, P, cm, ax = pr.at(q, shift)
                d, pe, c = judge(P, cm, q, shift)
    it = 0
    while it < iters:
        it += 1
        J, Jc = pr.jacobian(R, t, P, ax)
        e = (goal - P).reshape(-1)
        w = w3.copy()
        if nd:
            w[:3] *= min(1.0, PULL / max(float(np.linalg.norm(e[:3])), 1e-12))
        A = J.T @ (w[:, None] * J)
        g = J.T @ (w * e)
        if poly is not None:
            eb = nearest_support(poly, cm) - cm[:2]
            if eb.any():
                A += W_BALANCE * Jc[:2].T @ Jc[:2]
                g += W_BALANCE * Jc[:2].T @ eb
        if want is not None:
            A += W_COM * Jc.T @ Jc
            g += W_COM * Jc.T @ (want - cm)
        dev = np.concatenate([np.radians(q - home)[pr.free], shift])
        A[np.diag_indices(F + 3)] += stiff**2 + lam**2
        g -= stiff**2 * dev
        ok = np.concatenate([frozen <= 0, np.full(3, move_root)])
        lo = q[pr.free] <= lim.range_lo[pr.free] + 1e-9
        hi = q[pr.free] >= lim.range_hi[pr.free] - 1e-9
        dx = np.zeros(F + 3)
        for _ in range(3):  # a degree of freedom at the end of its range and pushed on sits this step out
            k = np.flatnonzero(ok)
            dx[:] = 0.0
            if len(k):
                dx[k] = np.linalg.solve(A[np.ix_(k, k)], g[k])
            out = np.concatenate([(lo & (dx[:F] < 0)) | (hi & (dx[:F] > 0)), np.zeros(3, bool)]) & ok
            if not out.any():
                break
            ok &= ~out
        walls = _walls(lim, q, pr.free, cols) if slide and F else None
        if walls is not None:
            ok = np.concatenate([np.ones(F, bool), np.full(3, move_root)])  # the walls say what may not turn
            dx = _along(A, g, ok, *walls)
        size = max(np.abs(dx[:F]).max(initial=0.0) / MAX_TURN, np.linalg.norm(dx[F:]) / MAX_SHIFT, 1.0)
        dx /= size
        frozen = np.maximum(frozen - 1, 0)
        aim = goal
        if walls is not None and nd:  # where the step meant the drag to be: the repair below makes up for curves
            aim = goal.copy()
            aim[0] = P[0] + J[:3] @ dx
        q1, held = _inside(lim, q, pr.free, np.degrees(dx[:F]), cols, spans, walls)
        if held and walls is None:
            frozen[np.isin(fj, list(held))] = FREEZE
        s1 = shift + dx[F:]
        R1, t1, P1, cm1, ax1 = pr.at(q1, s1)
        for _ in range(RESTORE if len(at_pin) else 0):
            # a long step swings a pinned foot off its spot (turns are not straight lines) and a held joint leaves
            # it short: bring the pins back before judging, with the least change of the other joints
            miss = (aim - P1)[nd:].reshape(-1)
            off = np.linalg.norm((aim - P1)[at_pin], axis=1).max()
            if off <= 0.1 * PIN_TOL and (walls is None or np.linalg.norm((aim - P1)[:nd]) <= 0.1 * PIN_TOL):
                break
            if walls is not None:
                Jp = pr.jacobian(R1, t1, P1, ax1)[0]
                wp = np.maximum(w3, 0.1 * W_PIN)[:, None] * Jp
                now = 1.0 - lim.values(q1[None], walls[0])[0]
                H = Jp.T @ wp + np.diag(soft**2) * 1e-2
                fix = _along(H, wp.T @ (aim - P1).reshape(-1), ok, walls[0], walls[1], now)
                fix /= max(np.abs(fix[:F]).max(initial=0.0) / MAX_TURN, 1.0)
                q1, more = _inside(lim, q1, pr.free, np.degrees(fix[:F]), cols, spans, walls)
                held |= more
                s1 = s1 + fix[F:]
                R1, t1, P1, cm1, ax1 = pr.at(q1, s1)
                continue
            Jp = pr.jacobian(R1, t1, P1, ax1)[0][3 * nd :]
            k = np.flatnonzero(np.concatenate([~np.isin(fj, list(held)), np.full(3, move_root)]))
            wp = np.sqrt(w3[3 * nd :] / W_PIN)
            Jm = wp[:, None] * Jp[:, k] / soft[k]
            y = np.linalg.solve(Jm @ Jm.T + 1e-6 * np.eye(len(Jm)), wp * miss)
            fix = np.zeros(F + 3)
            fix[k] = Jm.T @ y / soft[k]
            fix /= max(np.abs(fix[:F]).max(initial=0.0) / MAX_TURN, 1.0)
            q1, more = _inside(lim, q1, pr.free, np.degrees(fix[:F]), cols, spans, walls)
            held |= more
            s1 = s1 + fix[F:]
            R1, t1, P1, cm1, ax1 = pr.at(q1, s1)
        d1, pe1, c1 = judge(P1, cm1, q1, s1)
        gain = c - c1
        if gain <= 0:
            lam *= 2.0 if held else 4.0  # held joints also sit out the next steps: the others make up for them
            if lam > 10.0:
                break
            continue
        lam = max(lam * 0.5, DAMP)
        slow = settle > 0.0 and gain < settle * c and pe1 <= PIN_TOL and not held
        q, shift, R, t, P, cm, ax, c = q1, s1, R1, t1, P1, cm1, ax1, c1
        if pe1 <= hold and (best[1] > PIN_TOL or d1 < best[0] - 1e-6 or (d1 < best[0] + tol and c1 < best[2])):
            best = (d1, pe1, c1, q.copy(), shift.copy())
        if (d1 <= tol and pe1 <= PIN_TOL and gain < 1e-6) or (gain < 1e-9 and not held) or slow:
            break
    d, pe, _, q, shift = best
    return Result(q, shift, d, pe, bool(lim.allowed(q)), it, sorted({lim.sk.joints[int(j)] for j in fj}), list(pins))


class Drag:
    """One drag from grab to release: each ``move`` starts where the last one ended, stays near the pose the drag
    started from, and lets the heels lift when the legs can fold no further with the feet flat (a deep crouch goes
    onto the balls of the feet, as a person's does). ``firm``: pinned joints that stay flat whatever is asked."""

    def __init__(self, lim, q0, joint: str, pins: list[Pin] | None = None, offset=(0.0, 0.0, 0.0), firm=(), **kw):
        self.joint, self.offset, self.kw = joint, tuple(offset), kw
        self.firm = frozenset(firm)
        q = np.array(lim.vector(q0) if isinstance(q0, dict) else q0, float)
        lim, self.home = lim.steer(q)
        self.lim = lim
        self.q, self.shift = self.home.copy(), np.zeros(3)
        self.pins = [pin_here(lim, self.home, f) for f in planted(lim, self.home)] if pins is None else list(pins)
        self.toes = False
        j = lim.sk.index(joint)
        R, t = lim.world(self.home[None], joints=[j])
        self.start = R[0, j] @ np.asarray(offset, float) + t[0, j]

    def move(self, target, iters: int = 6) -> Result:
        r = self._solve(target, iters)
        if r.error > LIFT and not self.toes:
            pins = _heels_free(self.lim, self.home, self.pins, self.firm)
            if pins is not None:
                flat, self.pins, self.toes = self.pins, pins, True
                r2 = self._solve(target, iters)
                if r2.error < r.error - 0.1 * LIFT:
                    r = r2
                else:  # lifting the heels does not help here: keep the feet flat
                    self.pins, self.toes = flat, False
        self.q, self.shift = r.q, r.shift
        return r

    def _solve(self, target, iters) -> Result:
        return drag(self.lim, self.q, self.joint, target, self.pins, offset=self.offset, home=self.home,
                    start=self.shift, iters=iters, **self.kw)  # fmt: skip


def _heels_free(lim, home, pins, firm=frozenset()) -> list[Pin] | None:
    """The same pins with each flat foot held by its ball (the joint below the ankle) instead; None when no pinned
    foot has one."""
    ball = {lim.sk.joints[b.effector]: b.joints[b.joints.index(b.effector) + 1] for b in limbs(lim)
            if b.kind == "leg" and b.joints.index(b.effector) + 1 < len(b.joints) - 1}  # fmt: skip
    ball = {j: b for j, b in ball.items() if j not in firm}
    if not any(p.joint in ball and p.facing is not None for p in pins):
        return None
    R, t = lim.world(np.asarray(home, float)[None])
    out = []
    for p in pins:
        if p.joint not in ball or p.facing is None:
            out.append(p)
            continue
        f, b = lim.sk.index(p.joint), ball[p.joint]
        turn = np.asarray(p.facing) @ R[0, f].T  # the pin may hold the foot elsewhere than ``home`` has it
        point = np.asarray(p.point, float) + turn @ (t[0, b] - t[0, f])
        out.append(Pin(lim.sk.joints[b], tuple(point), turn @ R[0, b]))
    return out


def pull(lim, q0, joint: str, target, pins: list[Pin] | None = None, *, offset=(0.0, 0.0, 0.0), firm=(),
         **kw) -> Result:  # fmt: skip
    """A drag whose target is given at once (a command, a script) instead of by a moving hand. A far target is walked
    to in steps, as a person would drag it, so a deep crouch is found as surely as a small lean."""
    d = Drag(lim, q0, joint, pins, offset, firm, **kw)
    r = drag(lim, d.q, joint, target, d.pins, offset=offset, **kw)
    if r.error <= 10 * TOL:
        return r
    way = np.asarray(target, float) - d.start
    n = min(int(np.ceil(np.linalg.norm(way) / STAGE)), STAGES)
    for i in range(1, n):
        d.move(d.start + way * i / n)
    s = d.move(target, ITERS)
    r = s if s.error < r.error else r
    if r.error > 10 * TOL:
        # joints that press on limits they share leave the plain solve a step at a time, and which way it zigzags hangs
        # on the last digits: go along those limits
        s = drag(lim, r.q, joint, target, r.pins, offset=offset, home=d.home, start=r.shift, slide=True, **kw)
        r = s if s.error < r.error else r
    return r


def _unlocked(lim, home, away: float, pins) -> np.ndarray:
    """The pose to stay near, with the pinned limbs' joints that rest at the end of their range (a straight knee or
    elbow) eased off it as the goal moves ``away`` (metres). A straight limb cannot start to fold on its own: no small
    turn of its
    joints shortens it, so a body standing on straight legs would never crouch."""
    amount = UNLOCK * min(away / UNLOCK_FULL, 1.0)
    names = {p.joint for p in pins}
    on = {
        x
        for b in limbs(lim)
        if names & {lim.sk.joints[j] for j in b.joints}
        for x in b.joints[: b.joints.index(b.effector)]
    }
    out = home.copy()
    for k in np.flatnonzero(np.isin(lim._dof_joint, list(on))):
        lo, hi = lim.range_lo[k], lim.range_hi[k]
        if hi - lo > 4 * UNLOCK:
            out[k] = np.clip(out[k], min(lo + amount, home[k] + amount), max(hi - amount, home[k] - amount))
    return out


def _stiffness(lim, free, joint, pins) -> np.ndarray:
    """How much each free degree of freedom (and the root) resists: the pulled limb and the pinned limbs least."""
    loose = set()
    ends = [joint] if joint is not None else []
    for name in ends + [p.joint for p in pins]:
        j = lim.sk.index(name)
        for b in limbs(lim):
            if j in b.joints:
                loose |= set(b.joints)
        loose.add(j)
    s = np.array([1.0 if int(j) in loose else TRUNK for j in lim._dof_joint[free]])
    return POSTURE * np.concatenate([s, np.full(3, TRUNK * ROOT)])


def _walls(lim, q, free, cols) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The limits pose ``q`` is near: their columns, slopes (W, F) per radian of each free degree of freedom, and
    how much is left of each. None when it is near none."""
    v = lim.values(q[None], cols)[0]
    on = np.asarray(cols)[v > 1.0 - NEAR]
    if not len(on):
        return None
    h = 1e-3  # degrees
    Q = np.repeat(q[None], len(free) + 1, 0)
    Q[np.arange(len(free)) + 1, free] += h
    V = lim.values(Q, on)
    return on, (V[1:] - V[0]).T / np.radians(h), 1.0 - V[0]


def _along(A, g, ok, _on, G, left) -> np.ndarray:
    """The step that solves ``A dx = g`` over the degrees of freedom ``ok`` without going through a wall
    (``G dx <= left``): an active set, the most broken wall added and one that pulls the wrong way dropped, a few
    times."""
    n = len(g)
    k = np.flatnonzero(ok)
    G = np.concatenate([G, np.zeros((len(G), n - G.shape[1]))], 1)[:, k]
    inv = np.linalg.inv(A[np.ix_(k, k)])
    free = inv @ g[k]
    lean: list[int] = []
    x, push = free, free[:0]
    for _ in range(SLIDES * 2):
        x = free
        if lean:
            W = G[lean]
            S = W @ inv @ W.T
            push = np.linalg.lstsq(S, W @ free - left[lean], rcond=1e-10)[0]
            x = free - inv @ W.T @ push
        if lean and np.any(push < 0):
            lean.pop(int(np.argmin(push)))
            continue
        past = G @ x - left
        past[lean] = -np.inf
        i = int(np.argmax(past))
        if past[i] <= 1e-6 or len(lean) >= SLIDES:
            break
        lean.append(i)
    dx = np.zeros(n)
    dx[k] = x
    return dx


def _inside(lim, q, free, step, cols, spans, walls=None) -> tuple[np.ndarray, set[int]]:
    """``q`` moved by ``step`` degrees on ``free``, kept inside every limit: the joints spanned by a limit the step
    breaks take half of it, then a quarter..., then none, while the others go the whole way. Returns the pose and the
    joints held back."""
    joints = lim._dof_joint[free]
    scale = np.ones(len(free))
    held: set[int] = set()
    if walls is not None:  # walls curve: a step along them ends a little past, so put it back square to them
        on, G, _left = walls
        q1 = q.copy()
        q1[free] = np.clip(q[free] + step, lim.range_lo[free], lim.range_hi[free])
        for _ in range(4):
            v = lim.values(q1[None], cols)[0]
            past = np.asarray(cols)[v > 1.0 + 1e-6]
            if not len(past):
                return q1, held
            w = np.flatnonzero(np.isin(on, past))
            if len(w) < len(past):
                break  # through a wall it was not near
            over = v[np.isin(cols, on[w])] - 1.0 + 1e-5
            q1[free] -= np.degrees(np.linalg.pinv(G[w], rcond=1e-6) @ over)
            q1[free] = np.clip(q1[free], lim.range_lo[free], lim.range_hi[free])
    for i in range(SCALES + len(free) + 1):
        q1 = q.copy()
        q1[free] = np.clip(q[free] + scale * step, lim.range_lo[free], lim.range_hi[free])
        if cols is None or not len(cols):
            return q1, held
        over = lim.values(q1[None], cols)[0] > 1.0 + 1e-6
        if not over.any():
            return q1, held
        bad = set().union(*(spans[int(c)] for c in np.asarray(cols)[over]))
        on = np.isin(joints, list(bad)) & (scale > 0)
        if not on.any():
            break
        held |= {int(j) for j in joints[on]}
        scale[on] = 0.0 if i >= SCALES else scale[on] * 0.5
    return q.copy(), held
