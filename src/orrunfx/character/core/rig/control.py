# SPDX-License-Identifier: GPL-3.0-or-later
"""Control rig for animators (A6): IK that stays inside the body's anatomical limits.

Any skeleton, any body plan. Poses are joint angles in the order of ``JointLimits.dofs`` (degrees),
the same channels keyframes and the Curves editor animate. A control is a ``Goal``: put a point of
a joint at a target (a hand, a foot, a paw, a tail tip), point an axis of a joint at a target (a
head or an eye looking at something), with a weight. ``solve`` moves the degrees of freedom of the
joints above each goal (``chain`` of them) by damped least squares on the goals' errors, and takes
only steps that keep every anatomical limit (``JointLimits``: ligaments, muscles at full stretch,
bone on bone, flesh): it starts from the nearest allowed pose and halves a step that would break a
limit, so a solved pose never breaks a knee. A target out of reach ends at the closest pose the
body allows.

Helpers build the usual controls on top of goals:

- ``two_bone``: an arm or leg reaching for a target, with an optional pole (the elbow or knee
  points toward it).
- ``spline``: a chain (spine, neck, tail, tentacle) laid along a curve.
- ``look_at``: a joint's axis aimed at a point.

``reach`` tells the animator how close each joint is to what the body can do: a colour from
neutral through amber to red, and the cause in plain words, with no units to read.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ITERS = 60
TOL = 1e-4  # metres: a goal this close is reached
DAMP = 0.02  # metres: damping of the least-squares step (keeps steps sane near full reach)
MAX_STEP = 15.0  # degrees per iteration per degree of freedom
HALVINGS = 8  # a step that breaks a limit is halved at most this many times
SEEDS = 4  # other starting poses tried when the descent stalls short of the targets
BATCH_HALVINGS = 4  # solve_frames: steps of 1, 1/2 ... 1/16

NEUTRAL = (0.62, 0.66, 0.70)  # steel grey, plenty of room
AMBER = (0.96, 0.66, 0.18)
RED = (0.93, 0.24, 0.21)
WARN = 0.35  # margin below which a control turns amber, reaching red at the limit


@dataclass
class Goal:
    """Put ``offset`` (metres, in ``joint``'s frame) at ``target`` (world), or, with ``aim`` set,
    point ``aim`` (a direction in ``joint``'s frame) at ``target``. ``chain`` joints with degrees
    of freedom, from the goal's joint upward, may move for it (the goal's joint itself only for an
    aim)."""

    joint: str
    target: tuple[float, float, float]
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    aim: tuple[float, float, float] | None = None
    weight: float = 1.0
    chain: int = 2


@dataclass
class Result:
    q: np.ndarray  # (D,) degrees, in the order of JointLimits.dofs
    error: list[float]  # per goal, metres (an aim: metres at 1 m along the aim)
    allowed: bool
    iterations: int
    moved: list[str] = field(default_factory=list)  # the joints that could move


def _moving(lim, goals: list[Goal]) -> np.ndarray:
    """Indices into the DOF vector the goals may move."""
    has = {int(j) for j in lim._dof_joint}
    dofs: set[int] = set()
    for g in goals:
        j = lim.sk.index(g.joint)
        n = g.chain
        if g.aim is None:
            j = int(lim.parents[j])  # a point on a joint is placed by the joints above it
        while j >= 0 and n > 0:
            if j in has:
                dofs.update(int(k) for k in np.flatnonzero(lim._dof_joint == j))
                n -= 1
            j = int(lim.parents[j])
    return np.array(sorted(dofs), np.int64)


def _points(lim, Q: np.ndarray, goals: list[Goal], W=None) -> np.ndarray:
    """(N, G, 3) the goals' points (for an aim, the point 1 m along the aim from the joint)."""
    R, t = lim.world(Q) if W is None else W
    out = []
    for g in goals:
        j = lim.sk.index(g.joint)
        local = np.asarray(g.aim if g.aim is not None else g.offset, np.float64)
        if g.aim is not None:
            local = local / max(np.linalg.norm(local), 1e-12)
        out.append(np.einsum("nab,b->na", R[:, j], local) + t[:, j])
    return np.stack(out, 1)


def _targets(lim, Q: np.ndarray, goals: list[Goal], W=None) -> np.ndarray:
    """(N, G, 3) where each goal's point should be."""
    _, t = lim.world(Q) if W is None else W
    out = []
    for g in goals:
        tgt = np.broadcast_to(np.asarray(g.target, np.float64), (len(Q), 3))
        if g.aim is not None:
            j = lim.sk.index(g.joint)
            d = tgt - t[:, j]
            tgt = t[:, j] + d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        out.append(tgt)
    return np.stack(out, 1)


def _error(lim, Q, goals) -> np.ndarray:
    """(N, G) distance of each goal's point from where it should be."""
    W = _world(lim, Q, goals)  # one forward kinematics for both
    return np.linalg.norm(_points(lim, Q, goals, W) - _targets(lim, Q, goals, W), axis=2)


def _world(lim, Q: np.ndarray, goals: list[Goal]):
    """Forward kinematics of just the goals' chains (the root down to each goal's joint)."""
    return lim.world(Q, joints=[lim.sk.index(g.joint) for g in goals])


def _free_columns(lim, free: np.ndarray):
    """The limit columns the free degrees of freedom can change (a structure only changes when a joint it
    spans turns); None with nothing free."""
    return lim.columns_of({int(j) for j in lim._dof_joint[free]}) if len(free) else None


def solve(lim, goals: list[Goal], q0=None, iters: int = ITERS, tol: float = TOL, starts: int = SEEDS) -> Result:
    """The allowed pose nearest ``q0`` (default rest) that brings the goals closest to their
    targets, moving only the joints the goals name (``Goal.chain``). When the descent from ``q0``
    stalls against a limit short of the targets, it starts again from up to ``starts`` other
    poses (the free joints' mid-range, then spread poses) and keeps the best."""
    q = np.zeros(lim.D) if q0 is None else np.asarray(lim.vector(q0) if isinstance(q0, dict) else q0, np.float64)
    best = _descend(lim, goals, q.copy(), iters, tol)
    if max(best.error) <= tol or starts <= 0:
        return best
    free = _moving(lim, goals)
    rng = np.random.default_rng(0)
    lo, hi = lim.range_lo[free], lim.range_hi[free]
    seeds = [(lo + hi) / 2] + [lo + rng.uniform(0.15, 0.85, len(free)) * (hi - lo) for _ in range(starts - 1)]
    w = np.array([g.weight for g in goals])
    for s in seeds:
        qs = q.copy()
        qs[free] = s
        r = _descend(lim, goals, qs, iters, tol)
        if r.allowed and (np.square(r.error) * w).sum() < (np.square(best.error) * w).sum():
            best = r
        if max(best.error) <= tol:
            break
    return best


def _descend(lim, goals: list[Goal], q: np.ndarray, iters: int, tol: float) -> Result:
    lim, q = lim.steer(q)
    free = _moving(lim, goals)
    cols = _free_columns(lim, free)  # q is allowed: a step that turns only free dofs can break only these
    wg = np.array([g.weight for g in goals])
    w = np.repeat(np.sqrt(wg), 3)
    h = 0.05  # degrees, for the finite-difference Jacobian
    it = 0
    errs = None  # the goals' errors at q, once known
    while it < iters:
        it += 1
        # residual and Jacobian (per free DOF, by central differences: one batched FK)
        Q = np.repeat(q[None], 1 + 2 * len(free), 0)
        idx = np.arange(len(free))
        Q[1 + 2 * idx, free] += h
        Q[2 + 2 * idx, free] -= h
        W = _world(lim, Q, goals)
        P = _points(lim, Q, goals, W) - _targets(lim, Q, goals, W)  # (N, G, 3) error vectors
        e = -P[0].reshape(-1)
        errs = np.linalg.norm(P[0], axis=1)
        if errs.max() < tol or not len(free):
            break
        J = ((P[1::2] - P[2::2]) / (2 * h)).reshape(len(free), -1).T  # (3G, F) metres per degree
        Jw, ew = J * w[:, None], e * w
        # damped least squares in degrees: (J^T J + lambda^2 I) dq = J^T e, lambda in metres/degree
        lam = DAMP * np.radians(1.0)
        dq = np.linalg.solve(Jw.T @ Jw + lam**2 * np.eye(len(free)), Jw.T @ ew)
        dq *= min(1.0, MAX_STEP / max(float(np.abs(dq).max()), 1e-12))  # scaled, not clipped: same direction
        # the longest step (1, 1/2, 1/4, ...) that keeps every limit; one batched check
        fr = 0.5 ** np.arange(HALVINGS + 1)
        C = np.repeat(q[None], len(fr), 0)
        C[:, free] += fr[:, None] * dq[None]
        C[:, free] = np.clip(C[:, free], lim.range_lo[free], lim.range_hi[free])
        # and, sliding along a limit, the nearest allowed poses to the full and half steps
        if cols is None:
            P2 = np.asarray(lim.project(C[:2]), np.float64).reshape(2, -1)
            C = np.concatenate([C, P2])
            ok = np.asarray(lim.allowed(C)).reshape(-1)
        else:
            ok_c = (lim.values(C, cols) <= 1.0 + 1e-6).all(1)
            # an allowed step projects onto itself; projected poses may turn other joints too, so they are
            # checked whole
            P2, ok_p = C[:2].copy(), ok_c[:2].copy()
            out = ~ok_c[:2]
            if out.any():
                P2[out] = np.asarray(lim.project(C[:2][out]), np.float64).reshape(int(out.sum()), -1)
                ok_p[out] = np.asarray(lim.allowed(P2[out])).reshape(-1)
            C = np.concatenate([C, P2])
            ok = np.concatenate([ok_c, ok_p])
        if not ok.any():
            break
        cand = C[ok]
        err = _error(lim, cand, goals)
        best = int(np.argmin((err**2 * wg).sum(1)))
        if (err[best] ** 2 * wg).sum() >= (errs**2 * wg).sum() - 1e-14:
            break  # pressed against a limit (or at the closest reach): nothing better is allowed
        q, errs = cand[best], err[best]
    if errs is None:
        errs = _error(lim, q[None], goals)[0]
    moved = sorted({lim.dofs[k][0] for k in free})
    return Result(q, [float(x) for x in errs], bool(lim.allowed(q)), it, moved)


def solve_frames(lim, goals: list[Goal], targets: np.ndarray, Q0=None, iters: int = 20, tol: float = TOL,
                 chunk: int = 256, slide: str = "project") -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Many poses at once: the same ``goals`` (joints, offsets, chains, weights) with per-pose ``targets``
    (N, G, 3), each pose descending from ``Q0`` (N, D) (default rest) by damped least squares, all poses in one
    batched forward kinematics and one batched limit check per step. Every step kept is allowed (the longest of
    1, 1/2, 1/4... that keeps every limit; a pose whose every step breaks one slides along it by projection, as
    ``solve`` does; ``slide`` "joints" holds one joint at a time still instead, some ten times quicker and a little less
    close at a limit). Returns (Q (N, D), errors (N, G) metres). Retargeting and baking
    use it: frames are independent, so a clip costs about as much as a few poses."""
    targets = np.asarray(targets, np.float64)
    N = len(targets)
    Q = np.zeros((N, lim.D)) if Q0 is None else np.array(Q0, np.float64).reshape(N, lim.D)
    lim, Q = lim.steer(Q)
    Q = np.array(Q, np.float64)
    free = _moving(lim, goals)
    errs = np.zeros((N, len(goals)))
    for a in range(0, N, chunk):
        Q[a : a + chunk], errs[a : a + chunk] = _descend_frames(lim, goals, targets[a : a + chunk],
                                                                Q[a : a + chunk], free, iters, tol, slide)  # fmt: skip
    return Q, errs


def _descend_frames(lim, goals, tg, Q, free, iters, tol, slide="project"):
    from .limits import _rodrigues

    n, nf = len(Q), len(free)
    wg = np.array([g.weight for g in goals])
    w = np.repeat(np.sqrt(wg), 3)
    joints = [lim.sk.index(g.joint) for g in goals]
    offs = [np.asarray(g.offset, np.float64) for g in goals]
    lam = DAMP * np.radians(1.0)
    fr = 0.5 ** np.arange(BATCH_HALVINGS + 1)
    cols = _free_columns(lim, free)
    dj = lim._dof_joint[free]
    # which goal each free DOF can move (its joint is the goal joint or above it), and the DOFs turned after it
    # on the same joint (its world axis is the joint's frame with those undone)
    moves = np.array([[int(dj[i]) in lim._anc[j] for j in joints] for i in range(nf)], bool)  # (F, G)
    later = [[int(m) for m in np.flatnonzero(lim._dof_joint == dj[i]) if m > free[i]] for i in range(nf)]

    def fk(Qs):
        R, t = lim.world(Qs, joints=joints)
        P = np.stack([np.einsum("nab,b->na", R[:, j], o) + t[:, j] for j, o in zip(joints, offs, strict=True)], 1)
        return R, t, P

    live = np.ones(n, bool)
    R, t, P = fk(Q)
    E = np.linalg.norm(P - tg, axis=2)
    if not nf:
        return Q, E
    for _ in range(iters):
        live &= E.max(1) >= tol
        idx = np.flatnonzero(live)
        if not len(idx):
            break
        m = len(idx)
        q = Q[idx]
        Rm, tm, Pm = R[idx], t[idx], P[idx]
        # analytic Jacobian: a revolute DOF moves a point p by axis x (p - joint) per radian
        Jm = np.zeros((m, len(goals), 3, nf))
        for i in range(nf):
            v = np.broadcast_to(lim._dof_axis[free[i]], (m, 3))
            for k in later[i]:  # undo the DOFs turned after this one on the same joint
                v = np.einsum("nba,nb->na", _rodrigues(lim._dof_axis[k], np.radians(q[:, k])), v)
            ax = np.einsum("nab,nb->na", Rm[:, dj[i]], v)
            for g in np.flatnonzero(moves[i]):
                Jm[:, g, :, i] = np.cross(ax, Pm[:, g] - tm[:, dj[i]]) * np.radians(1.0)
        Jm = Jm.reshape(m, -1, nf)
        e = (tg[idx] - Pm).reshape(m, -1)
        Jw, ew = Jm * w[None, :, None], e * w[None]
        A = np.einsum("mgi,mgj->mij", Jw, Jw) + lam**2 * np.eye(nf)[None]
        dq = np.linalg.solve(A, np.einsum("mgi,mg->mi", Jw, ew)[..., None])[..., 0]
        dq *= np.minimum(1.0, MAX_STEP / np.maximum(np.abs(dq).max(1), 1e-12))[:, None]
        C = np.repeat(q[:, None], len(fr), 1)  # (m, H, D)
        C[:, :, free] += fr[None, :, None] * dq[:, None, :]
        C[:, :, free] = np.clip(C[:, :, free], lim.range_lo[free], lim.range_hi[free])
        flat = C.reshape(-1, lim.D)
        Rc, tc, Pc = fk(flat)
        ce = np.linalg.norm(Pc - np.repeat(tg[idx], len(fr), 0), axis=2).reshape(m, len(fr), -1)
        raw = (ce**2 * wg).sum(2)
        # the best step that keeps every limit, checked lazily: each pose's best-scoring step first, the next
        # only for the poses whose better steps broke a limit (most steps are allowed)
        order = np.argsort(raw, 1)
        ok = np.zeros((m, len(fr)), bool)
        tried = np.zeros((m, len(fr)), bool)
        todo = np.arange(m)
        for r_ in range(len(fr)):
            if not len(todo):
                break
            h_ = order[todo, r_]
            Ch = C[todo, h_]
            okh = np.asarray(lim.allowed(Ch)).reshape(-1) if cols is None else (
                lim.values(Ch, cols) <= 1.0 + 1e-6).all(1)  # fmt: skip
            ok[todo, h_] = okh
            tried[todo, h_] = True
            todo = todo[~okh]
        score = np.where(ok, raw, np.inf)
        best = np.argmin(score, 1)
        cur = (E[idx] ** 2 * wg).sum(1)
        better = score[np.arange(m), best] < cur - 1e-14
        pick = np.flatnonzero(better) * len(fr) + best[better]
        rows = idx[better]
        Q[rows] = flat[pick]
        E[rows] = ce[np.flatnonzero(better), best[better]]
        R[rows], t[rows], P[rows] = Rc[pick], tc[pick], Pc[pick]
        # a pose whose every step breaks a limit slides along it: the nearest allowed poses to its full and
        # half steps (one batched projection for all such poses)
        blocked = (tried & ~ok).any(1)  # a better step broke a limit
        live[idx[~better & ~blocked]] = False  # converged: the best step is allowed and no better
        stuck = np.flatnonzero(~better & blocked)
        if len(stuck):
            if slide == "joints":
                still = np.unique(dj)
                n2 = 2 * len(still)
                # (S, joints, 2, D): the full and a quarter step
                Ps = np.repeat(C[stuck][:, None, [0, 2]], len(still), 1)
                for i, j in enumerate(still):
                    own = free[dj == j]
                    Ps[:, i][:, :, own] = q[stuck][:, None, own]
                Ps = Ps.reshape(-1, lim.D)
                fine = (lim.values(Ps, cols) <= 1.0 + 1e-6).all(1).reshape(len(stuck), n2)
            else:
                Cs = C[stuck][:, :2].reshape(-1, lim.D)
                Ps = np.asarray(lim.project(Cs), np.float64).reshape(-1, lim.D)
                n2 = 2
                fine = np.ones((len(stuck), 2), bool)
            Rs_, ts_, Pss = fk(Ps)
            es = np.linalg.norm(Pss - np.repeat(tg[idx[stuck]], n2, 0), axis=2).reshape(len(stuck), n2, -1)
            sc = np.where(fine, (es**2 * wg).sum(2), np.inf)
            b2 = np.argmin(sc, 1)
            # a slide must gain (1 % of the squared error, or reach the tolerance) to be worth another projection
            ok2 = sc[np.arange(len(stuck)), b2] < np.minimum(0.99 * cur[stuck], cur[stuck] - 1e-14)
            pk = np.flatnonzero(ok2) * n2 + b2[ok2]
            r2 = idx[stuck[ok2]]
            Q[r2], E[r2] = Ps[pk], es[np.flatnonzero(ok2), b2[ok2]]
            R[r2], t[r2], P[r2] = Rs_[pk], ts_[pk], Pss[pk]
            live[idx[stuck[~ok2]]] = False  # at a limit or the closest reach
    return Q, E


# ------------------------------------------------------------------ controls built on goals
def two_bone(end: str, target, pole=None, offset=(0.0, 0.0, 0.0), pole_weight: float = 1e-4) -> list[Goal]:
    """An arm or leg: ``end`` (a hand, a foot) reaches ``target`` moving the two limb joints above
    it; with ``pole`` the middle joint (elbow, knee) is drawn toward that point, lightly, so it
    picks the side the bend goes to without pulling the end off its target."""
    goals = [Goal(end, tuple(target), offset=tuple(offset), chain=2)]
    if pole is not None:
        goals.append(Goal(end, tuple(pole), weight=pole_weight, chain=0))
    return goals


def _pole_goals(lim, goals: list[Goal]) -> list[Goal]:
    """Resolve a pole goal (chain=0) onto the middle joint of the limb above its end."""
    out = []
    for g in goals:
        if g.chain == 0 and g.aim is None:
            j = lim.sk.index(g.joint)
            has = {int(x) for x in lim._dof_joint}
            p = int(lim.parents[j])
            while p >= 0 and p not in has:
                p = int(lim.parents[p])
            # the middle joint's own point is placed by the joint above it
            out.append(Goal(lim.sk.joints[p], g.target, weight=g.weight, chain=1))
        else:
            out.append(g)
    return out


def spline(joints: list[str], curve, weight: float = 1.0) -> list[Goal]:
    """A chain (spine, neck, tail, tentacle) along a curve: ``curve`` (K, 3) points; each joint
    after the first goes to the point at its share of the curve's length (by the chain's rest
    proportions this is the same as by arc length when the curve is as long as the chain)."""
    curve = np.asarray(curve, np.float64)
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    goals = []
    n = len(joints)
    for i, j in enumerate(joints[1:], start=1):
        x = s[-1] * i / (n - 1)
        k = min(int(np.searchsorted(s, x, side="right")) - 1, len(seg) - 1)
        t = (x - s[k]) / max(seg[k], 1e-12)
        goals.append(Goal(j, tuple(curve[k] + t * (curve[k + 1] - curve[k])), weight=weight, chain=1))
    return goals


def look_at(joint: str, target, aim=(0.0, 0.0, 1.0), chain: int = 1, weight: float = 1.0) -> Goal:
    """Point ``aim`` (a direction in ``joint``'s frame) at ``target``; ``chain`` joints from
    ``joint`` up may turn (a head alone, or head and neck)."""
    return Goal(joint, tuple(target), aim=tuple(aim), chain=chain, weight=weight)


def solve_controls(lim, goals: list[Goal], q0=None, **kw) -> Result:
    """``solve`` with pole goals (from ``two_bone``) resolved onto their limbs' middle joints."""
    return solve(lim, _pole_goals(lim, goals), q0, **kw)


# ------------------------------------------------------------------ reach: what the animator sees
def _nice(name: str) -> str:
    name = name.replace("__", " ").replace("_", " ")
    for side, word in ((".L", " (left)"), (".R", " (right)")):
        if name.endswith(side):
            name = name[: -len(side)] + word
    return name


def plain_words(cause: str) -> str:
    """A limit's cause as an animator would say it (no units, no internal names)."""
    kind, _, what = cause.partition(":")
    if kind == "range":
        joint, _, dof = what.rpartition(".")
        return f"{_nice(joint)} at the end of its {_nice(dof)}"
    if kind == "bone":
        a, _, b = what.partition("/")
        return f"bone of the {_nice(a)} meets the {_nice(b)}"
    nice = _nice(what)
    if kind == "muscle":
        return f"{nice} fully stretched"
    if kind == "ligament":
        return f"{nice} ligament taut"
    if kind == "soft_tissue":
        return f"flesh pressing at the {nice}"
    return nice


def colour(margin: float) -> tuple[float, float, float]:
    """Neutral with room to spare, through amber, to red at the limit."""
    if margin >= WARN:
        return NEUTRAL
    s = 1.0 - max(margin, 0.0) / WARN  # 0 at WARN, 1 at the limit
    a, b = (NEUTRAL, AMBER) if s < 0.5 else (AMBER, RED)
    f = s * 2 if s < 0.5 else s * 2 - 1
    return tuple(float(x + f * (y - x)) for x, y in zip(a, b, strict=True))


def reach(lim, q) -> dict[str, dict]:
    """Per joint with degrees of freedom: ``margin`` (1 = rest, 0 = at the limit), ``colour``
    (RGB 0-1) and ``why`` (the nearest limit in plain words, empty while there is room)."""
    return _reach_of(lim.margin(q))


def reach_many(lim, Q) -> list[dict[str, dict]]:
    """``reach`` of many poses (N, D), their limits checked in one batch."""
    return [_reach_of(m) for m in lim.margins(Q)]


def _reach_of(m: dict) -> dict[str, dict]:
    out = {}
    for joint, (marg, cause) in m["joints"].items():
        out[joint] = {
            "margin": marg,
            "colour": colour(marg),
            "why": plain_words(cause) if marg < WARN else "",
        }
    return out


# ------------------------------------------------------------------ mirroring (A7)
MIRROR_PROBE = 20.0  # degrees: the turn each degree of freedom is tried with to find its mirror's sign


def other_side(joint: str) -> str | None:
    """The joint's partner on the body's other side (``.L``/``.R``, ``l_``/``r_``, ``_l``/``_r``,
    ``Left``/``Right``), or None for a centre joint."""
    for a, b in ((".L", ".R"), ("_l", "_r"), ("_L", "_R")):
        if joint.endswith(a):
            return joint[: -len(a)] + b
        if joint.endswith(b):
            return joint[: -len(b)] + a
    for a, b in (("l_", "r_"), ("L_", "R_"), ("Left", "Right"), ("left", "right")):
        if joint.startswith(a):
            return b + joint[len(a) :]
        if joint.startswith(b):
            return a + joint[len(b) :]
    return None


def is_left(joint: str) -> bool:
    return joint.endswith((".L", "_l", "_L")) or joint.startswith(("l_", "L_", "Left", "left"))


@dataclass
class MirrorMap:
    """How a pose mirrors across the body's midplane: degree of freedom ``k`` becomes ``sign[k]`` times
    degree of freedom ``to[k]`` (its partner on the other side, or itself on a centre joint). ``error``
    is the worst mismatch found while probing (0 for a symmetric rig)."""

    to: np.ndarray
    sign: np.ndarray
    normal: np.ndarray
    error: float


def mirror_map(lim) -> MirrorMap:
    """Find, for any skeleton, which degree of freedom mirrors onto which and with what sign: the midplane
    comes from the rest positions of left and right joints, and each degree of freedom is turned by
    ``MIRROR_PROBE`` degrees and matched, both signs tried, against its partner's turn reflected in that
    plane. Built once per limits object."""
    memo = lim.__dict__.get("_mirror_map")
    if memo is not None:
        return memo
    sk = lim.sk
    names = list(sk.joints)
    _, t0 = lim.world(np.zeros((1, lim.D)))
    pairs = [(i, names.index(o)) for i, n in enumerate(names) if is_left(n) and (o := other_side(n)) in names]
    if pairs:
        d = np.sum([t0[0, a] - t0[0, b] for a, b in pairs], axis=0)
        normal = d / max(np.linalg.norm(d), 1e-12)
    else:  # no sides: mirror across the x = 0 plane
        normal = np.array([1.0, 0.0, 0.0])
    M = np.eye(3) - 2.0 * np.outer(normal, normal)
    jmap = np.array([names.index(o) if (o := other_side(n)) in names else i for i, n in enumerate(names)])
    to = np.arange(lim.D)
    for k, (joint, dof) in enumerate(lim.dofs):
        o = other_side(joint)
        if o is not None and (o, dof) in lim._index:
            to[k] = lim._index[(o, dof)]
    R0, _ = lim.world(np.zeros((1, lim.D)))
    R0 = R0[0]
    sign, worst = np.ones(lim.D), 0.0
    for k in range(lim.D):
        Q = np.zeros((3, lim.D))
        Q[0, k] = MIRROR_PROBE
        Q[1, to[k]] = MIRROR_PROBE
        Q[2, to[k]] = -MIRROR_PROBE
        R, _ = lim.world(Q)
        dR = R @ np.swapaxes(R0, -1, -2)[None]  # each joint's world turn from rest
        want = (M @ dR[0] @ M)[jmap]  # the probe's turns, reflected and moved to the other side
        errs = [float(np.abs(dR[c] - want).max()) for c in (1, 2)]
        sign[k] = 1.0 if errs[0] <= errs[1] else -1.0
        worst = max(worst, min(errs))
    memo = MirrorMap(to, sign, normal, worst)
    lim.__dict__["_mirror_map"] = memo
    return memo


def mirror(lim, q, side: str = "flip") -> np.ndarray:
    """The mirrored pose. ``side``: "flip" swaps the two sides (and mirrors the centre: a lean left becomes a
    lean right); "left" copies the left side onto the right, "right" the right onto the left (a symmetric
    pose; the centre is kept). The result is not projected; callers keep it inside the limits."""
    if side not in ("flip", "left", "right"):
        raise ValueError("side: 'flip', 'left' or 'right'")
    m = mirror_map(lim)
    q = np.asarray(q, np.float64)
    flipped = np.empty_like(q)
    flipped[m.to] = m.sign * q
    if side == "flip":
        return flipped
    out = q.copy()
    for k, (joint, _dof) in enumerate(lim.dofs):
        if m.to[k] != k and is_left(joint) == (side == "right"):  # a side joint with a partner
            out[k] = flipped[k]  # the target side takes the source side's mirrored values
    return out


# ------------------------------------------------------------------ scene keys (joint-local XYZ Euler)
def _dof_rotation(lim, ks, angles) -> np.ndarray:
    from .limits import _rodrigues

    R = np.eye(3)
    for k, a in zip(ks, angles, strict=True):
        R = R @ _rodrigues(lim._dof_axis[k], np.radians([a]))[0]
    return R


def euler_of(lim, q) -> dict[str, list[float]]:
    """Each joint that is turned, as the scene keys' joint-local XYZ Euler degrees (R = Rz Ry Rx)."""
    q = np.asarray(q, np.float64)
    out: dict[str, list[float]] = {}
    for j in sorted({int(x) for x in lim._dof_joint}):
        ks = np.flatnonzero(lim._dof_joint == j)
        if not np.any(q[ks]):
            continue
        R = _dof_rotation(lim, ks, q[ks])
        ay = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
        ax = np.arctan2(R[2, 1], R[2, 2])
        az = np.arctan2(R[1, 0], R[0, 0])
        out[lim.sk.joints[j]] = [float(np.degrees(a)) for a in (ax, ay, az)]
    return out


def _dof_rotations(lim, ks, A: np.ndarray) -> np.ndarray:
    """(N, 3, 3): ``_dof_rotation`` for N rows of angles (N, len(ks)) degrees."""
    from .limits import _rodrigues

    R = np.broadcast_to(np.eye(3), (len(A), 3, 3)).copy()
    for i, k in enumerate(ks):
        R = R @ _rodrigues(lim._dof_axis[k], np.radians(A[:, i]))
    return R


def _euler_rotations(E: np.ndarray) -> np.ndarray:
    """(N, 3, 3) from (N, 3) joint-local XYZ Euler degrees (R = Rz Ry Rx), as ``skinning.euler_xyz``."""
    from .limits import _rodrigues

    a = np.asarray(E, np.float64)
    X, Y, Z = (np.eye(3)[i] for i in range(3))
    return _rodrigues(Z, np.radians(a[:, 2])) @ _rodrigues(Y, np.radians(a[:, 1])) @ _rodrigues(X, np.radians(a[:, 0]))


def euler_of_many(lim, Q) -> list[dict[str, list[float]]]:
    """``euler_of`` of many poses (N, D), each joint's rotation worked out for all poses at once."""
    Q = np.asarray(Q, np.float64).reshape(-1, lim.D)
    out: list[dict[str, list[float]]] = [{} for _ in range(len(Q))]
    for j in sorted({int(x) for x in lim._dof_joint}):
        ks = np.flatnonzero(lim._dof_joint == j)
        rows = np.flatnonzero(np.any(Q[:, ks] != 0, axis=1))
        if not len(rows):
            continue
        R = _dof_rotations(lim, ks, Q[rows][:, ks])
        ay = -np.arcsin(np.clip(R[:, 2, 0], -1.0, 1.0))
        ax = np.arctan2(R[:, 2, 1], R[:, 2, 2])
        az = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        E = np.degrees(np.stack([ax, ay, az], 1))
        name = lim.sk.joints[j]
        for r, e in zip(rows, E, strict=True):
            out[int(r)][name] = [float(x) for x in e]
    return out


def _about(a: np.ndarray, b: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """(N,) radians about ``axis`` from the directions ``a`` to ``b`` (N, 3), seen along it."""
    return np.arctan2((np.cross(a, b) * axis).sum(-1), (a * b).sum(-1) - (a @ axis) * (b @ axis))


def reach_angles(a1, a2, v, way: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The two pairs of angles (radians, (N,) each) about the unit axes ``a1`` and then ``a2`` that turn the direction
    ``v`` to ``way`` (N, 3), or as near to it as they can."""
    along = a2 * (a2 @ v)
    c0, c1, c2 = a1 @ along, a1 @ (v - along), a1 @ np.cross(a2, v)  # a1 . way = c0 + c1 cos + c2 sin
    mid, size = np.arctan2(c2, c1), max(float(np.hypot(c1, c2)), 1e-12)
    half = np.arccos(np.clip((way @ a1 - c0) / size, -1.0, 1.0))
    return [(_about(_axis_turns(a2, q2) @ v, way, a1), q2) for q2 in (mid + half, mid - half)]


def three_angles(axes, R: np.ndarray, first=0.0) -> list[np.ndarray]:
    """The two sets (N, 3) of angles in degrees about three unit axes, one after the other, that make the rotations
    ``R`` (N, 3, 3). Where the first and the last axis have become one, the first angle is ``first``."""
    a1, a2, a3 = axes
    R = np.asarray(R, np.float64)
    w = R @ a3
    square = np.cross(a3, np.eye(3)[int(np.argmin(np.abs(a3)))])
    square /= np.linalg.norm(square)
    flat = np.linalg.norm(np.cross(w, a1), axis=1) < 1e-7
    out = []
    for q1, q2 in reach_angles(a1, a2, a3, w):
        q1 = np.where(flat, np.radians(first), q1)
        left = R @ square
        back = np.einsum("nba,nb->na", _axis_turns(a1, q1) @ _axis_turns(a2, q2), left)
        out.append(np.degrees(np.stack([q1, q2, _about(np.broadcast_to(square, back.shape), back, a3)], 1)))
    return out


def ball_angles(lim, ks, R: np.ndarray, near: np.ndarray | None = None) -> np.ndarray:
    """(N, 3): the angles in degrees of a joint's three degrees of freedom ``ks`` that make the rotations ``R`` (N, 3, 3),
    in closed form. Two sets of angles make every rotation: the one nearest to ``near`` (N, 3) is given (whole turns
    added where that is nearer), or without it the one inside the joint's ranges, the smaller of two."""
    axes = [lim._dof_axis[k] / np.linalg.norm(lim._dof_axis[k]) for k in ks]
    if near is None:
        both = three_angles(axes, R)
        return inner(both, lim.range_lo[ks], lim.range_hi[ks])
    near = np.asarray(near, np.float64)
    both = [near + (q - near + 180.0) % 360.0 - 180.0 for q in three_angles(axes, R, near[:, 0])]
    cost = [((q - near) ** 2).sum(1) for q in both]
    return np.where((cost[1] < cost[0] - 1e-9)[:, None], both[1], both[0])


def inner(both: list[np.ndarray], lo, hi) -> np.ndarray:
    """Of two sets of angles in degrees (N, K) each row's one that is inside the ranges, or least outside; of two such
    the smaller."""
    both = [(q + 180.0) % 360.0 - 180.0 for q in both]
    cost = [1e3 * (np.maximum(lo - q, 0) + np.maximum(q - hi, 0)).max(1) + np.abs(q).sum(1) for q in both]
    return np.where((cost[1] < cost[0] - 1e-9)[:, None], both[1], both[0])


def _axis_turns(axis: np.ndarray, rad: np.ndarray) -> np.ndarray:
    from .limits import _rodrigues

    return _rodrigues(axis, np.asarray(rad, np.float64))


def balls(lim) -> list[np.ndarray]:
    """The degrees of freedom of every joint that has three."""
    out = lim.__dict__.get("_balls")
    if out is None:
        ks = [np.flatnonzero(lim._dof_joint == j) for j in sorted({int(x) for x in lim._dof_joint})]
        out = lim.__dict__["_balls"] = [k for k in ks if len(k) == 3]
    return out


def nearer(lim, q: np.ndarray, to: np.ndarray) -> np.ndarray:
    """Pose ``q`` (D,) with the angles of each ball joint written the way nearest to those of ``to``, the same rotations:
    going from ``to`` to it then takes the short way."""
    q, to = np.asarray(q, np.float64), np.asarray(to, np.float64)
    out = q
    for ks in balls(lim):
        if np.abs(q[ks] - to[ks]).max() > 60.0:
            out = out.copy() if out is q else out
            out[ks] = ball_angles(lim, ks, _dof_rotations(lim, ks, q[None, ks]), to[None, ks])[0]
    return out


def dofs_of(lim, euler: dict) -> np.ndarray:
    """The degree-of-freedom pose closest to scene-key Euler rotations ({joint: [x, y, z] degrees}); a
    rotation a joint's degrees of freedom cannot make is matched as closely as they allow."""
    return dofs_of_many(lim, [euler])[0]


def dofs_of_many(lim, eulers: list[dict]) -> np.ndarray:
    """(N, D): ``dofs_of`` for many keys at once (an imported clip's keys: one batched Gauss-Newton per joint
    instead of one per key and joint)."""
    N = len(eulers)
    Q = np.zeros((N, lim.D))
    joints = list(lim.sk.joints)
    names = {n for e in eulers for n in e}
    for name in sorted(names):
        if name not in joints:
            continue
        ks = np.flatnonzero(lim._dof_joint == lim.sk.index(name))
        if not len(ks):
            continue
        rows = np.array([i for i, e in enumerate(eulers) if name in e], np.int64)
        want = _euler_rotations(np.array([np.asarray(eulers[i][name], np.float64)[:3] for i in rows]))
        if len(ks) == 3:
            Q[rows[:, None], ks[None, :]] = ball_angles(lim, ks, want)
            continue
        a = np.zeros((len(rows), len(ks)))
        live = np.ones(len(rows), bool)
        n = len(ks)
        for _ in range(30):  # Gauss-Newton on the rotation's entries, each row until it has converged
            idx = np.flatnonzero(live)
            if not len(idx):
                break
            ai = a[idx]
            r = (_dof_rotations(lim, ks, ai) - want[idx]).reshape(len(idx), 9)
            done = np.abs(r).max(1) < 1e-10
            live[idx[done]] = False
            idx, ai, r = idx[~done], ai[~done], r[~done]
            if not len(idx):
                break
            J = np.empty((len(idx), 9, n))
            for i in range(n):
                d = np.zeros(n)
                d[i] = 1e-4
                J[:, :, i] = ((_dof_rotations(lim, ks, ai + d) - _dof_rotations(lim, ks, ai - d)) / 2e-4).reshape(-1, 9)
            a[idx] = ai - np.einsum("nij,nj->ni", np.linalg.pinv(J), r)
        Q[rows[:, None], ks[None, :]] = a
    return Q
