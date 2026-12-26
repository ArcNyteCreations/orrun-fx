# SPDX-License-Identifier: GPL-3.0-or-later
"""Fit the template's shape, pose and segment sizes to a body's surface (articulated ICP, Gauss-Newton).

Hinges, sizes and shape all have analytic derivatives. Tips found on the target lead the first rounds; after them the
nearest surface facing the same way does, in both directions."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .landmarks import Tips, level_centre
from .template import FINGER, Template

NOISE = 0.003  # metres: how closely a surface point should be matched
TIP_NOISE = 0.004


def rodrigues(axis, ang):
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


@dataclass
class State:
    move: np.ndarray  # whole body: shift
    size: float  # and scale
    beta: np.ndarray
    turn: np.ndarray
    grow: np.ndarray


@dataclass
class Fitted:
    points: np.ndarray  # the template's skin on the target
    joints: np.ndarray  # (J, 3)
    turned: np.ndarray  # (J, 3, 3) rotation of each joint from the template's rest
    state: State
    tips: dict[str, int]  # template tip name -> target point
    notes: list[str] = field(default_factory=list)


class Model:
    def __init__(self, t: Template):
        self.t = t
        self.pos = t.bind[:, :3, 3]
        J = len(t.names)
        self.own = [[] for _ in range(J)]
        for i, tr in enumerate(t.turns):
            self.own[tr.joint].append(i)
        self.grows = {j: i for i, (j, _s) in enumerate(t.stretch)}
        self.tj = np.array([tr.joint for tr in t.turns])
        self.sj = np.array([j for j, _ in t.stretch])

    def zero(self) -> State:
        t = self.t
        return State(np.zeros(3), 1.0, np.zeros(len(t.shapes)), np.zeros(len(t.turns)), np.zeros(len(t.stretch)))

    def frames(self, s: State):
        """Per joint: affine 3x4 from the shaped rest, rest joint, posed joint; per hinge: its world axis now."""
        t = self.t
        j0 = self.pos + np.tensordot(s.beta, t.joint_shapes, 1)
        J = len(t.names)
        A, T = np.empty((J, 3, 3)), np.empty((J, 3))
        axes = np.empty((len(t.turns), 3))
        for j in range(J):
            p = t.parents[j]
            Ap, Tp = (s.size * np.eye(3), s.move) if p < 0 else (A[p], T[p])
            L = np.eye(3)
            for i in self.own[j]:
                axes[i] = Ap @ L @ t.turns[i].axis
                L = L @ rodrigues(t.turns[i].axis, s.turn[i])
            if j in self.grows:
                L = L * np.exp(s.grow[self.grows[j]])
            A[j] = Ap @ L
            T[j] = Ap @ j0[j] + Tp - A[j] @ j0[j]
        axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-300)
        return A, T, j0, np.einsum("jab,jb->ja", A, j0) + T, axes

    def points(self, s: State, fr=None, sub=slice(None)):
        t = self.t
        A, T, *_ = fr or self.frames(s)
        v = t.points[sub] + np.tensordot(s.beta, t.shapes[:, sub], 1)
        ji, jw = t.ji[sub], t.jw[sub]
        return np.einsum("vk,vkab,vb->va", jw, A[ji], v) + np.einsum("vk,vka->va", jw, T[ji])

    def jacobian(self, s: State, fr, sub):
        """(n, 3, P) of the posed points ``sub``: shift 3, size 1, shape, hinges, sizes."""
        t = self.t
        A, T, _j0, jp, axes = fr
        v = t.points[sub] + np.tensordot(s.beta, t.shapes[:, sub], 1)
        ji, jw = t.ji[sub], t.jw[sub]
        y = (np.einsum("vkab,vb->vka", A[ji], v) + T[ji]) * jw[..., None]  # each joint's share
        M = np.einsum("vk,vkab->vab", jw, A[ji])
        n = len(v)
        out = np.empty((n, 3, 4 + len(s.beta) + len(s.turn) + len(s.grow)))
        out[:, :, :3] = np.eye(3)
        out[:, :, 3] = (y.sum(1) - s.move) / s.size
        k = 4
        out[:, :, k : k + len(s.beta)] = np.einsum("vab,Bvb->vaB", M, t.shapes[:, sub])
        k += len(s.beta)
        for js, kind in ((self.tj, "turn"), (self.sj, "grow")):
            D = t.below[:, js][ji]  # (n, 8, K)
            S = np.einsum("vka,vkK->vaK", y, D) - np.einsum("vk,vkK->vK", jw, D)[:, None, :] * jp[js].T[None]
            if kind == "turn":
                S = np.cross(axes.T[None], S, axis=1)
            out[:, :, k : k + len(js)] = S
            k += len(js)
        return out

    def step(self, s: State, d: np.ndarray) -> State:
        nb, nt = len(s.beta), len(s.turn)
        return State(s.move + d[:3], s.size + d[3], s.beta + d[4 : 4 + nb], s.turn + d[4 + nb : 4 + nb + nt],
                     s.grow + d[4 + nb + nt :])  # fmt: skip

    def prior(self, s: State):
        """(residual, 1/spread) of every parameter; the whole-body shift and size are free."""
        t = self.t
        sig = np.concatenate([np.full(4, np.inf), np.full(len(s.beta), 1.0), [tr.sigma for tr in t.turns],
                              [g for _, g in t.stretch]])  # fmt: skip
        x = np.concatenate([s.move, [s.size], s.beta, s.turn, s.grow])
        inv = 1.0 / sig
        return np.where(np.isfinite(sig), x, 0.0) * inv, inv


def match_fingers(t: Template, posed_pts, posed_joints, v, tips: Tips, side: str, wrist: np.ndarray):
    """Which target tip is which finger: the order whose rigid fit from the template's hand is best."""
    from itertools import permutations

    names = [f"{side}_{f}" for f in ("thumb", *FINGER)]
    src = np.concatenate([posed_pts[[t.tips[n] for n in names]], posed_joints[[t.index(f"{side}_wrist")]]])
    dst_t = v[tips.hands[side]]
    w = np.array([1, 1, 1, 1, 1, 1.0])
    size = np.linalg.norm(src[2] - src[5])
    best = None
    for perm in permutations(range(5)):
        q = np.concatenate([dst_t[list(perm)], wrist[None]])
        a, b = src - src.mean(0), q - q.mean(0)
        H = (a * w[:, None]).T @ b
        U, S, Vt = np.linalg.svd(H)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        k = np.trace(np.diag(S) @ D) / (a**2).sum()
        err = np.sqrt(((k * a @ R.T - b) ** 2).sum(1).mean()) / size
        turn = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
        cost = err + 0.05 * max(turn - np.radians(60), 0.0)
        if best is None or cost < best[0]:
            best = (cost, perm, err)
    return {n: tips.hands[side][i] for n, i in zip(names, best[1], strict=True)}, best[2]


TAG = 0.012  # metres two different fingers count as further apart than they are


def _nearest_name(t: Template, names: dict[int, str], i: int) -> str:
    """The template finger whose tip is nearest to its skin point ``i``."""
    k = min(names, key=lambda q: float(np.linalg.norm(t.points[q] - t.points[i])))
    return names[k]


def _finger_tags(tips: Tips, part: np.ndarray, names: dict[int, str]) -> np.ndarray:
    """(n, 5) extra coordinates that hold different fingers apart in a nearest-point search; zero off the fingers."""
    out = np.zeros((len(part), 5))
    order = ("thumb", *FINGER)
    for sd, base in (("l", 1), ("r", 6)):
        for q, i in enumerate(tips.hands[sd]):
            if i in names:
                out[part == base + q, order.index(names[i][2:])] = TAG
    return out


def fit(
    t: Template, v, tips: Tips, tp_tips: Tips, tgt, tgt_n, near_hand, tgt_part, rounds: int = 24, log=None
) -> Fitted:
    """Fit to target skin ``v`` (samples ``tgt`` with normals ``tgt_n``). ``tp_tips``: the same tips found on the
    template itself, so both wrists are measured the same way. ``tgt_part``: ``tips.part`` of each sample."""
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree

    from .mesh import vertex_normals

    m = Model(t)
    s = m.zero()
    h1, h0 = np.ptp(v[:, 2]), np.ptp(t.points[:, 2])
    s.size = h1 / h0
    s.move = v[tips.head] - s.size * t.points[t.tips["head"]]
    s.move[2] = v[:, 2].min() - s.size * t.points[:, 2].min()
    notes: list[str] = []

    # arms: turn each shoulder so the hand points where the target's does
    wrist = {}
    marks = {"head": tips.head}
    for sd in "lr":
        tip0 = tp_tips.hands[sd][0]
        at_wrist = np.argmin(np.linalg.norm(t.points - m.pos[t.index(f"{sd}_wrist")], axis=1))
        back = tp_tips.dist[tip0] - tp_tips.dist[at_wrist]
        k = s.size
        wrist[sd] = level_centre(v, tips.dist, tips.hands[sd][0], back * k, 0.006 * h1, 0.25 * h1)
        w0 = level_centre(t.points, tp_tips.dist, tip0, back, 0.006 * h0, 0.25 * h0)
        a = m.pos[t.index(f"{sd}_uparm")]
        sh = s.size * a + s.move
        d0, d1 = w0 - a, wrist[sd] - sh
        d0, d1 = d0 / np.linalg.norm(d0), d1 / np.linalg.norm(d1)
        ax = np.cross(d0, d1)
        ang = np.arctan2(np.linalg.norm(ax), d0 @ d1)
        i = m.own[t.index(f"{sd}_uparm")]
        # hinge angles about (arm, side, front) that point the arm there
        axes = [t.turns[q].axis for q in i]
        aim = rodrigues(ax / max(np.linalg.norm(ax), 1e-12), ang) @ d0

        def miss(q, axes=axes, d0=d0, aim=aim):
            R = rodrigues(axes[0], q[0]) @ rodrigues(axes[1], q[1]) @ rodrigues(axes[2], q[2])
            return np.concatenate([R @ d0 - aim, 0.02 * q])

        r = least_squares(miss, np.zeros(3))
        s.turn[i] = r.x
        marks[f"{sd}_toe"] = tips.feet[sd]
    fr = m.frames(s)
    P = m.points(s, fr)
    open_hand = {}
    for sd in "lr":
        if len(tips.hands[sd]) == 5:
            got, err = match_fingers(t, P, fr[3], v, tips, sd, wrist[sd])
            open_hand[sd] = err < 0.25
            if open_hand[sd]:
                marks.update(got)
        else:
            open_hand[sd] = False
        if not open_hand[sd]:
            notes.append(f"{'left' if sd == 'l' else 'right'} hand: five separate fingers were not found")
    # fingers by name on both skins: a finger looks for its own finger first
    name_t = {t.tips[f"{sd}_{n}"]: f"{sd}_{n}" for sd in "lr" for n in ("thumb", *FINGER)}
    name_v = {i: n for n, i in marks.items() if n[2:] in ("thumb", *FINGER)}
    named = {i: _nearest_name(t, name_t, i) for sd in "lr" for i in tp_tips.hands[sd]}
    tags_t = _finger_tags(tp_tips, tp_tips.part, named)
    tags_q = _finger_tags(tips, tgt_part, name_v)
    turn_prior0 = s.turn.copy()  # the shoulder's starting turn is a finding, not a deviation
    keep = np.isin(m.tj, [t.index(f"{sd}_uparm") for sd in "lr"])
    turn_prior0[~keep] = 0.0

    mk = list(marks)
    mv = np.array([t.tips[k] for k in mk])
    mp = v[[marks[k] for k in mk]]
    mw = np.array([1 / 0.02 if k == "head" or k.endswith("toe") else 1 / TIP_NOISE for k in mk])
    rng = np.random.default_rng(0)
    dom = np.take_along_axis(t.ji, t.jw.argmax(1)[:, None], 1)[:, 0]
    hand_joint = np.array([n[2:] == "wrist" or any(f in n for f in ("thumb", *FINGER)) for n in t.names])
    hands = np.flatnonzero(hand_joint[dom])
    tree_b = cKDTree(np.concatenate([tgt, tgt_n * 0.03], 1))
    tree_h = cKDTree(np.concatenate([tgt, tgt_n * 0.01, tags_q], 1)[near_hand])
    hid = np.flatnonzero(near_hand)
    P_ = 4 + len(s.beta) + len(s.turn) + len(s.grow)
    ishand = np.zeros(len(t.points), bool)
    ishand[hands] = True
    for it in range(rounds):
        fr = m.frames(s)
        P = m.points(s, fr)
        H, g = np.zeros((P_, P_)), np.zeros(P_)
        r0, inv = m.prior(s)
        off = np.zeros(P_)
        off[4 + len(s.beta) : 4 + len(s.beta) + len(s.turn)] = turn_prior0
        r0 = r0 - off * inv
        fade = 1.0 if it < 8 else 0.35
        w = mw * fade
        J = m.jacobian(s, fr, mv)
        r = P[mv] - mp
        H += np.einsum("nda,ndb,n->ab", J, J, w**2)
        g += np.einsum("nda,nd,n->a", J, r, w**2)
        for sd in "lr":  # wrist centre against the ring centre found on the skin
            if it < 8:
                j = t.index(f"{sd}_wrist")
                q = np.flatnonzero((t.jw[:, 0] > 0) & (np.linalg.norm(t.points - m.pos[j], axis=1) < 0.045))
                J = m.jacobian(s, fr, q).mean(0)
                r = P[q].mean(0) - wrist[sd]
                H += J.T @ J / 0.015**2
                g += J.T @ r / 0.015**2
        lam = max(0.15, 1.0 * 0.85 ** max(it - 6, 0))
        if it >= 5:
            N = vertex_normals(P, t.faces)
            body = rng.choice(len(tgt), 3500, replace=False)
            vb = rng.choice(np.flatnonzero(~ishand), 1500, replace=False)
            vh = rng.choice(np.flatnonzero(ishand), 1500, replace=False)
            tm = cKDTree(np.concatenate([P, N * 0.03], 1))
            tmh = cKDTree(np.concatenate([P[hands], N[hands] * 0.01, tags_t[hands]], 1))
            src, dst = [], []
            _, i = tm.query(np.concatenate([tgt[body], tgt_n[body] * 0.03], 1), workers=-1)
            ok = ~near_hand[body]
            src.append(i[ok]), dst.append(body[ok])
            hb = rng.choice(hid, min(2500, len(hid)), replace=False)
            _, i = tmh.query(np.concatenate([tgt[hb], tgt_n[hb] * 0.01, tags_q[hb]], 1), workers=-1)
            src.append(hands[i]), dst.append(hb)
            _, i = tree_h.query(np.concatenate([P[vh], N[vh] * 0.01, tags_t[vh]], 1), workers=-1)
            src.append(vh), dst.append(hid[i])
            _, i = tree_b.query(np.concatenate([P[vb], N[vb] * 0.03], 1), workers=-1)
            src.append(vb), dst.append(i)
            a, b = np.concatenate(src), np.concatenate(dst)
            d = P[a] - tgt[b]
            nn = tgt_n[b]
            agree = np.einsum("nd,nd->n", N[a], nn)
            dist = np.linalg.norm(d, axis=1)
            c = np.where(near_hand[b], 0.006, 0.02) * (2.0 if it < 10 else 1.0)
            w = (agree > 0.4) / (1 + (dist / c) ** 2) ** 2  # Geman-McClure
            J = m.jacobian(s, fr, a)
            rn = np.einsum("nd,nd->n", d, nn)
            Jn = np.einsum("ndp,nd->np", J, nn)
            k = w / NOISE**2 * 0.1  # samples are correlated: a tenth of them count
            H += (Jn * k[:, None]).T @ Jn
            g += Jn.T @ (k * rn)
            Jf = J.reshape(-1, P_)
            kf = np.repeat(k * 0.05, 3)
            H += (Jf * kf[:, None]).T @ Jf
            g += Jf.T @ (kf * d.ravel())
            if log:
                gap = 1000 * np.abs(rn)
                log(f"round {it}: median {np.median(gap):.2f} mm, hand {np.median(gap[near_hand[b]]):.2f} mm")
        H += np.diag((inv**2) * lam * 10)
        g += inv * r0 * lam * 10
        H[np.diag_indices(P_)] += 1e-6 * np.trace(H) / P_ * 1e-3
        step = -np.linalg.solve(H, g)
        a = step[4 + len(s.beta) :]
        k = min(1.0, 0.5 / max(np.abs(a).max(), 1e-12))
        s = m.step(s, step * k)
    fr = m.frames(s)
    R = np.empty_like(fr[0])
    for j in range(len(R)):
        U, _S, Vt = np.linalg.svd(fr[0][j])
        R[j] = U @ Vt
    return Fitted(m.points(s, fr), fr[3], R, s, marks, notes)
