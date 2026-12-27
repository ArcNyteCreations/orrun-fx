# SPDX-License-Identifier: GPL-3.0-or-later
"""A real fist for any body: tight, so nothing in it can give when it lands.

The knuckles and middle joints fold right down, the fingertips press into the palm, the four fingers lie side by side, and the thumb
crosses outside, bent, its pad pressed on the middle segments of the index and middle fingers (never tucked inside, never sticking
out). Hands differ, so the angles are found on the body's own skin: each finger closes until its flesh presses ``PRESS`` into what it
meets, and the thumb is laid on the closed fingers. Worked out once per body and hand, then kept."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np

FINGERS = ("index", "middle", "ring", "pinky")
FOLD = {
    "1": 105.0,
    "2": 112.0,
    "3": 85.0,
}  # a finger rolled up as far as it goes, so nothing is left to hold inside; the knuckle gives when the palm is in the way
PRESS = 0.003  # [m] how deep flesh presses into flesh where it touches: a clenched fist has no gaps
DIG = 0.006  # [m] and the fingertips into the palm, which is the softest
SIDE = 0.001  # [m] and one finger into the next
TOGETHER = np.linspace(0.0, -25.0, 26)  # [degrees] how far a finger may lean to the middle one to touch it
THUMB = (
    ("1", "flexion"),
    ("1", "abduction"),
    ("1", "opposition"),
    ("2", "flexion"),
    ("2", "opposition"),
    ("3", "flexion"),
)
NAIL = np.radians(
    35
)  # the thumb's nail looks out of the fist and this far up to the knuckles: its pad presses with the side next to the palm
KEPT = 32
_MADE: OrderedDict = OrderedDict()


class Hand:
    """One hand's skin, posed by its joints as the plain skin is."""

    def __init__(self, lim, side: str):
        self.lim, self.side = lim, side
        sk, body = lim.sk, lim.ch.body
        pts = np.asarray(body.points, float)
        W = np.zeros((len(pts), lim.J))
        np.add.at(
            W, (np.arange(len(pts))[:, None], np.asarray(body.joint_indices)), np.asarray(body.joint_weights, float)
        )
        W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
        own = [
            j
            for j, n in enumerate(sk.joints)
            if n == f"{side}_wrist" or n.startswith(tuple(f"{side}_{f}" for f in (*FINGERS, "thumb")))
        ]
        keep = np.flatnonzero(W[:, own].sum(1) > 0.5)
        at = np.full(len(pts), -1)
        at[keep] = np.arange(len(keep))
        self.points, self.joints = pts[keep], own
        self.weights = W[np.ix_(keep, own)] / W[np.ix_(keep, own)].sum(1, keepdims=True)
        counts = np.asarray(body.face_counts, int)
        idx = np.asarray(body.face_indices, int)
        start = np.concatenate([[0], np.cumsum(counts)[:-1]])
        tris = np.concatenate(
            [
                np.stack([idx[start], idx[start + k], idx[start + k + 1]], 1)[counts > k + 1]
                for k in range(1, counts.max() - 1)
            ]
        )
        tris = at[tris]
        self.tris = tris[(tris >= 0).all(1)]
        most = np.array([sk.joints[own[k]].split("_", 1)[1] for k in self.weights.argmax(1)])
        self.part = np.array([m if m[-1:] in "123" else "palm" for m in most])
        self.wrist = sk.index(f"{side}_wrist")
        self.R0, self.t0 = (x[0] for x in lim.world(np.zeros((1, lim.D))))

    def index(self, joint: str, dof: str) -> int | None:
        return self.lim._index.get((f"{self.side}_{joint}", dof))

    def posed(self, Q, of=slice(None)):
        """(points (n, v, 3), joint turns, joint places) in the wrist's own space for poses ``Q`` (n, D); ``of``: these points only."""
        R, t = self.lim.world(np.atleast_2d(Q))
        Rw, tw = R[:, self.wrist], t[:, self.wrist]
        R, t = np.einsum("nba,njbc->njac", Rw, R), np.einsum("nba,njb->nja", Rw, t - tw[:, None])
        D = np.einsum("njab,jcb->njac", R[:, self.joints], self.R0[self.joints])
        s = t[:, self.joints] - np.einsum("njab,jb->nja", D, self.t0[self.joints])
        W, n = self.weights[of], len(Q := np.atleast_2d(Q))
        T = (W @ np.concatenate([D.reshape(n, -1, 9), s], 2).transpose(1, 0, 2).reshape(len(self.joints), -1)).reshape(
            len(W), n, 12
        )
        p = np.einsum("vnab,vb->nva", T[..., :9].reshape(len(W), n, 3, 3), self.points[of]) + T[..., 9:].transpose(
            1, 0, 2
        )
        return p, R, t

    def normals(self, p) -> np.ndarray:
        a, b, c = (p[self.tris[:, k]] for k in range(3))
        f = np.cross(b - a, c - a)
        n = np.zeros_like(p)
        for k in range(3):
            np.add.at(n, self.tris[:, k], f)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


class Skin:
    """Some of a hand's skin to press against: how far outside it a point is."""

    def __init__(self, points, normals):
        from scipy.spatial import KDTree

        self.p, self.n, self.tree = points, normals, KDTree(points)

    def off(self, x, near: int = 4) -> np.ndarray:
        """(n,): the distance of points out from the skin [m], below 0 inside it."""
        d, i = self.tree.query(x, k=near)
        w = 1.0 / np.maximum(d, 1e-4) ** 2
        w /= w.sum(1, keepdims=True)
        side = np.einsum("nkc,nkc->nk", x[:, None] - self.p[i], self.n[i])
        return (w * side).sum(1)


def _close(h: Hand, q, f: str) -> np.ndarray:
    """A finger rolled shut: middle and tip joint first, then the knuckle, each as far as the flesh lets it."""
    ks: Any = [h.index(f"{f}{k}", "flexion") for k in "123"]
    p0 = h.posed(np.zeros_like(q))[0][0]
    palm = h.part == "palm"
    skin = Skin(p0[palm], h.normals(p0)[palm])
    mine = np.flatnonzero(np.isin(h.part, [f"{f}2", f"{f}3"]))
    top = np.minimum([FOLD[k] for k in "123"], h.lim.box_hi[ks])
    few = max(3, len(mine) // 20)

    def best(share, tips):
        a, b = (x.ravel() for x in np.meshgrid(share, tips))
        Q = np.repeat(q[None], len(a), 0)
        Q[:, ks] = np.stack([a, b, b], 1) * top
        P = h.posed(Q, mine)[0]
        off = np.partition(skin.off(P.reshape(-1, 3)).reshape(len(a), -1), few, 1)[:, few]
        i = int(
            np.argmin(
                1.5 * (1.0 - a)
                + 8.0 * (1.0 - b)
                + 900.0 * np.maximum(-DIG - off, 0.0)
                + 250.0 * np.maximum(off + DIG, 0.0)
            )
        )
        return a[i], b[i]

    a, b = best(np.linspace(0.6, 1.0, 9), np.linspace(0.6, 1.0, 9))
    a, b = best(np.clip(a + np.linspace(-0.04, 0.04, 5), 0, 1), np.clip(b + np.linspace(-0.04, 0.04, 5), 0, 1))
    q = q.copy()
    q[ks] = np.array([a, b, b]) * top
    return q


def _beside(h: Hand, q, f: str, other: str) -> np.ndarray:
    """A folded finger leant toward its neighbour until the two touch."""
    k = h.index(f"{f}1", "spread")
    if k is None:
        return q
    P = h.posed(q)[0][0]
    their = np.isin(h.part, [f"{other}{i}" for i in "23"])
    skin = Skin(P[their], h.normals(P)[their])
    # the front of the fist, and its lower half: two fingers that touch only at their middle joints leave a gap under them
    mine = np.flatnonzero(h.part == f"{f}2")
    j2, j3 = (h.posed(q)[2][0, h.lim.sk.index(f"{h.side}_{f}{k}")] for k in "23")
    mine = mine[(P[mine] - j2) @ (j3 - j2) > 0.45 * ((j3 - j2) @ (j3 - j2))]
    Q = np.repeat(q[None], len(TOGETHER), 0)
    Q[:, k] = np.clip(TOGETHER, h.lim.box_lo[k], None)
    few = max(2, len(mine) // 10)
    off = np.array([np.partition(skin.off(x), few)[few] for x in h.posed(Q, mine)[0]])
    return Q[int(np.argmin(np.abs(off + SIDE)))]


def _thumb(h: Hand, q) -> np.ndarray:
    """The thumb laid across the closed fingers: its pad on the middle segments of index and middle finger, its tip toward the ring one."""
    from scipy.optimize import least_squares

    ks = [h.index(f"thumb{k}", d) for k, d in THUMB]
    have = [i for i, k in enumerate(ks) if k is not None]
    ks = np.array([ks[i] for i in have])
    if not len(ks):
        return q
    P, R, t = h.posed(q)
    P, R, t = P[0], R[0], t[0]
    sk, s = h.lim.sk, h.side
    at = lambda n: t[sk.index(f"{s}_{n}")]  # noqa: E731
    N = h.normals(P)
    fingers = np.isin(h.part, [f"{f}{k}" for f in FINGERS for k in "123"])
    skin, palm = Skin(P[fingers], N[fingers]), h.part == "palm"
    rest = Skin(P[palm], N[palm])
    mids = [0.5 * (at(f"{f}2") + at(f"{f}3")) for f in FINGERS[:3]]
    across = _unit(mids[1] - mids[0])
    along = _unit(at("index3") - at("index2") + at("middle3") - at("middle2"))
    out = np.cross(along, across)
    knuckles = np.mean([at(f"{f}1") for f in FINGERS], 0)
    out = _unit(
        out if out @ (np.mean(mids, 0) - knuckles) > 0 else -out
    )  # away from the fist, off the fingers' middle segments
    nail = np.cos(NAIL) * out - np.sin(NAIL) * along
    # the pad of the thumb: the skin of its last segment on the bending side
    tip3, tip0 = sk.index(f"{s}_thumb3"), sk.index(f"{s}_thumb_null")
    outer = np.flatnonzero(np.isin(h.part, ["thumb2", "thumb3"]))
    last = np.flatnonzero(h.part == "thumb3")
    q0 = q.copy()
    q0[ks] = 0.0
    p0, r0, t0 = (x[0] for x in h.posed(q0))
    bend = h.index("thumb3", "flexion")
    q1 = q0.copy()
    q1[bend] += 5.0
    way = h.posed(q1)[2][0, tip0] - t0[tip0]
    seg = _unit(t0[tip0] - t0[tip3])
    way = _unit(way - seg * (way @ seg))  # where the pad faces
    n0 = h.normals(p0)
    pad = last[(n0[last] @ way > 0.6) & ((p0[last] - t0[tip3]) @ seg > 0.25 * np.linalg.norm(t0[tip0] - t0[tip3]))]
    if len(pad) < 3:
        pad = last
    is_pad, is_last = np.isin(outer, pad), np.isin(outer, last)
    way3 = r0[tip3].T @ way
    lo, hi = h.lim.range_lo[ks], h.lim.range_hi[ks]
    goal = 0.35 * mids[0] + 0.65 * mids[1]

    def miss(x):
        qq = q.copy()
        qq[ks] = x
        p, r, tt = (a[0] for a in h.posed(qq, outer))
        d = skin.off(p)
        low = rest.off(p[is_last])
        c = p[is_pad].mean(0) - goal
        lie = _unit(tt[tip0] - tt[tip3])
        face = r[tip3] @ way3
        return np.concatenate([
            2000.0 * np.minimum(d + PRESS, 0.0) / np.sqrt(len(outer)), 260.0 * np.array([d[is_pad].mean() + 0.4 * PRESS]),
            60.0 * np.minimum(low + PRESS, 0.0) / np.sqrt(len(last)) * 6,
            45.0 * np.array([c @ across, c @ along]), 1.0 * (lie - across), 1.0 * (face + nail),
            0.05 * (np.asarray(x) / 60.0)])  # fmt: skip

    best = None
    for x0 in ((20, 15, 5, 30, 5, 40), (32, 5, 5, 45, 5, 60), (10, 28, 5, 20, 5, 30), (30, 25, 5, 50, 5, 20)):
        x0 = np.clip(np.array(x0, float)[have], lo + 0.5, hi - 0.5)
        r = least_squares(miss, x0, bounds=(lo, hi), diff_step=0.02, x_scale=30.0, max_nfev=20)
        if best is None or r.cost < best.cost:
            best = r
    q = q.copy()
    q[ks] = best.x
    return q


def _unit(v):
    return np.asarray(v, float) / max(np.linalg.norm(v), 1e-12)


def closed(lim, side: str) -> dict[tuple[str, str], float]:
    """{(joint, degree of freedom): degrees} of this body's own tight fist."""
    key = (id(lim.ch.body), side)
    got = _MADE.get(key)
    if got is not None and got[0] is lim.ch.body:
        _MADE.move_to_end(key)
        return got[1]
    h = Hand(lim, side)
    q = np.zeros(lim.D)
    for f in FINGERS:
        q = _close(h, q, f)
    for f, other in (("index", "middle"), ("ring", "middle"), ("pinky", "ring")):
        q = _beside(h, q, f, other)
    q = _thumb(h, q)
    out = {
        (j, d): float(q[k])
        for k, (j, d) in enumerate(lim.dofs)
        if j.startswith(tuple(f"{side}_{f}" for f in (*FINGERS, "thumb")))
    }
    _MADE[key] = (lim.ch.body, out)
    while len(_MADE) > KEPT:
        _MADE.popitem(last=False)
    return out
