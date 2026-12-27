# SPDX-License-Identifier: GPL-3.0-or-later
"""Arms that stay out of the body: a motion captured from one person swings the arms of another, broader one through their
chest. ``ArmRoom`` measures how far the posed skin of an arm lies inside the skin of the trunk, and how far that arm has to
turn about its shoulder to come out. The skin is taken as the skeleton moves it, without flesh that gives way."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import KDTree

TRUNK, ARM = 4000, 500  # points on the skin of trunk and thighs, and of one arm
GIVE = 0.006  # metres a forearm or hand may lie inside the trunk
PRESS = 0.025  # metres an upper arm may: a hanging arm lies against the side, and the flesh of both gives way
DEEP = 0.10  # metres inside, at most: further away it is another side of the body
MOST = 12.0  # degrees an arm turns out at most: past that it no longer looks like the motion
HINGE = 22.0  # degrees: skin this close to the armpit can't be turned out, it folds
DAMP = 0.05  # how much a small turn counts beside getting out at once
SIDES = ("l", "r")


def _turned(v: np.ndarray) -> np.ndarray:
    """(..., 3, 3) of rotation vectors."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*v.shape[:-1], 3, 3)


def _joined(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation vectors: ``b`` and then ``a``."""
    from scipy.spatial.transform import Rotation

    both = Rotation.from_rotvec(a).as_matrix() @ Rotation.from_rotvec(b).as_matrix()
    return Rotation.from_matrix(both).as_rotvec()


class _Skin:
    """Points spread evenly over some triangles of the skin, moved by the joints."""

    def __init__(self, x, n, W, count: int):
        area = np.linalg.norm(n, axis=1)
        rng = np.random.default_rng(0)
        pick = np.searchsorted(np.cumsum(area) / area.sum(), (np.arange(count) + 0.5) / count)
        u = np.sort(rng.random((count, 2)), axis=1)
        w = np.stack([u[:, 0], u[:, 1] - u[:, 0], 1 - u[:, 1]], 1)
        x = np.einsum("ij,ijk->ik", w, x[pick])
        W = np.einsum("ij,ijk->ik", w, W[pick])
        self.joints = np.flatnonzero(W.max(0) > 0.01)
        W = W[:, self.joints]
        self.W = W / W.sum(1, keepdims=True)
        self.x, self.n = x, n[pick] / area[pick, None]

    def at(self, R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(points, normals) for the joints' turns and shifts from rest."""
        A = np.einsum("pj,jab->pab", self.W, R[self.joints])
        n = np.einsum("pab,pb->pa", A, self.n)
        return np.einsum("pab,pb->pa", A, self.x) + self.W @ t[self.joints], n / np.linalg.norm(
            n, axis=1, keepdims=True
        )


class ArmRoom:
    def __init__(self, lim):
        """Raises ValueError for a character without a skin that goes with the joints."""
        body, names = lim.ch.body, list(lim.sk.joints)
        if (
            body is None
            or body.joint_indices is None
            or not len(body.points)
            or (np.asarray(body.face_counts) != 3).any()
        ):
            raise ValueError("no skin of triangles")
        self.lim = lim
        R, t = lim.world(np.zeros((1, lim.D)))
        self.R0, self.t0 = R[0], t[0]
        root = []  # of every joint: 0 trunk and thighs, 1 left arm, 2 right arm, 3 something else
        for i, n in enumerate(names):
            up = i
            while up >= 0 and names[up] not in ("l_uparm", "r_uparm"):
                up = int(lim.parents[up])
            root.append(
                1 + SIDES.index(names[up][0])
                if up >= 0
                else 0
                if n == "root" or n.startswith(("c_spine", "l_upleg", "r_upleg"))
                else 3
            )
        part = np.array(root)
        P = len(body.points)
        W = np.zeros((P, len(names)))
        np.add.at(W, (np.arange(P)[:, None], np.asarray(body.joint_indices)), np.asarray(body.joint_weights))
        f = np.asarray(body.face_indices).reshape(-1, 3)
        x = np.asarray(body.points, float)[f]
        n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        real = np.linalg.norm(n, axis=1) > 1e-12
        share = np.stack([W[:, part == k].sum(1) for k in range(3)], 1)[f].min(1)
        of = [np.flatnonzero(real & (share[:, k] > (0.6 if k == 0 else 0.9))) for k in range(3)]
        if min(map(len, of)) < 8:
            raise ValueError("no skin on the trunk or the arms")
        self.trunk = _Skin(x[of[0]], n[of[0]], W[f[of[0]]], TRUNK)
        self.arms = [_Skin(x[k], n[k], W[f[k]], ARM) for k in of[1:]]
        self.low = []  # per arm, which of its points go with the forearm and hand
        for s, k in zip(SIDES, self.arms, strict=True):
            low = names.index(f"{s}_lowarm")
            self.low.append((k.W * np.array([self._under(low, int(j)) for j in k.joints])).sum(1) > 0.5)
        self.elbow = [names.index(f"{s}_lowarm") for s in SIDES]
        self.wrist = [names.index(f"{s}_wrist") for s in SIDES]
        self.shoulder = [names.index(f"{s}_uparm") for s in SIDES]

    def _under(self, top: int, j: int) -> bool:
        while j >= 0 and j != top:
            j = int(self.lim.parents[j])
        return j == top

    def _inside(self, q, tree, n, gap):
        """(which points of ``q`` are nearer than ``gap`` to the outside of the trunk or inside, the way out of there,
        how far that is)."""
        far, j = tree.query(q, distance_upper_bound=DEEP)
        ok = np.flatnonzero(np.isfinite(far))
        up = np.einsum("ij,ij->i", q[ok] - tree.data[j[ok]], n[j[ok]])
        hit = (up < gap[ok]) & (up < 0.02 - 0.7 * far[ok])  # straight under the skin, not beside where it ends
        return ok[hit], n[j[ok[hit]]], gap[ok[hit]] - up[hit]

    def _out(self, q0, at, tree, n, gap) -> tuple[np.ndarray, float]:
        """(the smallest turn about ``at`` that brings the points ``q0`` out, how far the deepest has to go)."""
        T, first = np.zeros(3), 0.0
        for turn in range(20):
            q = (q0 - at) @ _turned(T).T
            i, out, need = self._inside(q + at, tree, n, gap)
            J = np.cross(q[i], out)
            able = need < np.radians(HINGE) * np.linalg.norm(J, axis=1)
            if not able.any():
                break
            J, need = J[able], need[able]
            if not turn:
                first = float(need.max())
            if need.max() < 0.001:
                break
            w = need / need.max()
            H = J.T @ (J * w[:, None])
            d = np.linalg.solve(H + DAMP * np.trace(H) / 3 * np.eye(3), J.T @ (w * need))
            T = _joined(d * min(1.0, 0.25 / max(float(np.linalg.norm(d)), 1e-9)), T)
        return T, first

    def turns(self, Q: np.ndarray, whole: bool = False, arms: tuple = (0, 1)) -> tuple[np.ndarray, np.ndarray]:
        """((F, 2, 3, 3) rotation vectors in the body's space that bring each arm out of the trunk: the upper arm about
        the shoulder, then the forearm, still reaching for where the wrist was, about the elbow, or (``whole``) the
        whole arm about the shoulder; (F, 2) metres it is too far in now) for the poses ``Q``. ``arms``: which to look at."""
        R, t = self.lim.world(Q)
        v, deep = np.zeros((len(Q), 2, 3, 3)), np.zeros((len(Q), 2))
        for f in range(len(Q)):
            D = R[f] @ self.R0.transpose(0, 2, 1)
            s = t[f] - np.einsum("jab,jb->ja", D, self.t0)
            x, n = self.trunk.at(D, s)
            tree = KDTree(x)
            for k in arms:
                sh, el, wr = t[f, self.shoulder[k]], t[f, self.elbow[k]], t[f, self.wrist[k]]
                q, low = self.arms[k].at(D, s)[0], self.low[k]
                gap = np.where(low, -GIVE, -PRESS)
                if whole:
                    v[f, k, 2], deep[f, k] = self._out(q, sh, tree, n, gap)
                    continue
                v[f, k, 0], a = self._out(q[~low], sh, tree, n, gap[~low])
                now = sh + _turned(v[f, k, 0]) @ (el - sh)
                back = aimed((wr - el)[None], (wr - now)[None])[0]
                v[f, k, 1], b = self._out(now + (q[low] - el) @ back.T, now, tree, n, gap[low])
                deep[f, k] = max(a, b)
        return v, deep


def aimed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(F, 3, 3) the least turn from the directions ``a`` to ``b`` (F, 3)."""
    a, b = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (a, b))
    c = np.cross(a, b)
    size = np.linalg.norm(c, axis=1, keepdims=True)
    return _turned(c * np.arctan2(size, (a * b).sum(1, keepdims=True)) / np.maximum(size, 1e-12))


def steady(v: np.ndarray, fps: float) -> np.ndarray:
    """The turns (F, 3) without jumps from frame to frame, held a little before and after they are asked for."""
    if len(v) < 3 or not v.any():
        return v
    n = max(1, round(0.10 * fps))

    def hull(x):
        return gaussian_filter1d(
            maximum_filter1d(x, 4 * n + 1, axis=0, mode="nearest"), n, axis=0, mode="nearest", truncate=2.0
        )

    return hull(np.maximum(v, 0.0)) - hull(np.maximum(-v, 0.0))  # each way on its own: where they meet nothing flips


def limited(v: np.ndarray) -> np.ndarray:
    size = np.degrees(np.linalg.norm(v, axis=-1, keepdims=True))
    return v * np.minimum(1.0, MOST / np.maximum(size, 1e-9))
