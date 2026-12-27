# SPDX-License-Identifier: GPL-3.0-or-later
"""A person's own face or hand, drawn in a few hundredths of a second on the processor: what the dots of the head and hand windows sit
on, and the pictures of their ready shapes."""

from __future__ import annotations

import numpy as np

SKIN, INSIDE, WHITE, IRIS, PUPIL = (0.60, 0.43, 0.35), (0.13, 0.035, 0.03), (0.80, 0.80, 0.78), (0.16, 0.24, 0.27), (0.02, 0.02, 0.02)
KEY = np.array([-0.45, -0.75, 0.55])  # from the upper left, in front
IRIS_DEG, PUPIL_DEG = 26.0, 11.0  # half the angle each takes on the eyeball


def _fragments(p: np.ndarray, tri: np.ndarray, w: int, h: int):
    """(pixel, triangle, its three weights) of every pixel centre inside a triangle, for points in pixels."""
    a, b, c = p[tri[:, 0]], p[tri[:, 1]], p[tri[:, 2]]
    lo = np.clip(np.ceil(np.minimum(np.minimum(a, b), c)[:, :2] - 0.5), 0, [w, h]).astype(int)
    hi = np.clip(np.floor(np.maximum(np.maximum(a, b), c)[:, :2] - 0.5) + 1, 0, [w, h]).astype(int)
    size = np.maximum(hi - lo, 0)
    count = size[:, 0] * size[:, 1]
    t = np.repeat(np.arange(len(tri)), count)
    k = np.arange(len(t)) - np.repeat(np.cumsum(count) - count, count)
    x, y = lo[t, 0] + k % np.maximum(size[t, 0], 1), lo[t, 1] + k // np.maximum(size[t, 0], 1)
    q = np.stack([x + 0.5, y + 0.5], 1)
    ab, ac, aq = (b - a)[t, :2], (c - a)[t, :2], q - a[t, :2]
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    det = np.where(np.abs(det) < 1e-9, 1e-9, det)
    v = (aq[:, 0] * ac[:, 1] - aq[:, 1] * ac[:, 0]) / det
    u = (ab[:, 0] * aq[:, 1] - ab[:, 1] * aq[:, 0]) / det
    inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
    return (y * w + x)[inside], t[inside], np.stack([1 - u - v, v, u], 1)[inside]


def _drawn(p: np.ndarray, xy: np.ndarray, tri: np.ndarray, size: int, soft: int, colours) -> np.ndarray:
    """(size, size, 4) uint8: the triangles ``tri`` of points ``p``, seen along +Y with +Z up, at the places ``xy`` on a picture
    ``size * soft`` wide. ``colours(corners, weights)`` answers the colour of every pixel."""
    n = size * soft
    flat = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    normal = np.stack([np.bincount(tri.ravel(), np.repeat(flat[:, k], 3), len(p)) for k in range(3)], 1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    seen = tri[flat[:, 1] < 0]
    px, t, w = _fragments(np.column_stack([xy, p[:, 1]]), seen, n, n)
    of = seen[t]
    order = np.argsort(-(w * p[of, 1]).sum(1), kind="stable")  # the nearest is written last
    top = np.full(n * n, -1)
    top[px[order]] = order
    top = top[top >= 0]
    px, of, w = px[top], of[top], w[top]
    nn = np.einsum("nk,nka->na", w, normal[of])
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
    key = KEY / np.linalg.norm(KEY)
    light = 0.95 * np.clip(0.8 * (nn @ key) + 0.2, 0, None) + 0.22 * (0.5 + 0.5 * nn[:, 2]) + 0.12 * np.clip(-nn[:, 1], 0, 1)
    out = np.zeros((n * n, 4))
    out[px, :3], out[px, 3] = np.clip(colours(of, w) * light[:, None], 0, 1) ** (1 / 2.2), 1.0
    out = out.reshape(size, soft, size, soft, 4).mean((1, 3))
    out[..., :3] /= np.maximum(out[..., 3:], 1e-6)
    return (255 * out + 0.5).astype(np.uint8)


class FacePicture:
    """``points`` and ``tri`` are the whole body's skin at rest, ``face`` its character.face.Face."""

    def __init__(self, points, tri, face):
        self.face, self.rest = face, np.asarray(points, float)
        eyes = face.sockets()
        self.apart = float(np.linalg.norm(eyes[0] - eyes[1]))
        self.middle = 0.5 * (eyes[0] + eyes[1]) - [0, 0, 0.42 * self.apart]
        self.half = 1.6 * self.apart  # metres from the middle to the picture's edge
        far = np.abs(self.rest[:, [0, 2]] - self.middle[[0, 2]]).max(1) < 1.6 * self.half
        tri = np.asarray(tri)[far[np.asarray(tri)].any(1)]
        used, self.tri = np.unique(tri, return_inverse=True)
        self.tri = self.tri.reshape(-1, 3)
        self.at = self.rest[used]
        where = np.full(len(self.rest), -1)
        where[used] = np.arange(len(used))
        self.mine = where[face.ids]
        self.eye = np.full(len(used), -1)
        self.centre = [np.asarray(e[1], float) for e in face.eyes]
        for k, (ball, *_rest) in enumerate(face.eyes):
            i = self.mine[ball]
            self.eye[i[i >= 0]] = k
        self.inside = self._behind_the_lips(eyes)

    def _behind_the_lips(self, eyes) -> np.ndarray:
        """Which points the closed mouth hides: they are drawn dark when it opens."""
        n = 200
        xy = self.spot(self.at, n)
        seen = self.tri[(self.eye[self.tri] < 0).all(1)]
        px, t, w = _fragments(np.column_stack([xy, self.at[:, 1]]), seen, n, n)
        front = np.full(n * n, np.inf)
        np.minimum.at(front, px, (w * self.at[seen[t], 1]).sum(1))
        i = np.clip(xy.astype(int), 0, n - 1)
        mouth = 0.5 * (eyes[0] + eyes[1]) - [0, 0, 1.05 * self.apart]
        near = np.linalg.norm((self.at - mouth)[:, [0, 2]], axis=1) < 0.65 * self.apart
        return near & (self.at[:, 1] > front[i[:, 1] * n + i[:, 0]] + 0.09 * self.apart)

    def spot(self, points: np.ndarray, size: int) -> np.ndarray:
        """Where points (n, 3) of the resting or moved face are on a picture ``size`` pixels wide."""
        s = 0.5 * size / self.half
        return np.stack([0.5 * size + s * (points[:, 0] - self.middle[0]), 0.5 * size - s * (points[:, 2] - self.middle[2])], 1)

    def draw(self, weights: np.ndarray, size: int, soft: int = 2) -> np.ndarray:
        """(size, size, 4) uint8 colours of the face with those 52 weights; nothing where there is no face."""
        moves = self.face.moves(weights)
        p, ok = self.at.copy(), self.mine >= 0
        p[self.mine[ok]] += moves[ok]

        def colours(of, w):
            out = np.where(self.inside[of].any(1)[:, None], INSIDE, SKIN)
            for k, c in enumerate(self.centre):
                on = np.nonzero((self.eye[of] == k).all(1))[0]
                if len(on):
                    q = np.einsum("nk,nka->na", w[on], self.at[of[on]]) - c  # on the ball at rest: the iris turns with it
                    angle = np.degrees(np.arccos(np.clip(-q[:, 1] / np.maximum(np.linalg.norm(q, axis=1), 1e-9), -1, 1)))[:, None]
                    out[on] = np.where(angle < PUPIL_DEG, PUPIL, np.where(angle < IRIS_DEG, IRIS, WHITE))
            return out

        return _drawn(p, self.spot(p, size * soft), self.tri, size, soft, colours)


class HandPicture:
    """A hand of the body whose joint limits are ``lim``, held still by its wrist and seen on its palm or its back."""

    def __init__(self, lim, side: str, tri):
        self.lim, self.side = lim, side
        body, sk = lim.ch.body, lim.sk
        self.R0, self.t0 = (x[0] for x in lim.world(np.zeros((1, lim.D))))
        self.wrist = sk.index(f"{side}_wrist")
        hand = np.array([self._under(j) for j in range(lim.J)])
        ji, jw, points = np.asarray(body.joint_indices), np.asarray(body.joint_weights, float), np.asarray(body.points, float)
        mid = self.t0[sk.index(f"{side}_middle1")] - self.t0[self.wrist]
        self.long = float(np.linalg.norm(mid))
        up = mid / self.long
        mine = (hand[ji] * jw).sum(1) > 0.5
        arm = ~mine & (((points - self.t0[self.wrist]) @ up) > -0.8 * self.long) & (np.linalg.norm(points - self.t0[self.wrist], axis=1) < 1.2 * self.long)
        keep = mine | arm
        tri = np.asarray(tri)
        used, self.tri = np.unique(tri[keep[tri].all(1)], return_inverse=True)
        self.tri = self.tri.reshape(-1, 3)
        self.rest, self.ji, self.jw = points[used], ji[used], jw[used]
        # the palm faces the way the fingertips go when the fingers close
        q = np.zeros((1, lim.D))
        for f in ("index", "middle", "ring", "pinky"):
            if (k := lim._index.get((f"{side}_{f}1", "flexion"))) is not None:
                q[0, k] = 30.0
        tip = sk.index(f"{side}_middle3")
        palm = lim.world(q)[1][0, tip] - self.t0[tip]
        palm -= up * (palm @ up)
        self.palm = palm / np.linalg.norm(palm)
        self.up = up

    def _under(self, j: int) -> bool:
        while j >= 0:
            if j == self.wrist:
                return True
            j = int(self.lim.parents[j])
        return False

    def view(self, palm: bool) -> np.ndarray:
        """The picture's axes at rest as rows: right, into it, up."""
        into = -self.palm if palm else self.palm
        return np.stack([np.cross(into, self.up), into, self.up])

    def spot(self, p: np.ndarray, size: int) -> np.ndarray:
        s = size / (3.05 * self.long)
        return np.stack([0.5 * size + s * p[:, 0], 0.83 * size - s * p[:, 2]], 1)

    def placed(self, q, palm: bool) -> tuple[np.ndarray, np.ndarray]:
        """(the skin's points, the joints) in the picture's axes for the pose ``q``."""
        R, t = (x[0] for x in self.lim.world(np.asarray(q, float).reshape(1, -1)))
        back = self.view(palm) @ self.R0[self.wrist] @ R[self.wrist].T  # the wrist as it is at rest
        t = (t - t[self.wrist]) @ back.T
        M = np.einsum("ab,jbc,jdc->jad", back, R, self.R0)
        at = np.einsum("nkab,nkb->nka", M[self.ji], self.rest[:, None] - self.t0[self.ji]) + t[self.ji]
        return (self.jw[..., None] * at).sum(1) / np.maximum(self.jw.sum(1, keepdims=True), 1e-9), t

    def draw(self, q, size: int, soft: int = 2, palm: bool = True) -> np.ndarray:
        p, _ = self.placed(q, palm)
        return _drawn(p, self.spot(p, size * soft), self.tri, size, soft, lambda of, _w: np.tile(SKIN, (len(of), 1)))


__all__ = ["FacePicture", "HandPicture"]
