# SPDX-License-Identifier: GPL-3.0-or-later
"""Skin that touches skin, held apart for its bake: closed lips, the corners of the eyes, toes (docs/plans/import-skin-detail.md).

A store keeps the skin's shape in cells of 1 mm, and two surfaces less than a few cells apart run together in it. The
store doesn't have to be of the body as it stands, though: a shell carries it to any pose, and the body's own rest shape
is as good a pose as the others. So the bake gets a shape with those surfaces moved apart, and the shell closes them again."""

from __future__ import annotations

import numpy as np

GAP = 3.0  # cells of air kept between two surfaces
THICK = 3.0  # cells of flesh kept between the two sides of a thin part (a lid, the wing of the nose)
CROSSED = 0.5  # cells: surfaces that run into each other by less are touching, not a thin part
FACING = -0.35  # cosine between the normals of two surfaces that face each other
STIFF = 0.01  # how much neighbours hold each other back, against the wish to be apart
REACH = 0.03  # metres round a touch that may give way
ROUNDS = 8
NEAR = 6  # of the samples that face one, this many
MOST = 6_000_000  # samples


class TooFine(ValueError):
    """More touching skin than there is room to work on."""


def _samples(p, tris, step: float) -> tuple[np.ndarray, np.ndarray]:
    """(triangle, corner weights) of points at most about ``step`` apart on triangles ``tris``."""
    c = p[tris]
    longest = np.linalg.norm(c - np.roll(c, 1, 1), axis=2).max(1)
    n = np.clip(np.ceil(longest / step), 1, 12).astype(int)
    of, at = [], []
    for k in np.unique(n):
        i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
        up = np.stack([i, j], -1)[i + j < k] + 1 / 3
        down = np.stack([i, j], -1)[i + j < k - 1] + 2 / 3
        w = np.concatenate([up, down]) / k
        w = np.c_[1 - w.sum(1), w]
        t = np.nonzero(n == k)[0]
        of.append(np.repeat(t, len(w)))
        at.append(np.tile(w, (len(t), 1)))
    return np.concatenate(of), np.concatenate(at)


def _facing(p, tris, fn, vn, reach: float) -> np.ndarray:
    """The triangles that may come within ``reach`` of one facing the other way: a coarse look by their middles."""
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    c = p[tris]
    size = np.linalg.norm(c - np.roll(c, 1, 1), axis=2).max(1)
    n = vn[tris].sum(1) + fn
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    mid = c.mean(1)
    out = np.zeros(len(tris), bool)
    far = np.percentile(size, 99.0)
    big = size > far  # few: kept, and measured on their own, so they don't widen the search for the rest
    out[big] = True
    room = reach + 1.2 * far
    turn = room * n
    d = cKDTree(np.c_[mid, turn]).query(np.c_[mid, -turn], k=1, distance_upper_bound=room * np.sqrt(1.0 + 2.0 * (1.0 + 0.5 * FACING)), workers=-1)[0]
    return out | np.isfinite(d)


def _solve(A, b, x, rounds: int = 400, tol: float = 1e-4) -> np.ndarray:
    """Conjugate gradients from ``x`` with the diagonal as preconditioner (scipy's takes other names in each version)."""
    m = 1.0 / A.diagonal()
    r = b - A @ x
    z = m * r
    d, rz, stop = z, r @ z, tol * np.linalg.norm(b)
    for _ in range(rounds):
        if np.linalg.norm(r) <= stop:
            break
        q = A @ d
        k = rz / (d @ q)
        x, r = x + k * d, r - k * q
        z = m * r
        rz, old = r @ z, rz
        d = z + (rz / old) * d
    return x


def _run_through(q: np.ndarray, p: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Which points ``q``, just between two surfaces back to back, lie in the body twice: two parts have run into each
    other there. Inside once is a thin part's own flesh."""
    from ..destruction.fracture import winding_inside

    lo, hi = p[np.unique(tris)].min(0) - 1.0, p[np.unique(tris)].max(0) + 1.0
    box = np.stack(np.meshgrid(*zip(lo, hi, strict=True), indexing="ij"), -1).reshape(-1, 3)
    six = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])  # outside in: it takes one off
    walls = np.concatenate([six[:, [0, 2, 1]], six[:, [0, 3, 2]]]) + len(p)
    return winding_inside(q, np.concatenate([p, box]), np.concatenate([tris, walls]))


def hold_apart(points: np.ndarray, tris: np.ndarray, cell: float) -> np.ndarray | None:
    """``points`` (welded: a place has one number) with the surfaces of ``tris`` at least some cells of ``cell`` metres from
    each other, or None where they are already. ``TooFine``: too much of it touches at this ``cell``."""
    import scipy.sparse as sp
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    p0 = np.asarray(points, np.float64)
    tris = np.asarray(tris, np.int64)
    fn = np.cross(p0[tris[:, 1]] - p0[tris[:, 0]], p0[tris[:, 2]] - p0[tris[:, 0]])
    vn = np.stack([np.bincount(tris.ravel(), np.repeat(fn[:, k], 3), len(p0)) for k in range(3)], 1)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-300)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-300)
    gap, thick = GAP * cell, THICK * cell
    reach = 1.2 * max(gap, thick)
    some = np.nonzero(_facing(p0, tris, fn, vn, reach))[0]
    of, w = _samples(p0, tris[some], cell)
    if len(of) > MOST:
        raise TooFine(f"{len(of):,} samples")
    of = some[of]
    n = np.einsum("nk,nkd->nd", w, vn[tris[of]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)

    def pairs(p, among):
        """Facing samples nearer than they should be: (one, other, the way from one to the other, what is missing)."""
        x = np.einsum("nk,nkd->nd", w[among], p[tris[of[among]]])
        x0 = np.einsum("nk,nkd->nd", w[among], p0[tris[of[among]]])
        # near in place and with opposite normals at once: a flat stretch of skin finds nothing, however dense
        turn = reach * n[among]
        far = reach * np.sqrt(1.0 + 2.0 * (1.0 + FACING))
        d, b = cKDTree(np.c_[x, turn]).query(np.c_[x, -turn], k=NEAR, distance_upper_bound=far, workers=-1)
        a, k = np.nonzero(np.isfinite(d))
        b = b[a, k]
        na, nb = n[among][a], n[among][b]
        ok = (na * nb).sum(1) < FACING
        a, b, na, nb = a[ok], b[ok], na[ok], nb[ok]
        way = na - nb
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-300)
        # which side they face each other on is how they stood in the file: moving them never changes it
        was = ((x0[b] - x0[a]) * way).sum(1)
        air = was > 0
        close = np.nonzero(~air & (was > -CROSSED * cell))[0]
        if len(close):  # a hair apart back to back: run into each other, or the two sides of an edge?
            _u, one, all_ = np.unique(np.stack([of[among[a[close]]], of[among[b[close]]]], 1), axis=0, return_index=True, return_inverse=True)
            mid = 0.5 * (x0[a[close[one]]] + x0[b[close[one]]])
            air[close] = _run_through(mid, p0, tris)[all_.ravel()]
        way = np.where(air[:, None], way, -way)
        d = x[b] - x[a]
        along = (d * way).sum(1)
        ok = np.linalg.norm(d - along[:, None] * way, axis=1) < 0.75 * cell  # opposite each other, not past
        need = np.where(air, gap, thick) - along
        ok &= need > 0.02 * cell
        return among[a[ok]], among[b[ok]], way[ok], need[ok]

    a, b, _way, _need = pairs(p0, np.arange(len(of)))
    if not len(a):
        return None
    touch = np.unique(np.r_[tris[of[a]].ravel(), tris[of[b]].ravel()])
    free = np.zeros(len(p0), bool)
    used = np.unique(tris)
    free[used] = np.isfinite(cKDTree(p0[touch]).query(p0[used], distance_upper_bound=REACH)[0])
    num = np.cumsum(free) - 1
    m = int(free.sum())
    e = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1), axis=0)
    e = e[free[e].any(1) & (e[:, 0] != e[:, 1])]
    # neighbours want to move alike, the nearer the more; the edge of the region stands still
    s = np.sqrt(STIFF * np.median(np.linalg.norm(p0[e[:, 0]] - p0[e[:, 1]], axis=1)) / np.maximum(np.linalg.norm(p0[e[:, 0]] - p0[e[:, 1]], axis=1), 1e-9))
    rows = np.repeat(np.arange(len(e)), 2)
    val = np.stack([s, -s], 1).ravel()
    keep = free[e.ravel()]
    D = sp.csr_matrix((val[keep], (rows[keep], num[e.ravel()[keep]])), (len(e), m))
    L = sp.kron(D.T @ D + 1e-5 * sp.eye(m), sp.eye(3), "csr")
    among = np.nonzero(free[tris[of]].any(1))[0]
    u, p = np.zeros(3 * m), p0
    have: dict[str, np.ndarray] = {}
    for _ in range(ROUNDS):
        a, b, way, need = pairs(p, among)
        if not len(a) or np.percentile(need, 98) < 0.25 * cell:
            break
        now = ((np.einsum("nk,nkd->nd", w[b], p[tris[of[b]]] - p0[tris[of[b]]])
                - np.einsum("nk,nkd->nd", w[a], p[tris[of[a]]] - p0[tris[of[a]]])) * way).sum(1)  # fmt: skip
        new = {"a": a, "b": b, "way": way, "want": now + need}
        have = {k: np.concatenate([have[k], v]) if have else v for k, v in new.items()}
        at = np.arange(len(have["a"]))
        r, c, v = [], [], []
        for side, sign in (("a", -1.0), ("b", 1.0)):
            t, q = tris[of[have[side]]], w[have[side]]
            for k in range(3):
                ok = free[t[:, k]]
                for x in range(3):
                    r.append(at[ok])
                    c.append(3 * num[t[ok, k]] + x)
                    v.append(sign * q[ok, k] * have["way"][ok, x])
        C = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (len(at), 3 * m))
        count = np.bincount(np.r_[tris[of[have["a"]]].ravel(), tris[of[have["b"]]].ravel()], minlength=len(p0))
        each = 1.0 / np.maximum(count[tris[of[have["a"]]]].max(1), count[tris[of[have["b"]]]].max(1))  # a vertex, not a sample, one vote
        W = sp.diags(each)
        A = L + C.T @ W @ C
        u = _solve(A, C.T @ (each * have["want"]), u)
        p = p0.copy()
        p[free] += u.reshape(-1, 3)
    return p
