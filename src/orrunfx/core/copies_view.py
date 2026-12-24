# SPDX-License-Identifier: GPL-3.0-or-later
"""Lighter versions of things that stand in huge numbers of copies, for the working view (core/copies_draw.py)."""

from __future__ import annotations

import numpy as np

from .geometry import Geometry
from .instances import Many

SMALL = 0.2  # a loose piece under this share of the thing's size is a leaf, not a trunk


def tris_of(g: Geometry) -> int:
    return int(np.maximum(np.diff(np.asarray(g.prim_start)) - 2, 0)[np.asarray(g.prim_closed, bool)].sum())


def real_tris(g: Geometry, depth: int = 4) -> int:
    """How many triangles the real geometry would have, without making it."""
    from .instances import REF, is_copy

    n, m = tris_of(g), is_copy(g)
    if m.any() and depth:
        many = np.bincount(np.asarray(g.read("point", REF))[m], minlength=len(g.refs))
        n += sum(int(k) * real_tris(r, depth - 1) for k, r in zip(many, g.refs, strict=True) if k)
    return n


def _size(m: Many) -> float:
    P = np.asarray(m.geo.P, float)
    return float(np.linalg.norm(np.ptp(P, axis=0)) * np.cbrt(np.abs(np.linalg.det(m.M[:, :, :3]))).mean()) if len(P) else 0.0


def _share(full: np.ndarray, k: np.ndarray, size: np.ndarray, most: float) -> np.ndarray:
    """Triangles a copy of each thing gets: larger things more, none more than it has."""
    if (full * k).sum() <= most:
        return full
    lo, hi = 0.0, float((full / np.maximum(size, 1e-9)).max())
    for _ in range(60):
        c = 0.5 * (lo + hi)
        lo, hi = (c, hi) if (np.minimum(full, c * size) * k).sum() <= most else (lo, c)
    return np.minimum(full, lo * size)


def levels(P, T, counts) -> list[tuple]:
    """Lighter versions of a surface with about ``counts`` triangles each, finest first: (points, triangles, the triangle of ``T``
    that each stands for). Small loose pieces such as leaves turn into fewer and larger ones with the same area in all, which keep
    their shape in the finest and are plain sheets after that; solid parts get their near points joined."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    P, T = np.asarray(P, float), np.asarray(T, np.int64)
    n = len(P)
    e = np.concatenate([T[:, :2], T[:, 1:]])
    _, piece = connected_components(coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), (n, n)), directed=False)
    lo, hi = np.full((3, n), np.inf), np.full((3, n), -np.inf)
    for k in range(3):
        np.minimum.at(lo[k], piece, P[:, k])
        np.maximum.at(hi[k], piece, P[:, k])
    small = np.linalg.norm(hi - lo, axis=0) < SMALL * np.linalg.norm(np.ptp(P, axis=0))
    of = piece[T[:, 0]]
    sheet = small[of]
    if len(np.unique(of[sheet])) < 8:
        sheet[:] = False
    C = P[T]
    area = 0.5 * np.linalg.norm(np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0]), axis=1)
    share = area[sheet].sum() / max(area.sum(), 1e-30)
    which = np.flatnonzero(sheet)
    leaves = _sheets(C[sheet], which, of[sheet], area[sheet]) if len(which) else None
    solid = (P, T[~sheet], np.flatnonzero(~sheet))
    out = []
    for most in counts:
        # the budget by area, but a trunk always keeps enough to have a shape
        some = int(np.clip(most * share, 0, max(most - 12, most // 2))) if len(solid[1]) else most
        bits = []
        if leaves is not None and not out:
            mid, _x, _y, A, _own, whose = leaves
            keep, g = _some(A, max(int(some * len(A) / len(which)), 1))
            stays = np.zeros(len(A), bool)
            stays[keep] = True
            on = stays[whose]
            m = mid[whose[on]][:, None]
            use, t = np.unique(T[which[on]], return_inverse=True)
            Q = np.empty((len(use), 3))
            Q[t.reshape(-1)] = (m + g * (C[which[on]] - m)).reshape(-1, 3)
            bits.append((Q, t.reshape(-1, 3), which[on]))
        elif leaves is not None:
            bits.append(_quads(*leaves[:5], max(some // 2, 1)))
        if len(solid[1]):
            room = max(most - (some if leaves is not None else 0), 2)
            if len(solid[1]) > room:
                solid = _joined(*solid, room)
            bits.append(solid)
        at = np.cumsum([0, *(len(b[0]) for b in bits)])
        out.append((np.concatenate([b[0] for b in bits]), np.concatenate([b[1] + a for b, a in zip(bits, at, strict=False)]), np.concatenate([b[2] for b in bits])))
    return out


def _sheets(C, own, of, area):
    """Every piece as a flat four-cornered sheet: (middles, half its length, half its width, areas, a triangle
    of it), and the piece of every triangle."""
    _, first, of = np.unique(of, return_index=True, return_inverse=True)
    m = len(first)
    A = np.bincount(of, area, m)
    mid = np.stack([np.bincount(of, C[:, :, k].mean(1) * area, m) for k in range(3)], 1) / np.maximum(A, 1e-30)[:, None]
    D = (C - mid[of][:, None]).reshape(-1, 3)
    w, f = np.repeat(area / 3, 3), np.repeat(of, 3)
    S = np.empty((m, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            S[:, i, j] = S[:, j, i] = np.bincount(f, D[:, i] * D[:, j] * w, m)
    val, vec = np.linalg.eigh(S)
    wide = np.sqrt(np.maximum(val[:, 1] / np.maximum(val[:, 2], 1e-30), 0.01))[:, None]  # width over length
    h = np.sqrt(A[:, None] / wide) / 2
    return mid, vec[:, :, 2] * h, vec[:, :, 1] * h * wide, A, own[first], of


def _some(A, most):
    """``most`` of the pieces, larger ones likelier and the same ones from level to level, and how much longer they get to cover
    what they all did."""
    m = len(A)
    if m <= most:
        return np.arange(m), 1.0
    chance = np.random.default_rng(m).random(m) ** (A.mean() / np.maximum(A, 1e-6 * A.mean() + 1e-30))
    keep = np.sort(np.argpartition(-chance, most)[:most])
    return keep, float(np.sqrt(A.sum() / max(A[keep].sum(), 1e-30)))


def _quads(mid, x, y, A, own, most):
    """``most`` of the sheets, pointed like a leaf."""
    keep, g = _some(A, most)
    g *= np.sqrt(2.0)  # (from the middle to a corner)
    mid, x, y, own = mid[keep], x[keep] * g, y[keep] * g, own[keep]
    j = 4 * np.arange(len(mid))[:, None]
    return np.stack([mid - x, mid - y, mid + x, mid + y], 1).reshape(-1, 3), np.concatenate([j + [0, 1, 2], j + [0, 2, 3]]), np.tile(own, 2)


def _joined(P, T, own, most):
    """The surface with near points joined until it has at most ``most`` triangles."""
    use, T = np.unique(T, return_inverse=True)
    T = T.reshape(-1, 3)
    X = P[use]
    lo, wide = X.min(0), float(np.ptp(X, axis=0).max())
    best = None
    a, b = 1.0, 2048.0  # cells across
    for _ in range(9):
        k = np.sqrt(a * b)
        q = np.floor((X - lo) / max(wide / k, 1e-12)).astype(np.int64)
        _, to = np.unique(q[:, 0] * 4_194_304**2 + q[:, 1] * 4_194_304 + q[:, 2], return_inverse=True)
        t = to.reshape(-1)[T]
        good = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        if good.sum() <= most:
            a, best = k, (to.reshape(-1), t[good], own[good])
        else:
            b = k
    if best is None or not len(best[1]):  # too few for any shape: a post along it
        c, (lo, hi) = X.mean(0), (X.min(0), X.max(0))
        k = int(np.argmax(hi - lo))
        r = float(np.sort(hi - lo)[1]) / 4
        side = np.eye(3)[(k + 1) % 3] * r
        p0, p1 = c.copy(), c.copy()
        p0[k], p1[k] = lo[k], hi[k]
        return np.stack([p0 - side, p0 + side, p1 + side, p1 - side]), np.array([[0, 1, 2], [0, 2, 3]]), np.repeat(own[:1], 2)
    to, t, prim = best
    n = int(np.max(to)) + 1
    mean = np.stack([np.bincount(to, X[:, k], n) for k in range(3)], 1) / np.bincount(to, minlength=n)[:, None]
    live, t = np.unique(t, return_inverse=True)
    return mean[live], t.reshape(-1, 3), prim
