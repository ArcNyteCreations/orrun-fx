# SPDX-License-Identifier: GPL-3.0-or-later
"""Lighter versions of things that stand in huge numbers of copies, for the working view (core/copies_draw.py)."""

from __future__ import annotations

import numpy as np

from . import native
from .geometry import Geometry
from .instances import Many

SMALL = 0.2  # a loose piece under this share of the thing's size is a leaf, not a trunk
OPEN = 0.4  # open edges a triangle of the small pieces: leaves have 0.45 (a mushroom) to 2, the parts of machines under 0.3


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


def levels(P, T, counts, colour=None) -> list[tuple]:
    """Lighter versions of a surface with about ``counts`` triangles each, finest first: (points, triangles, the triangle of ``T``
    that each stands for, how far the surface strays from the real one in its own units, or None for one with leaves). A hard
    surface keeps its shape, its edges and the lines between the ``colour`` of its triangles (one number each) for as long as
    ``counts`` allow (native ``simplify``). The leaves of a plant turn into fewer and larger ones with the same area in all, which
    keep their shape in the finest and are plain sheets after that."""
    P, T = np.asarray(P, float), np.asarray(T, np.int64)
    colour = np.zeros(len(T), np.int64) if colour is None else np.asarray(colour, np.int64)
    C = P[T]
    area = 0.5 * np.linalg.norm(np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0]), axis=1)
    W, t = _welded(P, T)
    sheet, of = _leaves(P, T, t, area)
    if not sheet.any():
        return [x for x in native.simplify(W, t, colour, counts) if len(x[1])]
    share = area[sheet].sum() / max(area.sum(), 1e-30)
    which = np.flatnonzero(sheet)
    leaves = _sheets(C[sheet], which, of[sheet], area[sheet])
    wood = np.flatnonzero(~sheet)
    # the budget by area, but a trunk always keeps enough to have a shape
    some = [int(np.clip(k * share, 0, max(k - 12, k // 2))) if len(wood) else k for k in counts]
    solid = native.simplify(W, t[wood], colour[wood], [max(k - n, 2) for k, n in zip(counts, some, strict=True)]) if len(wood) else []
    out = []
    for i, n in enumerate(some):
        bits = []
        if not i:
            mid, _x, _y, A, _own, whose = leaves
            keep, g = _some(A, max(int(n * len(A) / len(which)), 1))
            stays = np.zeros(len(A), bool)
            stays[keep] = True
            on = stays[whose]
            m = mid[whose[on]][:, None]
            use, q = np.unique(T[which[on]], return_inverse=True)
            Q = np.empty((len(use), 3))
            Q[q.reshape(-1)] = (m + g * (C[which[on]] - m)).reshape(-1, 3)
            bits.append((Q, q.reshape(-1, 3), which[on]))
        else:
            bits.append(_quads(*leaves[:5], max(n // 2, 1)))
        if solid:
            p, q, src, _ = next(x for x in reversed(solid[:i + 1]) if len(x[1]) or x is solid[0])
            bits.append((p, q, wood[src]))
        at = np.cumsum([0, *(len(b[0]) for b in bits)])
        out.append((np.concatenate([b[0] for b in bits]), np.concatenate([b[1] + a for b, a in zip(bits, at, strict=False)]), np.concatenate([b[2] for b in bits]), None))
    return out


def _welded(P, T) -> tuple[np.ndarray, np.ndarray]:
    """The points that lie on one another as one: files part them along the seams of their pictures and at sharp edges."""
    lo = P.min(0)
    q = ((P - lo) * ((2**21 - 1) / max(float(np.ptp(P, axis=0).max()), 1e-30))).round().astype(np.int64)
    _, first, to = np.unique(q[:, 0] << 42 | q[:, 1] << 21 | q[:, 2], return_index=True, return_inverse=True)
    return P[first], to.reshape(-1)[T]


def _leaves(P, T, t, area) -> tuple[np.ndarray, np.ndarray]:
    """Which triangles are leaves, and the loose piece of each: small pieces, where these are open sheets on the whole. Bolts, lamps
    and buttons are small too, but closed or nearly so (``t``: the triangles with welded points)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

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
        return np.zeros(len(T), bool), of
    e = np.sort(np.concatenate([t[:, :2], t[:, 1:], t[:, [2, 0]]]), axis=1)
    _, at, many = np.unique(e[:, 0] << 32 | e[:, 1], return_index=True, return_counts=True)
    edges = np.bincount(of[at[many == 1] % len(T)], minlength=n) / np.maximum(np.bincount(of, minlength=n), 1)  # open ones a triangle
    if (edges[of] * area)[sheet].sum() < OPEN * area[sheet].sum():
        sheet = np.zeros(len(T), bool)
    return sheet, of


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
