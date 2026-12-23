# SPDX-License-Identifier: GPL-3.0-or-later
"""A light stand-in for huge numbers of copies, for the working view (docs/PLANTS.md).

A forest can hold billions of triangles as copies. The final renderer draws them all from one mesh each; the working view gets
this: every thing with fewer triangles, sheets such as leaves as fewer and larger ones with the same area in all, solid parts
with their near points joined, and the whole within a budget."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .geometry import Geometry
from .instances import Many, _alike, _laid, light

MOST = 900_000  # triangles in all
LEAST = 8  # triangles a copy, before copies are left out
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


def stand_in(g: Geometry, most: int = MOST) -> Geometry:
    """``g`` as real geometry of about ``most`` triangles."""
    base, many = light(g, lambda thing, k: thing.count("prim") > 0 and bool(np.all(thing.prim_closed)))
    parts = [base] if base is not None and base.count("point") else []
    left = max(most - sum(tris_of(b) for b in parts), most // 4)
    if many:
        full = np.array([tris_of(m.geo) for m in many], float)
        k = np.array([len(m.M) for m in many], float)
        size = np.array([_size(m) for m in many])
        give = _share(full, k, size, left)
        keeps = np.where(give < LEAST, np.minimum(np.maximum(give / np.minimum(LEAST, full), 1.0 / k), 1.0), 1.0)
        with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            smalls = list(pool.map(lambda a: simpler(a[0].geo, max(int(a[1]), LEAST)), zip(many, give, strict=True)))
        for m, small, keep in zip(many, smalls, keeps, strict=True):
            M, attrs = m.M, m.attrs
            if keep < 1.0:  # fewer, larger copies, spread evenly through them all
                rows = np.random.default_rng(len(M)).permutation(len(M))[: max(int(len(M) * keep), 1)]
                M = M[rows].copy()
                M[:, :, :3] *= min(keep**-0.5, 3.0)
                attrs = {a: v[rows] for a, v in attrs.items()}
            if small.count("prim"):
                parts.append(_laid(small, M, attrs))
    if not parts:
        return Geometry()
    return Geometry.merge(_alike(parts)) if len(parts) > 1 else parts[0]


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


def simpler(g: Geometry, tris: int) -> Geometry:
    """``g`` with about ``tris`` triangles, kept for the next one who asks."""
    if tris_of(g) <= tris:
        return g
    kept = g.__dict__.get("simple")
    if kept is not None and kept[0] == tris:
        return kept[1]
    out = _simpler(g, max(tris, 2))
    g.simple = (tris, out)
    return out


def _simpler(g: Geometry, tris: int) -> Geometry:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    T, own = g.triangles()
    T, own, P = np.asarray(T, np.int64), np.asarray(own, np.int64), np.asarray(g.P, float)
    n = len(P)
    e = np.concatenate([T[:, :2], T[:, 1:]])
    _, piece = connected_components(coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), (n, n)), directed=False)
    of = piece[T[:, 0]]
    _, of = np.unique(of, return_inverse=True)
    m = int(of.max()) + 1
    C = P[T]
    N = np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0])
    area = 0.5 * np.linalg.norm(N, axis=1)
    order = np.argsort(of, kind="stable")
    at = np.flatnonzero(np.r_[True, np.diff(of[order]) > 0])
    lo, hi = np.minimum.reduceat(C.min(1)[order], at), np.maximum.reduceat(C.max(1)[order], at)
    small = np.linalg.norm(hi - lo, axis=1) < SMALL * np.linalg.norm(np.ptp(P, axis=0))
    if small.sum() < 8:
        small[:] = False
    sheet = small[of]
    # the budget by area, but a trunk always keeps enough to have a shape
    share = area[sheet].sum() / max(area.sum(), 1e-30)
    for_sheets = int(np.clip(tris * share, 0, max(tris - 12, tris // 2))) if (~sheet).any() else tris
    bits = []
    if sheet.any():
        bits.append(_quads(P, T[sheet], own[sheet], of[sheet], area[sheet], max(for_sheets // 2, 1)))
    if (~sheet).any():
        bits.append(_joined(P, T[~sheet], own[~sheet], tris - (for_sheets if sheet.any() else 0)))
    Q, at, U, prim = [], [], [], []
    n = 0
    for q, src, t, p in bits:
        Q.append(q)
        at.append(src)
        U.append(t + n)
        prim.append(p)
        n += len(q)
    at, prim = np.concatenate(at), np.concatenate(prim)
    out = Geometry.from_polys(np.concatenate(Q), np.concatenate(U))
    for i in g.attrib_info("point"):
        if i.name not in ("P", "N"):
            out.set_attrib("point", i.name, np.asarray(g.read("point", i.name))[at], type=i.type)
    for i in g.attrib_info("prim"):
        out.set_attrib("prim", i.name, np.asarray(g.read("prim", i.name))[prim], type=i.type)
    for name, a in dict.items(g.attribs["detail"]):
        out.attribs["detail"][name] = np.asarray(a).copy()
    return out


def _quads(P, T, own, of, area, most):
    """``most`` flat four-cornered sheets in place of all the small pieces, with their area in all."""
    ids, of = np.unique(of, return_inverse=True)
    m = len(ids)
    A = np.bincount(of, area, m)
    pick = np.arange(m)
    if m > most:
        pick = np.sort(np.random.default_rng(m).choice(m, most, replace=False, p=A / A.sum())) if A.sum() > 0 and (A > 0).sum() >= most else np.linspace(0, m - 1, most).astype(int)
    big = A.sum()
    new = np.full(m, -1)
    new[pick] = np.arange(len(pick))
    on = new[of] >= 0
    T, own, of, area, A, m = T[on], own[on], new[of[on]], area[on], A[pick], len(pick)
    G = P[T].mean(1)
    mid = np.stack([np.bincount(of, G[:, k] * area, m) for k in range(3)], 1) / np.maximum(A, 1e-30)[:, None]
    D = P[T].reshape(-1, 3) - np.repeat(mid[of], 3, 0)
    w = np.repeat(area / 3, 3)
    f = np.repeat(of, 3)
    S = np.stack([np.stack([np.bincount(f, D[:, i] * D[:, j] * w, m) for j in range(3)], 1) for i in range(3)], 1)
    val, vec = np.linalg.eigh(S)
    x, y = vec[:, :, 2], vec[:, :, 1]
    long = np.sqrt(np.maximum(val[:, 1:2] / np.maximum(val[:, 2:3], 1e-30), 0.01))  # width over length
    a = A[:, None] * big / max(A.sum(), 1e-30)
    h = np.sqrt(a / long) / 2
    x, y, c = x * h, y * h * long, mid
    first = np.zeros(m, np.int64)
    first[of[::-1]] = np.arange(len(T))[::-1]
    Q = np.stack([c - x - y, c + x - y, c + x + y, c - x + y], 1).reshape(-1, 3)
    j = 4 * np.arange(m)[:, None]
    t = np.concatenate([j + [0, 1, 2], j + [0, 2, 3]])
    return Q, np.repeat(T[first, 1], 4), t, np.tile(own[first], 2)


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
        _, src, to = np.unique(q[:, 0] * 4_194_304**2 + q[:, 1] * 4_194_304 + q[:, 2], return_index=True, return_inverse=True)
        t = to.reshape(-1)[T]
        good = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        if good.sum() <= most:
            a, best = k, (src, to.reshape(-1), t[good], own[good])
        else:
            b = k
    if best is None or not len(best[2]):  # too few for any shape: a post along it
        c, (lo, hi) = X.mean(0), (X.min(0), X.max(0))
        k = int(np.argmax(hi - lo))
        r = float(np.sort(hi - lo)[1]) / 4
        side = np.eye(3)[(k + 1) % 3] * r
        p0, p1 = c.copy(), c.copy()
        p0[k], p1[k] = lo[k], hi[k]
        return np.stack([p0 - side, p0 + side, p1 + side, p1 - side]), np.repeat(use[:1], 4), np.array([[0, 1, 2], [0, 2, 3]]), np.repeat(own[:1], 2)
    src, to, t, prim = best
    n = len(src)
    mean = np.stack([np.bincount(to, X[:, k], n) for k in range(3)], 1) / np.bincount(to, minlength=n)[:, None]
    live, t = np.unique(t, return_inverse=True)
    return mean[live], use[src[live]], t.reshape(-1, 3), prim
