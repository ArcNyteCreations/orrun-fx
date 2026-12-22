# SPDX-License-Identifier: GPL-3.0-or-later
"""Triangle-mesh helpers for the match: splitting long edges without cracks, thinning, smoothness matrices."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def query(V: np.ndarray, F: np.ndarray):
    """Closest points and rays on a mesh, on the CPU: the same answer on every PC, and the GPU stays free."""
    from ...core import native
    from ...unified.meshquery import MeshQuery

    return MeshQuery(V, F, engine_="core" if native.wants("MeshBvh") else "numpy")


def edges_of(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(unique edges (e, 2) with the lower id first, edge id of each triangle's 01, 12, 20 (m, 3))."""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    n = int(F.max(initial=0)) + 1
    key, inv = np.unique(e[:, 0] * n + e[:, 1], return_inverse=True)
    return np.stack([key // n, key % n], 1), inv.reshape(3, -1).T


def edge_lengths(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    e, _ = edges_of(F)
    return np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)


def face_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.stack([sum(np.bincount(F[:, k], fn[:, c], len(V)) for k in range(3)) for c in range(3)], 1)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-300)


class TooFine(ValueError):
    """The asked detail needs more triangles than allowed."""


def split_long(P: np.ndarray, W: np.ndarray, F: np.ndarray, region: np.ndarray,
               h: float | Callable[[np.ndarray], np.ndarray], VT: np.ndarray | None = None, FT: np.ndarray | None = None, M: np.ndarray | None = None, limit: int = 1_500_000):
    """Split every edge longer than ``h`` inside ``region`` (triangle mask) until none is left; ``h`` may also
    be a function of the edges' middles, for a mesh that grows coarser outwards. ``W`` is each
    vertex's position id (weld): both sides of a UV seam split alike, so no crack opens. An edge the region shares
    with the rest is never split, and the triangles grow towards it. Returns (P, W, F, region, VT, FT, M); old vertices and triangles outside keep
    their numbers and order (outside triangles first)."""
    P, W, VT = P.copy(), W.copy(), None if VT is None else VT.copy()
    out, F = F[~region], F[region]
    given = len(F)
    FTo, FT = (None, None) if FT is None else (FT[~region], FT[region])
    Mo, M = (None, None) if M is None else (M[~region], M[region])
    big = int(W.max()) + 1
    span = 1 << 31  # position ids stay under this through every pass
    rim = np.empty(0, np.int64)
    if len(out):
        eo, _ = edges_of(W[out])
        rim = eo[:, 0] * span + eo[:, 1]
    for _ in range(48):
        ew, te = edges_of(W[F])
        at = np.zeros(int(W.max()) + 1, np.int64)
        at[W] = np.arange(len(W))
        p, q = P[at[ew[:, 0]]], P[at[ew[:, 1]]]
        length = np.linalg.norm(p - q, axis=1)
        beside = np.zeros(len(ew))
        np.maximum.at(beside, te.ravel(), np.repeat(length[te].max(1), 3))
        # long sides first: splitting the short sides of a triangle whose long side must stay (the region's edge)
        # would go on for ever and leave needles there
        mark = (length > (h(0.5 * (p + q)) if callable(h) else h)) & (length > 0.7 * beside)
        mark &= ~np.isin(ew[:, 0] * span + ew[:, 1], rim)
        if not mark.any():
            break
        if len(F) + 2 * int(mark.sum()) > limit + given:  # a dense scan may well start above the limit
            raise TooFine(f"the region would need over {limit + given:,} triangles; use a coarser detail size")
        new_w = np.full(len(ew), -1, np.int64)
        new_w[mark] = big + np.arange(int(mark.sum()))
        big += int(mark.sum())
        m = mark[te]
        mid = _mids(F, m)
        vid, first = mid
        ends = np.stack([F, np.roll(F, -1, 1)], -1)[m][first]
        base = len(P)
        P = np.concatenate([P, 0.5 * (P[ends[:, 0]] + P[ends[:, 1]])])
        W = np.concatenate([W, new_w[te[m][first]]])
        MV = np.full(F.shape, -1, np.int64)
        MV[m] = base + vid
        tables = [(F, MV)]
        if FT is not None and VT is not None:
            has = m & (FT.min(1) >= 0)[:, None]
            MT = np.full(F.shape, -1, np.int64)
            if has.any():
                tid, tfirst = _mids(FT, has)
                te_ends = np.stack([FT, np.roll(FT, -1, 1)], -1)[has][tfirst]
                MT[has] = len(VT) + tid
                VT = np.concatenate([VT, 0.5 * (VT[te_ends[:, 0]] + VT[te_ends[:, 1]])])
            tables.append((FT, MT))
        done, src = split_triangles(m, tables)
        F = done[0]
        if FT is not None:
            FT = done[1]
        if M is not None:
            M = M[src]
    reg = np.r_[np.zeros(len(out), bool), np.ones(len(F), bool)]
    return (P, W, np.concatenate([out, F]), reg, VT, None if FT is None else np.concatenate([FTo, FT]),
            None if M is None else np.concatenate([Mo, M]))


def _mids(F: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For the marked triangle edges: (number of each one's new point, first occurrence of each new point)."""
    e = np.sort(np.stack([F, np.roll(F, -1, 1)], -1)[m], 1)
    _, first, inv = np.unique(e[:, 0] * (int(F.max()) + 1) + e[:, 1], return_index=True, return_inverse=True)
    return inv.ravel(), first


def split_triangles(m: np.ndarray, tables):
    """Triangles with 0 to 3 split edges cut into 1 to 4, the same way for every index table. (tables, source row)"""
    cnt = m.sum(1)
    src, parts = [np.flatnonzero(cnt == 0)], [[T[cnt == 0]] for T, _ in tables]
    for want in (1, 2, 3):
        rows = np.flatnonzero(cnt == want)
        if not len(rows):
            continue
        # turn each triangle so its split edges come first: 01, then 12
        turn = np.zeros(len(rows), np.int64)
        for r in (2, 1, 0):
            if want == 1:
                turn[m[rows, r]] = r
            elif want == 2:
                turn[m[rows, r] & m[rows, (r + 1) % 3]] = r
        col = (turn[:, None] + np.arange(3)) % 3
        for k, (T, N) in enumerate(tables):
            a, b, c = T[rows[:, None], col].T
            p, q, s = N[rows[:, None], col].T
            parts[k] += [np.stack(t, 1) for t in
                         {1: [(a, p, c), (p, b, c)], 2: [(p, b, q), (a, p, q), (a, q, c)],
                          3: [(a, p, s), (p, b, q), (s, q, c), (p, q, s)]}[want]]
        src += [rows] * (want + 1)
    return [np.concatenate(p) for p in parts], np.concatenate(src)


def thin(V: np.ndarray, F: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """A mesh with about one vertex per ``h`` cube (the vertex nearest the cube's mean): only for the fit."""
    cell = np.floor((V - V.min(0)) / h).astype(np.int64)
    dims = cell.max(0) + 1
    _, inv = np.unique(cell @ np.array([dims[1] * dims[2], dims[2], 1]), return_inverse=True)
    inv = inv.ravel()
    n = int(np.max(inv)) + 1
    mean = np.stack([np.bincount(inv, V[:, c], n) for c in range(3)], 1) / np.bincount(inv, minlength=n)[:, None]
    order = np.lexsort((np.linalg.norm(V - mean[inv], axis=1), inv))
    pick = order[np.r_[True, np.diff(inv[order]) > 0]]
    G = inv[F]
    G = G[(G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 2] != G[:, 0])]
    _, one = np.unique(np.sort(G, 1), axis=0, return_index=True)
    return V[pick], G[np.sort(one)]


def laplacian(V: np.ndarray, F: np.ndarray):
    """(cotangent stiffness matrix, lumped areas), with slivers clamped."""
    from scipy.sparse import coo_matrix, diags

    n = len(V)
    I, J, X = [], [], []
    area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2
    for k in range(3):
        a, b, c = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        u, w = V[b] - V[a], V[c] - V[a]
        cot = np.einsum("ij,ij->i", u, w) / np.maximum(2 * area, 1e-30)
        I.append(b)
        J.append(c)
        X.append(np.clip(cot, 0.02, 20.0) / 2)
    A = coo_matrix((np.concatenate(X), (np.concatenate(I), np.concatenate(J))), shape=(n, n)).tocsr()
    A = A + A.T
    mass = np.bincount(F[:, 0], area / 3, n) + np.bincount(F[:, 1], area / 3, n) + np.bincount(F[:, 2], area / 3, n)
    return diags(np.asarray(A.sum(1)).ravel()) - A, np.maximum(mass, 1e-3 * np.median(mass[mass > 0]))


def smoothness(V: np.ndarray, F: np.ndarray):
    """The bending matrix: u' B u is the integral of |laplacian(u)|^2 over the surface."""
    from scipy.sparse import diags

    L, mass = laplacian(V, F)
    return (L.T @ diags(1.0 / mass) @ L).tocsc()


def walk(V: np.ndarray, F: np.ndarray, start: np.ndarray, reach: float) -> np.ndarray:
    """Distance along the surface's edges from the nearest of the ``start`` vertices (inf past ``reach``)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    e, _ = edges_of(F)
    w = np.maximum(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), 1e-12)
    G = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(V), len(V))).tocsr()
    return dijkstra(G, directed=False, indices=np.asarray(start, np.int64), limit=reach, min_only=True)
