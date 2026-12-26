# SPDX-License-Identifier: GPL-3.0-or-later
"""Skin weights from the registered template onto any body mesh.

Robust Skin Weights Transfer via Weight Inpainting (Abdrashitov, Raichstat, Monsen, Hill; SIGGRAPH Asia 2023 Technical
Communications): a point takes the weights of the closest place on the source only when that place is near and faces
the same way; all other points are filled in by the smoothest weights that meet the matched ones (minimum of
W' (L M^-1 L - L) W with the matched rows fixed). Written from the paper."""

from __future__ import annotations

import numpy as np

from .mesh import Surface, components, face_normals, vertex_normals

MOST = 8  # joints per point
TURN = np.cos(np.radians(35.0))  # the paper's normal test


def cotangent(v: np.ndarray, f: np.ndarray):
    """(L, m): cotangent Laplacian (negative semi-definite) and lumped area of each point."""
    from scipy.sparse import coo_matrix, diags

    n = len(v)
    ii, jj, ww = [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        x, y = v[f[:, a]] - v[f[:, c]], v[f[:, b]] - v[f[:, c]]
        cot = np.einsum("ij,ij->i", x, y) / np.maximum(np.linalg.norm(np.cross(x, y), axis=1), 1e-12)
        cot = np.clip(0.5 * cot, 1e-4, 1e3)  # slivers and obtuse corners: keep it positive
        ii += [f[:, a], f[:, b]]
        jj += [f[:, b], f[:, a]]
        ww += [cot, cot]
    A = coo_matrix((np.concatenate(ww), (np.concatenate(ii), np.concatenate(jj))), shape=(n, n)).tocsr()
    area = 0.5 * np.linalg.norm(face_normals(v, f), axis=1)
    m = np.bincount(f.ravel(), np.repeat(area / 3, 3), n)
    return A - diags(np.asarray(A.sum(1)).ravel()), np.maximum(m, 1e-3 * max(m.mean(), 1e-300))


def inpaint(v, f, W: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Rows of ``W`` that are not ``known`` filled in smoothly over the mesh."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu

    U = np.flatnonzero(~known)
    if not len(U):
        return W
    size = v.max(0) - v.min(0)
    L, m = cotangent(v / max(size.max(), 1e-300), f)
    m = m / m.mean()
    Q = (L @ diags(1.0 / m) @ L - L).tocsr()
    held = np.flatnonzero(known)
    cols = np.flatnonzero(W[held].any(0))
    QU = Q[U]
    rhs = -(QU[:, held] @ W[np.ix_(held, cols)])
    A = QU[:, U] + 1e-10 * diags(np.ones(len(U)))
    out = W.copy()
    out[U] = 0.0
    out[np.ix_(U, cols)] = splu(A.tocsc()).solve(rhs)
    out[U] = np.maximum(out[U], 0.0)
    out[U] /= np.maximum(out[U].sum(1, keepdims=True), 1e-12)
    return out


def transfer(source: Surface, sw: np.ndarray, v: np.ndarray, f: np.ndarray, reach: float | np.ndarray):
    """(W (n, J), matched (n,) bool) for the target mesh. ``reach``: farthest match in metres. A separate piece of the
    mesh with no match of its own (an eye, teeth, lashes) rides the nearest matched skin as one."""
    n = len(v)
    vn = vertex_normals(v, f)
    tri, w, d, agree = source.closest(v, vn)
    W = np.einsum("nk,nkj->nj", w, sw[source.f[tri]])
    ok = (d <= reach) & (agree >= TURN)
    used = np.zeros(n, bool)
    used[f.ravel()] = True
    piece = components(f, n)
    size = np.bincount(piece)
    good = np.bincount(piece, ok & used)
    loose = (good < 0.5 * size)[piece] & (size < 0.2 * n)[piece]
    main = ok & used & ~loose
    if not main.any():
        raise ValueError("no point of the body matched the fitted template")
    if loose.any():
        from scipy.spatial import cKDTree

        tree = cKDTree(v[main])
        rows = np.flatnonzero(main)
        order = np.argsort(piece[loose], kind="stable")
        li = np.flatnonzero(loose)[order]
        cuts = np.flatnonzero(np.diff(piece[li])) + 1
        for g in np.split(li, cuts):
            _, q = tree.query(v[g])
            W[g] = W[rows[q]].mean(0)
    known = main | loose
    known_piece = np.bincount(piece, main) > 0
    known |= ~known_piece[piece]
    return inpaint(v, f, W, known), known & ~loose


def soften(v, f, W: np.ndarray, where: np.ndarray, length: float) -> np.ndarray:
    """Weights spread over the skin by about ``length`` metres (one implicit heat step), faded in by ``where`` (n,)
    0..1. For the deep folds of armpit and groin, where the skin has the least room to share a big turn."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu

    on = np.zeros(len(v), bool)
    on[f[(where[f] > 1e-3).any(1)].ravel()] = True
    if not on.any():
        return W
    L, m = cotangent(v, f)
    A = (diags(m) - 0.5 * length**2 * L).tocsr()
    free = np.flatnonzero(on)
    rest = np.flatnonzero(~on)
    cols = np.flatnonzero(W[free].any(0))
    rhs = m[free, None] * W[np.ix_(free, cols)] - A[free][:, rest] @ W[np.ix_(rest, cols)]
    got = np.maximum(splu(A[free][:, free].tocsc()).solve(rhs), 0.0)
    got /= np.maximum(got.sum(1, keepdims=True), 1e-12)
    out = W.copy()
    k = where[free, None]
    out[np.ix_(free, cols)] = (1 - k) * W[np.ix_(free, cols)] + k * got
    return out


def strongest(W: np.ndarray, most: int = MOST, least: float = 1e-3):
    """(joints, weights) (n, most): the strongest joints of each point, summing to 1; unused slots are joint 0, 0."""
    k = min(most, W.shape[1])
    ji = np.argsort(-W, axis=1, kind="stable")[:, :k]
    jw = np.take_along_axis(W, ji, 1)
    jw = np.where(jw < least, 0.0, jw)
    jw /= jw.sum(1, keepdims=True)
    return np.where(jw > 0, ji, 0), jw
