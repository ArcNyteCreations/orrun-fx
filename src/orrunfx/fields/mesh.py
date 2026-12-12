# SPDX-License-Identifier: GPL-3.0-or-later
"""Field to polygons: narrow-band dual contouring with exact crossings and normals.

The bounds are split into blocks of 8 x 8 x 8 cells. The field is read once at each block's centre; a
block further from the surface than its own half diagonal (times the field's Lipschitz bound, plus a two
cell margin) cannot hold any surface and is skipped. Only the corners of the remaining blocks are sampled,
so the cost follows the surface area, not the volume: 400 cells across costs about what a dense 100 did.

Inside the band it is the same dual contouring as ``splatchar.model.contour`` (Ju et al. 2002): every grid
edge whose ends change sign gets its crossing by bisection on the exact field and its normal from the
field's gradient; each cell with crossings gets the point that best fits its tangent planes (truncated SVD,
biased to the mass point, kept inside the cell), so corners and edges stay sharp at any angle to the grid.
``sharp=False`` uses the mass point instead (surface nets), which rounds every edge.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .model import FieldError

BLOCK = 8
MAX_CORNERS = 60_000_000  # sampled corners in the band; refuses past this with a clear message


def mesh_field(dist: Callable, grad: Callable, lo, hi, resolution: int, *, sharp: bool = True,
               lipschitz: float = 1.0, svd_tol: float = 0.1, chunk: int = 1_000_000, stats: dict | None = None):
    """Mesh the zero set of ``dist`` in [lo, hi] with ``resolution`` cells along the longest side.

    Returns ``(points (n, 3), quads (m, 4), cell)``: quads are wound so their normal points out of the solid.
    ``stats``, if given, gets the block counts (``blocks``, ``blocks_near``) and ``corner_samples``.
    """
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    ext = hi - lo
    if not np.all(np.isfinite(ext)) or ext.max() <= 0:
        raise FieldError("the meshing bounds are empty or endless; set the bounds by hand")
    cell = float(ext.max()) / int(resolution)
    n = np.maximum(np.ceil(ext / cell - 1e-9).astype(np.int64), 1)  # cells per axis

    def evaluate(P):
        return np.concatenate([dist(P[s : s + chunk]) for s in range(0, len(P), chunk)]) if len(P) else np.zeros(0)

    # 1. blocks near the surface
    nb = -(-n // BLOCK)
    bi = np.stack(np.meshgrid(*[np.arange(k) for k in nb], indexing="ij"), -1).reshape(-1, 3)
    bsize = np.minimum((bi + 1) * BLOCK, n) - bi * BLOCK  # blocks at the far edge can be smaller
    centre = lo + (bi * BLOCK + 0.5 * bsize) * cell
    reach = 0.5 * np.linalg.norm(bsize, axis=1) * cell + 2.0 * cell
    keep = np.abs(evaluate(centre)) <= max(lipschitz, 1.0) * reach
    bi, bsize = bi[keep], bsize[keep]
    if stats is not None:
        stats.update(blocks=len(keep), blocks_near=len(bi), corner_samples=len(bi) * (BLOCK + 1) ** 3)
    if not len(bi):
        return np.zeros((0, 3)), np.zeros((0, 4), np.int64), cell

    # 2. per block: sample its (B+1)^3 corners, keep the crossing edges the block owns. An edge belongs to the
    # block that holds its lower corner (corners on a block's far faces belong to the next block, except at the
    # far side of the bounds), so every edge is found once and no global corner table is needed.
    if len(bi) * (BLOCK + 1) ** 3 > MAX_CORNERS:
        raise FieldError(f"resolution {resolution} needs about {len(bi) * (BLOCK + 1) ** 3 / 1e6:.0f}M samples near "
                         f"the surface (limit {MAX_CORNERS / 1e6:.0f}M); lower the resolution or mesh a smaller box")
    B1 = BLOCK + 1
    off = np.stack(np.meshgrid(*[np.arange(B1)] * 3, indexing="ij"), -1)  # (B1, B1, B1, 3)
    cstride = np.array([n[1] * n[2], n[2], 1], np.int64)
    pts, nrm, cells_of, quads = [], [], [], []
    per = max(1, chunk // B1**3)
    for s in range(0, len(bi), per):
        bb, bs = bi[s : s + per], bsize[s : s + per]
        last = (bb * BLOCK + bs) == n  # block touches the far side of the bounds, per axis
        c = np.minimum(bb[:, None, None, None, :] * BLOCK + off[None], n)  # (k, B1, B1, B1, 3)
        D = evaluate(lo + c.reshape(-1, 3) * cell).reshape(c.shape[:4])
        inside = D < 0
        for axis in range(3):
            sl0 = [slice(None)] * 4
            sl1 = [slice(None)] * 4
            sl0[axis + 1] = slice(0, BLOCK)
            sl1[axis + 1] = slice(1, B1)
            cross = inside[tuple(sl0)] != inside[tuple(sl1)]
            e = np.argwhere(cross)  # (block, o0, o1, o2), offset of the lower corner
            if not len(e):
                continue
            o, bk = e[:, 1:], e[:, 0]
            own = o[:, axis] < bs[bk, axis]
            for k in range(3):
                if k != axis:
                    own &= (o[:, k] < bs[bk, k]) | ((o[:, k] == bs[bk, k]) & last[bk, k])
            e, o, bk = e[own], o[own], bk[own]
            if not len(e):
                continue
            idx = bb[bk] * BLOCK + o
            f0 = D[bk, o[:, 0], o[:, 1], o[:, 2]]
            o1_ = o.copy()
            o1_[:, axis] += 1
            f1 = D[bk, o1_[:, 0], o1_[:, 1], o1_[:, 2]]
            lower_inside = f0 < 0
            step = np.zeros(3)
            step[axis] = cell
            p0 = lo + idx * cell
            t0, t1 = np.zeros(len(e)), np.ones(len(e))
            for _ in range(10):  # bisection on the exact field, then a last linear step inside the bracket
                tm = 0.5 * (t0 + t1)
                fm = evaluate(p0 + tm[:, None] * step)
                same = (fm < 0) == (f0 < 0)
                t0, f0 = np.where(same, tm, t0), np.where(same, fm, f0)
                t1, f1 = np.where(same, t1, tm), np.where(same, f1, fm)
            den = f0 - f1
            t = np.where(np.abs(den) > 1e-30, t0 + (t1 - t0) * f0 / np.where(den == 0, 1, den), 0.5 * (t0 + t1))
            x = p0 + np.clip(t, 0.0, 1.0)[:, None] * step
            o1, o2 = [k for k in range(3) if k != axis]
            cs = []
            for d1, d2 in ((0, 0), (-1, 0), (-1, -1), (0, -1)):
                cc = idx.copy()
                cc[:, o1] += d1
                cc[:, o2] += d2
                cs.append(cc)
            cs = np.stack(cs, 1)  # (e, 4, 3)
            valid = ((cs >= 0) & (cs < n)).all(axis=(1, 2))
            cs, x, lower_inside = cs[valid], x[valid], lower_inside[valid]
            if not len(x):
                continue
            g = grad(x)
            ck = (cs * cstride).sum(2)  # (e, 4) cell keys
            pts.append(np.repeat(x, 4, 0))
            nrm.append(np.repeat(g, 4, 0))
            cells_of.append(ck.reshape(-1))
            # the cell loop runs counter-clockwise in the (o1, o2) plane: +axis for x and z, -axis for y;
            # outward is +axis when the lower end is inside
            flip = lower_inside ^ (axis == 1)
            quads.append(np.where(flip[:, None], ck, ck[:, ::-1]))
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 4), np.int64), cell
    X, G, C = np.concatenate(pts), np.concatenate(nrm), np.concatenate(cells_of)

    # 4. one vertex per cell
    ucell, inv = np.unique(C, return_inverse=True)
    m = len(ucell)
    cnt = np.bincount(inv, minlength=m).astype(np.float64)
    mass = np.stack([np.bincount(inv, X[:, k], m) for k in range(3)], 1) / cnt[:, None]
    if sharp:
        A = np.zeros((m, 3, 3))
        rhs = np.zeros((m, 3))
        nd = np.einsum("ij,ij->i", G, X)
        for i in range(3):
            rhs[:, i] = np.bincount(inv, G[:, i] * nd, m)
            for j in range(i, 3):
                A[:, i, j] = A[:, j, i] = np.bincount(inv, G[:, i] * G[:, j], m)
        r = rhs - np.einsum("nij,nj->ni", A, mass)
        U, S, Vt = np.linalg.svd(A)
        Sinv = np.where(S > svd_tol * S[:, :1], 1.0 / np.maximum(S, 1e-30), 0.0)
        V = mass + np.einsum("nji,nj,nkj,nk->ni", Vt, Sinv, U, r)
        cmin = lo + np.stack([ucell // cstride[0], (ucell // cstride[1]) % n[1], ucell % n[2]], 1) * cell
        V = np.clip(V, cmin - 0.5 * cell, cmin + 1.5 * cell)
    else:
        V = mass
    Q = np.searchsorted(ucell, np.concatenate(quads))
    return V, Q, cell


def split_quads(Q: np.ndarray, V: np.ndarray, dist: Callable) -> np.ndarray:
    """Triangles: each quad split along the diagonal whose midpoint lies closer to the surface."""
    if not len(Q):
        return np.zeros((0, 3), np.int64)
    use02 = np.abs(dist(0.5 * (V[Q[:, 0]] + V[Q[:, 2]]))) <= np.abs(dist(0.5 * (V[Q[:, 1]] + V[Q[:, 3]])))
    t = np.where(use02[:, None, None], np.stack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]], 1),
                 np.stack([Q[:, [0, 1, 3]], Q[:, [1, 2, 3]]], 1))
    return t.reshape(-1, 3)
