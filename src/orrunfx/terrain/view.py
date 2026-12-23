# SPDX-License-Identifier: GPL-3.0-or-later
"""A terrain with its scattered rocks as one brick store for the Solid view, which traces one store at a time: the far tile's
bricks, and finer ones only where rocks lie."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

MOST = 30_000  # bricks tried for the rocks at the finest level (a few seconds)
INDEX = 1 << 24  # brick places the view's index may span (app/field_store.py MAX_INDEX, with room)
LEVELS = 8  # app/field_store.py MAX_LEVELS


class SolidView:
    """Calling it gives the store the Solid view traces, worked out the first time."""

    def __init__(self, whole, rocks: list, placed: list):
        self.parts, self.store = (whole, rocks, placed), None

    def __call__(self):
        if self.store is None:
            self.store = with_rocks(*self.parts)
        return self.store


def with_rocks(whole, rocks: list, placed: list):
    """``whole`` (the far tile) and each of ``rocks`` at its (n, 3, 4) matrices ``placed``."""
    from ..unified.bricks import BAND, BRICK, KEEP, BrickStore, Level, morton

    boxes, kinds, mats = [], [], []
    for r, (st, M) in enumerate(zip(rocks, placed, strict=True)):
        if len(M):
            lo, hi = (np.asarray(v, np.float64) for v in st.bounds())
            c = np.array([[(lo, hi)[i >> a & 1][a] for a in range(3)] for i in range(8)])
            p = np.einsum("nij,kj->nki", M[:, :, :3], c) + M[:, None, :, 3]
            boxes.append(np.stack([p.min(1), p.max(1)], 1))
            kinds.append(np.full(len(M), r))
            mats.append(np.asarray(M, np.float64))
    if not boxes or not whole.levels:
        return whole
    B, kind, M = np.concatenate(boxes) - whole.origin, np.concatenate(kinds), np.concatenate(mats)
    size = (B[:, 1] - B[:, 0]).max(1)
    ok = size >= 0.05 * size.max()
    B, kind, M = B[ok], kind[ok], M[ok]
    inv = np.linalg.inv(M[:, :, :3])
    small = np.linalg.svd(M[:, :, :3], compute_uv=False)[:, -1]
    span = np.array([(lv.coord.max(0) - lv.coord.min(0) + 1) for lv in whole.levels[:1]])[0]
    fine = 0
    while fine < min(6, LEVELS - len(whole.levels)):  # halve the cell until the usual rock is 6 cells wide, or it is too much
        c = whole.cell / 2 ** (fine + 1)
        if np.prod(span * 2.0 ** (fine + 1)) * 1.2 > INDEX or np.prod((B[:, 1] - B[:, 0]) / (BRICK * c) + 2.0, 1).sum() > MOST:
            break
        fine += 1
        if np.median(size) >= 6 * c:
            break
    cell = whole.cell / 2 ** fine
    at = np.arange(BRICK)
    z, y, x = np.meshgrid(at, at, at, indexing="ij")
    corner = np.stack([x, y, z], -1).reshape(-1, 3)
    out, below = [], np.zeros((0, 3), np.int64)
    for i in range(fine + len(whole.levels)):
        cl = cell * 2 ** i
        old = whole.levels[i - fine] if i >= fine else None
        row, near = _over(B, BRICK * cl)
        new = np.unique(np.concatenate([near, below >> 1]), axis=0)
        new = new[np.argsort(morton(new), kind="stable")]
        key = morton(new)
        must = np.isin(key, morton(below >> 1))
        d = np.empty((len(new), BRICK ** 3), np.float32)
        for q in range(0, len(new), 1024):
            p = whole.origin + (new[q:q + 1024, None] * BRICK + corner[None]) * cl
            d[q:q + 1024] = whole.sample_sdf(p.reshape(-1, 3)).reshape(len(p), -1)
        slot = np.searchsorted(key, morton(near))
        for r, st in enumerate(rocks):  # each rock only in the bricks round it
            mine = np.nonzero(kind[row] == r)[0]
            lo, hi = (np.asarray(v, np.float64) for v in st.bounds())
            lv = _level(st, 0.5 * cl / float(small[kind == r].max(initial=1e-9)))

            def near_rock(j, st=st, lo=lo, hi=hi, lv=lv, i=i, cl=cl, near=near, row=row):
                i_ = row[j]
                p = whole.origin + (near[j, None] * BRICK + corner[None]) * cl - M[i_, None, :, 3]
                p = np.einsum("nij,nkj->nki", inv[i_], p).reshape(-1, 3)
                e = np.sqrt((np.maximum(np.maximum(lo - p, p - hi), 0.0) ** 2).sum(1))  # off the rock: how far its box
                on = e <= (0 if i else 1.5 * cl / small[np.repeat(i_, BRICK ** 3)])  # is, which is never too far
                e[on] = st.sample_sdf(p[on], lv)
                return j, (e.reshape(len(j), -1) * small[i_, None]).astype(np.float32)

            with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
                for j, e in pool.map(near_rock, [mine[q:q + 256] for q in range(0, len(mine), 256)]):
                    np.minimum.at(d, slot[j], e)
        keep = (np.abs(d).min(1) <= KEEP * cl) | ((d.min(1) < 0) & (d.max(1) > 0)) | must
        new, d = new[keep], d[keep]
        sdf = np.rint((np.clip(d / (BAND * cl), -1, 1) + 1) * 127.5).astype(np.uint8)
        if old is not None:  # the tile's own bricks, under the new ones where both are
            stay = ~np.isin(old.key, morton(new))
            new, sdf = np.concatenate([new, old.coord[stay].astype(np.int64)]), np.concatenate([sdf, old.sdf[stay]])
        o = np.argsort(morton(new), kind="stable")
        out.append(Level(new[o], sdf[o]))
        below = new
    st = BrickStore(whole.origin.copy(), cell, out, lipschitz=max([whole.lipschitz, *(r.lipschitz for r in rocks)]),
                    dense_top=False, name=whole.name)
    st.terrain_tile = whole.terrain_tile
    return st


def _level(st, cell: float) -> int:
    """The coarsest level of a rock with cells no bigger than ``cell``: more of it would fall between the samples."""
    if not st.levels:
        return 0  # a group: its own copies have the levels
    return int(np.clip(np.floor(np.log2(max(cell / st.cell, 1.0))), 0, len(st.levels) - 1))


def _over(B: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """The bricks of ``size`` metres round the boxes (n, 2, 3), as far out as a brick's distances reach (half a brick):
    which box, and the brick."""
    a = np.maximum(np.floor((B[:, 0] - 0.5 * size) / size).astype(np.int64), 0)
    n = np.maximum(np.floor((B[:, 1] + 0.5 * size) / size).astype(np.int64) - a + 1, 1)
    r = np.repeat(np.arange(len(B)), n.prod(1))
    k = np.arange(len(r)) - np.repeat(np.cumsum(n.prod(1)) - n.prod(1), n.prod(1))
    nx, ny = n[r, 0], n[r, 1]
    return r, a[r] + np.stack([k % nx, k // nx % ny, k // (nx * ny)], 1)
