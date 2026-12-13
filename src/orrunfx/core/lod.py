# SPDX-License-Identifier: GPL-3.0-or-later
"""Level of detail for huge point and splat sets (docs/NATIVE_CORE.md "Level of detail").

``PointLOD.build`` sorts the points in Z-order (``native.morton_order``) and cuts them into chunks of CHUNK
points. Each coarser level groups the points of an octree cell (points sharing a Morton code prefix), never
across a chunk, taking the next cell size that at least halves the nodes, until each chunk is one node. A node
sits at its points' mean, with the smallest sphere about it that holds every point's own sphere, so its radius
is the most any point can be off when the node stands in for them.

``select`` picks, per chunk and per view, the coarsest level whose error, projected to pixels from the
chunk's nearest point to the camera, stays under ``max_error_px``. If the result is over the point budget, it
raises the error bound until it fits (a binary search), so a view never takes more than its share.
``select_views`` splits one budget over several views by weight (a hero view gets most of it).

Simulation never reads LOD: solvers keep the full points, and LOD only chooses what to draw and stream.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import native
from .chunks import CHUNK

FANOUT = 8  # smallest chunk: a chunk must hold at least one octree split


@dataclass
class Level:
    P: np.ndarray  # (m, 3) float32 node centres
    R: np.ndarray  # (m,) float32 bounding radius (the node's error)
    count: np.ndarray  # (m,) int64 leaves under each node
    chunk_start: np.ndarray  # (k + 1,) int64: the nodes of chunk c are chunk_start[c]:chunk_start[c + 1]

    def __len__(self) -> int:
        return len(self.R)


class PointLOD:
    def __init__(self, order: np.ndarray, levels: list[Level], lo: np.ndarray, hi: np.ndarray, chunk: int):
        self.order, self.levels, self.lo, self.hi, self.chunk = order, levels, lo, hi, chunk
        self.k = len(lo)
        # the largest error of each level in each chunk, (n_levels, k): what select() compares
        self.max_error = np.stack([np.maximum.reduceat(lv.R, lv.chunk_start[:-1]) if len(lv) else np.zeros(self.k)
                                   for lv in levels]).astype(np.float64)
        self.nodes = np.stack([np.diff(lv.chunk_start) for lv in levels])  # (n_levels, k)

    @classmethod
    def build(cls, points, radius=0.0, chunk: int = CHUNK) -> PointLOD:
        p = np.ascontiguousarray(points, dtype=np.float32)
        n = len(p)
        if n == 0:
            raise ValueError("no points")
        if chunk < FANOUT:
            raise ValueError(f"chunk must be at least {FANOUT}")
        order = native.morton_order(p)
        P = p[order]
        if np.ndim(radius):
            R = np.asarray(radius, dtype=np.float32).reshape(n)[order]
        else:
            R = np.full(n, radius, dtype=np.float32)
        codes = native.morton_codes(P)  # sorted, so every octree cell is a contiguous run
        chunk_id = np.arange(n, dtype=np.int64) // chunk
        k = int(chunk_id[-1]) + 1
        starts = np.minimum(np.arange(k + 1, dtype=np.int64) * chunk, n)
        lo, hi = native.chunk_bounds(P, chunk)
        levels = [Level(P, R, np.ones(n, dtype=np.int64), starts)]
        shift = 0
        while (np.diff(levels[-1].chunk_start) > 1).any():
            # the next octree level that at least halves the nodes (a cell, never across a chunk)
            while True:
                shift += 3
                key_change = np.flatnonzero((np.diff(codes >> np.uint64(min(shift, 63))) != 0)
                                            | (np.diff(chunk_id) != 0)) + 1
                first = np.concatenate([[0], key_change]).astype(np.int64)
                if len(first) * 2 <= len(levels[-1]) or shift >= 63:
                    break
            levels.append(_cluster(P, R, first, chunk_id))
        return cls(order, levels, lo, hi, chunk)

    # -- choosing a level per chunk ----------------------------------------------------------------------
    def chunk_distance(self, eye) -> np.ndarray:
        """Distance from the eye to each chunk's box (0 inside it)."""
        e = np.asarray(eye, dtype=np.float64)
        d = np.maximum(np.maximum(self.lo - e, e - self.hi), 0.0)
        return np.sqrt((d * d).sum(axis=1))

    def select(self, eye, fov_y: float, height_px: int, max_error_px: float = 1.0, budget: int | None = None,
               visible: np.ndarray | None = None) -> Selection:
        """The level of each chunk for one view. ``visible`` (bool per chunk, e.g. from ChunkTable relevance)
        leaves out chunks the view can't see; level -1 means not drawn."""
        if max_error_px <= 0:
            raise ValueError("max_error_px must be above 0")
        px_per_unit = height_px / (2.0 * math.tan(fov_y / 2.0))
        dist = np.maximum(self.chunk_distance(eye), 1e-6)
        vis = np.ones(self.k, bool) if visible is None else np.asarray(visible, bool)

        def pick(tau: float) -> np.ndarray:
            ok = self.max_error * px_per_unit / dist[None, :] <= tau  # (levels, k): fine enough
            # coarsest fine-enough level; level 0 (the points themselves) is always fine enough
            lvl = np.where(ok.any(axis=0), len(self.levels) - 1 - np.argmax(ok[::-1], axis=0), 0)
            return np.where(vis, lvl, -1)

        def total(lvl: np.ndarray) -> int:
            on = lvl >= 0
            return int(self.nodes[lvl[on], np.flatnonzero(on)].sum())

        lvl, tau = pick(max_error_px), float(max_error_px)
        if budget is not None and total(lvl) > budget:
            lo_t, hi_t = tau, tau
            while total(pick(hi_t)) > budget and hi_t < 1e12:
                hi_t *= 4.0
            for _ in range(40):  # the smallest error bound that fits the budget
                mid = math.sqrt(lo_t * hi_t)
                if total(pick(mid)) > budget:
                    lo_t = mid
                else:
                    hi_t = mid
                if hi_t / lo_t < 1.01:
                    break
            tau, lvl = hi_t, pick(hi_t)
        return Selection(self, lvl, tau)

    def select_views(self, views: list[dict], budget: int) -> list[Selection]:
        """One selection per view; ``views`` are dicts of select()'s arguments plus ``weight`` (share of the
        budget, default 1). The views share one resident set: what two views both need is streamed once."""
        w = np.array([float(v.get("weight", 1.0)) for v in views])
        shares = np.floor(budget * w / w.sum()).astype(int)
        out = []
        for v, share in zip(views, shares, strict=True):
            args = {k: x for k, x in v.items() if k != "weight"}
            out.append(self.select(budget=int(share), **args))
        return out


@dataclass
class Selection:
    lod: PointLOD
    level: np.ndarray  # (k,) level per chunk, -1 not drawn
    error_px: float  # the error bound used (above the request when the budget forced it)

    @property
    def count(self) -> int:
        on = self.level >= 0
        return int(self.lod.nodes[self.level[on], np.flatnonzero(on)].sum())

    def gather(self) -> tuple[np.ndarray, np.ndarray]:
        """(points, radii) to draw: every chunk at its level, in chunk order."""
        P, R = [], []
        for c in np.flatnonzero(self.level >= 0):
            lv = self.lod.levels[self.level[c]]
            a, b = lv.chunk_start[c], lv.chunk_start[c + 1]
            P.append(lv.P[a:b])
            R.append(lv.R[a:b])
        if not P:
            return np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
        return np.concatenate(P), np.concatenate(R)


def _cluster(P: np.ndarray, R: np.ndarray, first: np.ndarray, chunk_id: np.ndarray) -> Level:
    """One node per run of leaves starting at ``first``: the leaves' mean, and the smallest sphere about it
    that holds every leaf's own sphere (exact over the leaves, not grown level on level)."""
    C, Rn, cnt = native.lod_cluster(P, R, first)
    per_chunk = np.bincount(chunk_id[first], minlength=int(chunk_id[-1]) + 1)
    return Level(C, Rn, cnt, np.concatenate([[0], np.cumsum(per_chunk)]).astype(np.int64))
