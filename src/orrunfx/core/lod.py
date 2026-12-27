# SPDX-License-Identifier: GPL-3.0-or-later
"""Level of detail for huge point sets (docs/NATIVE_CORE.md "Level of detail").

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
from dataclasses import dataclass, field

import numpy as np

from . import native

CHUNK = 1 << 16  # points per chunk (chunks.CHUNK; kept here so reading stores needs no Warp import)

FANOUT = 8  # smallest chunk: a chunk must hold at least one octree split


@dataclass
class Level:
    P: np.ndarray  # (m, 3) float32 node centres
    R: np.ndarray  # (m,) float32 bounding radius (the node's error)
    count: np.ndarray  # (m,) int64 leaves under each node
    chunk_start: np.ndarray  # (k + 1,) int64: the nodes of chunk c are chunk_start[c]:chunk_start[c + 1]
    first: np.ndarray | None = None  # (m,) int64: node i holds sorted leaves first[i]:first[i + 1] (None: one each)
    # per-node attributes (name -> (m, w) array): the mean over the node's leaves, e.g. colour ``Cd``
    attrs: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.R)


class PointLOD:
    def __init__(self, order: np.ndarray, levels: list[Level], lo: np.ndarray, hi: np.ndarray, chunk: int,
                 max_error: np.ndarray | None = None):
        self.order, self.levels, self.lo, self.hi, self.chunk = order, levels, lo, hi, chunk
        self.k = len(lo)
        # the largest error of each level in each chunk, (n_levels, k): what select() compares. A streamed LOD
        # (core/stream.py) passes it in, so its levels on disk are never read whole.
        if max_error is None:
            max_error = np.stack([np.maximum.reduceat(lv.R, lv.chunk_start[:-1]) if len(lv) else np.zeros(self.k)
                                  for lv in levels])
        self.max_error = np.asarray(max_error, dtype=np.float64)
        self.nodes = np.stack([np.diff(lv.chunk_start) for lv in levels])  # (n_levels, k)

    @classmethod
    def build(cls, points, radius=0.0, chunk: int = CHUNK, attrs: dict | None = None) -> PointLOD:
        """``attrs`` (name -> one row per point, e.g. colour ``Cd``) are carried to every level as the mean over
        each node's leaves (float32), for drawing coarse nodes in their points' colour."""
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
        A = {k: _rows2d(v, n)[order] for k, v in (attrs or {}).items()}
        levels = [Level(P, R, np.ones(n, dtype=np.int64), starts, attrs=A)]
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
            levels.append(_cluster(P, R, first, chunk_id, A))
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
        box = getattr(self, "_box64", None)
        if box is None or box[2] is not self.lo or box[3] is not self.hi:
            box = self._box64 = (np.asarray(self.lo, np.float64), np.asarray(self.hi, np.float64), self.lo, self.hi)
        lvl, tau = native.lod_select(self.max_error, self.nodes, box[0], box[1], eye, px_per_unit, max_error_px,
                                     budget, visible)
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


def frustum_visible(lo: np.ndarray, hi: np.ndarray, eye, forward, right, up, fov_y: float, aspect: float,
                    margin: float = 0.0) -> np.ndarray:
    """Which boxes (lo, hi per chunk) a camera can see: the box's bounding sphere is not wholly outside any of
    the four side planes or behind the eye (conservative: a box near a corner may be kept). ``forward``,
    ``right``, ``up`` are the camera's unit axes; ``margin`` (a number or one per box) grows the spheres."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    c = 0.5 * (lo + hi) - np.asarray(eye, np.float64)
    rad = 0.5 * np.linalg.norm(hi - lo, axis=1) + np.asarray(margin, np.float64)
    f, r, u = (np.asarray(v, np.float64) for v in (forward, right, up))
    ty = math.tan(fov_y / 2.0)
    tx = ty * aspect
    ok = c @ f >= -rad
    for n in (ty * f - u, ty * f + u, tx * f - r, tx * f + r):
        ok &= c @ (n / np.linalg.norm(n)) >= -rad
    return ok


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

    def gather_attrs(self, names) -> dict:
        """Per-node attributes of the same nodes as ``gather``, in the same order: each name of the LOD's
        ``attrs`` (the leaves' mean), or ``count`` (leaves under each node; 1 = an original point)."""
        out: dict = {}
        on = np.flatnonzero(self.level >= 0)
        for name in names:
            parts = []
            for c in on:
                lv = self.lod.levels[self.level[c]]
                a, b = lv.chunk_start[c], lv.chunk_start[c + 1]
                parts.append(lv.count[a:b] if name == "count" else lv.attrs[name][a:b])
            if parts:
                out[name] = np.concatenate(parts)
            elif name == "count":
                out[name] = np.zeros(0, np.int64)
            else:
                w = self.lod.levels[0].attrs[name].shape[1]
                out[name] = np.zeros((0, w), self.lod.levels[0].attrs[name].dtype)
        return out


def _rows2d(a, n: int) -> np.ndarray:
    a = np.asarray(a)
    if len(a) != n:
        raise ValueError(f"an attribute needs one row per point ({n}), got {len(a)}")
    return np.ascontiguousarray(a.reshape(n, -1), dtype=np.float32)


def mean_runs(a: np.ndarray, first: np.ndarray) -> np.ndarray:
    """The mean of each run of rows (run i = first[i]:first[i + 1], the last to the end), summed in float64."""
    if not len(first):
        return np.zeros((0, a.shape[1]), np.float32)
    s = np.add.reduceat(a.astype(np.float64), first, axis=0)
    cnt = np.diff(np.append(first, len(a)))
    return (s / cnt[:, None]).astype(np.float32)


def _cluster(P: np.ndarray, R: np.ndarray, first: np.ndarray, chunk_id: np.ndarray, attrs: dict | None = None) -> Level:
    """One node per run of leaves starting at ``first``: the leaves' mean, and the smallest sphere about it
    that holds every leaf's own sphere (exact over the leaves, not grown level on level)."""
    C, Rn, cnt = native.lod_cluster(P, R, first)
    per_chunk = np.bincount(chunk_id[first], minlength=int(chunk_id[-1]) + 1)
    A = {k: mean_runs(v, first) for k, v in (attrs or {}).items()}
    return Level(C, Rn, cnt, np.concatenate([[0], np.cumsum(per_chunk)]).astype(np.int64), first, A)


# -- splats: what a coarse node looks like ----------------------------------------------------------------
