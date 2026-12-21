# SPDX-License-Identifier: GPL-3.0-or-later
"""Detail erosion on world-aligned overlapping patches (docs/plans/terrain.md, decision 4).

Schott et al. 2024 amplify a coarse terrain by eroding it again at finer and finer grids; their code (MIT,
read for reference) iterates over the whole grid, so a tile's result depends on where the tile is cut. Here
the fine grid is split into **patches fixed in world space**: patch (i, j) covers fine cells
``[i S - halo, i S + 2 S + halo]`` (S = half a patch), neighbouring patches overlap by half, and a point's
delta is the sum of the two-by-two patches covering it weighted by a smooth partition of unity that is zero at
every patch's edge. A patch is computed from the terrain's earlier stages at its own points only, plus the
**coarse parent drainage area** as a floor on its own (so it knows big rivers come through it), so any tile
that needs it computes the same bits.
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from .fmath import bilinear
from .macro import OFFS, thermal

HALF = 24  # S: half a patch, in fine cells
HALO = 8
_CACHE: OrderedDict = OrderedDict()
_CACHE_MAX = 4096
_LOCK = threading.Lock()
_DIAG = np.sqrt(2.0)


def _weight(u):
    """Partition of unity on [0, 2): w(u) + w(u + 1) == 1 on [0, 1)."""
    t = np.where(u < 1.0, u, u - 1.0)
    s = t * t * (3.0 - 2.0 * t)
    return np.where(u < 1.0, s, 1.0 - s)


def accumulate_doubling(rcv: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Sum of ``w`` over each cell and everything upstream, in log(depth) passes: after pass k a cell holds
    everything up to 2^k - 1 hops above it; the cells exactly 2^k above it bring theirs (pointer doubling)."""
    n = len(rcv)
    s = w.astype(np.float64).copy()
    jump = rcv.copy()
    ok = jump != np.arange(n)
    while ok.any():
        s = s + np.bincount(jump[ok], weights=s[ok], minlength=n)
        ok = ok & ok[jump]
        jump = jump[jump]
    return s


def _erode_patch(h: np.ndarray, area_floor: np.ndarray, cell: float, p: dict) -> np.ndarray:
    """Fine stream power + thermal on one patch (its border cells are outlets). Returns the new heights."""
    ny, nx = h.shape
    n = ny * nx
    idx = np.arange(n).reshape(ny, nx)
    K = 1e-4 * float(p.get("erodibility", 1.0))
    m = float(p.get("m", 0.4))
    years = float(p.get("years", 20000.0))
    iters = int(p.get("iterations", 8))
    dt = years / max(iters, 1)
    border = np.zeros((ny, nx), bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    w = np.full(n, cell * cell)
    for _ in range(iters):
        P = np.pad(h, 1, constant_values=np.inf)
        best = np.zeros((ny, nx))
        rcv = idx.copy()
        dist = np.full((ny, nx), cell)
        for dy, dx in OFFS:
            d = cell * (_DIAG if dy and dx else 1.0)
            s = (h - P[1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx]) / d
            b = s > best
            best = np.where(b, s, best)
            rcv = np.where(b, idx + dy * nx + dx, rcv)
            dist = np.where(b, d, dist)
        rcv = np.where(border, idx, rcv).ravel()
        a = accumulate_doubling(rcv, w)
        a = np.maximum(a, area_floor.ravel())
        hf = h.ravel()
        hr = hf[rcv]
        slope = np.maximum(hf - hr, 0.0) / dist.ravel()
        e = K * dt * np.power(a, m) * slope
        hn = np.maximum(hf - e, hr)  # never cut below the receiver (Schott's clamp for an implicit solve)
        hn = np.where(border.ravel(), hf, hn)
        h = hn.reshape(ny, nx)
        h, _ = thermal(h, float(p.get("talus", 40.0)), cell, 2, rate=0.2)
    return h


def patch(key: str, pi: int, pj: int, cell: float, prefix, area_of, p: dict) -> tuple[np.ndarray, float, float]:
    """The height delta raster of patch (pi, pj) and its origin: ``prefix(x, y)`` is the terrain before this
    stage, ``area_of(x, y)`` the coarse drainage area."""
    ck = (key, pi, pj)
    with _LOCK:  # the map preview cooks patches on a worker thread
        hit = _CACHE.get(ck)
        if hit is not None:
            _CACHE.move_to_end(ck)
            return hit
    i = np.arange(-HALO, 2 * HALF + HALO + 1)
    X = (pi * HALF + i)[None, :] * cell
    Y = (pj * HALF + i)[:, None] * cell
    X, Y = np.broadcast_arrays(X, Y)
    h0 = prefix(X, Y)
    floor = area_of(X, Y)
    coarse_cell = float(p.get("coarse_cell", cell * 8))
    floor = np.maximum(floor - coarse_cell * coarse_cell, 0.0)
    h1 = _erode_patch(h0.copy(), floor, cell, p)
    out = (h1 - h0, (pi * HALF - HALO) * cell, (pj * HALF - HALO) * cell)
    with _LOCK:
        _CACHE[ck] = out
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return out


def delta(key: str, x, y, cell: float, prefix, area_of, p: dict) -> np.ndarray:
    """Detail erosion's height change at world points (x, y) (any shape), blended from the patches."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    shape = np.broadcast(x, y).shape
    xf = np.broadcast_to(x, shape).ravel()
    yf = np.broadcast_to(y, shape).ravel()
    span = HALF * cell
    ux, uy = xf / span, yf / span
    bx, by = np.floor(ux).astype(np.int64), np.floor(uy).astype(np.int64)
    out = np.zeros(xf.shape)
    # the 2 x 2 patches covering a point are (bx - 1 or bx) x (by - 1 or by); sum them in a fixed order
    for oy in (-1, 0):
        for ox in (-1, 0):
            pi, pj = bx + ox, by + oy
            wgt = _weight(ux - pi) * _weight(uy - pj)
            keys = pi * 1_000_003 + pj  # group points by patch
            for kk in np.unique(keys):
                sel = keys == kk
                a, b = int(pi[sel][0]), int(pj[sel][0])
                d, ox0, oy0 = patch(key, a, b, cell, prefix, area_of, p)
                gx = (xf[sel] - ox0) / cell
                gy = (yf[sel] - oy0) / cell
                out[sel] = out[sel] + wgt[sel] * bilinear(d, gx, gy)
    return out.reshape(shape)
