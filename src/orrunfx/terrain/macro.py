# SPDX-License-Identifier: GPL-3.0-or-later
"""The macro layer: uplift + stream power erosion with lakes, hillslope diffusion and thermal erosion.

One deterministic solve over a world's fixed macro grid (docs/plans/terrain.md, decision 2). Grids are
``(ny, nx)`` float64 arrays in metres, ``dx`` the cell size in metres, times in years.

- Flow routing: D8 steepest descent; every border cell is an outlet with a fixed height.
- Lakes: each interior pit's basin gets a spill level from a priority flood over the basin graph (the idea of
  Barnes et al. 2014, done on basins instead of cells; reimplemented). The pit drains to the pass cell, so every
  cell drains to the border and lake cells sit below their level and do not erode.
- Stream power ``dh/dt = U - K A^m S`` with n = 1, solved implicitly from the outlets up the receiver tree
  (Braun and Willett 2013, reimplemented), so a step of tens of thousands of years stays stable.
- Hillslope diffusion (explicit, sub-stepped) and thermal erosion to a talus angle (mass conserving).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

# 8 neighbours: (dy, dx)
OFFS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
_DIAG = np.sqrt(2.0)


def _shift(a: np.ndarray, dy: int, dx: int, fill: float) -> np.ndarray:
    """``a`` read at (y + dy, x + dx), ``fill`` outside."""
    ny, nx = a.shape
    p = np.pad(a, 1, constant_values=fill)
    return p[1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx]


def border_mask(shape) -> np.ndarray:
    b = np.zeros(shape, bool)
    b[0, :] = b[-1, :] = b[:, 0] = b[:, -1] = True
    return b


def d8(h: np.ndarray, dx: float, outlet: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Steepest-descent receivers (flat indices; a cell with no lower neighbour, or an outlet, is its own)
    and the distance to the receiver (0 for its own)."""
    ny, nx = h.shape
    best = np.zeros(h.shape)
    rcv = np.arange(ny * nx).reshape(ny, nx)
    dist = np.zeros(h.shape)
    idx = rcv.copy()
    for dy, dxx in OFFS:
        d = dx * (_DIAG if dy and dxx else 1.0)
        s = (h - _shift(h, dy, dxx, np.inf)) / d
        better = s > best
        best = np.where(better, s, best)
        rcv = np.where(better, idx + dy * nx + dxx, rcv)
        dist = np.where(better, d, dist)
    if outlet is None:
        outlet = border_mask(h.shape)
    rcv = np.where(outlet, idx, rcv)
    dist = np.where(outlet, 0.0, dist)
    return rcv.ravel(), dist.ravel()


def roots(rcv: np.ndarray) -> np.ndarray:
    """The outlet or pit each cell drains to (pointer jumping, log steps)."""
    r = rcv.copy()
    while True:
        nr = r[r]
        if np.array_equal(nr, r):
            return r
        r = nr


def depth(rcv: np.ndarray) -> np.ndarray:
    """Hops from each cell to its root (pointer jumping)."""
    n = len(rcv)
    d = (rcv != np.arange(n)).astype(np.int64)
    j = rcv.copy()
    while True:
        jj = j[j]
        d = d + d[j]
        if np.array_equal(jj, j):
            return d
        j = jj


def levels(rcv: np.ndarray) -> list[np.ndarray]:
    """Cells grouped by depth, roots first: every receiver sits in an earlier group."""
    dep = depth(rcv)
    order = np.argsort(dep, kind="stable")
    counts = np.bincount(dep)
    return np.split(order, np.cumsum(counts)[:-1])


def accumulate(rcv: np.ndarray, groups: list[np.ndarray], w: np.ndarray) -> np.ndarray:
    """Sum of ``w`` over each cell and everything upstream of it (drainage area when w is cell area)."""
    a = np.asarray(w, np.float64).ravel().copy()
    for g in reversed(groups[1:]):
        np.add.at(a, rcv[g], a[g])
    return a


@dataclass
class Routing:
    rcv: np.ndarray  # flat receiver indices, acyclic, every path ends at a border outlet
    dist: np.ndarray  # metres to the receiver
    groups: list  # cells by depth
    level: np.ndarray  # (ny, nx) lake water level, -inf where no lake
    lake: np.ndarray  # (ny, nx) bool: cell under its basin's spill level
    carve: np.ndarray  # (ny, nx) bool: on a path re-routed from a pit out over its pass


def route(h: np.ndarray, dx: float, outlet: np.ndarray | None = None) -> Routing:
    """D8 receivers with every interior pit re-routed over its basin's spill pass (lakes)."""
    ny, nx = h.shape
    n = ny * nx
    if outlet is None:
        outlet = border_mask(h.shape)
    rcv, dist = d8(h, dx, outlet)
    root = roots(rcv)
    hf = h.ravel()
    isroot = root == np.arange(n)
    level = np.full(n, -np.inf)
    carve = np.zeros(n, bool)
    pits = np.flatnonzero(isroot & ~outlet.ravel())
    if len(pits):
        lab = root.reshape(ny, nx)
        idx = np.arange(n).reshape(ny, nx)
        keys, passes, ca, cb = [], [], [], []
        for dy, dxx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            ys = slice(0, ny - dy)
            xs = slice(max(0, -dxx), nx - max(0, dxx))
            yb = slice(dy, ny)
            xb = slice(max(0, dxx), nx + min(0, dxx))
            la, lb = lab[ys, xs].ravel(), lab[yb, xb].ravel()
            m = la != lb
            ia, ib = idx[ys, xs].ravel()[m], idx[yb, xb].ravel()[m]
            la, lb = la[m], lb[m]
            lo, hi = np.minimum(la, lb), np.maximum(la, lb)
            keys.append(lo * n + hi)
            passes.append(np.maximum(hf[ia], hf[ib]))
            ca.append(ia)
            cb.append(ib)
        keys = np.concatenate(keys)
        passes = np.concatenate(passes)
        ca = np.concatenate(ca)
        cb = np.concatenate(cb)
        order = np.lexsort((ca, passes, keys))  # lowest pass per basin pair (ties by cell index)
        keys, passes, ca, cb = keys[order], passes[order], ca[order], cb[order]
        first = np.ones(len(keys), bool)
        first[1:] = keys[1:] != keys[:-1]
        keys, passes, ca, cb = keys[first], passes[first], ca[first], cb[first]
        adj: dict[int, list] = {}
        for k, p, a, b in zip(keys.tolist(), passes.tolist(), ca.tolist(), cb.tolist(), strict=True):
            ra, rb = int(root[a]), int(root[b])
            adj.setdefault(ra, []).append((rb, p, a, b))  # from basin ra into rb: cell a in ra, b in rb
            adj.setdefault(rb, []).append((ra, p, b, a))
        best = {int(r): -np.inf for r in np.flatnonzero(isroot & outlet.ravel())}
        heap = [(-np.inf, r) for r in sorted(best)]
        heapq.heapify(heap)
        via: dict[int, tuple[int, int]] = {}
        done: set[int] = set()
        while heap:
            lv, b = heapq.heappop(heap)
            if b in done:
                continue
            done.add(b)
            for nb, p, cell, other in adj.get(b, ()):
                if nb in done:
                    continue
                nl = max(p, lv)
                if nl < best.get(nb, np.inf):
                    best[nb] = nl
                    via[nb] = (cell, other)
                    heapq.heappush(heap, (nl, nb))
        d8rcv = rcv.copy()
        for b in pits.tolist():
            if b not in via:
                continue
            level[b] = best[b]
            out_cell, pass_cell = via[b]
            # carve: reverse the path from the pass cell down to the pit, so the pit drains out over the pass
            path = [pass_cell]
            while path[-1] != b and len(path) <= n:
                path.append(int(d8rcv[path[-1]]))
            for k in range(len(path) - 1, 0, -1):
                rcv[path[k]] = path[k - 1]
                dist[path[k]] = dx
            rcv[pass_cell] = out_cell
            dist[pass_cell] = dx * (_DIAG if abs(pass_cell - out_cell) not in (1, nx) else 1.0)
            carve[path] = True
        level = level[root]  # each cell gets its basin's level
    lake = hf < level
    return Routing(rcv, dist, levels(rcv), level.reshape(ny, nx), lake.reshape(ny, nx), carve.reshape(ny, nx))


def stream_power(h: np.ndarray, r: Routing, area: np.ndarray, U: np.ndarray, K: np.ndarray, m: float,
                 dt: float, lake_fill: float = 0.25) -> np.ndarray:
    """One implicit step of ``dh/dt = U - K A^m S`` (n = 1). Outlets keep their height. Lake cells take the
    uplift and fill ``lake_fill`` of their depth with sediment, except along the carved outflow path, which
    erodes toward the pass like any channel (so outlets cut down and lakes drain over time)."""
    hf = h.ravel()
    out = hf.copy()
    Uf, Kf = U.ravel(), K.ravel()
    lakef = r.lake.ravel() & ~r.carve.ravel()
    levf = r.level.ravel()
    Am = np.power(np.maximum(area, 1e-9), m)
    for g in r.groups[1:]:
        rc = r.rcv[g]
        base = hf[g] + Uf[g] * dt
        F = Kf[g] * dt * Am[g] / np.maximum(r.dist[g], 1e-9)
        hr = out[rc]
        hn = (base + F * hr) / (1.0 + F)
        hn = np.where(base > hr, hn, base)
        lk = lakef[g]
        if lk.any():
            fill = base + lake_fill * np.maximum(levf[g] - base, 0.0)
            hn = np.where(lk, fill, hn)
        out[g] = hn
    return out.reshape(h.shape)


MAX_DIFFUSE_STEPS = 32  # explicit sub-steps per call; past this diffuse() goes implicit
JACOBI_ITERATIONS = 8


def diffuse(h: np.ndarray, kappa: float, dt: float, dx: float, fixed: np.ndarray,
            weight: np.ndarray | None = None) -> np.ndarray:
    """Linear hillslope diffusion ``dh/dt = kappa lap h`` (explicit, stable sub-steps; ``fixed`` cells hold).
    ``weight`` (0..1 per cell) scales it, so channels can be left to the rivers."""
    if kappa <= 0.0:
        return h
    steps = max(1, int(np.ceil(dt * 4.0 * kappa / (dx * dx) / 0.9)))
    w = 1.0 if weight is None else weight
    if steps > MAX_DIFFUSE_STEPS:  # a long step: implicit sub-steps (stable at any size), a bounded amount of work
        c = kappa * (dt / MAX_DIFFUSE_STEPS) / (dx * dx) * w
        for _ in range(MAX_DIFFUSE_STEPS):
            h0, hn = h, h
            for _ in range(JACOBI_ITERATIONS):  # (1 + 4c) h' - c sum(neighbours of h') = h
                p = np.pad(hn, 1, mode="edge")
                nb = p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1]
                hn = np.where(fixed, h0, (h0 + c * nb) / (1.0 + 4.0 * c))
            h = hn
        return h
    c = kappa * (dt / steps) / (dx * dx)
    for _ in range(steps):
        p = np.pad(h, 1, mode="edge")
        lap = p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1] - 4.0 * h
        h = np.where(fixed, h, h + c * lap * w)
    return h


def thermal(h: np.ndarray, talus_deg, dx: float, iters: int, rate: float = 0.25,
            weight: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Thermal erosion: material above the talus slope (degrees, one value or one per cell) slides to lower
    neighbours (mass conserving, nothing leaves the grid). Returns the new heights and the debris (height
    gained by deposition)."""
    tan = np.tan(np.radians(talus_deg))
    h = h.copy()
    debris = np.zeros_like(h)
    w = 1.0 if weight is None else weight
    for _ in range(int(iters)):
        p = np.pad(h, 1, mode="edge")
        ny, nx = h.shape
        ex = []
        for dy, dxx in OFFS:
            d = dx * (_DIAG if dy and dxx else 1.0)
            nb = p[1 + dy:1 + dy + ny, 1 + dxx:1 + dxx + nx]
            ex.append(np.maximum(h - nb - tan * d, 0.0))
        ex = np.stack(ex)
        tot = ex.sum(0)
        mx = ex.max(0)
        move = rate * mx * w  # how much leaves the cell
        frac = np.where(tot > 0, move / np.where(tot > 0, tot, 1.0), 0.0)
        gain = np.zeros((ny + 2, nx + 2))
        for k, (dy, dxx) in enumerate(OFFS):
            gain[1 + dy:1 + dy + ny, 1 + dxx:1 + dxx + nx] += ex[k] * frac
        # what slid past the border stays in the border cell (the edge pad mirrors it back)
        gain[1, :] += gain[0, :]
        gain[-2, :] += gain[-1, :]
        gain[:, 1] += gain[:, 0]
        gain[:, -2] += gain[:, -1]
        g = gain[1:-1, 1:-1]
        h = h - move + g
        debris += g
    return h, debris
