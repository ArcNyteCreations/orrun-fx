# SPDX-License-Identifier: GPL-3.0-or-later
"""Motion blur for surfaces that are made anew every frame (splashing water, spray, sand, snow).

Such a surface has no points that could be followed from one frame to the next. What moves it is known all the same: the
speed of the particles it was drawn round. ``Flow`` holds that speed in cells; ``FlowShell`` is a lattice of tetrahedra over
the store's bricks whose corners go with it. The renderer already draws a store through posed tetrahedra (``shell.py``): a
ray's piece inside one is a straight ray in the store, at the ray's own moment. So the water moves and stretches with the
flow while the shutter is open, and on the frame itself it is exactly the store.

A lattice corner's way is thinned where neighbours would run through each other before the shutter closes (``settle``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .motion import Shutter

BRICK = 8
MOST_CUBES = 40_000  # past this the lattice's cubes are twice as wide
STILL = 0.25  # of the store's finest cell: what moves less while the shutter is open stays a plain store
_CORNERS = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)])
# a cube as five tetrahedra; every other cube is the mirror image, so that neighbours share their faces' diagonals
_EVEN = np.array([[0, 1, 2, 4], [3, 2, 1, 7], [5, 1, 4, 7], [6, 4, 2, 7], [1, 2, 4, 7]])
_ODD = np.array([[1, 0, 5, 3], [2, 0, 3, 6], [4, 0, 6, 5], [7, 3, 5, 6], [0, 3, 5, 6]])


@dataclass
class Flow:
    """How fast something goes, by cells of ``cell`` metres: the cells that hold some of it (n, 3; cell i spans
    [i, i + 1) * cell) and their mean velocity (n, 3) [m/s]."""

    cell: float
    cells: np.ndarray
    velocity: np.ndarray

    @staticmethod
    def of(points, velocities, cell: float) -> Flow | None:
        x, v = np.asarray(points, np.float64).reshape(-1, 3), np.asarray(velocities, np.float32).reshape(-1, 3)
        ok = np.isfinite(x).all(1) & np.isfinite(v).all(1)
        x, v = x[ok], v[ok]
        if not len(x):
            return None
        i = np.floor(x / cell).astype(np.int64)
        lo = i.min(0)
        dim = i.max(0) - lo + 1
        i -= lo
        key = (i[:, 0] * dim[1] + i[:, 1]) * dim[2] + i[:, 2]
        if float(np.prod(dim.astype(float))) <= max(4.0 * len(x), 4e6):
            n = np.bincount(key, minlength=int(np.prod(dim)))
            used = np.flatnonzero(n)
            total = [np.bincount(key, v[:, k], len(n))[used] for k in range(3)]
            n = n[used]
        else:
            used, key, n = np.unique(key, return_inverse=True, return_counts=True)
            total = [np.bincount(key, v[:, k], len(used)) for k in range(3)]
        cells = np.stack([used // (dim[1] * dim[2]), used // dim[2] % dim[1], used % dim[2]], 1) + lo
        return Flow(float(cell), cells.astype(np.int32), (np.stack(total, 1) / n[:, None]).astype(np.float32))

    def at(self, points) -> tuple[np.ndarray, np.ndarray]:
        """(velocities (m, 3), which points have some of it round them): the mean of the cells about each point."""
        p = np.asarray(points, np.float64) / self.cell - 0.5
        base = np.floor(p).astype(np.int64)
        f = p - base
        lo = self.cells.min(0).astype(np.int64) - 1
        dim = self.cells.max(0) - lo + 3
        c = self.cells - lo
        keys = (c[:, 0] * dim[1] + c[:, 1]) * dim[2] + c[:, 2]
        order = np.argsort(keys)
        keys = keys[order]
        out, weight = np.zeros((len(p), 3)), np.zeros(len(p))
        for d in _CORNERS:
            q = base + d - lo
            inside = ((q >= 0) & (q < dim)).all(1)
            k = (q[:, 0] * dim[1] + q[:, 1]) * dim[2] + q[:, 2]
            j = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
            hit = inside & (keys[j] == k)
            w = np.where(hit, np.prod(np.where(d, f, 1.0 - f) + 1e-3, 1), 0.0)
            out += self.velocity[order[j]] * w[:, None]
            weight += w
        return out / np.maximum(weight, 1e-30)[:, None], weight > 0.0


def _volumes(x: np.ndarray, tets: np.ndarray) -> np.ndarray:
    a = x[tets[:, 0]]
    return np.einsum("ij,ij->i", np.cross(x[tets[:, 1]] - a, x[tets[:, 2]] - a), x[tets[:, 3]] - a)


def settle(x: np.ndarray, tets: np.ndarray, way: np.ndarray, times: tuple[float, ...], least: float = 0.15) -> np.ndarray:
    """``way`` (how far each corner goes in a frame), evened out among neighbours until at none of ``times`` [frames] a
    tetrahedron is thinner than ``least`` of what it was."""
    whole = _volumes(x, tets)
    way = way.copy()
    pairs = np.concatenate([tets[:, [a, b]] for a in range(4) for b in range(4) if a != b])
    near = np.bincount(pairs[:, 0], minlength=len(x))
    for turn in range(40):
        bad = np.zeros(len(tets), bool)
        for t in times:
            bad |= _volumes(x + t * way, tets) < least * whole
        if not bad.any():
            return way
        soft = np.zeros(len(x), bool)
        soft[tets[bad]] = True
        for _ in range(turn // 8):  # not enough: their neighbours too
            soft[tets[soft[tets].any(1)]] = True
        mean = np.stack([np.bincount(pairs[:, 0], way[pairs[:, 1], k], len(x)) for k in range(3)], 1) / np.maximum(near, 1)[:, None]
        way[soft] = 0.5 * (way[soft] + mean[soft])
    while True:  # (never met so far: the whole of it slower)
        way *= 0.5
        if all((_volumes(x + t * way, tets) >= least * whole).all() for t in times):
            return way


class FlowShell:
    """The lattice over one store, as the renderer's shells are (``shell.ShellMap``): ``prev`` and ``next`` are where its
    corners are a frame before and after."""

    trims, sheet, whole, tet_tri, subdiv, wrinkle = True, False, None, None, None, None

    def __init__(self, points, tets, prev, next, name: str = "flow"):
        self.rest_shell = np.asarray(points, np.float64)
        self.tets = np.asarray(tets, np.int64)
        self.prev, self.next, self.name = np.asarray(prev, np.float64), np.asarray(next, np.float64), name

    @property
    def posed(self) -> np.ndarray:
        return self.rest_shell

    posed_shell = rest = posed

    def shell_at(self, points) -> np.ndarray:
        return np.asarray(points, np.float64)

    def maps(self, posed_shell=None):
        from .shell import tet_maps

        y = self.rest_shell if posed_shell is None else posed_shell
        return tet_maps(y[self.tets], self.rest_shell[self.tets])

    def vertex_maps(self, posed_shell=None) -> np.ndarray:
        return np.broadcast_to(np.eye(3), (len(self.rest_shell), 3, 3)).copy()

    @staticmethod
    def build(bricks, flow: Flow, frame_time: float, shutter: Shutter, name: str = "flow") -> FlowShell | None:
        """The lattice for ``bricks`` (in world space), or None when it hardly moves. ``frame_time``: seconds a frame."""
        t0, _, t1 = shutter.moments()
        reach = max(abs(t0), abs(t1)) * frame_time
        if reach <= 0.0 or not len(flow.cells) or float(np.linalg.norm(flow.velocity, axis=1).max()) * reach < STILL * bricks.cell_at(0):
            return None
        coord = np.asarray(bricks.levels[0].coord, np.int64)
        if not len(coord):
            return None
        wide = 1
        while len(cubes := np.unique(coord // wide, axis=0)) > MOST_CUBES:
            wide *= 2
        h = BRICK * bricks.cell_at(0) * wide
        corners = (cubes[:, None] + _CORNERS[None]).reshape(-1, 3)
        nodes, at = np.unique(corners, axis=0, return_inverse=True)
        at = at.reshape(-1, 8)
        odd = (cubes.sum(1) & 1).astype(bool)
        tets = np.concatenate([at[~odd][:, _EVEN].reshape(-1, 4), at[odd][:, _ODD].reshape(-1, 4)])
        x = np.asarray(bricks.origin, np.float64) + nodes * h
        flip = _volumes(x, tets) < 0.0
        tets[flip] = tets[flip][:, [0, 2, 1, 3]]
        v, known = flow.at(x)
        v = _fill(v, known, tets)
        if v is None:
            return None
        way = settle(x, tets, v * frame_time, tuple(np.unique([t0, 0.5 * t0, 0.5 * t1, t1])))
        return FlowShell(x, tets, x - way, x + way, name)


def _fill(v: np.ndarray, known: np.ndarray, tets: np.ndarray) -> np.ndarray | None:
    """Corners in the open go as fast as the nearest that touch the flow."""
    if not known.any():
        return None
    pairs = np.concatenate([tets[:, [a, b]] for a in range(4) for b in range(4) if a != b])
    v, known = np.where(known[:, None], v, 0.0), known.copy()
    while not known.all():
        use = pairs[known[pairs[:, 1]] & ~known[pairs[:, 0]]]
        if not len(use):
            break  # (a piece of its own that nothing flows in: it stays)
        n = np.bincount(use[:, 0], minlength=len(v))
        new = n > 0
        for k in range(3):
            v[new, k] = (np.bincount(use[:, 0], v[use[:, 1], k], len(v))[new]) / n[new]
        known |= new
    return v
