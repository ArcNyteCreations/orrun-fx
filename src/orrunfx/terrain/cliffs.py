# SPDX-License-Identifier: GPL-3.0-or-later
"""Cliffs on a terrain: the steep rock of a height field broken into real 3D blocks, with ledges, cracks and overhangs a
height field can't hold (docs/plans/rocks-and-ground.md).

The same idea as the rocks' joints (rocks/shape.py), on a lattice that goes on for ever: beds of uneven height, each cut
by its own cracks; a block is the part of its cell behind its own face, set back by its own amount; past a depth no
crack reaches. A height under a crest says nothing of the wall beside it, so all of this goes by the real distance to the
terrain's surface (``Skin``). Everything is a function of world position, and the terrain is read at a fixed cell, so any
tile, ring or level gives the same cliff.
"""

from __future__ import annotations

import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from typing import Any

import numpy as np

from ..core import native
from ..rocks import noise as N
from ..rocks.shape import smax
from ..rocks.types import TYPES
from .fmath import bilinear, smoothstep

DEFAULTS: dict[str, Any] = {"rock": "sandstone", "block": 3.0, "depth": 0.6, "slope": 42.0, "fallen": 0.4, "ledges": 1.0, "crack": 1.0,
            "rough": 1.0, "strength": 1.0}
SLIVER = 0.3  # a block whose middle stands this far before its face (of its own half width) falls out whole
LIP = 0.08  # how far round the lip of a hollow is worn, x the smallest side of a block
BARE = 4.0  # how soon the rock round a cliff is as broken as its blocks, over how much of a cliff a spot is
SOFT = 9.0  # degrees either side of the slope they start at


def heights(t, i0: int, j0: int, nx: int, ny: int, c: float) -> np.ndarray:
    """The terrain's raster, a large one in strips side by side (any part of a terrain is the same however it is cut)."""
    rows = 192
    if ny <= 2 * rows:
        return t.raster(i0, j0, nx, ny, c, surface=False)["height"].astype(np.float64)
    with ThreadPoolExecutor(max(1, min(os.cpu_count() or 1, 8))) as pool:
        return np.concatenate(list(pool.map(
            lambda j: t.raster(i0, j0 + j, nx, min(rows, ny - j), c, surface=False)["height"].astype(np.float64), range(0, ny, rows))))


def steepness(cl: Cliffs, i0: int, j0: int, nx: int, ny: int) -> tuple:
    """On samples ``cl.read`` apart: the height, its slope along x and y, 0..1 how much of a wall each is, and how far it stands
    over the ground before it, once near by and once farther out (what slopes gently has none; true ``4 small`` from the edge)."""
    from scipy.ndimage import gaussian_filter, minimum_filter

    c, m = cl.read, 4  # the filter's reach
    h = heights(cl.t, i0 - m, j0 - m, nx + 2 * m, ny + 2 * m, c)
    gy, gx = np.gradient(gaussian_filter(h, 1.0, truncate=3.0), c)
    h, gx, gy = (v[m:-m, m:-m] for v in (h, gx, gy))
    lo = float(cl.s["slope"])
    wall = smoothstep(lo - SOFT, lo + SOFT, np.degrees(np.arccos(np.clip(1 / np.sqrt(1 + gx * gx + gy * gy), -1, 1))))
    rise = [h - minimum_filter(h, 2 * w + 1) - 0.8 * w * c for w in (max(int(round(f * cl.small / c)), 1) for f in (0.8, 2.0))]
    return h, gx, gy, wall, rise


class Skin:
    """The terrain's surface round a box as the cliffs see it: how far any 3D point is from it, and how much of a cliff
    the nearest spot is. Read from points on a grid fixed in the world; :meth:`at` is worked out in chunks of a second
    fixed grid, only where asked. Several threads may ask at once."""

    def __init__(self, cl: Cliffs, box):
        from scipy.spatial import KDTree

        from ..unified.meshquery import MeshQuery, engine

        self.cl, c = cl, cl.read
        a, b = cl.reach()
        pad = max(4 * float(cl.g.max()), 2 * a + 2 * b) + 4 * c
        self.i0, self.j0 = int(math.floor((box[0] - pad) / c)), int(math.floor((box[1] - pad) / c))
        nx, ny = int(math.ceil((box[2] + pad) / c)) - self.i0 + 2, int(math.ceil((box[3] + pad) / c)) - self.j0 + 2
        h, gx, gy, wall, rise = steepness(cl, self.i0, self.j0, nx, ny)
        self.h, self.wall = h, wall.ravel()
        X, Y = np.meshgrid((np.arange(nx) + self.i0) * c, (np.arange(ny) + self.j0) * c)
        nz = 1 / np.sqrt(1 + gx * gx + gy * gy)
        self.p = np.stack([X, Y, h], -1).reshape(-1, 3)
        self.n = np.stack([-gx * nz, -gy * nz, nz], -1).reshape(-1, 3)
        k = np.arange(nx * ny).reshape(ny, nx)
        q = np.stack([k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1]], -1).reshape(-1, 4)
        tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        self.m = self.wall * np.clip(rise[0] / (0.8 * cl.small), 0, 1).ravel()  # a wall's foot stays under that ground
        steep = tris[(self.wall[tris] > 0.5).any(1)]
        self.any = len(steep) > 0
        self.wide: dict[int, tuple] = {}  # :meth:`spans`' filters by width
        if not self.any:
            return
        # the cracks run on into the ground behind a wall's top, not into the ground before its foot
        kind = engine(gpu=False)
        # (only spots this close to a wall change; none is nearer to a triangle than to its corners less its longest side)
        reach = 1.5 * cl.core
        side = max(float(np.linalg.norm(self.p[steep[:, i]] - self.p[steep[:, i - 1]], axis=1).max()) for i in range(3))
        far = KDTree(self.p[np.unique(steep)]).query(self.p, distance_upper_bound=(reach + side) * 1.001)[0]
        by = np.flatnonzero(np.isfinite(far))
        dist, f, bary = MeshQuery(self.p, steep, engine_=kind).query(self.p[by])
        top = (self.p[steep[f], 2] * bary).sum(1)
        self.m[by] = np.maximum(self.m[by], np.clip(1 - np.abs(dist) / reach, 0, 1) * np.clip((self.p[by, 2] - top) / cl.small + 1.0, 0, 1))
        # no hollow is cut lower than the ground before the wall: it would stand there as a fin
        rise = np.maximum(np.maximum(*rise), 0).ravel()
        self.m = np.minimum(self.m, rise / (1.3 * cl.core * self.n[:, 2]))
        self.tris, self.mesh = tris, MeshQuery(self.p, tris, engine_=kind)
        self._grid(box)

    def near(self, q) -> tuple:
        """Per point: metres from the surface (below 0: inside the ground), the triangle that holds the nearest spot and
        that spot's place in it."""
        d, f, bary = self.mesh.query(q)
        return np.where(q[:, 2] < self._height(q), -np.abs(d), np.abs(d)), self.tris[f], bary

    def of(self, values, tri, bary) -> np.ndarray:
        """Values of the grid's points at spots :meth:`near` found."""
        return np.einsum("mk,mk...->m...", bary, values[tri])

    def _height(self, q) -> np.ndarray:
        c = self.cl.read
        return bilinear(self.h, np.clip(q[:, 0] / c - self.i0, 0, self.h.shape[1] - 1.001),
                        np.clip(q[:, 1] / c - self.j0, 0, self.h.shape[0] - 1.001))

    def spans(self, x, y, wide: float) -> tuple:
        """Per spot (x, y): whether a cliff reaches it, and the heights between which its rock may be cut. ``wide``: how far
        round the spot counts too."""
        from scipy.ndimage import maximum_filter, minimum_filter

        c, (a, b) = self.cl.read, self.cl.reach()
        n = 2 * int(math.ceil((max(a, b) + wide) / c)) + 1
        i = np.clip(np.rint(x / c).astype(np.int64) - self.i0, 0, self.h.shape[1] - 1)
        j = np.clip(np.rint(y / c).astype(np.int64) - self.j0, 0, self.h.shape[0] - 1)
        got = self.wide.get(n)
        if got is None:
            m = self.m[: self.h.size].reshape(self.h.shape)
            got = self.wide[n] = (maximum_filter(m, n) > 0, minimum_filter(self.h, n), maximum_filter(self.h, n))
        return got[0][j, i], got[1][j, i] - a, got[2][j, i] + b

    # -- the grid ------------------------------------------------------------------------------------------------------
    def _grid(self, box) -> None:
        cl = self.cl
        a, b = cl.reach()
        self.c = c = cl.small / 3
        lo = np.array([box[0], box[1], self.h.min() - 2 * a])
        hi = np.array([box[2], box[3], self.h.max() + 2 * b])
        self.a = np.floor((lo - 2 * c) / c).astype(np.int64) // 8
        self.size = np.floor((hi + 2 * c) / c).astype(np.int64) // 8 - self.a + 1
        self.slot = np.full(int(np.prod(self.size)), -1, np.int32)  # per chunk of 8 cells: its row in ``got``
        self.got = np.zeros((64, 729, 8), np.float32)  # chunks hold their far edges too, so a cell never spans two
        self.used = 0
        self.lock = threading.Lock()

    def _chunks(self, ids) -> np.ndarray:
        """What bends the cracks (3) and the soft beds (1), the distance, how much of a cliff, bare rock, the lean."""
        cl, n, e = self.cl, self.size, np.arange(9)
        at = np.stack([ids // (n[1] * n[2]), ids // n[2] % n[1], ids % n[2]], 1)
        E = np.stack(np.meshgrid(e, e, e, indexing="ij"), -1).reshape(-1, 3)
        P = (((at + self.a) * 8)[:, None] + E[None]).reshape(-1, 3) * self.c
        lam = 1 / (2.6 * float(cl.g.max()))
        wide = 0.3 * float(cl.g[:2].mean()) * np.array((1.0, 1.0, 0.25))  # no crack runs straight across a whole wall
        v = [0.24 * cl.small * N.smooth(P * lam + 7.0 * k, cl.seed + 40 + k)
             + wide[k] * N.smooth(P * (0.5 * lam) - 5.0 * k, cl.seed + 50 + k) for k in range(3)]
        v.append(0.35 * cl.small * N.smooth(P * 0.11 / cl.small + 3.3, cl.seed + 60))
        # the cracks end within the reach: farther out only the side counts, and whole chunks out there need no search
        out = max(cl.reach()) + 2 * self.c
        on = np.repeat(np.abs(self.near(((at + self.a) * 8 + 4) * self.c)[0]) < out + 7 * self.c, 729)
        d = np.where(P[:, 2] < self._height(P), -out, out)
        w = np.zeros((len(P), 3))
        w[:, 2] = 1
        d[on], tri, bary = self.near(P[on])
        w[on] = self.of(np.stack([self.m, self.wall, self.n[:, 2]], 1), tri, bary)
        v += [np.clip(d, -out, out), *w.T]
        return np.stack(v, 1).astype(np.float32).reshape(len(ids), 729, 8)

    def fill(self, ids) -> None:
        """Works out the chunks ``ids`` that aren't yet. Readers take ``slot`` first and ``got`` after it: rows are written
        before a new ``slot`` names them, and a row never changes."""
        if not len(ids):
            return
        with self.lock:
            ids = np.asarray(ids)
            ids = ids[self.slot[ids] < 0]  # another thread may have been here
            if not len(ids):
                return
            n = self.used + len(ids)
            if n > len(self.got):
                more = np.zeros((max(n, 2 * len(self.got)), 729, 8), np.float32)
                more[: self.used] = self.got[: self.used]
                self.got = more
            self.got[self.used:n] = self._chunks(ids)
            slot = self.slot.copy()
            slot[ids] = np.arange(self.used, n)
            self.used, self.slot = n, slot

    def at(self, p) -> np.ndarray:
        """(m, 8) of :meth:`_chunks` at points."""
        q = p / self.c - self.a * 8
        i = np.clip(np.floor(q).astype(np.int64), 0, self.size * 8 - 1)
        t = np.clip(q - i, 0, 1).astype(np.float32)
        b = i >> 3
        b = (b[:, 0] * self.size[1] + b[:, 1]) * self.size[2] + b[:, 2]
        self.fill(np.unique(b[self.slot[b] < 0]))
        i &= 7
        slot = self.slot
        at = slot[b].astype(np.int64) * 729 + (i[:, 0] * 9 + i[:, 1]) * 9 + i[:, 2]
        v = self.got.reshape(-1, 8)
        out = np.zeros((len(p), 8), np.float32)
        for k in range(8):
            o = (k >> 2, (k >> 1) & 1, k & 1)
            w = np.ones(len(p), np.float32)
            for a in range(3):
                w *= t[:, a] if o[a] else 1 - t[:, a]
            out += w[:, None] * v[at + (o[0] * 9 + o[1]) * 9 + o[2]]
        return out


class Cliffs:
    def __init__(self, t, s: dict):
        self.t = t
        self.s = {**DEFAULTS, **{k: v for k, v in s.items() if v is not None}}
        if self.s["rock"] not in TYPES:
            raise ValueError(f"no rock type {self.s['rock']!r} (one of {', '.join(TYPES)})")
        self.type = T = TYPES[self.s["rock"]]
        b = max(float(self.s["block"]), 0.05)
        shape = np.asarray((T.blocks[0], T.blocks[1], max(T.blocks[2], 0.35)) if not T.columns else (0.6, 0.6, 2.2))
        self.g = (b * shape).astype(np.float64)
        self.mass = np.clip(np.rint(b * np.array((1.1, 1.1, 1.5 if not T.columns else 2.2)) / self.g), 1, 6).astype(np.int64)  # blocks to a mass
        self.seed = int(t.seed) * 7 + 41
        a = float(N.unit3(np.array([3]), np.array([5]), np.array([7]), self.seed)[0]) * math.pi
        self.R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
        self.small = float(self.g.min())
        self.deep = float(self.s["depth"]) * self.small * 2.2  # how far in the cracks reach
        self.out = 0.45 * self.deep  # the faces stand this far before the terrain's own surface, so it keeps its place
        self.core = 1.7 * self.deep - self.out  # solid rock from here in
        self.lap = 0.08 * self.small  # how far whole rock runs past a closed crack
        self.read = b / 8  # metres between the terrain samples a block's middle is read from

    def fade(self, c: float) -> float:
        """1 where cells can hold the blocks, 0 where they can't."""
        return float(np.clip(self.small / (2.0 * c) - 1.0, 0.0, 1.0)) * float(self.s["strength"])

    def skin(self, box) -> Skin:
        return Skin(self, box)

    def samples(self, box) -> float:
        """Roughly how many terrain samples :meth:`skin` reads for ``box``."""
        return (box[2] - box[0]) * (box[3] - box[1]) / self.read**2

    # -- the lattice ---------------------------------------------------------------------------------------------------
    def _edge(self, a: int, i, row):
        g, irr = self.g[a], min(0.35 + 0.8 * self.type.irregular, 0.9)
        shift = N.unit3(row, np.full_like(row, 77 + a), np.zeros_like(row), self.seed) if a < 2 else 0.0
        return (i + shift + irr * (N.unit3(i, row, np.full_like(i, a), self.seed) - 0.5)) * g

    def _cells(self, a: int, x, row):
        """([(cell, its lower edge, its upper edge)]: the one x is in and its neighbours, the nearer first, how far the edge
        to the nearer is, and how far the other)."""
        shift = N.unit3(row, np.full_like(row, 77 + a), np.zeros_like(row), self.seed) if a < 2 else 0.0
        i = np.floor(x / self.g[a] - shift).astype(np.int64)
        lo, hi = self._edge(a, i, row), self._edge(a, i + 1, row)
        i = i - (x < lo) + (x >= hi)
        lo, hi = self._edge(a, i, row), self._edge(a, i + 1, row)
        s = np.where(x - lo < hi - x, -1, 1)
        return tuple((j, self._edge(a, j, row), self._edge(a, j + 1, row)) for j in (i, i + s, i - s)), np.maximum(np.minimum(x - lo, hi - x), 0), np.maximum(x - lo, hi - x)

    def _faces(self, ix, iy, iz, mid, half, skin):
        """Per block: its face's normal (in the lattice's axes), how far its middle is behind it, and its crack's width."""
        w = mid @ self.R.T
        u1, u2, u3, u4 = (N.unit3(ix, iy, iz * 16 + a, self.seed) for a in range(4))
        # neighbours belong to one mass (about 1.1 x 1.1 x 1.5 block sizes) with one face through them all: few steps, large faces
        big = np.floor_divide(np.stack([ix, iy, iz], 1), self.mass)
        m1, m2 = (N.unit3(big[:, 0], big[:, 1], big[:, 2] * 16 + a, self.seed + 9) for a in range(2))
        at = (big + 0.5) * self.mass * self.g
        _d, tri, bary = skin.near(at @ self.R.T)  # its face goes through the ground's nearest spot to its middle
        n = skin.of(skin.n, tri, bary) @ self.R
        foot = skin.of(skin.p, tri, bary) @ self.R
        r, a = np.arange(len(n)), np.abs(n).argmax(1)
        n[r, a] += np.sign(n[r, a]) * (0.1 + 0.6 * m1 + 0.05 * u1)  # faces like to follow the cracks
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        dm = ((mid - foot) * n).sum(1)
        # blocks have fallen out in patches, not everywhere
        torn = N.smooth(w * (0.22 / float(self.g.max())), self.seed + 70) * 0.5 + 0.5
        gone = u3 < float(self.s["fallen"]) * np.clip(2.6 * torn - 0.75, 0, 1.4)
        bed = N.unit3(iz, np.full_like(iz, 5), np.zeros_like(iz), self.seed + 3)
        back = self.deep * (0.4 * m2 + 0.14 * bed * bed + 0.1 * u2 + gone * (0.25 + 0.4 * u4))
        width = 0.35 + 1.4 * np.clip(2 * torn - 0.6, 0, 1)
        off = dm + back - self.out
        # what a face leaves of a block as a thin wedge has fallen too
        off = np.where(off > SLIVER * (np.abs(n) * half).sum(1), off + 9 * self.small, off)
        return n, off, self.type.crack * float(self.s["crack"]) * 1.1 * self.small * u4**3 * width

    def _block(self, q, d0, ix, iy, iz, edges, skin, k: float) -> np.ndarray:
        """Distance to one block a point: its cell, cut off by its own face."""
        key = ((iz & 0xFFFFF) << 42) | ((iy & 0x1FFFFF) << 21) | (ix & 0x1FFFFF)
        _, at, inv = np.unique(key, return_index=True, return_inverse=True)  # points share blocks: work each out once
        lo = np.stack([e[0][at] for e in edges], 1)
        hi = np.stack([e[1][at] for e in edges], 1)
        mid, half = (lo + hi) / 2, (hi - lo) / 2
        n, off, crack = self._faces(ix[at], iy[at], iz[at], mid, half, skin)
        box, face = None, off[inv]
        for a in range(3):
            e = q[:, a] - mid[inv, a]
            face = face + e * n[inv, a]
            w = np.abs(e) - half[inv, a]
            box = w if box is None else np.maximum(box, w)
        # cracks close a little way behind the face: there the blocks grow into one another and the rock is whole
        gap = crack[inv]
        gap = gap - (gap + self.lap) * np.clip(-face / (0.6 * self.small) - 0.25, 0, 1)
        return smax(box + gap, np.maximum(face, d0 - 1.5 * self.out), k)

    def carve(self, p: np.ndarray, ground: np.ndarray, m: np.ndarray, skin: Skin, c: float, use_native: bool | None = None) -> np.ndarray:
        """The distance at world points ``p`` once the cliffs are cut: ``ground`` the fine ground's own, ``m`` (0..1) how
        much of the cliffs cells of ``c`` can hold here."""
        if not len(p):
            return ground
        if skin.mesh.engine != "core" or not native.wants("cliff_cut", use_native):
            return self._cut(p, ground, m, skin, c)
        core, mesh = native._core, skin.mesh._impl
        assert core is not None and isinstance(mesh, core.MeshBvh)
        p, ground, m = (np.ascontiguousarray(v, np.float64) for v in (p, ground, m))
        while True:
            slot = skin.slot  # before ``got`` (Skin.fill)
            d, missing = core.cliff_cut(
                p, ground, m, *self._numbers(c), mesh, skin.n, (skin.c, skin.a.tolist(), skin.size.tolist()),
                slot, skin.got.reshape(-1))
            if not len(missing):
                return d
            skin.fill(missing)

    def _numbers(self, c: float) -> tuple:
        """What the compiled kernel needs to know of this kind of cliff (native/orrunfx-core/src/cliffs.rs, ``Kind``)."""
        T, s, small = self.type, self.s, self.small
        kind = [*self.g, *self.mass, *self.R[:2, 0], *self.R[:2, 1], min(0.35 + 0.8 * T.irregular, 0.9), small, self.deep,
                self.out, self.core, (0.05 + 0.25 * T.round) * small, T.crack * float(s["crack"]) * 1.1 * small,
                float(s["fallen"]), (0.1 + 1.4 * T.bed_cut) * float(s["ledges"]) * small * 0.9,
                T.rough * 1.4 * float(s["rough"]) * small, float(c), self.lap]
        waves = N.octaves(self.seed + 101, 1.2 * small, max(2.5 * c, 0.02 * small), T.hurst, T.facet)
        return ([float(v) for v in kind], [N.salt(self.seed + a) for a in (0, 9, 3, 70)],
                [(*w[:3], N.salt(w[3]), w[4], N.salt(w[5])) for w in waves])

    def _cut(self, p: np.ndarray, ground: np.ndarray, m: np.ndarray, skin: Skin, c: float) -> np.ndarray:
        """:meth:`carve` in numpy."""
        T, s = self.type, self.s
        v = skin.at(p)
        d0 = v[:, 4].astype(np.float64)
        m = m * v[:, 5]
        ground = ground + np.minimum(3 * m, 1) * (d0 - ground)
        q = (p + v[:, :3]) @ self.R
        k = (0.05 + 0.25 * T.round) * self.small
        best = np.full(len(p), np.inf)
        every = np.arange(len(p))
        # a neighbour's block is at least as far as the crack to it, less the ``lap``: only points nearer to that crack than
        # to what they have found so far need to look (the answer is the same as looking at all 27)
        lap = self.lap
        cz, gz, far = self._cells(2, q[:, 2], np.zeros(len(p), np.int64))
        ez = far.copy()
        for fz in range(3):
            on = every if fz == 0 else np.nonzero((gz, ez)[fz - 1] - lap < best)[0]
            iz, z0, z1 = (v[on] for v in cz[fz])
            cy, gy, ey = self._cells(1, q[on, 1], iz)
            far[on] = np.minimum(far[on], ey)
            for fy in range(3):
                w = np.arange(len(on)) if fy == 0 else np.nonzero((gy, ey)[fy - 1] - lap < best[on])[0]
                oy = on[w]
                iy, y0, y1 = (v[w] for v in cy[fy])
                jz = iz[w]
                cx, gx, ex = self._cells(0, q[oy, 0], jz * 8191 + iy)
                far[oy] = np.minimum(far[oy], ex)
                for fx in range(3):
                    u = np.arange(len(oy)) if fx == 0 else np.nonzero((gx, ex)[fx - 1] - lap < best[oy])[0]
                    if not len(u):
                        continue
                    at = oy[u]
                    ix, x0, x1 = (v[u] for v in cx[fx])
                    edges = ((x0, x1), (y0[u], y1[u]), (z0[w][u], z1[w][u]))
                    best[at] = np.minimum(best[at], self._block(q[at], d0[at], ix, iy[u], jz[u], edges, skin, k))
        # nobody looked past the farther cracks: rock may start right there
        best = np.minimum(best, np.maximum(far, 0.35 * self.small))
        d = np.minimum(best, d0 + self.core)
        if s["ledges"] > 0:  # soft beds worn back
            bz = q[:, 2] + v[:, 3]
            th = self.g[2] * 0.45
            i = np.floor(bz / th).astype(np.int64)
            f = bz / th - i
            soft = N.unit3(i, np.full_like(i, 11), np.zeros_like(i), self.seed)
            e = np.clip(np.minimum(f, 1 - f) / 0.25, 0, 1)
            e = e * np.clip(1.25 + d / (1.2 * self.small), 0, 1)  # worn from outside: not deep in the rock
            d = d + (0.1 + 1.4 * T.bed_cut) * float(s["ledges"]) * self.small * 0.9 * soft**3 * e * e * (3 - 2 * e)
        # where a cliff begins the cut starts shallow and gets deeper, so the ground runs into it without a jump
        # (the lip where a hollow meets the ground is worn round, not a knife's edge)
        def cut(d, ground, m, bare):
            return np.minimum(smax(d, ground - m * bare * 2.2 * self.out, LIP * self.small), ground + m * 1.3 * self.core)

        amp = T.rough * 1.4 * float(s["rough"]) * self.small
        if amp > 0:  # the blocks' faces are broken, and so is the bare rock between and below them
            near = 1.5 * amp + 4.5 * c
            on = np.nonzero((np.abs(d) < near) | (np.abs(cut(d, ground, m, v[:, 6])) < near))[0]
            broken = amp * N.rough(p[on], self.seed + 101, 1.2 * self.small, max(2.5 * c, 0.02 * self.small), T.hurst, T.facet)
            d[on] -= broken
            ground[on] -= broken * v[on, 6] * np.minimum(BARE * m[on], 1)
        return cut(d, ground, m, v[:, 6])

    def reach(self) -> tuple[float, float]:
        """Metres along the normal the surface may move (in, out)."""
        j = 0.15 * self.small
        return self.core + 0.4 * self.small + j, 1.5 * self.out + j
