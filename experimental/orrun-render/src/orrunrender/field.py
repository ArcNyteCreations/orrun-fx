"""FR0: the unified material field as Orrastra Render reads it, and the CPU reference that later phases test against.

The unified field (``docs/UNIFIED_FIELD.md``) keeps one object as a sparse tree of 8x8x8-cell bricks. The U1 brick
store writes them as an ``orrunfx.stream/1`` folder of raw arrays; Orrastra Render reads those arrays with numpy and
never imports ``orrunfx``. Until the U1 reader lands (phase FR3), :class:`BrickSet` holds exactly the arrays that
contract names, and :func:`from_sdf` builds one from any distance function (the U0 objects, an analytic sphere).

Contract (agreed with the U1 thread, 2026-12-14):

- Level ``l`` has cell ``cell * 2**l``; bricks are 8 cells a side, at integer brick coords ``coord`` (int32, n x 3)
  from the shared ``origin``, sorted by Morton key. Level ``l + 1`` brick ``(i, j, k)`` is the parent of level ``l``
  bricks ``(2i..2i+1, 2j..2j+1, 2k..2k+1)``. The top level is dense over the object's bounds.
- Distance: ``sdf`` (n x 512, uint8) at the brick's 8^3 cell corners, x fastest; the +1 corner of each axis lives
  in the neighbour brick. ``d = (q / 255 * 2 - 1) * band * cell_l``, ``band`` = 4 cells, negative inside, clamped at
  +-band. A corner whose neighbour brick is absent is read (trilinearly) from the next coarser level.

The reference intersector finds the exact first zero of the trilinear distance along a ray: bricks are visited in
the order the ray enters them, cells by a 3D DDA, cells whose eight corners share one sign are skipped, and in a
cell with a sign change the distance along the ray (a cubic) is split at its extrema and the first bracketed root is
refined by bisection. It is plain Python per ray: a correctness reference for the Slang kernels of FR1, not a
renderer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BRICK = 8  # cells per brick side
BAND = 4.0  # distance band in cells (the U1 store's meta.band)
_OFF = 1 << 20  # brick coords are offset by this before Morton interleaving (21 bits a coord)
# FR3 sharp-edge records (U1 ``bricks.EDGE_*``): count|flag byte, then per plane oct normal (2 B) + offset (1 B)
EDGE_PLANES = 3
EDGE_BYTES = 1 + 3 * EDGE_PLANES
EDGE_RANGE = 2.0  # plane offsets span +- this many cells from the cell centre
SMOOTH_H = 0.5  # FR3 smooth normals: cube stencil half-width in cells (field.slang SMOOTH_H)
SMOOTH_H_EDGE = 0.15  # the cube's half size where a corner lands in a sharp-edge cell


def _spread(v: np.ndarray) -> np.ndarray:
    """The low 21 bits of uint64 numbers, two empty bits after each."""
    v = (v | (v << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    v = (v | (v << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    v = (v | (v << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    v = (v | (v << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    return (v | (v << np.uint64(2))) & np.uint64(0x1249249249249249)


def morton(coord: np.ndarray) -> np.ndarray:
    """Morton (z-order) keys, uint64, of int brick coords (n x 3), each coord offset by 2^20 first."""
    c = (np.asarray(coord, np.int64) + _OFF).astype(np.uint64) & np.uint64(0x1FFFFF)
    return _spread(c[:, 0]) | (_spread(c[:, 1]) << np.uint64(1)) | (_spread(c[:, 2]) << np.uint64(2))


def oct_decode(q: np.ndarray) -> np.ndarray:
    """(..., 2) uint8 octahedral normals (U1's ``oct_encode``: ``q = round(u * 127) + 128``) -> unit (..., 3)."""
    uv = (np.asarray(q).astype(np.float64) - 128) / 127
    u, v = uv[..., 0], uv[..., 1]
    z = 1 - np.abs(u) - np.abs(v)
    t = np.maximum(-z, 0)
    n = np.stack([u - np.where(u >= 0, t, -t), v - np.where(v >= 0, t, -t), z], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def edge_planes(rec: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode sharp-edge records (m, 10): plane count (m,), concave flag (m,; True = min of the planes, a concave
    edge; False = max, a convex edge or corner), unit normals (m, 3, 3) and offsets (m, 3) in the units of
    ``cell``. Plane k of a cell is ``n_k . (p - centre) - o_k``; planes past the count are unused."""
    rec = np.asarray(rec, np.uint8).reshape(-1, EDGE_BYTES)
    cnt = (rec[:, 0] & 3).astype(np.int64)
    concave = ((rec[:, 0] >> 2) & 1).astype(bool)
    k = np.arange(EDGE_PLANES)
    n = oct_decode(np.stack([rec[:, 1 + 3 * k], rec[:, 2 + 3 * k]], -1))
    o = (rec[:, 3 + 3 * k].astype(np.float64) - 128) / 127 * EDGE_RANGE * cell
    return cnt, concave, n, o


def edge_saddle(rec: np.ndarray) -> np.ndarray:
    """Which records (m, 10) are saddle corners, where convex and concave edges meet: plane 0 combined by the
    record's max or min with the other two, which combine the other way (U1's ``bricks.EDGE_SADDLE``)."""
    return (np.asarray(rec, np.uint8).reshape(-1, EDGE_BYTES)[:, 0] & 8) > 0


def edge_distance(rec: np.ndarray, rel: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Distance inside sharp-edge cells (``rel``: points relative to their cell centres, same units as ``cell``):
    the max (convex) or min (concave) of the cell's planes, as U1's ``bricks.edge_distance``; and which plane is
    active there (its normal is the surface normal at a hit)."""
    cnt, concave, n, o = edge_planes(rec, cell)
    dk = np.einsum("mkc,mc->mk", n, np.asarray(rel, np.float64).reshape(-1, 3)) - o
    use = np.arange(EDGE_PLANES)[None] < np.maximum(cnt, 1)[:, None]
    big = np.where(concave[:, None], np.inf, -np.inf)
    dk = np.where(use, dk, big)
    k = np.where(concave, np.argmin(dk, 1), np.argmax(dk, 1))
    d = dk[np.arange(len(k)), k]
    out = (d > 0) != concave  # outside the planes' solid (outside a convex edge, inside a concave one)
    if out.any():
        d = d.copy()
        d[out] = np.where(concave[out], -1.0, 1.0) * _solid_distance(np.where(concave[out, None], -dk[out], dk[out]),
                                                                       n[out], use[out])
    sad = edge_saddle(rec)
    if sad.any():
        sg = np.where(concave[sad], -1.0, 1.0)
        e, m = sg[:, None] * dk[sad], n[sad]
        i = 1 + (e[:, 2] < e[:, 1])
        d, k = d.copy(), k.copy()
        k[sad] = np.where(e[np.arange(len(e)), i] > e[:, 0], i, 0)
        c = [np.einsum("mc,mc->m", m[:, a], m[:, b]) for a, b in ((0, 1), (0, 2), (1, 2))]
        e0, e1, e2 = e.T
        d[sad] = sg * np.where(np.maximum(e0, np.minimum(e1, e2)) > 0,
                               np.minimum(_wedge(e0, e1, c[0]), _wedge(e0, e2, c[1])),
                               np.maximum(e0, -_wedge(-e1, -e2, c[2])))
    return d, k


def _wedge(ei: np.ndarray, ej: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Outside the wedge where both plane values are negative (``c`` the normals' cosine): the distance to it."""
    s2 = 1 - c * c
    a, b = ei - c * ej, ej - c * ei
    line = (s2 > 1e-4) & (a > 0) & (b > 0)
    return np.where(line, np.sqrt(np.maximum((a * ei + b * ej) / np.where(line, s2, 1), 0)), np.maximum(ei, ej))


def _solid_distance(e: np.ndarray, n: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Distance from points outside the solid {x: e_k(x) <= 0 for all planes} (``e`` (m, 3) plane values, ``n``
    (m, 3, 3) unit normals, ``use`` which planes exist): the nearest of the faces, edges and corner that are valid
    there (U1's ``bricks.edge_distance`` since c785811). In the band's 0.15-cell fit this is the true distance."""
    m = len(e)
    e = np.where(use, e, 0.0)
    best = np.full(m, np.inf)
    nn = np.einsum("mic,mjc->mij", n, n)
    for k in range(EDGE_PLANES):
        ok = use[:, k] & (e[:, k] > 0)
        for j in range(EDGE_PLANES):
            if j != k:
                ok &= ~use[:, j] | (e[:, j] - e[:, k] * nn[:, j, k] <= 1e-12)
        best = np.where(ok, np.minimum(best, e[:, k]), best)
    for i in range(EDGE_PLANES):
        for j in range(i + 1, EDGE_PLANES):
            c = nn[:, i, j]
            den = 1.0 - c * c
            ok = use[:, i] & use[:, j] & (den > 1e-9)
            den = np.where(ok, den, 1.0)
            ei, ej = np.where(ok, e[:, i], 0.0), np.where(ok, e[:, j], 0.0)
            a, b = (ei - c * ej) / den, (ej - c * ei) / den
            ok &= (a > 0) & (b > 0)
            for k in range(EDGE_PLANES):
                if k not in (i, j):
                    ek = np.where(use[:, k], e[:, k], 0.0)
                    ok &= ~use[:, k] | (ek - a * nn[:, i, k] - b * nn[:, j, k] <= 1e-12)
            best = np.where(ok, np.minimum(best, np.sqrt(np.maximum(a * ei + b * ej, 0.0))), best)
    three = use.all(1) & ~np.isfinite(best)
    if three.any():
        x = np.linalg.solve(n[three], np.where(use[three], e[three], 0.0)[..., None])[..., 0]
        best[three] = np.linalg.norm(x, axis=1)
    rest = ~np.isfinite(best)  # no candidate (parallel planes): the largest plane value bounds it below
    best[rest] = np.max(np.where(use[rest], e[rest], -np.inf), 1)
    return best


def edge_root(rec: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> tuple[float, int] | None:
    """First s in [0, 1] where a sharp-edge cell's distance changes sign along pa + s (pb - pa) (points relative
    to the cell centre, in cells), and the plane active there; None if it doesn't. The distance is a max (or
    min) of planes, so it is linear between the points where two planes cross: those split [0, 1] and each
    piece is solved exactly."""
    cnt, concave, n, o = edge_planes(rec, 1.0)
    k = max(int(cnt[0]), 1)
    n, o, concave, saddle = n[0, :k], o[0, :k], bool(concave[0]), bool(edge_saddle(rec)[0])
    a = n @ pa - o  # plane values at s = 0 ...
    b = n @ (pb - pa)  # ... and their slopes
    cuts = [0.0, 1.0]
    for i in range(k):
        for j in range(i + 1, k):
            if b[i] != b[j]:
                x = (a[j] - a[i]) / (b[i] - b[j])
                if 0.0 < x < 1.0:
                    cuts.append(float(x))
    cuts.sort()

    def on(v):  # the active plane
        if saddle:
            i = 1 + int(v[2] > v[1] if concave else v[2] < v[1])
            return i if (v[i] < v[0] if concave else v[i] > v[0]) else 0
        return int(np.argmin(v) if concave else np.argmax(v))

    def f(x):
        v = a + b * x
        return float(v[on(v)])

    for lo, hi in zip(cuts[:-1], cuts[1:]):
        flo, fhi = f(lo), f(hi)
        if (flo < 0) != (fhi < 0):
            x = lo + (hi - lo) * flo / (flo - fhi) if flo != fhi else lo
            v = a + b * (0.5 * (lo + hi))
            return x, on(v)
    return None


@dataclass
class BrickLevel:
    """One level of a brick set: brick coords (int32, n x 3, Morton order) and 8-bit distances (n x 512)."""

    coord: np.ndarray
    sdf: np.ndarray
    # FR2 surface tiles (orrunrender.field_tiles): per brick a 6-bit facing mask (+x, -x, +y, -y, +z, -z) and the
    # index of its first tile; ``tiles`` maps a channel name to its stored blocks (or raw texels). None = no tiles.
    facing: np.ndarray | None = None
    tile_first: np.ndarray | None = None
    tiles: dict = field(default_factory=dict)
    # FR3 sharp edges (U1 ``L0.edge_cell.u32`` / ``L0.edge_planes.u8``): sorted cell ids (brick row * 512 + z*64 +
    # y*8 + x) and their 10-byte plane records (see :func:`edge_distance`). Empty = no edge data.
    edge_cell: np.ndarray | None = None
    edge_planes: np.ndarray | None = None
    key: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.coord = np.ascontiguousarray(self.coord, np.int32).reshape(-1, 3)
        self.sdf = np.ascontiguousarray(self.sdf, np.uint8).reshape(-1, BRICK**3)
        if self.facing is not None:
            self.facing = np.ascontiguousarray(self.facing, np.uint8).reshape(-1)
            if len(self.facing) and int(self.facing.max()) >= 64:
                raise ValueError("a brick's facing mask has bits past the six facings (corrupt or newer format)")
            if self.tile_first is None:  # tiles follow the bricks in the order given
                pop = np.array([bin(i).count("1") for i in range(64)], np.int64)[self.facing]
                self.tile_first = (np.cumsum(pop) - pop).astype(np.uint32)
            self.tile_first = np.ascontiguousarray(self.tile_first, np.uint32).reshape(-1)
        self.edge_cell = np.zeros(0, np.uint32) if self.edge_cell is None else np.ascontiguousarray(self.edge_cell, np.uint32).reshape(-1)
        self.edge_planes = (np.zeros((0, EDGE_BYTES), np.uint8) if self.edge_planes is None
                            else np.ascontiguousarray(self.edge_planes, np.uint8).reshape(-1, EDGE_BYTES))
        if len(self.edge_cell) != len(self.edge_planes):
            raise ValueError("edge cells and edge planes differ in count")
        if len(self.edge_cell) and int(self.edge_cell.max()) >= len(self.coord) * BRICK**3:
            raise ValueError("an edge cell points past the level's bricks (corrupt store)")
        self.key = morton(self.coord)
        if len(self.key) > 1 and np.any(np.diff(self.key.astype(np.int64)) <= 0):
            order = np.argsort(self.key, kind="stable")
            self.coord, self.sdf, self.key = self.coord[order], self.sdf[order], self.key[order]
            if self.facing is not None:  # tile_first points into the tile arrays: it moves with its brick
                self.facing = self.facing[order]
                self.tile_first = self.tile_first[order]
            if len(self.edge_cell):  # edge cell ids name brick rows: renumber them
                new_row = np.empty(len(order), np.int64)
                new_row[order] = np.arange(len(order))
                ec = self.edge_cell.astype(np.int64)
                ids = new_row[ec // BRICK**3] * BRICK**3 + ec % BRICK**3
                o2 = np.argsort(ids, kind="stable")
                self.edge_cell, self.edge_planes = ids[o2].astype(np.uint32), self.edge_planes[o2]
        if len(self.edge_cell) > 1 and np.any(np.diff(self.edge_cell.astype(np.int64)) <= 0):
            raise ValueError("edge cells must be sorted and unique")

    @property
    def ntiles(self) -> int:
        if self.facing is None:
            return 0
        return int(np.unpackbits(self.facing[:, None], axis=1)[:, 2:].sum())

    def __len__(self) -> int:
        return len(self.coord)

    def edge_index(self, rows: np.ndarray, cells: np.ndarray) -> np.ndarray:
        """Edge record of each (brick row, in-brick cell (m x 3)), -1 where the cell is not a sharp-edge cell."""
        rows = np.asarray(rows, np.int64)
        if not len(self.edge_cell):
            return np.full(len(rows), -1, np.int64)
        c = np.asarray(cells, np.int64)
        cid = rows * BRICK**3 + c[:, 2] * BRICK * BRICK + c[:, 1] * BRICK + c[:, 0]
        j = np.minimum(np.searchsorted(self.edge_cell, cid), len(self.edge_cell) - 1)
        return np.where((rows >= 0) & (self.edge_cell[j] == cid), j, -1)

    def find(self, coord: np.ndarray) -> np.ndarray:
        """Index of each brick coord (m x 3) in this level, -1 where the level has no such brick."""
        k = morton(np.asarray(coord).reshape(-1, 3))
        i = np.searchsorted(self.key, k)
        i = np.minimum(i, max(len(self.key) - 1, 0))
        hit = (len(self.key) > 0) & (self.key[i] == k) if len(self.key) else np.zeros(len(k), bool)
        return np.where(hit, i, -1)


CREASE_KEYS = ("points", "depth_mm", "width_mm", "start")


@dataclass
class BrickSet:
    """One object's bricks: level 0 is the finest. See the module docstring for the contract."""

    cell: float
    origin: np.ndarray
    levels: list[BrickLevel]
    band: float = BAND
    channels: dict = field(default_factory=dict)  # FR2: tile channel name -> field_tiles.TileChannel
    # FR3: the dense top level's box in bricks (U1 meta ``top0`` and ``top``): corners past it read clamped into it,
    # as the U1 store does. None (the FR0 stand-in, a sparse U1 store): past the top's bricks reads the band's edge.
    top_box: tuple | None = None
    # FR6: the detail recipe's singular points (cores, deltas, minutiae), rows (x, y, z, nx, ny, nz, s) in local
    # units, s = +-1 (orrunrender.recipe); None = none
    recipe_singular: np.ndarray | None = None
    # C2: crease and nail-fold curves, {"points": (k, 3) local, "depth_mm": (k,), "width_mm": (k,), "start": (c,) first
    # point of each curve} (orrunrender.recipe.h_creases); None = none
    recipe_creases: dict | None = None
    # ground.Ground: the scanned layers this store's surface mixes, by weights in its level-0 bricks; None = none
    ground: object | None = None
    _aprons: dict = field(default_factory=dict, init=False, repr=False)

    def cell_at(self, level: int) -> float:
        return self.cell * (1 << level)

    def dequant(self, q: np.ndarray, level: int) -> np.ndarray:
        """Distances in metres from 8-bit samples of ``level``."""
        return (np.asarray(q, np.float64) / 255.0 * 2.0 - 1.0) * self.band * self.cell_at(level)

    def quant(self, d: np.ndarray, level: int) -> np.ndarray:
        x = np.clip(np.asarray(d, np.float64) / (self.band * self.cell_at(level)), -1.0, 1.0)
        return np.rint((x + 1.0) * 0.5 * 255.0).astype(np.uint8)

    @property
    def top(self) -> int:
        return len(self.levels) - 1

    @property
    def has_edges(self) -> bool:
        return any(len(lv.edge_cell) for lv in self.levels)

    def brick_box(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        """World-space boxes (lo, hi; n x 3) of a level's bricks."""
        size = BRICK * self.cell_at(level)
        lo = self.origin + self.levels[level].coord * size
        return lo, lo + size

    # -- sampling --------------------------------------------------------------------------------------------
    def corners(self, level: int) -> np.ndarray:
        """Own corner distances of each brick, metres, indexed [brick, x, y, z] (8 x 8 x 8)."""
        lv = self.levels[level]
        return self.dequant(lv.sdf, level).reshape(-1, BRICK, BRICK, BRICK).transpose(0, 3, 2, 1)

    def corner_values(self, c: np.ndarray, level: int) -> np.ndarray:
        """Distances (metres) at integer corners ``c`` (m x 3) of ``level``: the brick's own sample, else (absent
        brick) a trilinear read of the next coarser level; at a dense top, corners clamp into its box."""
        c = np.asarray(c, np.int64).reshape(-1, 3)
        if level == self.top and self.top_box is not None:
            t0 = np.asarray(self.top_box[0], np.int64) * BRICK
            c = np.clip(c, t0, t0 + np.asarray(self.top_box[1], np.int64) * BRICK - 1)
        lv = self.levels[level]
        j = lv.find(c // BRICK)
        loc = c % BRICK
        out = np.empty(len(c))
        have = j >= 0
        out[have] = self.dequant(lv.sdf[j[have], loc[have, 0] + BRICK * loc[have, 1] + BRICK * BRICK * loc[have, 2]],
                                 level)
        if (~have).any():
            if level < self.top:
                out[~have] = self.sample(self.origin + c[~have] * self.cell_at(level), level + 1)
            else:
                out[~have] = self.band * self.cell_at(level)
        return out

    def apron(self, level: int) -> np.ndarray:
        """Corner distances with the +1 apron, metres, [brick, x, y, z] (9 x 9 x 9): the 9th corner of each axis
        is the neighbour brick's first, or the next coarser level's value there when that brick is absent."""
        if level in self._aprons:
            return self._aprons[level]
        lv = self.levels[level]
        n = len(lv)
        out = np.empty((n, BRICK + 1, BRICK + 1, BRICK + 1))
        out[:, :BRICK, :BRICK, :BRICK] = self.corners(level)
        idx = np.stack(np.meshgrid(*[np.arange(BRICK + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
        edge = idx[(idx == BRICK).any(1)]  # the 217 apron corners of a brick
        c = (lv.coord[:, None, :].astype(np.int64) * BRICK + edge[None, :, :]).reshape(-1, 3)
        out[:, edge[:, 0], edge[:, 1], edge[:, 2]] = self.corner_values(c, level).reshape(n, len(edge))
        self._aprons[level] = out
        return out

    def sample(self, p: np.ndarray, level: int = 0, edges: bool = True) -> np.ndarray:
        """Distance at world points (m x 3), from ``level`` or, where it has no brick, coarser ones: trilinear,
        except in sharp-edge cells (``edges``), where the cell's planes give it (U1's read). Past every top-level
        brick: clamped into a dense top's box, else the band's edge (outside)."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        out = np.empty(len(p))
        if level > self.top:
            out[:] = self.band * self.cell_at(self.top)
            return out
        c = self.cell_at(level)
        u = (p - self.origin) / c
        b = np.floor(u / BRICK).astype(np.int64)
        lv = self.levels[level]
        j = lv.find(b)
        have = j >= 0
        if have.any():
            a = self.apron(level)
            f = u[have] - b[have] * BRICK
            i0 = np.clip(np.floor(f).astype(np.int64), 0, BRICK - 1)
            w = f - i0
            jj = j[have]
            acc = np.zeros(len(jj))
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        wt = ((w[:, 0] if dx else 1 - w[:, 0]) * (w[:, 1] if dy else 1 - w[:, 1])
                              * (w[:, 2] if dz else 1 - w[:, 2]))
                        acc += wt * a[jj, i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
            if edges and len(lv.edge_cell):
                e = lv.edge_index(jj, i0)
                k = e >= 0
                if k.any():
                    rel = p[have][k] - (self.origin + (b[have][k] * BRICK + i0[k] + 0.5) * c)
                    acc[k] = edge_distance(lv.edge_planes[e[k]], rel, c)[0]
            out[have] = acc
        rest = np.nonzero(~have)[0]
        if len(rest):
            if level == self.top and self.top_box is not None:  # outside the dense top's box: clamped corners
                i0 = np.floor(u[rest]).astype(np.int64)
                w = u[rest] - i0
                acc = np.zeros(len(rest))
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            wt = ((w[:, 0] if dx else 1 - w[:, 0]) * (w[:, 1] if dy else 1 - w[:, 1])
                                  * (w[:, 2] if dz else 1 - w[:, 2]))
                            acc += wt * self.corner_values(i0 + (dx, dy, dz), level)
                out[rest] = acc
            else:
                out[rest] = self.sample(p[rest], level + 1, edges)
        return out

    def gradient(self, p: np.ndarray, level: int = 0, h: float | None = None, edges: bool = True,
                 stencil: str = "cube") -> np.ndarray:
        """Gradient of :meth:`sample` (the smooth normal): ``cube`` (FR3, the GPU's) from the 8 corners of a cube
        ``h`` cells (default ``SMOOTH_H``) each side, or ``central`` differences (FR1, default h 0.5)."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        if stencil == "cube":
            def cube(pp, hh):
                e = hh * self.cell_at(level)
                g = np.zeros_like(pp)
                touch = np.zeros(len(pp), bool)
                for k in range(8):
                    s = np.array([2 * (k & 1) - 1, 2 * ((k >> 1) & 1) - 1, 2 * ((k >> 2) & 1) - 1], np.float64)
                    g += np.outer(self.sample(pp + s * e, level, edges), s)
                    if edges and h is None:
                        touch |= self.in_edge_cell(pp + s * e, level)
                return g / (8 * e), touch

            g, touch = cube(p, SMOOTH_H if h is None else h)
            if touch.any():  # the GPU's rule: a corner in a sharp-edge cell shrinks the cube (no rounding over it)
                g[touch] = cube(p[touch], SMOOTH_H_EDGE)[0]
            return g
        e = (0.5 if h is None else h) * self.cell_at(level)
        g = np.empty_like(p)
        for k in range(3):
            o = np.zeros(3)
            o[k] = e
            g[:, k] = (self.sample(p + o, level, edges) - self.sample(p - o, level, edges)) / (2 * e)
        return g

    def in_edge_cell(self, p: np.ndarray, level: int = 0) -> np.ndarray:
        """Whether world points (m x 3) are in a sharp-edge cell of ``level``."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        lv = self.levels[level] if level < len(self.levels) else None
        out = np.zeros(len(p), bool)
        if lv is None or not len(lv.edge_cell):
            return out
        u = (p - self.origin) / self.cell_at(level)
        b = np.floor(u / BRICK).astype(np.int64)
        j = lv.find(b)
        have = j >= 0
        if have.any():
            i0 = np.clip(np.floor(u[have] - b[have] * BRICK).astype(np.int64), 0, BRICK - 1)
            out[have] = lv.edge_index(j[have], i0) >= 0
        return out

    def nbytes(self, level: int | None = None) -> int:
        """Bytes of the stored arrays (coords + distances), one level or all."""
        lv = self.levels if level is None else [self.levels[level]]
        return int(sum(x.coord.nbytes + x.sdf.nbytes for x in lv))


# -- building a stand-in from a distance function -----------------------------------------------------------
def from_sdf(distance, lo, hi, cell: float, band: float = BAND, lipschitz: float = 1.0,
             top_bricks: int = 2, chunk: int = 1 << 18) -> BrickSet:
    """A brick set from ``distance(points (m x 3)) -> (m,)`` over the box ``lo``..``hi`` at level-0 ``cell``.

    A brick is kept at a level when the surface can pass through it (``|d(centre)| <= lipschitz * half
    diagonal``); the top level (the first whose bricks span the box in ``top_bricks`` or fewer a side) is dense.
    This is the stand-in for the U1 writer: same arrays, same rules, no layers, tiles or instances."""
    lo = np.asarray(lo, np.float64)
    hi = np.asarray(hi, np.float64)
    pad = (band + 1) * cell
    origin = lo - pad
    extent = (hi + pad) - origin
    top = 0
    while np.ceil(extent / (BRICK * cell * (1 << top))).max() > top_bricks:
        top += 1
    idx = np.stack(np.meshgrid(np.arange(BRICK), np.arange(BRICK), np.arange(BRICK), indexing="ij"), -1)
    local = idx[..., ::-1].reshape(-1, 3)  # [z, y, x] grid flattened -> x fastest, as (x, y, z) offsets
    bs = BrickSet(cell=float(cell), origin=origin, levels=[], band=band)
    levels = []
    for lvl in range(top + 1):
        c = cell * (1 << lvl)
        nb = np.ceil(extent / (BRICK * c)).astype(np.int64)
        grid = np.stack(np.meshgrid(*[np.arange(k) for k in nb], indexing="ij"), -1).reshape(-1, 3)
        if lvl < top:
            centre = origin + (grid + 0.5) * BRICK * c
            dc = np.concatenate([distance(centre[i:i + chunk]) for i in range(0, len(centre), chunk)])
            grid = grid[np.abs(dc) <= lipschitz * 0.5 * np.sqrt(3.0) * BRICK * c]
        pts = origin + (grid[:, None, :] * BRICK + local[None, :, :]) * c
        flat = pts.reshape(-1, 3)
        d = np.concatenate([distance(flat[i:i + chunk]) for i in range(0, len(flat), chunk)])
        levels.append(BrickLevel(grid.astype(np.int32), bs.quant(d, lvl).reshape(-1, BRICK**3)))
    bs.levels = levels
    return bs


def from_arrays(z) -> BrickSet:
    """A brick set from a mapping of arrays (an ``np.load``-ed .npz): ``cell``, ``origin``, ``band`` and per level
    ``L{l}.coord`` / ``L{l}.sdf``, the U1 file names without their dtype suffix."""
    from . import field_tiles as FT

    n = 0
    while f"L{n}.coord" in z:
        n += 1
    channels = FT.channels_from_json(str(z["channels"])) if "channels" in z else {}
    levels = []
    for l in range(n):
        has = f"L{l}.facing" in z
        levels.append(BrickLevel(z[f"L{l}.coord"], z[f"L{l}.sdf"], z[f"L{l}.facing"] if has else None,
                                 z[f"L{l}.tile_first"] if has else None,
                                 {k: np.asarray(z[f"L{l}.{k}"]) for k in channels if f"L{l}.{k}" in z}))
    return BrickSet(cell=float(z["cell"]), origin=np.asarray(z["origin"], np.float64), levels=levels,
                    band=float(z["band"]), channels=channels,
                    recipe_singular=np.asarray(z["recipe_singular"]) if "recipe_singular" in z else None,
                    recipe_creases={k: np.asarray(z[f"recipe_creases.{k}"]) for k in CREASE_KEYS}
                    if "recipe_creases.points" in z else None, ground=_ground_from(z))


def _ground_from(z):
    if "ground.weights" not in z:
        return None
    from . import ground as GD

    layers, cell = GD.layers_from_json(str(z["ground.layers"]))
    return GD.Ground(layers, z["ground.weights"], cell)


def to_arrays(bs: BrickSet, prefix: str = "") -> dict:
    out = {f"{prefix}cell": np.float64(bs.cell), f"{prefix}origin": bs.origin, f"{prefix}band": np.float64(bs.band)}
    for l, lv in enumerate(bs.levels):
        out[f"{prefix}L{l}.coord"] = lv.coord
        out[f"{prefix}L{l}.sdf"] = lv.sdf
        if lv.facing is not None:
            out[f"{prefix}L{l}.facing"] = lv.facing
            out[f"{prefix}L{l}.tile_first"] = lv.tile_first
            for k, v in lv.tiles.items():
                out[f"{prefix}L{l}.{k}"] = np.asarray(v)
    if bs.channels:
        from . import field_tiles as FT

        out[f"{prefix}channels"] = np.array(FT.channels_to_json(bs.channels))
    if bs.recipe_singular is not None:
        out[f"{prefix}recipe_singular"] = np.asarray(bs.recipe_singular, np.float64)
    if bs.ground is not None:
        from . import ground as GD

        out[f"{prefix}ground.weights"] = bs.ground.weights
        out[f"{prefix}ground.layers"] = np.array(GD.layers_json(bs.ground.layers, bs.ground.cell))
    if bs.recipe_creases is not None:
        for k in CREASE_KEYS:
            out[f"{prefix}recipe_creases.{k}"] = np.asarray(bs.recipe_creases[k])
    return out


# -- exact ray / trilinear-surface intersection (CPU reference) ---------------------------------------------
@dataclass
class FieldHit:
    t: np.ndarray  # hit distance along each ray (inf = miss)
    normal: np.ndarray  # unit normals (trilinear gradient of the hit cell); zero on misses
    brick: np.ndarray  # brick index in the level, -1 on misses
    cell: np.ndarray  # (x, y, z) cell in the brick
    entering: np.ndarray  # True where the ray goes from outside to inside

    @property
    def hit(self) -> np.ndarray:
        return np.isfinite(self.t)


def _trilinear(c: np.ndarray, w: np.ndarray) -> float:
    x, y, z = w
    c00 = c[0, 0, 0] * (1 - x) + c[1, 0, 0] * x
    c10 = c[0, 1, 0] * (1 - x) + c[1, 1, 0] * x
    c01 = c[0, 0, 1] * (1 - x) + c[1, 0, 1] * x
    c11 = c[0, 1, 1] * (1 - x) + c[1, 1, 1] * x
    return (c00 * (1 - y) + c10 * y) * (1 - z) + (c01 * (1 - y) + c11 * y) * z


def _trilinear_grad(c: np.ndarray, w: np.ndarray) -> np.ndarray:
    x, y, z = w
    gx = ((c[1, 0, 0] - c[0, 0, 0]) * (1 - y) * (1 - z) + (c[1, 1, 0] - c[0, 1, 0]) * y * (1 - z)
          + (c[1, 0, 1] - c[0, 0, 1]) * (1 - y) * z + (c[1, 1, 1] - c[0, 1, 1]) * y * z)
    gy = ((c[0, 1, 0] - c[0, 0, 0]) * (1 - x) * (1 - z) + (c[1, 1, 0] - c[1, 0, 0]) * x * (1 - z)
          + (c[0, 1, 1] - c[0, 0, 1]) * (1 - x) * z + (c[1, 1, 1] - c[1, 0, 1]) * x * z)
    gz = ((c[0, 0, 1] - c[0, 0, 0]) * (1 - x) * (1 - y) + (c[1, 0, 1] - c[1, 0, 0]) * x * (1 - y)
          + (c[0, 1, 1] - c[0, 1, 0]) * (1 - x) * y + (c[1, 1, 1] - c[1, 1, 0]) * x * y)
    return np.array([gx, gy, gz])


_VINV = np.linalg.inv(np.vander(np.array([0.0, 1 / 3, 2 / 3, 1.0]), 4, increasing=True))


def _first_root(c: np.ndarray, a: np.ndarray, b: np.ndarray) -> float | None:
    """First s in [0, 1] where the trilinear corners ``c`` (2x2x2) change sign along cell coords ``a + s b``."""
    g = np.array([_trilinear(c, a + s * b) for s in (0.0, 1 / 3, 2 / 3, 1.0)])
    k = _VINV @ g  # g(s) = k0 + k1 s + k2 s^2 + k3 s^3, exact for a trilinear along a line
    # split [0, 1] at the extrema (roots of 3 k3 s^2 + 2 k2 s + k1)
    cuts = [0.0]
    crit = np.roots([3 * k[3], 2 * k[2], k[1]]) if abs(k[3]) + abs(k[2]) > 0 else []
    cuts += sorted(float(r.real) for r in np.atleast_1d(crit) if abs(r.imag) < 1e-12 and 0.0 < r.real < 1.0)
    cuts.append(1.0)

    def ev(s: float) -> float:
        return k[0] + s * (k[1] + s * (k[2] + s * k[3]))

    for lo, hi in zip(cuts[:-1], cuts[1:]):
        glo, ghi = ev(lo), ev(hi)
        if (glo < 0) == (ghi < 0):
            continue
        for _ in range(48):  # bisection to ~1e-14 of a cell
            mid = 0.5 * (lo + hi)
            if (ev(mid) < 0) == (glo < 0):
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    return None


def intersect(bs: BrickSet, origins: np.ndarray, dirs: np.ndarray, tmax: float = np.inf, level: int = 0,
              tmin: float = 0.0, edges: bool = True) -> FieldHit:
    """First crossing of the zero surface of ``level`` by each ray (directions need not be unit; ``t`` is in units
    of the direction's length): trilinear, and in sharp-edge cells (``edges``) the cell's planes, whose active
    plane gives the normal. A ray that starts inside reports its exit (``entering`` False)."""
    o = np.asarray(origins, np.float64).reshape(-1, 3)
    d = np.asarray(dirs, np.float64).reshape(-1, 3)
    n = len(o)
    t_out = np.full(n, np.inf)
    nrm = np.zeros((n, 3))
    brick = np.full(n, -1, np.int64)
    cell_out = np.zeros((n, 3), np.int64)
    enter = np.zeros(n, bool)
    blo, bhi = bs.brick_box(level)
    apron = bs.apron(level)
    lv = bs.levels[level] if edges and len(bs.levels[level].edge_cell) else None
    c = bs.cell_at(level)
    with np.errstate(divide="ignore", invalid="ignore"):
        for r in range(n):
            inv = 1.0 / d[r]
            t0 = (blo - o[r]) * inv
            t1 = (bhi - o[r]) * inv
            tn = np.nanmax(np.minimum(t0, t1), axis=1)
            tf = np.nanmin(np.maximum(t0, t1), axis=1)
            tn = np.maximum(tn, tmin)
            tf = np.minimum(tf, tmax)
            cand = np.nonzero(tn < tf)[0]
            for b in cand[np.argsort(tn[cand])]:
                res = _walk_brick(apron[b], (o[r] - blo[b]) / c, d[r] / c, tn[b], tf[b], inv, lv, b, tmin)
                if res is not None:
                    t, cl, w, g = res
                    if g is None:
                        corners = apron[b, cl[0]:cl[0] + 2, cl[1]:cl[1] + 2, cl[2]:cl[2] + 2]
                        g = _trilinear_grad(corners, w)
                    ln = np.linalg.norm(g)
                    t_out[r], brick[r], cell_out[r] = t, b, cl
                    nrm[r] = g / ln if ln > 0 else 0.0
                    enter[r] = float(np.dot(g, d[r])) < 0
                    break
    return FieldHit(t_out, nrm, brick, cell_out, enter)


# How far (cells) a sharp-edge cell looks for a surface before and past its own stretch of a ray (field.slang's
# FACE_GAP): a wall lying on the face between two cells may sit a hair inside the other for each of them.
FACE_GAP = 0.05


def _walk_brick(a: np.ndarray, o: np.ndarray, d: np.ndarray, tn: float, tf: float, inv: np.ndarray,
                lv: BrickLevel | None = None, row: int = -1, tmin: float = 0.0):
    """3D DDA over one brick's cells in brick-cell coords (o, d); returns (t, cell, weights, normal or None: the
    hit cell's trilinear gradient) or None. With ``lv`` (edge data), its sharp-edge cells are solved by planes."""
    eps = 1e-9 * max(1.0, abs(tf))
    gap = FACE_GAP / float(np.abs(d).max())
    p = o + d * (tn + eps)
    cell = np.clip(np.floor(p).astype(np.int64), 0, BRICK - 1)
    step = np.where(d > 0, 1, -1)
    t = tn
    while True:
        bound = cell + (step > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(d != 0, (bound - o) / d, np.inf)
        t_exit = min(float(np.min(tx)), tf)
        cs = a[cell[0]:cell[0] + 2, cell[1]:cell[1] + 2, cell[2]:cell[2] + 2]
        e = lv.edge_index(np.array([row]), cell[None])[0] if lv is not None else -1
        if e >= 0:
            if t_exit > t:
                ctr = cell + 0.5
                n = edge_planes(lv.edge_planes[e], 1.0)[2][0]
                for ta, tb in ((t - gap if t - gap > tmin else t, t_exit + gap), (t, t_exit)):
                    res = edge_root(lv.edge_planes[e], o + d * ta - ctr, o + d * tb - ctr)
                    if res is None:
                        break
                    th = ta + res[0] * (tb - ta)
                    if t <= th <= t_exit or n[res[1]] @ d < 0:
                        return th, cell.copy(), np.clip(o + d * th - cell, 0.0, 1.0), n[res[1]]
        elif cs.min() < 0 <= cs.max():
            pa = o + d * t - cell
            pb = o + d * t_exit - cell
            s = _first_root(cs, pa, pb - pa)
            if s is not None:
                th = t + s * (t_exit - t)
                w = np.clip(o + d * th - cell, 0.0, 1.0)
                return th, cell.copy(), w, None
        if t_exit >= tf:
            return None
        k = int(np.argmin(tx))
        cell[k] += step[k]
        if not 0 <= cell[k] < BRICK:
            return None
        t = t_exit


# -- harness metrics -----------------------------------------------------------------------------------------
def compare(hit: FieldHit, t_true: np.ndarray, n_true: np.ndarray, dirs: np.ndarray, cell: float) -> dict:
    """Agreement of field hits with true hits (``t_true`` inf where the true surface is missed): hit-mask
    agreement; the distance error along the ray in cells; the surface error in cells (that error times the
    cosine to the true normal, which does not blow up at grazing angles); the normal error in degrees."""
    th = np.isfinite(t_true)
    both = hit.hit & th
    d = np.asarray(dirs, np.float64).reshape(-1, 3)[both]
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    err = np.abs(hit.t[both] - t_true[both]) / cell
    surf = err * np.abs(np.einsum("ij,ij->i", d, n_true[both]))
    cos = np.clip(np.einsum("ij,ij->i", hit.normal[both], n_true[both]), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos))

    def q(x, p):
        return float(np.percentile(x, p)) if len(x) else 0.0

    return {"rays": int(len(th)), "true_hits": int(th.sum()), "field_hits": int(hit.hit.sum()),
            "mask_mismatch": float(np.mean(hit.hit != th)),
            "t_err_cells_p50": q(err, 50), "t_err_cells_p99": q(err, 99),
            "surface_err_cells_p99": q(surf, 99), "surface_err_cells_max": q(surf, 100),
            "normal_err_deg_p50": q(ang, 50), "normal_err_deg_p99": q(ang, 99)}


def camera_rays(eye, target, res: int, fov_deg: float = 40.0, up=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """Pinhole rays (unit directions) through pixel centres of a ``res`` x ``res`` image."""
    eye = np.asarray(eye, np.float64)
    fwd = np.asarray(target, np.float64) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    upv = np.cross(right, fwd)
    h = np.tan(np.radians(fov_deg) / 2)
    s = (np.arange(res) + 0.5) / res * 2 - 1
    sx, sy = np.meshgrid(s, -s)
    d = fwd + h * (sx[..., None] * right + sy[..., None] * upv)
    d = d.reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return np.broadcast_to(eye, d.shape).copy(), d
