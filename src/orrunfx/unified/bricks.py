# SPDX-License-Identifier: GPL-3.0-or-later
"""U1: the brick store of the unified material field (docs/UNIFIED_FIELD.md "U1: the brick store").

One ``BrickStore`` is one object: a sparse tree of 8x8x8-cell bricks holding its shape (a narrow-band signed
distance) and its matter (surface tiles and custom channels), with levels of detail, non-destructive edit layers
and instance references to other stores. ``save`` writes it as an ``orrunfx.stream/1`` folder (meta ``kind``
"bricks") of raw little-endian files that numpy alone can map, so Orrun Render reads it without importing
Orrun FX; ``open_store`` maps one back.

**Grid.** Level ``l`` has cells of ``cell * 2**l``; brick ``b`` (int coords, >= 0) covers cells ``8b .. 8b+7``
from ``origin``. Level ``l+1`` brick ``b`` is the parent of level ``l`` bricks ``2b .. 2b+1``. The top level is
dense over the object's padded bounds, so every lookup resolves; finer levels keep the bricks within the band
of the surface.

**Shape.** ``sdf`` (n, 512) uint8 per level: the distance at the brick's 8^3 cell corners (``x`` fastest), the
``+1`` corner living in the neighbour brick, or read from the next coarser level when that brick is absent.
``d = (q / 255 * 2 - 1) * band * cell_l``, clamped to +-``band`` cells, negative inside. Trilinear between
corners; Lipschitz <= ``meta.lipschitz`` (1 for a true distance).

**Surface tiles** (colour, material maps, user tile channels). Per brick, a 6-bit ``facing`` mask (bit ``f`` for
facing ``f`` in +x, -x, +y, -y, +z, -z order) and ``tile_first``, the index of its first tile; its tiles follow in
facing order. A tile is r x r texels over the brick's face projection (drop the facing axis, keep the other two
in ascending order, no mirroring for minus facings), stored as (r/4)^2 GPU blocks row-major by block
(``blocks.py``: BC7 colour, BC5 normals, BC4 single channels). Baked from surface samples by least squares
(``colour_quality.Tiles``: the method the colour quality study settled). A point reads the tile of its own brick
and facing, else the nearest neighbouring brick's tile of that facing, else the same for the normal's
second largest axis, else the next coarser level.

**Custom channels** (``add_channel``): any name, dtype (u8, u16, f16, f32), width and rate (1, 2 or 8 cells per
sample: per voxel, per 2^3 block, per brick), sampled at the centres of their blocks and read trilinearly inside
the brick.

**Edit layers** (``edit``, ``paint``): sparse brick stores on the same grid with an operation (union, subtract,
intersect, replace for shape; paint for tiles), blend and opacity. Reads apply them in order; ``resolve`` writes a
store with them applied. **Instances** (``instance``): other stores placed by a 3x4 transform; reads take the
nearest surface among the store and its instances. An instance with a ``priority`` above 0 and a ``cover`` box (in
its own local space) is a hero region instead: inside the box it replaces what lies below it (the store and plain
instances), and across ``band`` metres in from the box faces shape and channels blend smoothly, so a character's
0.25 mm hand store and its 1 mm body store, both baked from the same skin, meet without a seam (format version 2).
A store with no bricks of its own and only instances is an assembly (a forest, a prop of several meshes, a
character).

Views (splats, quads, particles, strands) are made from it by ``views`` (U2); the Field Views node uses both.
``python -m orrunfx.unified.budget`` measures it against U0's targets.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from typing import Any
from pathlib import Path

import numpy as np

from ..core import native
from ..core.stream import FORMAT
from . import blocks as BC

KIND = "bricks"
VERSION = 2  # 2: hero instances (priority, cover box, blend band), the bc6h/f16/r32f codecs and the C2 detail recipe
# (recipe tile channels with scale and offset, meta "recipe": singular points and crease curves). A store is written with
# the oldest version that holds it, so stores without either stay version 1; version 1 files read as before.
BRICK = 8
BAND = 4.0  # cells of narrow band each side of the surface (the quantised range)
HEADROOM = 1024  # level-0 bricks of grid below a new object, for edits that grow it
KEEP = 1.8  # a brick below the top is kept when a corner is within this many cells (> sqrt 3: any cell the
# surface crosses, the last row included, whose far corners sit in the neighbour brick)
DIRS = 6
_AX = ((1, 2), (0, 2), (0, 1))  # in-plane axes of each facing axis
_DT = {"u8": "<u1", "u16": "<u2", "f16": "<f2", "f32": "<f4"}
_CORNERS = np.array([(x, y, z) for z in range(BRICK) for y in range(BRICK) for x in range(BRICK)], np.int64)
OPS = ("union", "subtract", "intersect", "replace", "offset", "paint")
EDGE_ANGLE = 30.0  # degrees between surface normals in one cell that make it a sharp-edge cell
EDGE_PLANES = 3  # planes stored per edge cell (an edge needs 2, a corner 3)
EDGE_BYTES = 1 + 3 * EDGE_PLANES
EDGE_RANGE = 2.0  # plane offsets are stored in +- this many cells from the cell centre
_CELL8 = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)], np.int64)
_EDGES12 = np.array([(a, b) for a in range(8) for b in range(8) if a < b and bin(a ^ b).count("1") == 1], np.int64)


# -- keys -----------------------------------------------------------------------------------------------------------
def _spread(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.uint64) & np.uint64(0x1FFFFF)
    v = (v | (v << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    v = (v | (v << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    v = (v | (v << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    v = (v | (v << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    return (v | (v << np.uint64(2))) & np.uint64(0x1249249249249249)


def morton(b: np.ndarray) -> np.ndarray:
    """63-bit Morton key of brick coords (m, 3), 0 <= coord < 2^21."""
    b = np.asarray(b, np.int64)
    return _spread(b[:, 0]) | (_spread(b[:, 1]) << np.uint64(1)) | (_spread(b[:, 2]) << np.uint64(2))


def facing_of(n: np.ndarray) -> np.ndarray:
    """Facing (0..5: +x, -x, +y, -y, +z, -z) of normals (m, 3): the main axis and its sign."""
    n = np.asarray(n, np.float64)
    ax = np.argmax(np.abs(n), axis=1)
    return (2 * ax + (n[np.arange(len(n)), ax] < 0)).astype(np.int64)


def second_facing(n: np.ndarray) -> np.ndarray:
    """The facing of normals' second largest axis (with its sign)."""
    n = np.asarray(n, np.float64)
    ax = np.argsort(np.abs(n), axis=1)[:, 1]
    return (2 * ax + (n[np.arange(len(n)), ax] < 0)).astype(np.int64)


_POP = np.array([bin(i).count("1") for i in range(64)], np.int64)


# -- channel specs --------------------------------------------------------------------------------------------------
@dataclass
class TileChannel:
    """A surface layer of r x r tiles. ``encoding``: "srgb" (colour), "linear" (material values), "normal"
    (tangent space x, y in the tile's facing frame; z rebuilt). Values are 0..255 like the textures they come
    from. ``default`` is read where no tile is near."""

    name: str
    codec: str = "bc7"
    r: int = 4
    encoding: str = "srgb"
    default: tuple = (128.0, 128.0, 128.0)
    # "recipe" channels (C2 detail recipe, docs/UNIFIED_FIELD.md): physical = stored * scale + offset, per value
    scale: tuple | None = None
    offset: tuple | None = None

    @property
    def width(self) -> int:
        return 3 if self.encoding.startswith("normal") else BC.CODECS[self.codec][1]

    def stored(self, physical: np.ndarray) -> np.ndarray:
        """Physical values (m, width) -> the values the tiles hold (clamped to 0..255 for the 8-bit codecs)."""
        v = np.asarray(physical, np.float64)
        if self.scale is None:
            return v
        v = (v - np.asarray(self.offset or (0.0,) * len(self.scale))) / np.asarray(self.scale)
        return v if self.codec in BC.FLOAT_CODECS else np.clip(v, 0.0, 255.0)

    def physical(self, stored: np.ndarray) -> np.ndarray:
        v = np.asarray(stored, np.float64)[..., :self.width]
        if self.scale is None:
            return v
        return v * np.asarray(self.scale) + np.asarray(self.offset or (0.0,) * len(self.scale))

    def meta(self) -> dict:
        m = {"codec": self.codec, "r": self.r, "encoding": self.encoding, "width": self.width,
             "default": [float(x) for x in self.default], "block_bytes": BC.CODECS[self.codec][0],
             "blocks_per_tile": (self.r // 4) ** 2}
        if self.scale is not None:
            m["scale"] = [float(x) for x in self.scale]
            m["offset"] = [float(x) for x in (self.offset or (0.0,) * len(self.scale))]
        return m


@dataclass
class VoxelChannel:
    """A user channel at ``rate`` cells per sample (1: every cell, 2: 2^3 blocks, 8: one per brick). u8/u16 store
    ``lo + q / qmax * (hi - lo)``; f16/f32 store the value."""

    name: str
    dtype: str = "f16"
    width: int = 1
    rate: int = 8
    lo: float = 0.0
    hi: float = 1.0
    default: float = 0.0

    @property
    def side(self) -> int:
        return BRICK // self.rate

    def meta(self) -> dict:
        return {"dtype": self.dtype, "width": self.width, "rate": self.rate, "lo": self.lo, "hi": self.hi,
                "default": self.default}

    def encode(self, v: np.ndarray) -> np.ndarray:
        if self.dtype in ("u8", "u16"):
            qmax = 255 if self.dtype == "u8" else 65535
            q = np.round((np.asarray(v, np.float64) - self.lo) / (self.hi - self.lo) * qmax)
            return np.clip(q, 0, qmax).astype(_DT[self.dtype])
        return np.asarray(v).astype(_DT[self.dtype])

    def decode(self, q: np.ndarray) -> np.ndarray:
        if self.dtype in ("u8", "u16"):
            qmax = 255 if self.dtype == "u8" else 65535
            return self.lo + q.astype(np.float32) / qmax * np.float32(self.hi - self.lo)
        return q.astype(np.float32)


# -- one level --------------------------------------------------------------------------------------------------------
class Level:
    """The bricks of one level, sorted by Morton key."""

    def __init__(self, coord: np.ndarray, sdf: np.ndarray | None, facing=None, tile_first=None, tiles=None,
                 voxels=None):
        self.coord = np.asarray(coord, np.int32).reshape(-1, 3)
        self.key = morton(self.coord)
        self.sdf = sdf  # (n, 512) uint8 or None (a paint layer)
        n = len(self.coord)
        self.facing = np.zeros(n, np.uint8) if facing is None else np.asarray(facing, np.uint8)
        self.tile_first = np.zeros(n, np.uint32) if tile_first is None else np.asarray(tile_first, np.uint32)
        self.tiles: dict[str, np.ndarray] = dict(tiles or {})  # name -> (tiles * blocks_per_tile, block bytes)
        self.voxels: dict[str, np.ndarray] = dict(voxels or {})  # name -> (n, side^3, width)
        # sharp edges (level 0 only): sorted cell ids (brick index * 512 + z*64 + y*8 + x) and their planes
        self.edge_cell = np.zeros(0, np.uint32)
        self.edge_planes = np.zeros((0, EDGE_BYTES), np.uint8)
        self._decoded: dict[str, np.ndarray] = {}
        self._up: tuple | None = None  # each tile's parent tile on the next level (BrickStore._patch_from_finer)
        self._kids: tuple | None = None  # the finer tiles under the parents it asked for last

    def __len__(self) -> int:
        return len(self.coord)

    @property
    def ntiles(self) -> int:
        return int(_POP[self.facing].sum()) if len(self.facing) else 0

    def find(self, b: np.ndarray, use_native: bool | None = None) -> np.ndarray:
        """Index of each brick coord (m, 3), -1 where the level has no such brick (the compiled core's
        ``brick_rows`` gives the same answers)."""
        b = np.asarray(b, np.int64)
        if native.wants("brick_rows", use_native) and b.ndim == 2 and b.shape[1] == 3:
            core = native._core
            assert core is not None
            rows = core.brick_rows(np.ascontiguousarray(self.key, np.uint64), np.ascontiguousarray(b))
            if rows is not None:  # None: keys not sorted (a level built by hand); numpy's answer then
                return rows
        ok = ((b >= 0) & (b < 1 << 21)).all(1)
        k = morton(np.where(ok[:, None], b, 0))
        i = np.searchsorted(self.key, k)
        i = np.minimum(i, max(len(self.key) - 1, 0))
        hit = ok & (len(self.key) > 0)
        if len(self.key):
            hit &= self.key[i] == k
        return np.where(hit, i, -1)

    def tile_index(self, bi: np.ndarray, f: np.ndarray) -> np.ndarray:
        """Tile number of facing ``f`` in brick ``bi`` (-1 where the brick has none or bi is -1)."""
        m = self.facing[np.maximum(bi, 0)].astype(np.int64)
        has = (bi >= 0) & ((m >> f) & 1).astype(bool)
        below = _POP[m & ((1 << f) - 1)]
        return np.where(has, self.tile_first[np.maximum(bi, 0)].astype(np.int64) + below, -1)

    def decoded(self, ch: TileChannel) -> np.ndarray:
        """(tiles, r*r, width) float32 texels of a tile channel (decoded once; a GPU decodes in hardware)."""
        out = self._decoded.get(ch.name)
        if out is None:
            data = np.asarray(self.tiles[ch.name])
            dec = BC.CODECS[ch.codec][3](data) if len(data) else np.zeros((0, 16, BC.CODECS[ch.codec][1]), np.float32)
            k = ch.r // 4
            t = len(dec) // (k * k)
            c = dec.shape[-1]
            dec = dec.reshape(t, k, k, 4, 4, c).transpose(0, 1, 3, 2, 4, 5).reshape(t, ch.r * ch.r, c)
            if ch.encoding.startswith("normal"):
                dec = np.concatenate([dec, BC.normal_z(dec)[..., None]], -1)
            out = self._decoded[ch.name] = dec.astype(np.float32)
        return out

    def nbytes(self) -> dict:
        out = {"coord": self.coord.nbytes, "key": self.key.nbytes}
        if self.sdf is not None:
            out["sdf"] = int(np.asarray(self.sdf).nbytes)
        if self.tiles:
            out["facing"] = self.facing.nbytes
            out["tile_first"] = self.tile_first.nbytes
        for k, v in self.tiles.items():
            out[f"tile:{k}"] = int(np.asarray(v).nbytes)
        for k, v in self.voxels.items():
            out[f"voxel:{k}"] = int(np.asarray(v).nbytes)
        if len(self.edge_cell):
            out["edges"] = int(np.asarray(self.edge_cell).nbytes + np.asarray(self.edge_planes).nbytes)
        return out


@dataclass
class Layer:
    """A non-destructive edit: a sparse store on the same grid, applied by ``op`` (``OPS``) with ``blend``
    ("hard" or "smooth", radius in metres) and ``opacity`` 0..1."""

    name: str
    op: str
    store: BrickStore
    blend: str = "hard"
    radius: float = 0.0
    opacity: float = 1.0
    enabled: bool = True
    tags: dict = field(default_factory=dict)  # free-form (e.g. a sculpt layer's tissue or driver), kept as is
    bind: dict | None = None  # optional frame the layer follows, e.g. {"bone": name, "rest": 3x4 list}

    def meta(self) -> dict:
        out = {"name": self.name, "op": self.op, "blend": self.blend, "radius": self.radius,
               "opacity": self.opacity, "enabled": self.enabled, "tags": self.tags}
        if self.bind is not None:
            out["bind"] = self.bind
        return out


def _smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def steepest(apron: np.ndarray, band: float) -> float:
    """The largest slope inside any cell of these bricks ((n, 9, 9, 9) 8-bit corners): what a march through them
    must divide its steps by. A field's own bound can be many times higher (it adds up the worst of every node)."""
    top = 0.0
    for s in range(0, len(apron), 2048):
        v = apron[s:s + 2048].astype(np.int16)
        g = np.zeros((len(v), 8, 8, 8), np.int32)
        for ax in (1, 2, 3):
            d = np.abs(np.diff(v, axis=ax)).astype(np.int32)
            for other in (1, 2, 3):  # each cell's steepest of its four edges along this axis
                if other != ax:
                    n = d.shape[other] - 1
                    d = np.maximum(np.take(d, range(n), other), np.take(d, range(1, n + 1), other))
            g += d * d
        top = max(top, float(np.max(g, initial=0)))
    return float(np.sqrt(top)) * 2.0 * band / 255.0


# -- the store --------------------------------------------------------------------------------------------------------
@dataclass
class BrickStore:
    origin: np.ndarray
    cell: float
    levels: list[Level] = field(default_factory=list)
    band: float = BAND
    lipschitz: float = 1.0
    dense_top: bool = True
    top: tuple = (0, 0, 0)  # bricks per axis of the dense top level
    top0: tuple = (0, 0, 0)  # its first brick (the grid has headroom below the object for edits)
    tile_channels: dict[str, TileChannel] = field(default_factory=dict)
    voxel_channels: dict[str, VoxelChannel] = field(default_factory=dict)
    layers: list[Layer] = field(default_factory=list)
    refs: list[BrickStore] = field(default_factory=list)
    drawn: object = field(default=None, init=False, repr=False, compare=False)  # the renderer's own form of it, kept for a store that never changes
    inst_ref: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint32))
    inst_xf: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 4), np.float32))
    inst_priority: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))  # 0: nearest-surface union
    inst_cover: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 3), np.float32))  # local lo, hi
    inst_band: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))  # metres
    name: str = ""
    folder: Path | None = None
    # C2 detail recipe extras (meta "recipe"): "singular" rows (x, y, z, nx, ny, nz, s) store-local, ridge phase
    # spirals; "creases" {"points": (k, 3) store-local, "depth_mm": (k,), "width_mm": (k,), "start": (c,) first point
    # of each curve} rest-space crease and nail-fold curves
    recipe: dict = field(default_factory=dict)
    # the scanned layers its ``ground`` voxel channel mixes on the surface (fields/ground.py Surface); None = none
    ground: Any = None
    edge_angle: float | None = None  # the threshold the sharp-edge cells were found with (None: no edge data)
    terrain_tile: Any = None  # terrain: the tile's heights, for the map card (terrain/ground.py ``build``)
    view_store: Any = None  # terrain: makes the one plain store the Solid view traces

    # -- building ---------------------------------------------------------------------------------------------------
    def cell_at(self, level: int) -> float:
        return self.cell * (1 << level)

    def corners(self, lv: int, coord: np.ndarray) -> np.ndarray:
        """World positions (n, 512, 3) of the 8^3 corners of bricks ``coord`` at level ``lv``."""
        cl = self.cell_at(lv)
        return self.origin + (coord.astype(np.int64)[:, None, :] * BRICK + _CORNERS[None]) * cl

    def quantise(self, d: np.ndarray, lv: int) -> np.ndarray:
        t = np.clip(np.asarray(d, np.float64) / (self.band * self.cell_at(lv)), -1, 1)
        return np.round((t + 1) * 127.5).astype(np.uint8)

    def dequantise(self, q: np.ndarray, lv: int) -> np.ndarray:
        return (q.astype(np.float32) / np.float32(127.5) - 1) * np.float32(self.band * self.cell_at(lv))

    @classmethod
    def from_distance(cls, distance, bounds, cell: float, levels: int | None = None, band: float = BAND,
                      lipschitz: float = 1.0, origin=None, dense_top: bool = True, name: str = "",
                      keep: float = KEEP, cull: bool = True, batch: int = 2_000_000,
                      edges: float | None = EDGE_ANGLE, program: str | None = None, meshes=None,
                      use_native: bool | None = None) -> BrickStore:
        """Sample a signed distance ``distance(p (m, 3)) -> (m,)`` into bricks. ``bounds`` (lo, hi) is the
        object's box. ``origin`` and ``levels`` fix the grid (an edit layer shares its object's); a sparse store
        (``dense_top`` False) keeps only bricks near the surface at every level. Below the top a brick is kept when
        a corner is within ``keep`` cells of the surface, so every cell the surface crosses has all 8 corners at
        its own level; distances further out come from coarser levels. ``edges`` (degrees, None for off) finds
        the level-0 cells a sharp edge or corner passes through and stores planes for them (``find_edges``).
        ``program`` (``sdf_native.compile_model``) is the same distance as a field program: then the compiled
        core builds the levels (``brick_build``: same bits as this method sampling ``program`` through
        ``sdf_eval``, in the same batches), and ``distance`` is only used for the sharp edges. ``meshes`` are the
        welded (points, triangles) a program's "mesh" nodes read (``meshsdf``)."""
        lo, hi = (np.asarray(x, np.float64) for x in bounds)
        ext = float((hi - lo).max())
        if levels is None:
            levels = max(1, int(np.ceil(np.log2(max(ext / (BRICK * cell), 1.0)))))
        top = levels - 1
        ctop = cell * (1 << top)
        side = BRICK * ctop
        if origin is None:  # headroom below the object (HEADROOM level-0 bricks) so edits can grow it there
            origin = lo - band * ctop - max(1, HEADROOM >> top) * side
        store = cls(np.asarray(origin, np.float64), float(cell), band=float(band), lipschitz=float(lipschitz),
                    dense_top=dense_top, name=name)
        b0 = np.floor((lo - band * ctop - store.origin) / side).astype(np.int64)
        b1 = np.floor((hi + band * ctop - store.origin) / side).astype(np.int64)
        if (b0 < 0).any():
            raise ValueError("the shape reaches below the grid's origin (edits can grow an object by at most "
                             f"{HEADROOM} bricks below it; resolve with a new origin for more)")
        if dense_top:
            store.top0 = tuple(int(x) for x in b0)
            store.top = tuple(int(x) for x in b1 - b0 + 1)
        if program is not None and native.wants("brick_build", use_native):
            core = native._core
            assert core is not None
            out = core.brick_build(program, [float(x) for x in store.origin], store.cell, int(levels), store.band,
                                   float(lipschitz), float(keep), bool(cull), bool(dense_top), [int(x) for x in b0],
                                   [int(x) for x in b1], int(batch), meshes)
            store.levels = [Level(c, s) for c, s in out]
            if edges is not None and store.levels and len(store.levels[0]):
                find_edges(store, distance, edges, batch=batch, program=program, meshes=meshes, use_native=use_native)
            return store
        grid = np.stack(np.meshgrid(*[np.arange(b0[i], b1[i] + 1) for i in range(3)], indexing="ij"), -1)
        cand = grid.reshape(-1, 3)
        built: list[Level | None] = [None] * levels
        for lv in range(top, -1, -1):
            cl = store.cell_at(lv)
            if cull and (lv < top or not dense_top):  # cheap test on the brick centre first (Lipschitz bound)
                ctr = store.origin + (np.asarray(cand, np.float64) + 0.5) * (BRICK * cl)
                dc = np.concatenate([np.asarray(distance(ctr[s:s + batch]), np.float64)
                                     for s in range(0, len(ctr), batch)]) if len(ctr) else np.zeros(0)
                reach = lipschitz * (np.sqrt(3) * 0.5 * BRICK * cl + keep * cl)
                cand = cand[np.abs(dc) <= reach]
            per = max(1, batch // 512)
            sdf = np.zeros((len(cand), 512), np.uint8)
            kept = np.ones(len(cand), bool)
            for s in range(0, len(cand), per):
                p = store.corners(lv, cand[s:s + per]).reshape(-1, 3)
                d = np.asarray(distance(p), np.float64).reshape(-1, 512)
                sdf[s:s + per] = store.quantise(d, lv)
                if lv < top or not dense_top:
                    kept[s:s + per] = np.abs(d).min(1) <= keep * cl
            cand, sdf = cand[kept], sdf[kept]
            order = np.argsort(morton(cand), kind="stable")
            built[lv] = Level(cand[order], sdf[order])
            if lv:
                kids = (cand[:, None, :] * 2 + _CORNERS[[0, 1, 8, 9, 64, 65, 72, 73]][None]).reshape(-1, 3)
                cand = np.unique(kids, axis=0)
        store.levels = [lv for lv in built if lv is not None]
        if edges is not None and store.levels and len(store.levels[0]):
            find_edges(store, distance, edges, batch=batch, use_native=use_native)
        return store

    @classmethod
    def from_field(cls, model, cell: float, **kw) -> BrickStore:
        """A field model (``fields.model.FieldModel``: ``distance``, ``bounds``, ``lipschitz``) as bricks."""
        from . import sdf_native

        kw.setdefault("lipschitz", float(model.lipschitz()))
        scanned = getattr(model, "scanned_cell", None)
        if scanned is not None and scanned() < cell:  # stones finer than these cells would be cut as edges, and leave cracks
            kw["edges"] = None
        use = kw.get("use_native")
        token = sdf_native.BAKE_CELL.set(float(cell))  # open imported meshes read as shells this cell's size
        try:
            meshes: list = []  # a cage's subdivided surface, read by the program's "mesh" node
            program = sdf_native.compile_model(model, meshes) if (native.wants("brick_build", use)
                                                                  or native.wants("sdf_eval", use)) else None
            if "program" in kw:
                meshes = kw.get("meshes") or []
            kw.setdefault("program", program)
            kw.setdefault("meshes", meshes or None)
            return cls.from_distance(sdf_native.distance(model, kw["program"], use, kw["meshes"]), model.bounds(),
                                     cell, **kw)
        finally:
            sdf_native.BAKE_CELL.reset(token)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """World box of the bricks (level 0) and of the instances."""
        los, his = [], []
        if self.levels and len(self.levels[0]):
            side = BRICK * self.cell
            c = self.levels[0].coord.astype(np.int64)
            los.append(self.origin + c.min(0) * side)
            his.append(self.origin + (c.max(0) + 1) * side)
        for ri, ref in enumerate(self.refs):
            sel = self.inst_ref == ri
            if not sel.any():
                continue
            rlo, rhi = ref.bounds()
            box = np.array([[x, y, z] for x in (rlo[0], rhi[0]) for y in (rlo[1], rhi[1]) for z in (rlo[2], rhi[2])])
            xf = self.inst_xf[sel].astype(np.float64)
            w = np.einsum("mij,kj->mki", xf[:, :, :3], box) + xf[:, None, :, 3]
            los.append(w.reshape(-1, 3).min(0))
            his.append(w.reshape(-1, 3).max(0))
        if not los:
            return np.zeros(3), np.zeros(3)
        return np.min(los, 0), np.max(his, 0)

    # -- shape reads ----------------------------------------------------------------------------------------------
    def _corner_values(self, c: np.ndarray, lv: int, absent: float) -> np.ndarray:
        """Distances at integer corners ``c`` (m, 3) of level ``lv``."""
        L = self.levels[lv]
        top = len(self.levels) - 1
        if lv == top and self.dense_top:
            t0 = np.asarray(self.top0, np.int64) * BRICK
            c = np.clip(c, t0, t0 + np.asarray(self.top, np.int64) * BRICK - 1)
        b = c >> 3
        loc = c & 7
        bi = L.find(b)
        out = np.empty(len(c), np.float32)
        hit = bi >= 0
        if hit.any():
            q = np.asarray(L.sdf)[bi[hit], loc[hit, 2] * 64 + loc[hit, 1] * 8 + loc[hit, 0]]
            out[hit] = self.dequantise(q, lv)
        miss = ~hit
        if miss.any():
            if lv < top:
                p = self.origin + c[miss] * self.cell_at(lv)
                out[miss] = self._sdf_level(p, lv + 1, absent)
            else:
                out[miss] = absent
        return out

    def _sdf_level(self, p: np.ndarray, lv: int, absent: float) -> np.ndarray:
        """Trilinear distance at level ``lv``; points whose own brick is absent read the next coarser level."""
        p = np.asarray(p, np.float64)
        g = (p - self.origin) / self.cell_at(lv)
        i0 = np.floor(g).astype(np.int64)
        out = np.empty(len(g), np.float32)
        top = len(self.levels) - 1
        bi = self.levels[lv].find(i0 >> 3)
        if lv < top or not self.dense_top:
            here = bi >= 0
            away = np.nonzero(~here)[0]
            if len(away):
                out[away] = self._sdf_level(p[away], lv + 1, absent) if lv < top else absent
            idx = np.nonzero(here)[0]
        else:
            idx = np.arange(len(g))
        if not len(idx):
            return out
        f = (g[idx] - i0[idx]).astype(np.float32)
        acc = np.zeros(len(idx), np.float32)
        for dx in (0, 1):
            wx = f[:, 0] if dx else 1 - f[:, 0]
            for dy in (0, 1):
                wy = f[:, 1] if dy else 1 - f[:, 1]
                for dz in (0, 1):
                    wz = f[:, 2] if dz else 1 - f[:, 2]
                    acc += wx * wy * wz * self._corner_values(i0[idx] + (dx, dy, dz), lv, absent)
        L = self.levels[lv]
        if len(L.edge_cell):  # sharp-edge cells: the stored planes replace trilinear inside the cell
            loc = i0[idx] & 7
            cid = bi[idx] * 512 + loc[:, 2] * 64 + loc[:, 1] * 8 + loc[:, 0]
            j = np.minimum(np.searchsorted(L.edge_cell, cid), len(L.edge_cell) - 1)
            e = (bi[idx] >= 0) & (np.asarray(L.edge_cell)[j] == cid)
            if e.any():
                ctr = self.origin + (i0[idx][e] + 0.5) * self.cell_at(lv)
                acc[e] = edge_distance(np.asarray(L.edge_planes)[j[e]], p[idx][e] - ctr, self.cell_at(lv))
        out[idx] = acc
        return out

    def far(self) -> float:
        """The distance a sparse store reads where it has no bricks (outside its band at the top level)."""
        return float(self.band * self.cell_at(max(len(self.levels) - 1, 0)))

    def _own_sdf(self, p: np.ndarray, level: int = 0) -> np.ndarray:
        """This store's bricks and edit layers (no instances)."""
        if not self.levels:
            return np.full(len(p), np.inf, np.float32)
        d = self._sdf_level(p, min(level, len(self.levels) - 1), self.far())
        for ly in self.layers:
            if not ly.enabled or ly.op == "paint":
                continue
            absent = 0.0 if ly.op == "offset" else ly.store.far()  # an offset adds nothing where it has no bricks
            e = ly.store._sdf_level(p, min(level, len(ly.store.levels) - 1), absent)
            k = ly.radius
            if ly.op == "union":
                r = _smin(d, e, k) if ly.blend == "smooth" and k > 0 else np.minimum(d, e)
            elif ly.op == "subtract":
                r = -_smin(-d, e, k) if ly.blend == "smooth" and k > 0 else np.maximum(d, -e)
            elif ly.op == "intersect":
                r = -_smin(-d, -e, k) if ly.blend == "smooth" and k > 0 else np.maximum(d, e)
            elif ly.op == "replace":
                r = np.where(ly.store.present(p, level), e, d)
            elif ly.op == "offset":  # a signed displacement (sculpt)
                r = d + e
            else:
                raise ValueError(f"unknown layer op {ly.op!r}")
            d = d + np.float32(ly.opacity) * (r - d) if ly.opacity < 1 else r
        return d.astype(np.float32)

    def present(self, p: np.ndarray, level: int = 0) -> np.ndarray:
        """Whether this store has a brick at ``p`` at ``level``."""
        lv = min(level, len(self.levels) - 1)
        b = np.floor((np.asarray(p, np.float64) - self.origin) / (BRICK * self.cell_at(lv))).astype(np.int64)
        return self.levels[lv].find(b) >= 0

    def _hero_weights(self, p: np.ndarray):
        """Hero instances over points ``p``: (points, instance, weight, local points) for the points inside each
        hero's cover box, lowest priority first; the weight rises smoothly from 0 on the box faces to 1 a band
        inside."""
        self._pad_instances()
        heroes = np.nonzero(self.inst_priority > 0)[0]
        out = []
        for i in heroes[np.argsort(self.inst_priority[heroes], kind="stable")]:
            xf = self.inst_xf[i].astype(np.float64)
            lp = (p - xf[:, 3]) @ np.linalg.inv(xf[:, :3]).T  # one transform for every point
            lo, hi = self.inst_cover[i].astype(np.float64)
            inside = np.minimum(lp - lo, hi - lp).min(1)
            sel = np.nonzero(inside > 0)[0]
            if not len(sel):
                continue
            band = float(self.inst_band[i])
            t = np.clip(inside[sel] / band, 0, 1) if band > 0 else np.ones(len(sel))
            out.append((sel, int(i), (t * t * (3 - 2 * t)).astype(np.float32), lp[sel]))
        return out

    def _pairs(self, p: np.ndarray):
        """(point, plain instance) pairs whose point is inside the instance's bounding sphere (plus the band).
        Hero instances (priority above 0) are placed by ``_hero_weights`` instead."""
        from scipy.spatial import KDTree

        m = len(self.inst_ref)
        if not m or not len(p):
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        cen = np.zeros((m, 3))
        rad = np.zeros(m)
        for ri, ref in enumerate(self.refs):
            sel = np.nonzero(self.inst_ref == ri)[0]
            if not len(sel):
                continue
            rlo, rhi = ref.bounds()
            c = (rlo + rhi) / 2
            xf = self.inst_xf[sel].astype(np.float64)
            cen[sel] = np.einsum("mij,j->mi", xf[:, :, :3], c) + xf[:, :, 3]
            s = np.linalg.norm(xf[:, :, :3], ord=2, axis=(1, 2))
            rad[sel] = s * (np.linalg.norm(rhi - rlo) / 2 + ref.far())
        self._pad_instances()
        keep = np.nonzero(self.inst_priority == 0)[0]
        if not len(keep):
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        tp = KDTree(p)
        ti = KDTree(cen[keep])
        coo = ti.sparse_distance_matrix(tp, float(np.max(rad[keep])), output_type="coo_matrix")
        inst, pt, dist = keep[coo.row.astype(np.int64)], coo.col.astype(np.int64), coo.data
        ok = dist <= rad[inst]
        # sparse_distance_matrix drops exact zero distances; add points sitting on an instance centre
        z = ti.query(p, k=1)
        on = np.nonzero(z[0] == 0)[0]
        inst, pt = np.concatenate([inst[ok], keep[z[1][on].astype(np.int64)]]), np.concatenate([pt[ok], on])
        return pt, inst

    def _local(self, p: np.ndarray, inst: np.ndarray):
        xf = self.inst_xf[inst].astype(np.float64)
        A, t = xf[:, :, :3], xf[:, :, 3]
        Ai = np.linalg.inv(A)
        lp = np.einsum("mij,mj->mi", Ai, p - t)
        smin = np.linalg.svd(A, compute_uv=False)[:, -1]
        return lp, smin, A, Ai

    def sample_sdf(self, p: np.ndarray, level: int = 0, nearest: bool = False):
        """Signed distance at world points ``p`` (m, 3): the store's bricks with its edit layers applied, and its
        instances (union; hero instances blended in over their cover). ``nearest``: also return which surface is
        nearest (-1 the store itself, else the instance number; a hero where its weight is 1/2 or more)."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        d, who = self._plain_sdf(p, level)
        for sel, i, w, lp in self._hero_weights(p):  # hero stores take over inside their cover
            ref = self.refs[int(self.inst_ref[i])]
            smin = np.linalg.svd(self.inst_xf[i].astype(np.float64)[:, :3], compute_uv=False)[-1]
            e = ref.sample_sdf(lp, level) * np.float32(smin)
            d[sel] = d[sel] + w * (e - d[sel])
            who[sel[w >= 0.5]] = i
        return (d, who) if nearest else d

    def _plain_sdf(self, p: np.ndarray, level: int):
        """Distance and nearest surface (-1 the store, else an instance) of the store and its plain instances."""
        d = self._own_sdf(p, level)
        who = np.full(len(p), -1, np.int64)
        pt, inst = self._pairs(p)
        if len(pt):
            lp, smin, _A, _Ai = self._local(p[pt], inst)
            e = np.empty(len(pt), np.float32)
            for ri, ref in enumerate(self.refs):
                sel = np.nonzero(self.inst_ref[inst] == ri)[0]
                if len(sel):
                    e[sel] = ref.sample_sdf(lp[sel], level) * smin[sel]
            order = np.argsort(e, kind="stable")  # the nearest instance per point wins
            first = np.unique(pt[order], return_index=True)[1]
            best_pt, best_e, best_i = pt[order][first], e[order][first], inst[order][first]
            closer = best_e < d[best_pt]
            d[best_pt[closer]] = best_e[closer]
            who[best_pt[closer]] = best_i[closer]
        if not self.levels and not self.layers:
            d = np.where(np.isfinite(d), d, np.float32(self.far_assembly()))
        return d, who

    def far_assembly(self) -> float:
        return max([ref.far() for ref in self.refs] + [0.0])

    def normal(self, p: np.ndarray, level: int = 0, h: float | None = None) -> np.ndarray:
        """Unit gradient of ``sample_sdf`` by central differences (``h`` default half a cell)."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        h = 0.5 * self._finest_cell() if h is None else h
        g = np.stack([self.sample_sdf(p + e, level) - self.sample_sdf(p - e, level) for e in np.eye(3) * h], 1)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-20)

    # the field interface the modeler's tools take (``fields.model.FieldModel``: distance, gradient, bounds,
    # lipschitz), so a brick store meshes, collides and samples like a field model
    def distance(self, p: np.ndarray) -> np.ndarray:
        return self.sample_sdf(p).astype(np.float64)

    def gradient(self, p: np.ndarray) -> np.ndarray:
        """Gradient of ``sample_sdf`` by central differences over half a cell (not normalised)."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        h = 0.5 * self._finest_cell()
        return np.stack([(self.sample_sdf(p + e) - self.sample_sdf(p - e)) / (2 * h) for e in np.eye(3) * h], 1)

    def _finest_cell(self) -> float:
        cells = [self.cell] if self.levels else []
        cells += [ref._finest_cell() for ref in self.refs]
        return min(cells) if cells else 1.0

    def apron(self, level: int = 0, use_native: bool | None = None) -> np.ndarray:
        """(n, 9, 9, 9) uint8 distances [z, y, x] of level ``level``'s bricks with the +1 corners filled in (from
        the neighbour brick, else the coarser level), for a renderer that wants a trilinear read inside one
        brick. Same quantisation as ``sdf``."""
        L = self.levels[level]
        n = len(L)
        if native.wants("brick_apron", use_native) and all(lv.sdf is not None for lv in self.levels):
            from .layout import _top_grid

            top0, dims = _top_grid(self)
            core = native._core
            assert core is not None
            return core.brick_apron([np.ascontiguousarray(lv.coord, np.int32) for lv in self.levels],
                                    [np.ascontiguousarray(lv.sdf, np.uint8) for lv in self.levels],
                                    [float(x) for x in self.origin], float(self.cell), float(self.band),
                                    bool(self.dense_top), [int(x) for x in top0], [int(x) for x in dims], int(level),
                                    float(self.far()))
        out = np.empty((n, 9, 9, 9), np.uint8)
        out[:, :8, :8, :8] = np.asarray(L.sdf).reshape(n, 8, 8, 8)
        g = np.array([(x, y, z) for z in range(9) for y in range(9) for x in range(9)
                      if x == 8 or y == 8 or z == 8], np.int64)
        c = (L.coord.astype(np.int64)[:, None, :] * BRICK + g[None]).reshape(-1, 3)
        v = self._corner_values(c, level, self.far()).reshape(n, len(g))
        out[:, g[:, 2], g[:, 1], g[:, 0]] = self.quantise(v, level)
        return out

    def measured_slope(self) -> float:
        """The steepest the stored distance is anywhere (at least 1): a bound for ``lipschitz`` that holds."""
        return max(1.0, *(steepest(self.apron(lv), self.band) for lv in range(len(self.levels)) if len(self.levels[lv])), 1.0)

    # -- surface tiles --------------------------------------------------------------------------------------------
    def bake_tiles(self, ch: TileChannel, points: np.ndarray, facing: np.ndarray, values: np.ndarray,
                   iters: int = 30, lam_rel: float = 0.02) -> dict:
        """Fit a tile channel at level 0 from surface samples (points (m, 3) world, facing (m,), values (m, c)
        0..255) by least squares to the bilinear read, encode it, and build its coarser levels. The samples should
        be an even grid of about 2 or more a texel along each side (``colour_quality.raster``). Returns counts."""
        from .colour_quality import Tiles

        L0 = self.levels[0]
        vals = np.asarray(values, np.float32).reshape(len(points), -1)
        if vals.shape[1] < 3:
            vals = np.concatenate([vals, np.zeros((len(vals), 3 - vals.shape[1]), np.float32)], 1)
        rel = (np.asarray(points, np.float64) - self.origin).astype(np.float32)
        b = np.floor(rel / np.float32(BRICK * self.cell)).astype(np.int64)
        if len(b) and b.max() >= 1 << 17:
            raise ValueError("tile baking keys bricks by 17 bits an axis: this store is too many bricks across")
        inside = L0.find(b) >= 0
        t = Tiles(BRICK * self.cell, ch.r).fit(rel[inside], np.asarray(facing)[inside], vals[inside],
                                                 iters=iters, lam_rel=lam_rel)
        key = t.keys
        f = (key & 1023).astype(np.int64)
        bp = key >> 10
        bc = np.stack([bp >> 34, (bp >> 17) & ((1 << 17) - 1), bp & ((1 << 17) - 1)], 1)
        self.tile_channels[ch.name] = ch
        self._set_tiles(0, ch, L0.find(bc), f, t.img)
        for lv in range(1, len(self.levels)):
            self._tiles_from_finer(ch, lv)
        return {"samples": int(len(points)), "outside": int((~inside).sum()), "tiles": int(len(key))}

    def tile_layout(self) -> tuple[np.ndarray, np.ndarray]:
        """(brick index, facing) of every level-0 tile, in tile order (the layout all tile channels share)."""
        L = self.levels[0]
        if L.facing is None:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        bits = (L.facing.astype(np.int64)[:, None] >> np.arange(DIRS)) & 1
        return np.nonzero(bits)

    def tile_texels(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(brick index, facing, texels (t, r*r, 3)) of every level-0 tile of channel ``name``, decoded (stored
        values: ``TileChannel.physical`` turns them into physical ones)."""
        return self._texels(0, self.tile_channels[name])

    def put_texels(self, ch: TileChannel | str, bi: np.ndarray, f: np.ndarray, img: np.ndarray) -> None:
        """Set level-0 texels (stored values, (t, r*r, c)) of a tile channel for bricks ``bi`` and facings ``f`` of
        the store's existing tile layout, and rebuild its coarser levels: for texels computed directly instead of
        fitted (``bake_tiles``). A channel new to the store starts at its default; the layout never grows here."""
        if isinstance(ch, str):
            ch = self.tile_channels[ch]
        L0 = self.levels[0]
        ti = L0.tile_index(np.asarray(bi, np.int64), np.asarray(f, np.int64)) if L0.facing is not None else \
            np.full(len(bi), -1)
        if (ti < 0).any():
            raise ValueError(f"tile channel {ch.name}: put_texels names a brick facing with no tile")
        blocks = None
        if ch.name in L0.tiles:
            have = self.tile_channels[ch.name]
            if (have.codec, have.r) != (ch.codec, ch.r):
                raise ValueError(f"tile channel {ch.name}: put_texels with {ch.codec} r={ch.r}, the store has "
                                 f"{have.codec} r={have.r}")
            abi, af, aimg = self._texels(0, ch)
            aimg = aimg.copy()
            k = ch.r // 4
            blocks = np.asarray(L0.tiles[ch.name]).reshape(len(abi), k * k, -1).copy()
            blocks[ti] = 0  # re-encoded from the new texels; every other tile keeps its blocks bit for bit
        else:
            abi, af = self.tile_layout()
            aimg = np.empty((len(abi), ch.r * ch.r, 3), np.float32)
            aimg[:] = np.asarray(ch.default, np.float32)[:3]
        self.tile_channels[ch.name] = ch
        v = np.asarray(img, np.float32).reshape(len(ti), ch.r * ch.r, -1)[..., :3]
        aimg[ti, :, : v.shape[-1]] = v
        self._set_tiles(0, ch, abi, af, aimg, blocks)
        for lv in range(1, len(self.levels)):
            self._tiles_from_finer(ch, lv)

    def encode_texels(self, ch: TileChannel, img: np.ndarray) -> np.ndarray:
        """The blocks (t, blocks a tile, bytes) of tiles' stored texels (t, r*r, 3): what ``put_blocks`` takes."""
        k = ch.r // 4
        blk = np.asarray(img, np.float32).reshape(-1, k, 4, k, 4, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 16, 3)
        return BC.CODECS[ch.codec][2](blk).reshape(-1, k * k, BC.CODECS[ch.codec][0])

    def put_blocks(self, ch: TileChannel, blocks: np.ndarray, batch: int = 2048) -> None:
        """A tile channel from the encoded blocks of every level-0 tile, in tile order: the same bytes on every level
        as ``put_texels`` of all the texels gives, with only a few runs of ``batch`` tiles decoded at a time."""
        self.put_all_blocks([(ch, blocks)], batch)

    def put_all_blocks(self, put: list, batch: int = 2048, step=lambda: None) -> None:
        """``put_blocks`` of several (channel, blocks), their coarser levels worked out side by side. ``step`` is called
        now and then; what it raises stops the work, and the store is then of no use."""
        from concurrent.futures import ThreadPoolExecutor

        if not put:
            return
        for ch, blocks in put:
            self.tile_channels[ch.name] = ch
            self.levels[0].tiles[ch.name] = np.asarray(blocks, np.uint8).reshape(-1, BC.CODECS[ch.codec][0])
            self.levels[0]._decoded.pop(ch.name, None)
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            for lv in range(1, len(self.levels)):
                P, F = self.levels[lv], self.levels[lv - 1]
                bits = (F.facing.astype(np.int64)[:, None] >> np.arange(DIRS)) & 1
                bi, f = np.nonzero(bits)
                pb = P.find(F.coord[bi].astype(np.int64) >> 1)
                for ch, _ in put:  # (moves tiles already there: before any is written)
                    self._lay_out(lv, ch, pb[pb >= 0], f[pb >= 0])
                up = np.where(pb >= 0, P.tile_index(np.maximum(pb, 0), f), -1)
                order = np.argsort(up, kind="stable")  # children by parent, in tile order
                order = order[up[order] >= 0]
                ends = np.searchsorted(up[order], np.arange(0, P.ntiles + batch, batch))
                cc = F.coord[bi].astype(np.int64)

                def halve(job, F=F, P=P, f=f, up=up, order=order, cc=cc) -> tuple:
                    ch, a, b = job
                    kids = np.sort(order[a:b])
                    img, key = self._halved(ch, cc[kids], f[kids], self._decode_tiles(F, ch, kids), up[kids])
                    return ch.name, key, self.encode_texels(ch, img.reshape(len(key), ch.r * ch.r, 3))

                done = {}
                for ch, _ in put:
                    k, nbytes = ch.r // 4, BC.CODECS[ch.codec][0]
                    done[ch.name] = out = np.empty((P.ntiles, k * k, nbytes), np.uint8)
                    out[:] = self.encode_texels(ch, np.broadcast_to(np.asarray(ch.default, np.float32)[:3], (1, ch.r * ch.r, 3)))
                jobs = [(ch, a, b) for ch, _ in put for a, b in zip(ends[:-1], ends[1:], strict=True) if b > a]
                todo = [pool.submit(halve, j) for j in jobs]
                try:
                    for t in todo:
                        name, key, blocks = t.result()
                        done[name][key] = blocks
                        step()
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                for name, out in done.items():
                    P.tiles[name] = out.reshape(-1, out.shape[-1])
                    P._decoded.pop(name, None)

    def patch_texels(self, name: str, ti: np.ndarray, img: np.ndarray) -> None:
        """New texels (stored values, (t, r*r, c)) for the level-0 tiles numbered ``ti`` of a channel the store already
        has, on every level: the same bytes ``put_texels`` of the whole channel gives, but only these tiles and the
        coarser tiles above them are encoded (a brush stroke). The arrays are replaced, never written in place, so a
        store that shares them stays as it was."""
        ch = self.tile_channels[name]
        ti = np.asarray(ti, np.int64)
        v = np.asarray(img, np.float32).reshape(len(ti), ch.r * ch.r, -1)[..., :3]
        full = np.empty((len(ti), ch.r * ch.r, 3), np.float32)
        full[:] = np.asarray(ch.default, np.float32)[:3]
        full[:, :, : v.shape[-1]] = v
        self._patch_tiles(self.levels[0], ch, ti, full)
        for lv in range(1, len(self.levels)):
            if not len(ti):
                return
            ti = self._patch_from_finer(ch, lv, ti)

    def _patch_tiles(self, L: Level, ch: TileChannel, ti: np.ndarray, img: np.ndarray) -> None:
        k = ch.r // 4
        nbytes = BC.CODECS[ch.codec][0]
        blk = img.reshape(len(ti), k, 4, k, 4, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 16, 3)
        out = np.asarray(L.tiles[ch.name]).reshape(L.ntiles, k * k, nbytes).copy()
        if len(ti):
            out[ti] = BC.CODECS[ch.codec][2](blk).reshape(-1, k * k, nbytes)
        L.tiles[ch.name] = out.reshape(-1, nbytes)
        L._decoded.pop(ch.name, None)

    def _decode_tiles(self, L: Level, ch: TileChannel, ti: np.ndarray) -> np.ndarray:
        """Texels (t, r*r, 3) of the tiles ``ti`` alone, as ``_texels`` gives them for all."""
        k = ch.r // 4
        nbytes = BC.CODECS[ch.codec][0]
        data = np.asarray(L.tiles[ch.name]).reshape(L.ntiles, k * k, nbytes)[ti].reshape(-1, nbytes)
        sub = Level(L.coord[:0], None)
        sub.tiles = {ch.name: data}
        img = sub.decoded(ch)
        if img.shape[-1] < 3:
            img = np.concatenate([img, np.zeros(img.shape[:-1] + (3 - img.shape[-1],), np.float32)], -1)
        return img[..., :3]

    def _patch_from_finer(self, ch: TileChannel, lv: int, ti: np.ndarray) -> np.ndarray:
        """``_tiles_from_finer`` for the parents of the finer level's tiles ``ti`` only; the parents' tile numbers."""
        P, F = self.levels[lv], self.levels[lv - 1]
        kept = F._up  # each tile's parent tile number, made once per tile layout
        if kept is None or kept[0] is not F.facing or kept[1] is not P.facing:
            bits = (F.facing.astype(np.int64)[:, None] >> np.arange(DIRS)) & 1
            bi, f = np.nonzero(bits)
            up = P.tile_index(P.find(F.coord[bi].astype(np.int64) >> 1), f)
            kept = F._up = (F.facing, P.facing, up, bi, f)
        _, _, up, bi, f = kept
        last = P._kids  # a stroke's channels ask for the same tiles one after another
        if last is None or last[0] is not up or not np.array_equal(last[1], ti):
            parents = np.unique(up[ti])
            is_parent = np.zeros(P.ntiles + 1, bool)
            is_parent[parents[parents >= 0]] = True  # (a tile with no parent reads the last one: False)
            last = P._kids = (up, ti, np.nonzero(is_parent[up])[0])
        kids = last[2]
        out, key = self._halved(ch, F.coord[bi[kids]].astype(np.int64), f[kids], self._decode_tiles(F, ch, kids),
                                up[kids])
        self._patch_tiles(P, ch, key, out.reshape(len(key), ch.r * ch.r, 3))
        return key

    def _set_tiles(self, lv: int, ch: TileChannel, bi: np.ndarray, f: np.ndarray, img: np.ndarray,
                   blocks: np.ndarray | None = None) -> None:
        """Store tiles (brick index, facing, (t, r*r, 3) texels) at a level, merging the facing masks of every
        tile channel there (a brick's tiles are in facing order; channels share the layout). ``blocks`` (t, blocks
        a tile, bytes) gives tiles already encoded (rows of all zero bytes are encoded from ``img``), so a partial
        re-bake keeps the rest bit for bit and skips their encoding."""
        L = self.levels[lv]
        ok = bi >= 0
        bi, f, img = bi[ok], f[ok], img[ok]
        blocks = None if blocks is None else np.asarray(blocks)[ok]
        self._lay_out(lv, ch, bi, f)
        self._write_tiles(L, ch, bi, f, img, blocks)

    def _lay_out(self, lv: int, ch: TileChannel, bi: np.ndarray, f: np.ndarray) -> None:
        """Make room at a level for tiles of ``ch`` on bricks ``bi`` and facings ``f``."""
        L = self.levels[lv]
        mask = L.facing.astype(np.int64).copy()
        np.bitwise_or.at(mask, bi, 1 << f)
        if (mask != L.facing).any() and any(k != ch.name for k in L.tiles):  # new facings: re-lay the channels already there
            old = {name: self._texels(lv, self.tile_channels[name]) for name in L.tiles if name != ch.name}
            L.facing = mask.astype(np.uint8)
            L.tile_first = self._firsts(L.facing)
            for name, (obi, of, oimg) in old.items():
                self._write_tiles(L, self.tile_channels[name], obi, of, oimg)
        else:
            L.facing = mask.astype(np.uint8)
            L.tile_first = self._firsts(L.facing)

    @staticmethod
    def _firsts(mask: np.ndarray) -> np.ndarray:
        c = _POP[mask.astype(np.int64)]
        return (np.cumsum(c) - c).astype(np.uint32)

    def _texels(self, lv: int, ch: TileChannel):
        """(brick index, facing, texels) of every tile of a channel at a level, decoded."""
        L = self.levels[lv]
        bits = (L.facing.astype(np.int64)[:, None] >> np.arange(DIRS)) & 1
        bi, f = np.nonzero(bits)  # row-major: bricks in order, facings ascending, as the tiles are laid out
        img = L.decoded(ch) if ch.name in L.tiles else np.zeros((len(bi), ch.r * ch.r, 3), np.float32)
        if img.shape[-1] < 3:  # one- and two-channel codecs: pad to the 3 channels the tile code works in
            img = np.concatenate([img, np.zeros(img.shape[:-1] + (3 - img.shape[-1],), np.float32)], -1)
        return bi, f, img[..., :3]

    def _write_tiles(self, L: Level, ch: TileChannel, bi, f, img, blocks=None) -> None:
        nt = L.ntiles
        full = np.zeros((nt, ch.r * ch.r, 3), np.float32)
        full[:] = np.asarray(ch.default, np.float32)[:3]
        ti = L.tile_index(bi, f)
        full[ti] = img[..., :3]
        k = ch.r // 4
        nbytes = BC.CODECS[ch.codec][0]
        blk = full.reshape(nt, k, 4, k, 4, 3).transpose(0, 1, 3, 2, 4, 5).reshape(nt, k * k, 16, 3)
        out = np.zeros((nt, k * k, nbytes), np.uint8)
        todo = np.ones(nt, bool)
        if blocks is not None:
            have = np.asarray(blocks).reshape(len(ti), k * k, nbytes)
            given = have.any((1, 2))
            out[ti[given]] = have[given]
            todo[ti[given]] = False
        if todo.any():
            out[todo] = BC.CODECS[ch.codec][2](blk[todo].reshape(-1, 16, 3)).reshape(-1, k * k, nbytes)
        L.tiles[ch.name] = out.reshape(nt * k * k, nbytes)
        L._decoded.pop(ch.name, None)

    def _tiles_from_finer(self, ch: TileChannel, lv: int) -> None:
        """Level ``lv``'s tiles from level ``lv - 1``'s: each parent tile is its children's tiles of the same
        facing, halved and placed by the child's position across the face; children stacked along the facing
        axis are averaged. Texels no child covers are filled from their neighbours."""
        P, F = self.levels[lv], self.levels[lv - 1]
        bi, f, img = self._texels(lv - 1, ch)
        if not len(bi):
            self._set_tiles(lv, ch, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, ch.r * ch.r, 3)))
            return
        cc = F.coord[bi].astype(np.int64)
        out, uk = self._halved(ch, cc, f, img, P.find(cc >> 1) * DIRS + f)
        self._set_tiles(lv, ch, (uk // DIRS).astype(np.int64), (uk % DIRS).astype(np.int64),
                        out.reshape(len(uk), ch.r * ch.r, 3))

    @staticmethod
    def _halved(ch: TileChannel, cc: np.ndarray, f: np.ndarray, img: np.ndarray, key: np.ndarray):
        """Child tiles (brick coords ``cc``, facings, texels) halved into their parents, one per distinct ``key``:
        ((parents, r, r, 3) texels, the keys in order)."""
        from .colour import _dilate

        r, h = ch.r, ch.r // 2
        a = f // 2
        ua = np.array([u for u, _ in _AX])[a]
        va = np.array([v for _, v in _AX])[a]
        cu = (cc[np.arange(len(cc)), ua] & 1)
        cv = (cc[np.arange(len(cc)), va] & 1)
        cw = (cc[np.arange(len(cc)), a] & 1)
        small = img[..., :3].reshape(-1, h, 2, h, 2, 3).mean((2, 4))  # (t, h, h, 3)
        uk, inv = np.unique(key, return_inverse=True)
        acc = np.zeros((len(uk), r, r, 3), np.float64)
        cnt = np.zeros((len(uk), r, r), np.float64)
        rows = np.arange(h)
        # a parent's quarter has at most two children, one behind the other: a place comes once in each turn
        for qu, qv, qw in np.ndindex(2, 2, 2):
            s = np.nonzero((cu == qu) & (cv == qv) & (cw == qw))[0]
            if not len(s):
                continue
            at = (inv[s][:, None, None], (qv * h + rows)[None, :, None], (qu * h + rows)[None, None, :])
            acc[at] += small[s]
            cnt[at] += 1.0
        out = acc / np.maximum(cnt, 1)[..., None]
        return _dilate(out.astype(np.float32), cnt > 0), uk

    def _tile_read(self, ch: TileChannel, p: np.ndarray, f: np.ndarray, lv: int, own_only: bool = False,
                   f2: np.ndarray | None = None):
        """Bilinear tile reads at level ``lv`` (own brick, else nearest neighbour of that facing, else, with
        ``f2``, the same for the second facing, else coarser level, else the default) and whether the point's
        own brick had the tile."""
        from .colour_quality import _bilerp

        L = self.levels[lv]
        side = BRICK * self.cell_at(lv)
        g = (p - self.origin) / side
        b = np.floor(g).astype(np.int64)
        local = g - b
        f0 = np.asarray(f, np.int64)
        f = f0.copy()
        ti = L.tile_index(L.find(b), f) if ch.name in L.tiles else np.full(len(p), -1)
        own = ti >= 0
        for fk in ([f] if f2 is None else [f, np.asarray(f2, np.int64)]):
            if own_only:
                break
            if fk is not f:  # the second facing, for points the first found nowhere at this level
                left = np.nonzero(ti < 0)[0]
                f[left] = fk[left]
                ti[left] = L.tile_index(L.find(b[left]), fk[left]) if ch.name in L.tiles else -1
            miss = np.nonzero(ti < 0)[0]
            if len(miss) and ch.name in L.tiles:
                offs = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z])
                lm = local[miss]
                gap = np.where(offs[None] > 0, 1 - lm[:, None], np.where(offs[None] < 0, lm[:, None], 0.0))
                order = np.argsort((gap ** 2).sum(2), 1, kind="stable")
                for k in range(len(offs)):
                    left = ti[miss] < 0
                    if not left.any():
                        break
                    m = miss[left]
                    o = offs[order[left, k]]
                    j = L.tile_index(L.find(b[m] + o), f[m])
                    hit = j >= 0
                    ti[m[hit]] = j[hit]
                    local[m[hit]] -= o[hit]
        out = np.empty((len(p), ch.width), np.float32)
        got = ti >= 0
        if got.any():
            a = f[got] // 2
            rows = np.arange(int(got.sum()))
            ua = np.array([u for u, _ in _AX])[a]
            va = np.array([v for _, v in _AX])[a]
            lg = local[got]
            idx, w = _bilerp(lg[rows, ua] * ch.r, lg[rows, va] * ch.r, ch.r)
            img = L.decoded(ch)
            out[got] = np.einsum("nk,nkc->nc", w, img[ti[got][:, None], idx])[:, :ch.width]
        rest = np.nonzero(~got)[0]
        if len(rest):
            if lv + 1 < len(self.levels) and not own_only:
                out[rest] = self._tile_read(ch, p[rest], f0[rest], lv + 1,
                                            f2=None if f2 is None else np.asarray(f2)[rest])[0]
            else:
                out[rest] = np.asarray(ch.default, np.float32)[:ch.width]
        return out, own

    def _own_sample(self, name: str, p: np.ndarray, n: np.ndarray | None, level: int) -> np.ndarray:
        if name in self.voxel_channels:
            return self._voxel_read(self.voxel_channels[name], p, level)
        if n is None:
            raise ValueError(f"tile channel {name!r} needs surface normals")
        ch = self.tile_channels[name]
        f = facing_of(n)
        lv = min(level, len(self.levels) - 1)
        v, own = self._tile_read(ch, p, f, lv, f2=second_facing(n))
        for ly in self.layers:
            if not ly.enabled or name not in ly.store.tile_channels:
                continue
            e, has = ly.store._tile_read(ly.store.tile_channels[name], p, f, min(lv, len(ly.store.levels) - 1),
                                         own_only=True)
            a = np.where(has & own, np.float32(ly.opacity), np.where(has, 1.0, 0.0)).astype(np.float32)[:, None]
            v = v + a * (e - v)
            own = own | has
        return v

    def sample(self, name: str, p: np.ndarray, n: np.ndarray | None = None, level: int = 0) -> np.ndarray:
        """Channel ``name`` at world points ``p`` (m, 3) with surface normals ``n`` (tile channels; default: the
        field's gradient), from the nearest surface among the store and its plain instances, edit layers applied,
        with hero instances blended over it inside their cover."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        n = self.normal(p, level) if n is None and name not in self.voxel_channels else n
        nn = None if n is None else np.asarray(n, np.float64)
        _d, who = self._plain_sdf(p, level)
        own = who < 0
        out = None
        if own.any() and not self.levels:  # an assembly: nothing near those points, read the channel's default
            ch = self._channel_spec(name)
            dv = np.zeros(1, np.float32) if ch is None else np.atleast_1d(np.asarray(ch.default, np.float32))
            if isinstance(ch, TileChannel):
                dv = dv[:ch.width]
            out = np.zeros((len(p), len(dv)), np.float32)
            out[own] = dv
        elif own.any():
            v = self._own_sample(name, p[own], None if nn is None else nn[own], level)
            out = np.zeros((len(p), v.shape[1]), np.float32)
            out[own] = v
        for ri, ref in enumerate(self.refs):
            sel = np.nonzero(~own & (self.inst_ref[np.maximum(who, 0)] == ri))[0]
            if not len(sel):
                continue
            v = self._ref_sample(ref, name, p[sel], None if nn is None else nn[sel], who[sel], level)
            if out is None:
                out = np.zeros((len(p), v.shape[1]), np.float32)
            out[sel] = v
        for sel, i, w, _lp in self._hero_weights(p):  # each hero blends over what lies under it, by its weight
            ref = self.refs[int(self.inst_ref[i])]
            v = self._ref_sample(ref, name, p[sel], None if nn is None else nn[sel], np.full(len(sel), i), level)
            if out is None:
                out = np.zeros((len(p), v.shape[1]), np.float32)
            out[sel] = out[sel] + w[:, None] * (v - out[sel])
        return np.zeros((len(p), 1), np.float32) if out is None else out

    def _ref_sample(self, ref: BrickStore, name: str, p: np.ndarray, n, inst: np.ndarray, level: int) -> np.ndarray:
        lp, _s, A, _Ai = self._local(p, inst)
        # a world normal goes to local space by the transpose of the linear part
        ln = None if n is None else np.einsum("mji,mj->mi", A, n)
        return ref.sample(name, lp, ln, level)

    def _channel_spec(self, name: str):
        '''The spec of a channel here or in any referenced store (None if no store has it).'''
        ch = self.tile_channels.get(name) or self.voxel_channels.get(name)
        if ch is None:
            for ref in self.refs:
                ch = ref._channel_spec(name)
                if ch is not None:
                    break
        return ch

    # -- custom channels ------------------------------------------------------------------------------------------
    def sample_points(self, ch: VoxelChannel, lv: int) -> np.ndarray:
        """World positions (n, side^3, 3) where channel ``ch`` is sampled at level ``lv`` (block centres)."""
        s = ch.side
        loc = np.array([(x, y, z) for z in range(s) for y in range(s) for x in range(s)], np.float64)
        c = self.levels[lv].coord.astype(np.float64)
        return self.origin + (c[:, None, :] * BRICK + (loc[None] + 0.5) * ch.rate) * self.cell_at(lv)

    def add_channel(self, ch: VoxelChannel, values) -> None:
        """Add a user channel (any name: "mana", "wetness", "temperature"...). ``values`` is a function of world
        points (m, 3) -> (m,) or (m, width), evaluated at every level's sample points, or a constant."""
        if ch.name in self.tile_channels or ch.name in ("sdf", "coord", "key", "facing", "tile_first"):
            raise ValueError(f"channel name {ch.name!r} is taken")
        self.voxel_channels[ch.name] = ch
        for lv, L in enumerate(self.levels):
            pts = self.sample_points(ch, lv)
            if callable(values):
                v = np.asarray(values(pts.reshape(-1, 3)), np.float64).reshape(len(L), ch.side ** 3, ch.width)
            else:
                v = np.broadcast_to(np.asarray(values, np.float64), (len(L), ch.side ** 3, ch.width))
            L.voxels[ch.name] = ch.encode(v)

    def _voxel_read(self, ch: VoxelChannel, p: np.ndarray, level: int) -> np.ndarray:
        out = np.full((len(p), ch.width), np.float32(ch.default))
        todo = np.arange(len(p))
        for lv in range(min(level, len(self.levels) - 1), len(self.levels)):
            if not len(todo):
                break
            L = self.levels[lv]
            if ch.name not in L.voxels:
                continue
            g = (p[todo] - self.origin) / self.cell_at(lv)
            b = np.floor(g / BRICK).astype(np.int64)
            bi = L.find(b)
            hit = bi >= 0
            s = ch.side
            if hit.any():
                q = np.clip((g[hit] - b[hit] * BRICK) / ch.rate - 0.5, 0, s - 1)
                i0 = np.minimum(np.floor(q).astype(np.int64), max(s - 2, 0))
                fr = (q - i0).astype(np.float32) if s > 1 else np.zeros_like(q, np.float32)
                data = ch.decode(np.asarray(L.voxels[ch.name])[bi[hit]])  # (h, s^3, w)
                acc = np.zeros((int(hit.sum()), ch.width), np.float32)
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            if s == 1 and (dx or dy or dz):
                                continue
                            w = (fr[:, 0] if dx else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1]) * \
                                (fr[:, 2] if dz else 1 - fr[:, 2])
                            if s == 1:
                                w = np.ones(len(fr), np.float32)
                            j = np.minimum(i0 + (dx, dy, dz), s - 1)
                            acc += w[:, None] * data[np.arange(len(j)), j[:, 2] * s * s + j[:, 1] * s + j[:, 0]]
                out[todo[hit]] = acc
            todo = todo[~hit]
        return out

    # -- edits ----------------------------------------------------------------------------------------------------
    def _layer_store(self, distance, bounds) -> BrickStore:
        # dense at the top over the edit's own box, so a point deep inside the edit reads inside
        return BrickStore.from_distance(distance, bounds, self.cell, levels=len(self.levels), band=self.band,
                                        origin=self.origin, dense_top=True, edges=self.edge_angle)

    def edit(self, distance, bounds, op: str = "union", blend: str = "hard", radius: float = 0.0,
             opacity: float = 1.0, name: str = "") -> Layer:
        """Add a shape edit as a layer: ``distance`` (a signed distance function of world points) sampled into
        sparse bricks inside ``bounds``, combined with what is below by ``op``. Nothing below is changed."""
        if op not in ("union", "subtract", "intersect", "replace"):
            raise ValueError("shape op must be union, subtract, intersect or replace (offset and paint have their own calls)")
        ly = Layer(name or f"{op}-{len(self.layers)}", op, self._layer_store(distance, bounds), blend, radius, opacity)
        self.layers.append(ly)
        return ly

    def offset(self, displacement, bounds, opacity: float = 1.0, name: str = "", tags: dict | None = None,
               bind: dict | None = None) -> Layer:
        """Add a sculpt layer: ``displacement(p) -> (m,)`` metres added to the distance (negative builds up,
        positive carves), sampled at the corners of the object's bricks inside ``bounds`` at every level and
        stored in the layer's own bricks (+-band cells, as the distance). Outside them it adds nothing."""
        lo, hi = (np.asarray(x, np.float64) for x in bounds)
        st = BrickStore(self.origin.copy(), self.cell, band=self.band, dense_top=False)
        levels = []
        for lv, L in enumerate(self.levels):
            side = BRICK * self.cell_at(lv)
            b0 = self.origin + L.coord.astype(np.float64) * side
            sel = ((b0 + side >= lo) & (b0 <= hi)).all(1)
            coord = L.coord[sel]
            d = np.asarray(displacement(self.corners(lv, coord).reshape(-1, 3)), np.float64).reshape(-1, 512)
            levels.append(Level(coord, self.quantise(d, lv)))
        st.levels = levels
        ly = Layer(name or f"offset-{len(self.layers)}", "offset", st, opacity=opacity, tags=dict(tags or {}),
                   bind=bind)
        self.layers.append(ly)
        return ly

    def paint(self, name: str, points: np.ndarray, facing: np.ndarray, values: np.ndarray, opacity: float = 1.0,
              layer: str = "") -> Layer:
        """Paint a tile channel as a layer: the tiles the samples touch are baked into a sparse layer (same grid
        and tile size) that covers what is below with ``opacity``. The bricks' shape is not touched."""
        ch = self.tile_channels.get(name)
        if ch is None:
            raise KeyError(f"no tile channel {name!r}; bake one first")
        L0 = self.levels[0]
        b = np.floor((np.asarray(points, np.float64) - self.origin) / (BRICK * self.cell)).astype(np.int64)
        coords = np.unique(b[L0.find(b) >= 0], axis=0)
        st = BrickStore(self.origin.copy(), self.cell, band=self.band, dense_top=False)
        st.levels = _levels_from_coords(coords, len(self.levels))
        st.bake_tiles(TileChannel(**{**ch.__dict__}), points, facing, values)
        ly = Layer(layer or f"paint-{len(self.layers)}", "paint", st, opacity=opacity)
        self.layers.append(ly)
        return ly

    def resolve(self) -> BrickStore:
        """A new store with the edit layers applied (instances are kept as references). Shape: every corner
        resampled through the layers. Tiles: per brick and facing, the base tile then each layer's tile over it
        (with its opacity where the base has one), as ``sample`` reads them."""
        if not self.levels:
            out = BrickStore(self.origin.copy(), self.cell, name=self.name)
        else:
            lo, hi = self.bounds()
            for ly in self.layers:
                if ly.enabled and ly.op in ("union", "replace"):
                    llo, lhi = ly.store.bounds()
                    lo, hi = np.minimum(lo, llo), np.maximum(hi, lhi)
            # no centre cull: offsets and smooth blends can be steeper than the base's Lipschitz bound
            out = BrickStore.from_distance(lambda q: self._own_sdf(q), (lo, hi), self.cell, levels=len(self.levels),
                                           band=self.band, lipschitz=self.lipschitz, origin=self.origin,
                                           name=self.name, cull=False, edges=self.edge_angle)
            for name, ch in self.tile_channels.items():
                bi, f, img = self._texels(0, ch)
                key = list(zip(morton(self.levels[0].coord[bi]).tolist(), f.tolist(), strict=True))
                tiles = dict(zip(key, img[..., :3], strict=True))
                coords = {k: (c, ff) for k, c, ff in zip(key, self.levels[0].coord[bi], f, strict=True)}
                has_base = set(tiles)
                for ly in self.layers:
                    if not ly.enabled or name not in ly.store.tile_channels:
                        continue
                    lbi, lf, limg = ly.store._texels(0, ly.store.tile_channels[name])
                    lc = ly.store.levels[0].coord[lbi]
                    lkey = list(zip(morton(lc).tolist(), lf.tolist(), strict=True))
                    for k, c, ff, t in zip(lkey, lc, lf, limg[..., :3], strict=True):
                        if k in tiles and k in has_base:
                            tiles[k] = tiles[k] + ly.opacity * (t - tiles[k])
                        else:
                            tiles[k] = t
                            coords[k] = (c, ff)
                    has_base.update(lkey)  # a later layer blends over what this one laid down, as sample does
                if not tiles:
                    continue
                ks = list(tiles)
                cs = np.array([coords[k][0] for k in ks], np.int64)
                fs = np.array([coords[k][1] for k in ks], np.int64)
                out.tile_channels[name] = ch
                out._set_tiles(0, ch, out.levels[0].find(cs), fs, np.stack([tiles[k] for k in ks]))
                for lv in range(1, len(out.levels)):
                    out._tiles_from_finer(ch, lv)
            for name, vch in self.voxel_channels.items():
                out.add_channel(vch, lambda q, nm=name, lv=0: self._voxel_read(self.voxel_channels[nm], q, lv))
        out.refs, out.inst_ref, out.inst_xf = list(self.refs), self.inst_ref.copy(), self.inst_xf.copy()
        out.recipe = dict(self.recipe)
        self._pad_instances()
        out.inst_priority, out.inst_cover = self.inst_priority.copy(), self.inst_cover.copy()
        out.inst_band = self.inst_band.copy()
        return out

    # -- instances ------------------------------------------------------------------------------------------------
    def instance(self, ref: BrickStore, transforms, priority: int = 0, cover=None, band: float = 0.0) -> np.ndarray:
        """Place ``ref`` (another store) at each transform ((m, 3, 4) or (m, 4, 4) local-to-world). Returns the
        new instance numbers. The referenced store is kept once however many times it is placed. ``priority``
        1 .. 254 with ``cover`` (a local (lo, hi) box) makes it a hero region that replaces what lies under it
        inside the box, blending over ``band`` metres in from the box faces (see the module notes)."""
        if not 0 <= int(priority) <= 254:
            raise ValueError("priority is 0 .. 254")
        if priority and cover is None:
            raise ValueError("a hero instance (priority above 0) needs a cover box")
        if priority:
            cov = np.asarray(cover, np.float64).reshape(2, 3)
            side = cov[1] - cov[0]
            if not (side > 0).all():
                raise ValueError("a cover box needs lo < hi on every axis")
            if not 0 <= band <= float(np.min(side)) / 2:
                raise ValueError("the blend band must be 0 .. half the cover box's smallest side")
        xf = np.asarray(transforms, np.float64)
        xf = xf.reshape(-1, xf.shape[-2], 4)[:, :3, :]
        ri = next((i for i, r in enumerate(self.refs) if r is ref), None)
        if ri is None:
            self.refs.append(ref)
            ri = len(self.refs) - 1
        start = len(self.inst_ref)
        self._pad_instances()
        self.inst_ref = np.concatenate([self.inst_ref, np.full(len(xf), ri, np.uint32)])
        self.inst_xf = np.concatenate([self.inst_xf, xf.astype(np.float32)])
        box = np.zeros((2, 3), np.float32) if cover is None else np.asarray(cover, np.float32).reshape(2, 3)
        self.inst_priority = np.concatenate([self.inst_priority, np.full(len(xf), int(priority), np.uint8)])
        self.inst_cover = np.concatenate([self.inst_cover, np.broadcast_to(box, (len(xf), 2, 3))])
        self.inst_band = np.concatenate([self.inst_band, np.full(len(xf), float(band), np.float32)])
        return np.arange(start, len(self.inst_ref))

    def _pad_instances(self) -> None:
        """Priority arrays as long as the instance list (stores built before version 2 have none)."""
        m = len(self.inst_ref)
        if len(self.inst_priority) != m:
            self.inst_priority = np.zeros(m, np.uint8)
            self.inst_cover = np.zeros((m, 2, 3), np.float32)
            self.inst_band = np.zeros(m, np.float32)

    # -- sizes ----------------------------------------------------------------------------------------------------
    def nbytes(self, level: int | None = None) -> dict:
        """Bytes of every array, by name (one level, or all of them, plus layers and instances)."""
        out: dict[str, int] = {}
        lvls = range(len(self.levels)) if level is None else [level]
        for lv in lvls:
            for k, v in self.levels[lv].nbytes().items():
                out[k] = out.get(k, 0) + v
        if level is None:
            for ly in self.layers:
                out[f"layer:{ly.name}"] = sum(ly.store.nbytes().values())
            if len(self.inst_ref):
                self._pad_instances()
                out["instances"] = self.inst_ref.nbytes + self.inst_xf.nbytes + (
                    self.inst_priority.nbytes + self.inst_cover.nbytes + self.inst_band.nbytes
                    if (self.inst_priority > 0).any() else 0)
        return out


# -- sharp edges --------------------------------------------------------------------------------------------------
def apron(store: BrickStore, level: int = 0, use_native: bool | None = None) -> np.ndarray:
    """``store.apron(level)``: each brick's 9^3 corners (the compiled core when it has ``brick_apron``)."""
    return store.apron(level, use_native)


def build(model, cell: float, **kw) -> BrickStore:
    """``BrickStore.from_field``: a field model as bricks, built by the compiled core when it can."""
    return BrickStore.from_field(model, cell, **kw)


def _dot3(a, b):
    """Row dot products in a fixed order, ``(x + y) + z`` (the compiled core's order; einsum's isn't fixed)."""
    return (a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]) + a[..., 2] * b[..., 2]


def _solve3(A: np.ndarray, b: np.ndarray):
    """``A x = b`` for (m, 3, 3) by Cramer's rule in a fixed order, and ``det A`` (LAPACK's order isn't fixed)."""
    def cross(u, v):
        return np.stack([u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1], u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2],
                         u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]], 1)

    r0, r1, r2 = A[:, 0], A[:, 1], A[:, 2]
    c12, c20, c01 = cross(r1, r2), cross(r2, r0), cross(r0, r1)
    det = _dot3(r0, c12)
    safe = np.where(det == 0, 1.0, det)
    x = (c12 * b[:, 0:1] + c20 * b[:, 1:2]) + c01 * b[:, 2:3]
    return x / safe[:, None], det


def edge_cos(angle: float) -> float:
    """The cosine an edge's normals must fall below (the compiled core gets it from here: one ``cos``)."""
    return float(np.cos(np.radians(angle)))


_COS10 = float(np.cos(np.radians(10)))


def _seq_sum(a: np.ndarray, axis: int) -> np.ndarray:
    """Sum along ``axis`` one element after another (numpy's pairwise sum has another order than a plain loop)."""
    a = np.moveaxis(np.asarray(a), axis, 0)
    out = a[0].copy()
    for k in range(1, len(a)):
        out = out + a[k]
    return out


def oct_encode(n: np.ndarray) -> np.ndarray:
    """Unit normals (m, 3) -> (m, 2) uint8 octahedral (``q = round(u * 127) + 128``, so 0 is exact)."""
    n = np.asarray(n, np.float64)
    n = n / np.maximum(((np.abs(n[..., 0]) + np.abs(n[..., 1])) + np.abs(n[..., 2]))[..., None], 1e-30)
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    sx, sy = np.where(x >= 0, 1.0, -1.0), np.where(y >= 0, 1.0, -1.0)
    u = np.where(z < 0, (1 - np.abs(y)) * sx, x)
    v = np.where(z < 0, (1 - np.abs(x)) * sy, y)
    return np.clip(np.round(np.stack([u, v], -1) * 127) + 128, 1, 255).astype(np.uint8)


def oct_decode(q: np.ndarray) -> np.ndarray:
    uv = (np.asarray(q).astype(np.float32) - 128) / np.float32(127)
    u, v = uv[..., 0], uv[..., 1]
    z = 1 - np.abs(u) - np.abs(v)
    t = np.maximum(-z, 0)
    n = np.stack([u - np.where(u >= 0, t, -t), v - np.where(v >= 0, t, -t), z], -1)
    return n / np.sqrt(_dot3(n, n))[..., None]


def edge_distance(planes: np.ndarray, rel: np.ndarray, cell: float) -> np.ndarray:
    """Distance inside sharp-edge cells: ``planes`` (m, EDGE_BYTES) uint8, ``rel`` (m, 3) the points relative to
    their cell centres. Byte 0: bits 0-1 the plane count (2 or 3), bit 2 the combination (0 max: a convex edge
    or corner, 1 min: a concave one). Then per plane 3 bytes: octahedral normal (2), offset (1, ``(q - 128) / 127
    * EDGE_RANGE`` cells). Plane ``k``: ``d_k = n_k . rel - o_k``. On and inside the surface the distance is the max
    (min) of the ``d_k``; off it (outside for max, inside for min), the distance to the nearest face, edge line or
    corner point of the planes' solid whose foot lies on that solid (see the code: with ``e_k = +-d_k``, a face
    ``k`` counts where the other planes are <= 0 at its foot; an edge ``(i, j)`` where ``a, b > 0`` for
    ``[a, b] = G^-1 [e_i, e_j]``, ``G`` the normals' Gram matrix, and the third plane <= 0 there, distance
    ``sqrt(a e_i + b e_j)``; with three planes, the corner point as the last resort)."""
    planes = np.asarray(planes)
    cnt = planes[:, 0] & 3
    use_min = ((planes[:, 0] >> 2) & 1).astype(bool)
    rel = np.asarray(rel, np.float32)
    d = np.zeros(len(planes), np.float32)
    ns, ds = [], []
    for k in range(EDGE_PLANES):
        n = oct_decode(planes[:, 1 + 3 * k:3 + 3 * k])
        o = (planes[:, 3 + 3 * k].astype(np.float32) - 128) / np.float32(127) * np.float32(EDGE_RANGE * cell)
        dk = _dot3(n, rel) - o
        ns.append(n)
        ds.append(dk)
        if k == 0:
            d = dk
        else:
            d = np.where(k < cnt, np.where(use_min, np.minimum(d, dk), np.maximum(d, dk)), d)
    # off the surface, the distance to the planes' solid (their intersection for max, the complement's for min):
    # the nearest of its faces, edge lines and corner point whose foot lies on it, so the field stays a true
    # distance round an edge or corner instead of max/min's underestimate (0.41 cell at most a cell out of an
    # edge, 0.73 of a corner)
    sgn = np.where(use_min, np.float32(-1), np.float32(1))
    used = np.arange(EDGE_PLANES)[None, :] < cnt[:, None]
    e = np.where(used, np.stack(ds, 1) * sgn[:, None], -np.inf)  # (m, 3): convex case, outside where any > 0
    e0 = np.where(used, e, 0)
    Nn = np.stack(ns, 1)  # (m, 3, 3)
    G = np.stack([np.stack([_dot3(Nn[:, i], Nn[:, k]) for k in range(EDGE_PLANES)], 1) for i in range(EDGE_PLANES)], 1)
    out = e.max(1) > 0
    best = np.full(len(planes), np.inf, np.float32)
    tol = np.float32(1e-5 * cell)
    for i in range(EDGE_PLANES):  # faces
        ok = used[:, i] & (e[:, i] > 0)
        for j in range(EDGE_PLANES):
            if j != i:
                ok &= ~used[:, j] | (e0[:, j] - e0[:, i] * G[:, i, j] <= tol)
        best = np.where(ok, np.minimum(best, e[:, i]), best)
    for i, j in ((0, 1), (0, 2), (1, 2)):  # edge lines
        c = G[:, i, j]
        s2 = 1 - c * c
        good = used[:, i] & used[:, j] & (s2 > 1e-4)
        s2 = np.maximum(s2, np.float32(1e-4))
        ei, ej = np.where(good, e0[:, i], 0), np.where(good, e0[:, j], 0)
        a, b = (ei - c * ej) / s2, (ej - c * ei) / s2
        ok = good & (a > 0) & (b > 0)
        k = 3 - i - j
        ok &= ~used[:, k] | (e0[:, k] - a * G[:, i, k] - b * G[:, j, k] <= tol)
        line = np.sqrt(np.maximum(a * ei + b * ej, 0))
        best = np.where(ok, np.minimum(best, line), best)
    three = cnt == 3
    if three.any():  # the corner point
        v, det = _solve3(Nn[three].astype(np.float64), e0[three].astype(np.float64))
        inv = np.abs(det) > 1e-6
        vd = np.where(inv, np.sqrt(_dot3(v, v)), np.inf).astype(np.float32)
        best[three] = np.minimum(best[three], vd)
    d = np.where(out & np.isfinite(best), sgn * best, d)
    return d.astype(np.float32)


_NEIGH26 = np.array([o for o in _CORNERS[(_CORNERS < 3).all(1)] - 1 if o.any()], np.int64)  # z, then y, then x
_THROUGH = 0.03  # cells: a crease on a cell face runs through the cells on both sides (and the stored planes
# are a quantisation step, 0.016 cell, and a degree of normal off the true ones)
CREASE_SLACK = 0.25  # cells: how far outside its cell a cell's own fitted crease can sit (5-20% of them on the
# reference parts are past 0.03, none past 0.25)


def _cross(u, v):
    return np.stack([u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1], u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2],
                     u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]], 1)


def crease_through(planes: np.ndarray, margin: float = _THROUGH) -> np.ndarray:
    """Whether edge records' creases pass through their own cell (the cube +-0.5 cell round the centre, widened
    by ``margin`` cells): with 2 planes their line, with 3 any of the three rays from the corner (the part of each
    plane pair's line where the third plane is below zero for max, above for min). A record whose crease misses
    its cell is a face cell beside a crease, whose planes only sharpen the read. Code that wants the creases
    (dual contouring, F6) passes ``CREASE_SLACK``: a cell's own fit can put its crease that far outside."""
    return _crease_rays(planes, margin).any(1)


def _crease_rays(planes: np.ndarray, margin: float = _THROUGH) -> np.ndarray:
    """(m, 3) whether each plane pair's crease passes through the record's cell: pairs (1, 2), (0, 2), (0, 1),
    i.e. column k is the pair without plane k (2-plane records: column 2 only)."""
    pl = np.asarray(planes)
    cnt = pl[:, 0] & 3
    sg = np.where((pl[:, 0] >> 2) & 1, -1.0, 1.0)
    n = [oct_decode(pl[:, 1 + 3 * k:3 + 3 * k]).astype(np.float64) for k in range(EDGE_PLANES)]
    o = [(pl[:, 3 + 3 * k].astype(np.float64) - 128) / 127 * EDGE_RANGE for k in range(EDGE_PLANES)]
    lim = 0.5 + margin
    out = np.zeros((len(pl), 3), bool)
    for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        c = _dot3(n[i], n[j])
        den = 1 - c * c
        line = den > 1e-6
        den = np.where(line, den, 1.0)
        a, b = (o[i] - c * o[j]) / den, (o[j] - c * o[i]) / den
        p0 = a[:, None] * n[i] + b[:, None] * n[j]
        u = _cross(n[i], n[j])
        lo, hi = np.full(len(pl), -np.inf), np.full(len(pl), np.inf)
        for ax in range(3):
            ua, pa = u[:, ax], p0[:, ax]
            par = np.abs(ua) < 1e-12
            su = np.where(par, 1.0, ua)
            t1, t2 = (-lim - pa) / su, (lim - pa) / su
            lo = np.where(par, np.where(np.abs(pa) <= lim, lo, np.inf), np.maximum(lo, np.minimum(t1, t2)))
            hi = np.where(par, hi, np.minimum(hi, np.maximum(t1, t2)))
        g0, g1 = sg * (_dot3(n[k], p0) - o[k]), sg * _dot3(n[k], u)  # the third plane: g0 + t g1 <= 0
        par = np.abs(g1) < 1e-12
        tb = -g0 / np.where(par, 1.0, g1)
        three = cnt == 3
        lo = np.where(three & par & (g0 > margin), np.inf, np.where(three & ~par & (g1 < 0), np.maximum(lo, tb), lo))
        hi = np.where(three & ~par & (g1 > 0), np.minimum(hi, tb), hi)
        out[:, k] = line & ((k == 2) | three) & (lo <= hi)
    return out


_UNUSED_NORMAL = oct_encode(np.array([[1.0, 0.0, 0.0]]))[0]  # what find_edges writes in an unused plane slot


def _borrow_planes(store: BrickStore, ap: np.ndarray, ec: np.ndarray, ep: np.ndarray, eb: np.ndarray, samples,
                   per: int):
    """find_edges pass 3: a cell a crease runs through can miss its own planes (an edge near a cell face leaves
    only a sliver of one face inside the cell, which no sample lands on, so the samples show one plane or a
    wrong second one). Its neighbour holding the crease has them: each level-0 cell next to an edge cell
    (``ec`` sorted ids, ``ep`` planes, ``eb`` base cells), with or without surface, borrows a neighbour's planes
    moved to its own centre where the crease passes through it, or where they read it better than trilinear by
    half (a face cell beside a crease: its corners hold the distance round the edge, not to its own face), on
    its surface samples or on its 3^3 grid within half a cell of the surface. The planes must agree with its
    corners and fit its surface samples within 0.15 cell; the closest fit of all its neighbours wins (ties: the
    lowest neighbour cell id, then neighbour order). A corner's record where only one of its creases runs
    through the cell keeps that crease's two planes if they fit. Returns the new cells' ids and planes."""
    L = store.levels[0]
    cell = store.cell
    ekey = np.sort(morton(eb))
    t = (eb[:, None, :] + _NEIGH26[None]).reshape(-1, 3)
    src = np.repeat(np.arange(len(eb)), len(_NEIGH26))
    nb = np.tile(np.arange(len(_NEIGH26)), len(eb))
    bi = L.find(t >> 3)
    k = morton(np.maximum(t, 0))
    j = np.minimum(np.searchsorted(ekey, k), len(ekey) - 1)
    ok = (bi >= 0) & ~((ekey[j] == k) & (t >= 0).all(1))
    t, src, nb, bi = t[ok], src[ok], nb[ok], bi[ok]
    lc = t - L.coord[bi].astype(np.int64) * BRICK
    tid = bi * 512 + lc[:, 2] * 64 + lc[:, 1] * 8 + lc[:, 0]
    o = np.lexsort((nb, src, tid))
    t, src, nb, bi, lc, tid = t[o], src[o], nb[o], bi[o], lc[o], tid[o]
    first = np.nonzero(np.r_[True, tid[1:] != tid[:-1]])[0] if len(tid) else np.zeros(0, np.int64)
    group = np.cumsum(np.r_[True, tid[1:] != tid[:-1]]) - 1 if len(tid) else np.zeros(0, np.int64)
    cells, planes = [], []
    for s in range(0, len(first), per * 8):
        g = first[s:s + per * 8]
        base, gb, gl = t[g], bi[g], lc[g]
        vals = np.stack([store.dequantise(ap[gb, gl[:, 2] + dz, gl[:, 1] + dy, gl[:, 0] + dx], 0)
                         for dx, dy, dz in _CELL8], 1).astype(np.float64)
        ctr, P, _N, A, _M, Q, dq = samples(base, vals)
        e = np.nonzero((group >= s) & (group < s + len(g)))[0]  # this chunk's pairs
        r = group[e] - s  # their target row
        enc = ep[src[e]].copy()
        off = _NEIGH26[nb[e]].astype(np.float64)
        cnt = enc[:, 0] & 3
        qok = np.ones(len(e), bool)
        for c in range(EDGE_PLANES):
            nc = oct_decode(enc[:, 1 + 3 * c:3 + 3 * c]).astype(np.float64)
            oc = (enc[:, 3 + 3 * c].astype(np.float64) - 128) / 127 * EDGE_RANGE - _dot3(nc, off)
            q = np.round(oc / EDGE_RANGE * 127) + 128
            used = cnt > c
            qok &= ~used | ((q >= 1) & (q <= 255))
            enc[:, 3 + 3 * c] = np.where(used, np.clip(q, 1, 255), enc[:, 3 + 3 * c]).astype(np.uint8)
        tri = np.abs(store._sdf_level(P.reshape(-1, 3), 0, store.far())).reshape(P.shape[:2])
        ng = _seq_sum(A.astype(np.float64), 1)
        etri = _seq_sum(tri * A.astype(np.float64), 1) / np.maximum(ng, 1)
        ns = A.shape[1]
        rel = (P[r] - ctr[r][:, None]).reshape(-1, 3).astype(np.float32)
        gw = A[r].astype(np.float64)
        corner = (base[r][:, None, :] + _CELL8[None]).reshape(-1, 3)
        crel = (store.origin + corner * cell - np.repeat(ctr[r], 8, 0)).astype(np.float32)

        def judge(enc):
            """Each pair's error on the target's surface samples and whether the record fits the target: the
            crease runs through the cell, or (a face cell next to it, whose corners hold the distance round the
            edge rather than to its own face) the planes read it better than trilinear by half, on its surface
            samples or off the surface on its 3^3 grid within half a cell of the surface (where the normals come
            from: a face on a grid plane reads right on the surface and wrong just off it)."""
            a = np.abs(edge_distance(np.repeat(enc, ns, 0), rel, cell)).reshape(-1, ns)
            err = _seq_sum(a * gw, 1) / np.maximum(_seq_sum(gw, 1), 1)
            wst = (a * gw).max(1)
            cd = edge_distance(np.repeat(enc, 8, 0), crel, cell).reshape(-1, 8)
            better = ((ng[r] >= 3) & (err < 0.5 * etri[r])) | _better_off_surface(store, enc, Q[r], dq[r], ctr[r])
            return err, qok & (crease_through(enc) | better) & _corners_agree(cd, vals[r], cell) & (wst < 0.15 * cell)

        err, good = judge(enc)
        # a corner's record where only one of its creases runs through the cell (the corner is outside it)
        # becomes that crease's two planes, an edge record, where those fit
        rays = _crease_rays(enc)
        one = (cnt == 3) & (rays.sum(1) == 1)
        if one.any():
            k = np.argmax(rays, 1)  # the plane left out
            keep = np.stack([np.where(k == 0, 1, 0), np.where(k == 2, 1, 2)], 1)
            red = np.zeros_like(enc)
            red[:, 0] = 2 | (enc[:, 0] & 4)
            for c in range(2):
                red[:, 1 + 3 * c:4 + 3 * c] = enc[np.arange(len(enc))[:, None], 1 + 3 * keep[:, c:c + 1] + np.arange(3)]
            red[:, 7:9] = _UNUSED_NORMAL
            red[:, 9] = 128
            err2, good2 = judge(red)
            use = one & good2
            enc = np.where(use[:, None], red, enc)
            err, good = np.where(use, err2, err), good | use
        score = np.where(good, err, np.inf)
        o = np.lexsort((np.arange(len(e)), score, r))
        best = o[np.r_[True, r[o][1:] != r[o][:-1]]] if len(o) else o
        best = best[np.isfinite(score[best])]
        cells.append(tid[e[best]])
        planes.append(enc[best])
    if not cells:
        return np.zeros(0, np.int64), np.zeros((0, EDGE_BYTES), np.uint8)
    return np.concatenate(cells), np.concatenate(planes)


def _better_off_surface(store: BrickStore, enc: np.ndarray, Q: np.ndarray, dq: np.ndarray,
                        ctr: np.ndarray) -> np.ndarray:
    """Whether edge records ``enc`` read the source better than trilinear by half on their cells' 3^3 grids ``Q``
    (m, 27, 3; ``dq`` the source's distance there, ``ctr`` the cell centres), counting the points within half a
    cell of the surface (at least 3)."""
    cell = store.cell
    near = (np.abs(dq) < 0.5 * cell).astype(np.float64)
    tri = np.abs(store._sdf_level(Q.reshape(-1, 3), 0, store.far()).reshape(-1, 27) - dq)
    rel = (Q - ctr[:, None]).reshape(-1, 3).astype(np.float32)
    pl = np.abs(edge_distance(np.repeat(enc, 27, 0), rel, cell).reshape(-1, 27) - dq)
    return (_seq_sum(near, 1) >= 3) & (_seq_sum(pl * near, 1) < 0.5 * _seq_sum(tri * near, 1))


def _corners_agree(cd: np.ndarray, vals: np.ndarray, cell: float) -> np.ndarray:
    """Planes' corner distances ``cd`` (m, 8) against the stored ones: the same sign (where the stored one is
    0.1 cell or more from the surface) and, as a true distance, between the stored one less 0.2 cell and sqrt 3
    times it plus 0.2 cell (a source built with min/max reads up to sqrt 3 times low round its own edges)."""
    ac, av = np.abs(cd), np.abs(vals)
    return (((av < 0.1 * cell) | ((cd < 0) == (vals < 0))) & (ac > av - 0.2 * cell)
            & (ac < np.sqrt(3) * av + 0.2 * cell)).all(1)


def find_edges(store: BrickStore, distance, angle: float = EDGE_ANGLE, batch: int = 2_000_000,
               per: int = 2048, program: str | None = None, meshes=None, use_native: bool | None = None) -> int:
    """Find the level-0 cells a sharp edge or corner passes through and store planes for them (``Level.edge_cell``,
    ``Level.edge_planes``; read by ``edge_distance``). Hermite data from the source: surface points with normals
    from ``distance``'s gradient, at the crossings on each surface cell's 12 edges (all surface cells, to find
    candidates) and also projected from a 3^3 grid inside the cell (candidates: the cells next to one whose
    crossing normals differ by more than ``angle`` degrees, since an edge can cross a cell without touching its
    edges' crossings). The normals are grouped into 2 or 3 planes, combined by max (convex) or min (concave),
    whichever fits the points inside the cell better. Planes are kept only where they beat the trilinear read
    (on the surface points, or just off the surface on the cell's 3^3 grid), each has a clean sample, they fit
    within 0.15 cell and agree with the corner signs. A third pass gives the cells next to an edge cell that the
    fit missed a neighbour's planes (``_borrow_planes``): where its crease runs through them (an edge near a cell
    face, which no sample shows) or where they read better than trilinear (a face cell beside a crease). So a
    record means "read this cell by its planes"; ``crease_through`` tells crease cells from face cells. Returns
    the number of edge cells.

    With a field ``program`` the compiled core does it all (``brick_edges``: the same bits as this code sampling
    the program through ``sdf_eval``, which is why every sum here has a fixed order). Without one (a sculpted layer, a
    scan) it asks ``distance`` for the same batches, and only the sampling is Python's."""
    L = store.levels[0]
    L.edge_cell = np.zeros(0, np.uint32)
    L.edge_planes = np.zeros((0, EDGE_BYTES), np.uint8)
    store.edge_angle = float(angle)
    if len(L) >= 1 << 23:
        raise ValueError("edge cells need fewer than 2**23 level-0 bricks (32-bit cell ids)")
    if native.wants("brick_edges", use_native) and (program is not None or native.has("FIELD_PROGRAM")):
        from .layout import _top_grid

        core = native._core
        assert core is not None
        top0, dims = _top_grid(store)
        ask = {} if program is not None else {
            "distance": lambda p: np.ascontiguousarray(distance(p), np.float64).reshape(-1)}  # fmt: skip
        cid, planes = core.brick_edges(program or "", [np.ascontiguousarray(lv.coord, np.int32) for lv in store.levels],
                                       [np.ascontiguousarray(lv.sdf, np.uint8) for lv in store.levels],
                                       [float(x) for x in store.origin], float(store.cell), float(store.band),
                                       bool(store.dense_top), [int(x) for x in top0], [int(x) for x in dims],
                                       float(store.far()), edge_cos(angle), _COS10, int(batch), int(per), meshes, **ask)
        L.edge_cell, L.edge_planes = cid, planes
        return int(len(cid))
    cell = store.cell
    cos_t = edge_cos(angle)
    h = 0.01 * cell

    def dist(p):
        return np.concatenate([np.asarray(distance(p[s:s + batch]), np.float64) for s in range(0, len(p), batch)]) \
            if len(p) else np.zeros(0)

    def grad(p):
        m = len(p)
        ex, ey, ez = np.array([h, 0.0, 0.0]), np.array([0.0, h, 0.0]), np.array([0.0, 0.0, h])
        d = dist(np.concatenate([p + ex, p - ex, p + ey, p - ey, p + ez, p - ez]))
        g = np.stack([d[0:m] - d[m:2 * m], d[2 * m:3 * m] - d[3 * m:4 * m], d[4 * m:5 * m] - d[5 * m:]], 1)
        mag = np.sqrt(_dot3(g, g))
        return g / np.maximum(mag, 1e-30)[:, None], mag / (2 * h)

    def clean(mag):
        """Samples whose difference step did not straddle a crease (|grad| as the field's own, not blended:
        a right angle reads about 0.71 there). Their normals and offsets make the planes."""
        return mag >= 0.97 * (np.median(mag) if len(mag) else 1.0)

    def crossings(base, vals):
        """Surface points (m, 12, 3), normals and mask on each cell's 12 edges, projected onto the source."""
        va, vb = vals[:, _EDGES12[:, 0]], vals[:, _EDGES12[:, 1]]
        mask = (va < 0) != (vb < 0)
        t = np.where(mask, va / np.where(mask, va - vb, 1), 0)
        e0 = _CELL8[_EDGES12[:, 0]]
        loc = e0[None] + t[..., None] * (_CELL8[_EDGES12[:, 1]] - e0)[None]
        pts = store.origin + (base[:, None, :] + loc) * cell
        q = pts[mask]
        n, mag = grad(q)
        P, N = np.zeros(pts.shape), np.zeros(pts.shape)
        P[mask], N[mask] = q - dist(q)[:, None] * n, n
        K = np.zeros(mask.shape, bool)
        K[mask] = clean(mag)
        return P, N, mask, K

    def spread(N, M):
        """Index of a first normal, and each sample's cosine to it (2 where masked)."""
        n0 = N[np.arange(len(N)), np.argmax(M, 1)]
        return n0, np.where(M, _dot3(N, n0[:, None]), 2.0)

    # pass 1: every surface cell, its corner values and whether its crossing normals spread past the angle
    ap = store.apron(0)
    bidx, bases, cvals, feats = [], [], [], []
    for s in range(0, len(L), per):
        v = store.dequantise(ap[s:s + per], 0)  # (k, 9, 9, 9) [z, y, x]
        cv = np.stack([v[:, dz:dz + 8, dy:dy + 8, dx:dx + 8] for dx, dy, dz in _CELL8], -1)
        neg = cv < 0
        surf = neg.any(-1) & ~neg.all(-1)
        b, z, y, x = np.nonzero(surf)
        if not len(b):
            continue
        base = L.coord[s + b].astype(np.int64) * BRICK + np.stack([x, y, z], 1)
        vals = cv[surf].astype(np.float64)
        _, N, M, _K = crossings(base, vals)
        _, d0 = spread(N, M)
        bidx.append(s + b)
        bases.append(base)
        cvals.append(vals)
        feats.append(d0.min(1) < cos_t)
    if not bidx:
        return 0
    bi_all, base_all, val_all, feat = (np.concatenate(a) for a in (bidx, bases, cvals, feats))
    fkey = np.sort(morton(base_all[feat]))
    if not len(fkey):
        return 0
    near = np.zeros(len(base_all), bool)
    for off in _CORNERS[(_CORNERS < 3).all(1)] - 1:  # the 27 neighbours
        k = morton(np.maximum(base_all + off, 0))
        j = np.minimum(np.searchsorted(fkey, k), len(fkey) - 1)
        near |= fkey[j] == k
    cand = np.nonzero(near)[0]

    # pass 2: the candidates, with surface points inside the cell too
    g3 = np.array([(a, b, c) for c in (0.25, 0.5, 0.75) for b in (0.25, 0.5, 0.75) for a in (0.25, 0.5, 0.75)]) - 0.5

    def samples(base, vals):
        """Hermite samples of cells: centres, points, normals, every surface sample (A) and the clean ones (M);
        and the 3^3 grid inside each cell (Q) with the source's distance there (dq)."""
        ctr = store.origin + (base + 0.5) * cell
        m = len(base)
        P1, N1, M1, K1 = crossings(base, vals)
        tp = (ctr[:, None, :] + g3[None] * cell).reshape(-1, 3)
        tn, _mag = grad(tp)
        Q, dq = tp, dist(tp)  # the grid and the source's distance there
        tp = tp - dq[:, None] * tn
        good = (np.abs((tp - np.repeat(ctr, 27, 0)) / cell) <= 0.5).all(1) & (np.abs(dist(tp)) < 0.02 * cell)
        tn, mag = grad(tp)
        N = np.concatenate([N1, tn.reshape(m, 27, 3)], 1)
        P = np.concatenate([P1, tp.reshape(m, 27, 3)], 1)
        A = np.concatenate([M1, good.reshape(m, 27)], 1)  # every surface sample: what the planes are judged on
        M = A & np.concatenate([K1, clean(mag).reshape(m, 27)], 1)  # the clean ones: what they are made from
        # a point on an edge line reads a normal that turns round the line (outside a convex edge, inside a
        # concave one): clean only where the normal just inside and just outside the surface agree
        q = np.nonzero(M.reshape(-1))[0]
        if len(q):
            Pq, Nq = P.reshape(-1, 3)[q], N.reshape(-1, 3)[q]
            na, _ = grad(Pq + 0.05 * cell * Nq)
            nb, _ = grad(Pq - 0.05 * cell * Nq)
            Mf = M.reshape(-1)
            Mf[q] = _dot3(na, nb) > _COS10
            M = Mf.reshape(M.shape)
        return ctr, P, N, A, M, Q.reshape(m, 27, 3), dq.reshape(m, 27)

    cells, planes, found = [], [], []
    for s in range(0, len(cand), per * 8):
        sel = cand[s:s + per * 8]
        base, vals, bi = base_all[sel], val_all[sel], bi_all[sel]
        m = len(sel)
        ctr, P, N, A, M, Q, dq = samples(base, vals)
        n0, d0 = spread(N, A)  # an edge is found from every sample (one side may only have blended ones) ...
        i1 = np.argmin(d0, 1)
        ar = np.arange(m)
        f = np.nonzero(d0[ar, i1] < cos_t)[0]
        if not len(f):
            continue
        N, P, M, A, n0, d0, ctr, base, vals, bi, Q, dq = (N[f], P[f], M[f], A[f], n0[f], d0[f], ctr[f], base[f],
                                                          vals[f], bi[f], Q[f], dq[f])
        gw = A.astype(np.float64)
        ns = A.shape[1]
        ar = np.arange(len(f))
        n1 = N[ar, i1[f]]
        # ... but a third plane only from clean ones: a blended normal on a straight edge is not a corner
        far2 = np.where(M, np.maximum(d0, _dot3(N, n1[:, None])), 2.0)
        i2 = np.argmin(far2, 1)
        third = far2[ar, i2] < cos_t
        C = np.stack([n0, n1, N[ar, i2]], 1)
        for _ in range(2):  # group the normals around 2 or 3 centres
            sims = np.stack([_dot3(N, C[:, None, c]) for c in range(EDGE_PLANES)], -1)  # centres from clean members
            sims[:, :, 2] = np.where(third[:, None], sims[:, :, 2], -9)
            lab = np.argmax(sims, -1)
            for c in range(EDGE_PLANES):
                sn = _seq_sum(np.where((M & (lab == c))[..., None], N, 0.0), 1)
                ln = np.sqrt(_dot3(sn, sn))[:, None]
                C[:, c] = np.where(ln > 1e-12, sn / np.maximum(ln, 1e-30), C[:, c])
        cnt = np.where(third, 3, 2)
        ok = np.ones(len(f), bool)
        enc = np.zeros((len(f), EDGE_BYTES), np.uint8)
        enc[:, 0] = cnt
        for c in range(EDGE_PLANES):
            w = (M & (lab == c)).astype(np.float64)
            w = np.where((_seq_sum(w, 1) > 0)[:, None], w, (A & (lab == c)).astype(np.float64))
            ws = _seq_sum(w, 1)
            ok &= (_seq_sum((M & (lab == c)).astype(np.float64), 1) > 0) | (c >= cnt)  # a clean sample each
            o = _seq_sum(_dot3(P - ctr[:, None], C[:, None, c]) * w, 1) / np.maximum(ws, 1)
            enc[:, 1 + 3 * c:3 + 3 * c] = oct_encode(np.where((cnt > c)[:, None], C[:, c], [1.0, 0, 0]))
            enc[:, 3 + 3 * c] = np.clip(np.round(np.where(c < cnt, o, 0) / (EDGE_RANGE * cell) * 127) + 128, 1, 255)
        # max or min: whichever fits the surface points inside the cell; keep it only where it beats trilinear
        rel = (P - ctr[:, None]).reshape(-1, 3).astype(np.float32)
        ng = np.maximum(_seq_sum(gw, 1), 1)
        corner = (base[:, None, :] + _CELL8[None]).reshape(-1, 3)
        crel = (store.origin + corner * cell - np.repeat(ctr, 8, 0)).astype(np.float32)
        errs, worst, cds, score = [], [], [], []
        for op in (0, 1):  # max or min: the surface points decide, the corners' signs break a tie (a sliver of
            e = enc.copy()  # surface fits both)
            e[:, 0] |= op << 2
            a = np.abs(edge_distance(np.repeat(e, ns, 0), rel, cell)).reshape(-1, ns)
            errs.append(_seq_sum(a * gw, 1) / ng)
            worst.append((a * gw).max(1))
            cds.append(edge_distance(np.repeat(e, 8, 0), crel, cell).reshape(-1, 8))
            wrong = ((cds[-1] < 0) != (vals < 0)) & (np.abs(vals) >= 0.1 * cell)
            score.append(errs[-1] + wrong.sum(1) * cell)
        use_min = score[1] < score[0]
        enc[:, 0] |= use_min.astype(np.uint8) << 2
        err = np.where(use_min, errs[1], errs[0])
        wst = np.where(use_min, worst[1], worst[0])
        tri = np.abs(store._sdf_level(P.reshape(-1, 3), 0, store.far())).reshape(-1, ns)
        etri = _seq_sum(tri * gw, 1) / ng
        cd = np.where(use_min[:, None], cds[1], cds[0])
        agree = ((np.abs(vals) < 0.1 * cell) | ((cd < 0) == (vals < 0))).all(1)
        # off the surface too, against the corners' stored distances: the planes give a true distance, which a
        # source built with min/max (a bound, not a distance, round its own edges) may read up to sqrt 3 times low
        ac, av = np.abs(cd), np.abs(vals)
        agree &= ((ac > av - 0.2 * cell) & (ac < np.sqrt(3) * av + 0.2 * cell)).all(1)
        # better than trilinear on the surface samples, or just off the surface (an edge on a grid line: the
        # surface samples sit on cell faces, where trilinear is right, but its normals bend round the edge)
        better = (err < 0.5 * etri) | _better_off_surface(store, enc, Q, dq, ctr)
        keep = ok & agree & (_seq_sum(gw, 1) >= 3) & better & (wst < 0.15 * cell)
        if keep.any():
            lc = base[keep] - L.coord[bi[keep]].astype(np.int64) * BRICK
            cells.append(bi[keep] * 512 + lc[:, 2] * 64 + lc[:, 1] * 8 + lc[:, 0])
            planes.append(enc[keep])
            found.append(base[keep])
    if cells:
        ec, ep, eb = np.concatenate(cells), np.concatenate(planes), np.concatenate(found)
        o = np.argsort(ec)
        c3, p3 = _borrow_planes(store, ap, ec[o], ep[o], eb[o], samples, per)
        cells.append(c3)
        planes.append(p3)
    if cells:
        cid = np.concatenate(cells)
        order = np.argsort(cid)
        L.edge_cell = cid[order].astype(np.uint32)
        L.edge_planes = np.concatenate(planes)[order]
    return int(len(L.edge_cell))


def _levels_from_coords(coords: np.ndarray, levels: int) -> list[Level]:
    """Sparse levels holding ``coords`` at level 0 and their parents above (no shape)."""
    out = []
    c = np.asarray(coords, np.int64).reshape(-1, 3)
    for _lv in range(levels):
        c = np.unique(c, axis=0)
        out.append(Level(c[np.argsort(morton(c), kind="stable")], None))
        c = c >> 1
    return out


# -- disk -------------------------------------------------------------------------------------------------------------
def _write(path: Path, a: np.ndarray, dtype: str) -> None:
    with open(path, "wb") as f:
        f.write(np.ascontiguousarray(a, dtype).tobytes())


def save(store: BrickStore, folder: str | Path) -> Path:
    """Write ``store`` as an ``orrunfx.stream/1`` folder (meta.json last). Layers go to ``layers/NN-name/``,
    referenced stores to ``refs/NN/`` (each saved once). Channel names become file names, so they may not hold
    a path separator or start with a dot."""
    folder = Path(folder)
    for name in (*store.tile_channels, *store.voxel_channels):
        if not name or "/" in name or "\\" in name or name.startswith(".") or "\0" in name:
            raise ValueError(f"channel name {name!r} can't be a file name (no '/', '\\' or leading '.')")
    target = folder.resolve()
    for src in _folders(store):  # its arrays may be memory maps of the files we would delete
        if src == target or target in src.parents:
            raise ValueError(f"{folder}: the store (or a layer or reference of it) is read from there; save elsewhere")
    if folder.exists() and any(folder.iterdir()):
        try:
            old = json.loads((folder / "meta.json").read_text())
        except (OSError, ValueError):
            old = {}
        if old.get("kind") != KIND:  # never wipe a folder that isn't a brick store
            raise FileExistsError(f"{folder} exists and is not a brick store")
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tiles_meta = {k: c.meta() for k, c in store.tile_channels.items()}
    for lv, L in enumerate(store.levels):
        _write(folder / f"L{lv}.coord.i32", L.coord, "<i4")
        _write(folder / f"L{lv}.key.u64", L.key, "<u8")
        if L.sdf is not None:
            _write(folder / f"L{lv}.sdf.u8", np.asarray(L.sdf), "<u1")
        if store.tile_channels:
            _write(folder / f"L{lv}.facing.u8", L.facing, "<u1")
            _write(folder / f"L{lv}.tile_first.u32", L.tile_first, "<u4")
        for name in store.tile_channels:
            _write(folder / f"L{lv}.{name}.{store.tile_channels[name].codec}", np.asarray(L.tiles[name]), "<u1")
        for name, ch in store.voxel_channels.items():
            _write(folder / f"L{lv}.{name}.{ch.dtype}", np.asarray(L.voxels[name]), _DT[ch.dtype])
        if len(L.edge_cell):
            _write(folder / f"L{lv}.edge_cell.u32", L.edge_cell, "<u4")
            _write(folder / f"L{lv}.edge_planes.u8", np.asarray(L.edge_planes), "<u1")
    layers = []
    for i, ly in enumerate(store.layers):
        sub = f"layers/{i:02d}-{_safe(ly.name)}"
        save(ly.store, folder / sub)
        layers.append({**ly.meta(), "path": sub})
    refs = []
    for i, ref in enumerate(store.refs):
        sub = f"refs/{i:02d}"
        save(ref, folder / sub)
        refs.append(sub)
    store._pad_instances()
    heroes = int((store.inst_priority > 0).sum())
    if len(store.inst_ref):
        _write(folder / "instances.f32", store.inst_xf.reshape(-1, 12), "<f4")
        _write(folder / "instances.ref.u32", store.inst_ref, "<u4")
    if heroes:
        _write(folder / "instances.priority.u8", store.inst_priority, "<u1")
        _write(folder / "instances.cover.f32", store.inst_cover.reshape(-1, 6), "<f4")
        _write(folder / "instances.band.f32", store.inst_band, "<f4")
    lo, hi = store.bounds()
    # the oldest version that reads it: 2 only for hero instances or the half-float skin codecs (bc6h, f16)
    v2 = heroes or bool(store.recipe) or any(c.codec in BC.FLOAT_CODECS or c.encoding == "recipe"
                                             for c in store.tile_channels.values()) or \
        any(json.loads((folder / sub / "meta.json").read_text())["version"] >= 2
            for sub in refs + [ly["path"] for ly in layers])
    meta = {"format": FORMAT, "kind": KIND, "version": 2 if v2 else 1, "name": store.name, "brick": BRICK,
            "cell": store.cell, "origin": [float(x) for x in store.origin], "band": store.band,
            "lipschitz": store.lipschitz, "dense_top": store.dense_top, "top": list(store.top),
            "top0": list(store.top0),
            "levels": len(store.levels), "level_bricks": [len(L) for L in store.levels],
            "level_tiles": [L.ntiles for L in store.levels],
            "level_edges": [int(len(L.edge_cell)) for L in store.levels],
            "edges": {"angle_deg": store.edge_angle, "planes": EDGE_PLANES, "bytes": EDGE_BYTES,
                      "offset_cells": EDGE_RANGE},
            "shape": bool(store.levels and store.levels[0].sdf is not None),
            "bounds": [[float(x) for x in lo], [float(x) for x in hi]],
            "facings": ["+x", "-x", "+y", "-y", "+z", "-z"], "tile_axes": [[1, 2], [0, 2], [0, 1]],
            "tile_channels": tiles_meta, "voxel_channels": {k: c.meta() for k, c in store.voxel_channels.items()},
            "layers": layers, "refs": refs, "instances": int(len(store.inst_ref)), "hero_instances": heroes}
    if store.ground is not None:
        meta["ground"] = store.ground.meta()
    if store.recipe:
        meta["recipe"] = recipe_meta(store.recipe)
    tmp = folder / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, folder / "meta.json")
    store.folder = folder
    return folder


def _folders(store: BrickStore) -> list[Path]:
    out = [Path(store.folder).resolve()] if store.folder is not None else []
    for ly in store.layers:
        out += _folders(ly.store)
    for ref in store.refs:
        out += _folders(ref)
    return out


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)[:40] or "layer"


def _map(path: Path, dtype: str, shape: tuple):
    if not shape[0]:
        return np.zeros(shape, dtype)
    return np.memmap(path, dtype=dtype, mode="r", shape=shape)


def open_store(folder: str | Path) -> BrickStore:
    """Map a saved brick store (its arrays stay on disk until read)."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    if meta.get("format") != FORMAT or meta.get("kind") != KIND:
        raise ValueError(f"{folder}: not an {FORMAT} brick store")
    if meta.get("version", 1) > VERSION:
        raise ValueError(f"{folder}: brick store version {meta['version']} is newer than this reader ({VERSION})")
    tch = {k: TileChannel(k, v["codec"], v["r"], v["encoding"], tuple(v["default"]),
                          tuple(v["scale"]) if "scale" in v else None, tuple(v["offset"]) if "offset" in v else None)
           for k, v in meta["tile_channels"].items()}
    vch = {k: VoxelChannel(k, v["dtype"], v["width"], v["rate"], v["lo"], v["hi"], v["default"])
           for k, v in meta["voxel_channels"].items()}
    levels = []
    for lv in range(meta["levels"]):
        n = meta["level_bricks"][lv]
        t = meta["level_tiles"][lv]
        coord = np.fromfile(folder / f"L{lv}.coord.i32", "<i4").reshape(n, 3) if n else np.zeros((0, 3), np.int32)
        sdf = _map(folder / f"L{lv}.sdf.u8", "<u1", (n, 512)) if meta["shape"] else None
        facing = tile_first = None
        if tch:
            facing = np.fromfile(folder / f"L{lv}.facing.u8", "<u1")
            tile_first = np.fromfile(folder / f"L{lv}.tile_first.u32", "<u4")
        tiles = {k: _map(folder / f"L{lv}.{k}.{c.codec}", "<u1", (t * (c.r // 4) ** 2, BC.CODECS[c.codec][0]))
                 for k, c in tch.items()}
        vox = {k: _map(folder / f"L{lv}.{k}.{c.dtype}", _DT[c.dtype], (n, c.side ** 3, c.width)) for k, c in vch.items()}
        lvl = Level(coord, sdf, facing, tile_first, tiles, vox)
        ne = meta.get("level_edges", [0] * meta["levels"])[lv]
        if ne:
            lvl.edge_cell = np.fromfile(folder / f"L{lv}.edge_cell.u32", "<u4")
            lvl.edge_planes = _map(folder / f"L{lv}.edge_planes.u8", "<u1", (ne, EDGE_BYTES))
        levels.append(lvl)
    st = BrickStore(np.asarray(meta["origin"], np.float64), float(meta["cell"]), levels, band=float(meta["band"]),
                    lipschitz=float(meta["lipschitz"]), dense_top=bool(meta["dense_top"]), top=tuple(meta["top"]),
                    top0=tuple(meta.get("top0", (0, 0, 0))), tile_channels=tch, voxel_channels=vch,
                    name=meta.get("name", ""), folder=folder, recipe=recipe_from_meta(meta.get("recipe")),
                    edge_angle=meta.get("edges", {}).get("angle_deg"))
    if "ground" in meta:
        from ..fields.ground import Surface

        st.ground = Surface.from_meta(meta["ground"])
    for m in meta["layers"]:
        if m["op"] not in OPS:
            raise ValueError(f"{folder}: layer op {m['op']!r} is newer than this reader")
    st.layers = [Layer(m["name"], m["op"], open_store(folder / m["path"]), m["blend"], m["radius"], m["opacity"],
                       m["enabled"], dict(m.get("tags", {})), m.get("bind")) for m in meta["layers"]]
    st.refs = [open_store(folder / r) for r in meta["refs"]]
    if meta["instances"]:
        st.inst_xf = np.fromfile(folder / "instances.f32", "<f4").reshape(-1, 3, 4)
        st.inst_ref = np.fromfile(folder / "instances.ref.u32", "<u4")
        st._pad_instances()
    if meta.get("hero_instances"):
        st.inst_priority = np.fromfile(folder / "instances.priority.u8", "<u1")
        st.inst_cover = np.fromfile(folder / "instances.cover.f32", "<f4").reshape(-1, 2, 3)
        st.inst_band = np.fromfile(folder / "instances.band.f32", "<f4")
    return st


def recipe_meta(rec: dict) -> dict:
    """The store's C2 recipe extras as JSON (docs/UNIFIED_FIELD.md, "Skin and detail-recipe tile channels")."""
    out = {}
    if rec.get("singular") is not None and len(rec["singular"]):
        out["singular"] = np.asarray(rec["singular"], np.float64).reshape(-1, 7).tolist()
    cr = rec.get("creases")
    if cr is not None and len(cr["points"]):
        out["creases"] = {"points": np.asarray(cr["points"], np.float64).reshape(-1, 3).tolist(),
                          "depth_mm": np.asarray(cr["depth_mm"], np.float64).tolist(),
                          "width_mm": np.asarray(cr["width_mm"], np.float64).tolist(),
                          "start": np.asarray(cr["start"], np.int64).tolist()}
    return out


def recipe_from_meta(m: dict | None) -> dict:
    if not m:
        return {}
    out = {}
    if m.get("singular"):
        out["singular"] = np.asarray(m["singular"], np.float64).reshape(-1, 7)
    if m.get("creases"):
        c = m["creases"]
        out["creases"] = {"points": np.asarray(c["points"], np.float64).reshape(-1, 3),
                          "depth_mm": np.asarray(c["depth_mm"], np.float64),
                          "width_mm": np.asarray(c["width_mm"], np.float64),
                          "start": np.asarray(c["start"], np.int64)}
    return out


def folder_bytes(folder: str | Path) -> int:
    return int(sum(f.stat().st_size for f in Path(folder).rglob("*") if f.is_file()))
