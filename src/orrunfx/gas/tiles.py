# SPDX-License-Identifier: GPL-3.0-or-later
"""Host side of the sparse tiled gas grid, shared by the gas engine (``gas.vk``) and the
microsolver nodes' Warp grid (``grid.TileGrid``): which 8 x 8 x 8 tiles are active, which slot each one holds, and the device index of them: a hash of
the active tiles' coordinates and a table of each slot's 26 neighbours (docs/SPARSE_SOLVERS.md "Gas tile index").
No GPU code in here; an engine subclass keeps the fields and implements the hooks ``_grow_fields``,
``_zero_slots`` and ``_upload``. See ``grid.py`` for the layout.
"""

from __future__ import annotations

import numpy as np

TILE = 8
TILE_VOXELS = TILE**3
BLOCK = 16  # tiles per block side (an OpenVDB lower internal node)
BLOCK_TILES = BLOCK**3

# Voxel kinds for the pressure solve
AIR = 0  # outside the active region or open domain side: pressure 0 (smoke leaves freely)
FLUID = 1  # an unknown of the pressure solve
SOLID = 2  # inside a collider or a closed domain wall: no flow through its faces

# closed domain sides, as bits of ``closed``
LO_X, HI_X, LO_Y, HI_Y, LO_Z, HI_Z = 1, 2, 4, 8, 16, 32

# Tiles are keyed by their signed coordinates packed into one int64, 21 bits an axis (a million tiles each way of
# the origin): sorted keys run x-major, the same order as C order over a box, so slot order stays repeatable.
KEY_BIAS = 1 << 20
KEY_MASK = (1 << 21) - 1


def tile_keys(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, np.int64).reshape(-1, 3) + KEY_BIAS
    return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]


def key_tiles(k: np.ndarray) -> np.ndarray:
    k = np.asarray(k, np.int64).reshape(-1)
    return np.stack([(k >> 42) & KEY_MASK, (k >> 21) & KEY_MASK, k & KEY_MASK], 1) - KEY_BIAS



def span(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lowest and highest of each column of ``(n, 3)`` (a column at a time: several times faster than ``min(0)``)."""
    return np.array([c[:, a].min() for a in range(3)]), np.array([c[:, a].max() for a in range(3)])


def unique_tiles(c: np.ndarray, grow: int = 0) -> np.ndarray:
    """The tiles of ``c`` ``(n, 3)`` once each in key order (x-major), grown ``grow`` times by their 26 neighbours.
    Marks them in the box they span; far-flung tiles, whose box would be mostly empty, are sorted by key instead."""
    c = np.asarray(c, np.int64).reshape(-1, 3)
    if not len(c):
        return c
    lo, hi = span(c)
    lo = lo - grow
    dim = hi + grow + 1 - lo
    if float(dim[0]) * float(dim[1]) * float(dim[2]) > 65536 + 64 * len(c):
        for _ in range(grow):
            c = key_tiles(np.unique(tile_keys((c[:, None, :] + OFFSETS[None]).reshape(-1, 3))))
        return key_tiles(np.unique(tile_keys(c)))
    m = np.zeros(dim, bool)
    q = c - lo
    m[q[:, 0], q[:, 1], q[:, 2]] = True
    for _ in range(grow):
        for axis in range(3):
            a = np.moveaxis(m, axis, 0)
            was = a.copy()
            a[1:] |= was[:-1]
            a[:-1] |= was[1:]
    return np.stack(np.unravel_index(np.flatnonzero(m), m.shape), 1) + lo


# Device tile index. Hash: open addressing with linear probing, ``hcap`` entries of 4 ints (tile x, y, z, slot;
# slot -1 = empty), load at most 1/2. Neighbour table: 27 ints per slot, the slots of the tiles at offsets
# (dx, dy, dz) in -1..1 at position (dx + 1) * 9 + (dy + 1) * 3 + dz + 1 (13 = the tile itself), -1 where that
# tile is inactive or outside the domain.
NBR = 27
HASH_MIN = 64
_HK = (0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x2C1B3C6D)
OFFSETS = np.stack(np.meshgrid(*([np.arange(-1, 2)] * 3), indexing="ij"), -1).reshape(-1, 3)  # (27, 3), NBR order


def tile_hash(c: np.ndarray) -> np.ndarray:
    """Hash of tile coordinates ``(n, 3)`` (uint32; mask with ``hcap - 1``). gas.slang ``tile_hash`` and
    grid.py ``tile_hash`` are its twins: change all three together."""
    c = np.asarray(c).astype(np.int64).astype(np.uint32)
    with np.errstate(over="ignore"):
        h = c[:, 0] * np.uint32(_HK[0]) + c[:, 1] * np.uint32(_HK[1]) + c[:, 2] * np.uint32(_HK[2])
        h ^= h >> np.uint32(15)
        h *= np.uint32(_HK[3])
        h ^= h >> np.uint32(12)
    return h


def build_hash(coords: np.ndarray, slots: np.ndarray, hcap: int) -> np.ndarray:
    """Open-addressing table (hcap, 4) of the tiles ``coords`` -> ``slots``. Keys are placed in the order given
    (a key that meets a taken entry steps on; of keys that want the same free entry in one round, the earlier
    wins), so the same tiles in the same order always give the same table."""
    table = np.full((hcap, 4), -1, np.int32)
    n = len(coords)
    if not n:
        return table
    mask = hcap - 1
    pos = (tile_hash(coords) & np.uint32(mask)).astype(np.int64)
    pending = np.arange(n)
    for _ in range(hcap):
        p = pos[pending]
        free = table[p, 3] < 0
        cand, cp = pending[free], p[free]
        placed = np.zeros(len(pending), bool)
        if len(cand):
            uniq, first = np.unique(cp, return_index=True)
            win = cand[first]
            table[uniq, :3] = coords[win]
            table[uniq, 3] = slots[win]
            placed[np.searchsorted(pending, win)] = True
        pending = pending[~placed]
        if not len(pending):
            return table
        pos[pending] = (pos[pending] + 1) & mask
    raise RuntimeError("tile hash full")


def hash_lookup(table: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Slots of tiles ``coords`` in a ``build_hash`` table, -1 when absent (host twin of the kernels' probe)."""
    coords = np.asarray(coords, np.int64).reshape(-1, 3)
    mask = len(table) - 1
    pos = (tile_hash(coords) & np.uint32(mask)).astype(np.int64)
    out = np.full(len(coords), -1, np.int64)
    todo = np.arange(len(coords))
    for _ in range(len(table)):
        e = table[pos[todo]]
        hit = (e[:, 3] >= 0) & np.all(e[:, :3] == coords[todo], axis=1)
        out[todo[hit]] = e[hit, 3]
        todo = todo[~hit & (e[:, 3] >= 0)]
        if not len(todo):
            break
        pos[todo] = (pos[todo] + 1) & mask
    return out


class HostTiles:
    """Tile bookkeeping (no fields: an engine subclass holds them). The domain has no box: ``lo``/``hi`` place the
    origin and the closed sides, which are walls (planes) at ``lo`` and ``hi``; along an open side tiles grow as far
    as the gas goes, to negative coordinates too (docs/plans/sims-cache-boxless.md). ``shape``/``tiles_shape`` are
    the voxels and tiles between ``lo`` and ``hi`` (the dense helpers for tests and the multigrid depth use them)."""

    def __init__(self, lo, hi, dx: float, capacity: int = 64, closed: int = 0, wind=(0.0, 0.0, 0.0)):
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)
        if dx <= 0 or np.any(hi <= lo):
            raise ValueError("grid needs dx > 0 and hi > lo on every axis")
        self.dx = float(dx)
        self.origin = lo
        self.shape = tuple(int(n) for n in np.maximum(1, np.ceil((hi - lo) / dx - 1e-6)).astype(int))  # voxels
        self.tiles_shape = tuple((n + TILE - 1) // TILE for n in self.shape)
        self.closed = int(closed)
        self.wind = tuple(float(x) for x in wind)
        self.blocks_shape = tuple((n + BLOCK - 1) // BLOCK for n in self.tiles_shape)
        self._top: dict[tuple[int, int, int], int] = {}  # block coordinates -> row of _leaf (hashed: no box)
        self._leaf = np.zeros((0, BLOCK_TILES), dtype=np.int32)  # per block: slot of each tile, or -1
        self._block_free: list[int] = []
        self._lin = np.zeros(0, dtype=np.int64)  # active tiles as keys (tile_keys), sorted (x-major)
        self._coord = np.zeros((0, 3), dtype=np.int32)
        self._free: list[int] = []
        self._active = np.zeros(0, dtype=np.int32)
        self._hash = np.full((HASH_MIN, 4), -1, np.int32)  # device index, see NBR / build_hash
        self._nbr = np.zeros((0, NBR), np.int32)
        self.capacity = 0
        self._grow(max(1, int(capacity)))
        self._upload(True)

    # -- engine hooks ------------------------------------------------------
    def _grow_fields(self, old: int, capacity: int) -> None:
        raise NotImplementedError

    def _zero_slots(self, slots: np.ndarray) -> None:
        raise NotImplementedError

    def _upload(self, changed: bool = True) -> None:
        raise NotImplementedError

    # -- sizes -------------------------------------------------------------
    @property
    def n_active(self) -> int:
        return int(len(self._active))

    @property
    def voxels(self) -> int:
        """Active voxels."""
        return self.n_active * TILE_VOXELS

    @property
    def threads(self) -> int:
        return self.voxels

    def world_to_voxel(self, p) -> np.ndarray:
        return (np.asarray(p, dtype=np.float64) - self.origin) / self.dx

    def tiles_in_box(self, lo, hi, pad: int = 0) -> np.ndarray:
        """Tile coordinates (n, 3) touching the world box ``lo``..``hi``, grown by ``pad`` tiles."""
        a = np.floor(self.world_to_voxel(lo) / TILE).astype(int) - pad
        b = np.floor(self.world_to_voxel(hi) / TILE).astype(int) + pad
        a, b = self.clip_tiles(a, b)
        if np.any(b < a):
            return np.zeros((0, 3), dtype=np.int32)
        axes = [np.arange(a[d], b[d] + 1) for d in range(3)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype(np.int32)

    def closed_lo(self) -> np.ndarray:
        return np.array([bool(self.closed & (1 << (2 * a))) for a in range(3)])

    def closed_hi(self) -> np.ndarray:
        return np.array([bool(self.closed & (2 << (2 * a))) for a in range(3)])

    def clip_tiles(self, a, b):
        """Tile ranges a..b cut at the closed sides (open sides have no end)."""
        a = np.where(self.closed_lo(), np.maximum(a, 0), a)
        b = np.where(self.closed_hi(), np.minimum(b, np.array(self.tiles_shape) - 1), b)
        return a, b

    def inside(self, c: np.ndarray) -> np.ndarray:
        """Which tiles ``(n, 3)`` lie on the gas side of every closed side."""
        c = np.asarray(c, np.int64).reshape(-1, 3)
        ok = np.ones(len(c), bool)
        lo, hi = self.closed_lo(), self.closed_hi()
        for a in range(3):
            if lo[a]:
                ok &= c[:, a] >= 0
            if hi[a]:
                ok &= c[:, a] < self.tiles_shape[a]
        return ok

    def active_tiles(self) -> np.ndarray:
        """Coordinates of the active tiles, in slot-list order."""
        return self._coord[self._active].copy()

    def active_mask(self) -> np.ndarray:
        """Dense bool mask over every tile of the domain (tests and small grids only)."""
        m = np.zeros(self.tiles_shape, dtype=bool)
        t = key_tiles(self._lin)
        t = t[((t >= 0) & (t < np.array(self.tiles_shape))).all(1)]
        if len(t):
            m[tuple(t.T)] = True
        return m

    def _lin_of(self, coords: np.ndarray) -> np.ndarray:
        return tile_keys(coords)

    def _rows(self, bc: np.ndarray) -> np.ndarray:
        """Row of _leaf of each block ``(n, 3)``, -1 where the block holds no active tile."""
        bc = np.asarray(bc, np.int64).reshape(-1, 3)
        if not len(bc) or not self._top:
            return np.full(len(bc), -1, np.int32)
        top = self._top
        lo, hi = span(bc)
        dim = hi + 1 - lo
        if float(dim[0]) * float(dim[1]) * float(dim[2]) <= 4096:  # the usual case: a small box of blocks
            table = np.full(dim, -1, np.int32)
            for at, row in top.items():
                q = np.array(at) - lo
                if (q >= 0).all() and (q < dim).all():
                    table[tuple(q)] = row
            q = bc - lo
            return table[q[:, 0], q[:, 1], q[:, 2]]
        keys, inv = np.unique(tile_keys(bc), return_inverse=True)
        got = np.array([top.get(tuple(int(v) for v in t), -1) for t in key_tiles(keys)], np.int32)
        return got[inv.reshape(-1)]

    def slot_at(self, tx: int, ty: int, tz: int) -> int:
        """Slot of tile (tx, ty, tz), or -1 when it is not active."""
        b = self._top.get((tx // BLOCK, ty // BLOCK, tz // BLOCK), -1)
        if b < 0:
            return -1
        return int(self._leaf[b, (tx % BLOCK) * 256 + (ty % BLOCK) * 16 + tz % BLOCK])

    def index_bytes(self) -> int:
        """Host memory of the tile index (map, blocks, coordinates)."""
        return int(48 * len(self._top) + self._leaf.nbytes + self._lin.nbytes + self._coord.nbytes) + self.device_index_bytes()

    def device_index_bytes(self) -> int:
        """Memory of the index the kernels read (hash, neighbour table, slot coordinates, active list): it grows
        with the active tiles, not with the space between them."""
        return int(self._hash.nbytes + self._nbr.nbytes + self._coord.nbytes + 4 * max(1, self.n_active))

    @property
    def hcap(self) -> int:
        return len(self._hash)

    def slots_of(self, coords) -> np.ndarray:
        """Slot of each tile ``(n, 3)``, -1 when it is inactive or behind a closed side."""
        c = np.asarray(coords, np.int64).reshape(-1, 3)
        out = np.full(len(c), -1, np.int32)
        inside = self.inside(c)
        if inside.any():
            ci = c[inside]
            b = self._rows(ci // BLOCK)
            got = np.full(len(ci), -1, np.int32)
            has = b >= 0  # a tile in a block with no active tile is inactive (and _leaf has no row for it)
            got[has] = self._leaf_get(ci[has])
            out[inside] = got
        return out

    def reindex(self) -> None:
        """Make the block map and the free lists again from the slot arrays: a checkpoint keeps arrays, not these."""
        at, loc = np.nonzero(self._leaf >= 0)
        blocks = self._coord[self._leaf[at, loc]].astype(np.int64) // BLOCK
        rows, first = np.unique(at, return_index=True)
        self._top = {(int(x), int(y), int(z)): int(row) for row, (x, y, z) in zip(rows, blocks[first], strict=True)}
        self._block_free = sorted(set(range(len(self._leaf))) - set(rows.tolist()), reverse=True)
        self._free = sorted(set(range(self.capacity)) - set(self._active.tolist()), reverse=True)

    # -- topology ----------------------------------------------------------
    def _grow(self, capacity: int) -> None:
        old = self.capacity
        if capacity <= old:
            return
        coord = np.zeros((capacity, 3), dtype=np.int32)
        coord[:old] = self._coord
        self._coord = coord
        nbr = np.full((capacity, NBR), -1, np.int32)
        nbr[:old] = self._nbr
        self._nbr = nbr
        self._free = sorted(set(self._free) | set(range(old, capacity)), reverse=True)  # pop() gives lowest
        self._grow_fields(old, capacity)
        self.capacity = capacity

    def set_tiles(self, wanted: np.ndarray) -> dict:
        """Make exactly the wanted tiles active: a bool mask over ``tiles_shape`` (small grids, tests) or tile
        coordinates ``(n, 3)`` (any size; what the solver passes).

        Tiles that stay keep their values; new tiles start at zero. Returns counts of added and removed
        tiles. Slot order is the tiles' order (x-major, C order over a box), so a run is repeatable."""
        wanted = np.asarray(wanted)
        if wanted.dtype == bool:
            if wanted.shape != self.tiles_shape:
                raise ValueError(f"wanted mask is {wanted.shape}, grid has {self.tiles_shape} tiles")
            lin = np.unique(self._lin_of(np.argwhere(wanted)))
        else:
            c = wanted.reshape(-1, 3).astype(np.int64)
            if len(c) and not self.inside(c).all():
                raise ValueError("wanted tile behind a closed side of the domain")
            if len(c) and (np.abs(c) >= KEY_BIAS).any():
                raise ValueError("wanted tile too far from the domain's origin")
            lin = np.unique(self._lin_of(c)) if len(c) else np.zeros(0, np.int64)
        cur = self._lin
        removed = np.setdiff1d(cur, lin, assume_unique=True)
        added = np.setdiff1d(lin, cur, assume_unique=True)
        if not len(removed) and not len(added):
            return {"added": 0, "removed": 0, "active": self.n_active}
        rc = key_tiles(removed) if len(removed) else np.zeros((0, 3), np.int64)
        freed = self._leaf_put(rc, -1)
        if len(freed):
            self._zero_slots(freed.astype(np.int32))
        self._free = sorted(set(self._free) | set(freed.tolist()), reverse=True)
        need = len(lin)
        if need > self.capacity:
            self._grow(max(need, int(self.capacity * 1.5) + 8))
        if len(added):
            slots = np.array([self._free.pop() for _ in range(len(added))], dtype=np.int32)  # lowest first
            ac = key_tiles(added)
            self._coord[slots] = ac
            self._leaf_put(ac, slots)
        self._lin = lin
        wc = key_tiles(lin) if len(lin) else np.zeros((0, 3), np.int64)
        self._active = self._leaf_get(wc).astype(np.int32)  # x-major (C order over a box): repeatable
        self._update_index(wc, rc, ac if len(added) else np.zeros((0, 3), np.int64), freed)
        self._upload(True)
        return {"added": int(len(added)), "removed": int(len(removed)), "active": self.n_active}

    def _leaf_get(self, c: np.ndarray) -> np.ndarray:
        if not len(c):
            return np.zeros(0, np.int32)
        b = self._rows(c // BLOCK)
        return self._leaf[b, (c[:, 0] % BLOCK) * 256 + (c[:, 1] % BLOCK) * 16 + c[:, 2] % BLOCK]

    def _leaf_put(self, c: np.ndarray, slots) -> np.ndarray:
        """Write slots (or -1, freeing) for tiles ``c``; blocks are made and dropped as needed. Returns the
        slots that were there before."""
        if not len(c):
            return np.zeros(0, np.int32)
        bc = c // BLOCK
        b = self._rows(bc)
        new = unique_tiles(bc[b < 0])
        for blk in new:  # one per newly touched block (128 voxels a side), not per tile
            k = self._block_free.pop() if self._block_free else len(self._leaf)
            if k == len(self._leaf):
                self._leaf = np.concatenate([self._leaf, np.full((max(4, len(self._leaf)), BLOCK_TILES), -1, np.int32)])
                self._block_free = sorted(range(k + 1, len(self._leaf)), reverse=True)
            self._top[int(blk[0]), int(blk[1]), int(blk[2])] = k
        b = self._rows(bc)
        loc = (c[:, 0] % BLOCK) * 256 + (c[:, 1] % BLOCK) * 16 + c[:, 2] % BLOCK
        old = self._leaf[b, loc].copy()
        self._leaf[b, loc] = slots
        if isinstance(slots, (int, np.integer)) and slots < 0:  # drop blocks left empty
            for k in np.unique(b):
                if (self._leaf[k] < 0).all():
                    self._top.pop(tuple(int(v) for v in bc[b == k][0]), None)
                    self._block_free.append(int(k))
            self._block_free.sort(reverse=True)
        return old

    def _update_index(self, active, removed, added, freed) -> None:
        """Device index after a tile change: the hash is rebuilt in domain order (a few ms for 10k tiles, and the
        same table every run); neighbour rows change only for the added tiles and the active tiles next to an
        added or removed one."""
        n = len(active)
        hcap = self.hcap
        while hcap < 2 * n:
            hcap *= 2
        while hcap > HASH_MIN and hcap >= 8 * max(n, 1):  # shrink after a big plume dies down
            hcap //= 2
        self._hash = build_hash(np.asarray(active, np.int64), self._active, hcap)
        if len(freed):
            self._nbr[np.asarray(freed, np.int64)] = -1
        changed = np.concatenate([np.asarray(removed, np.int64).reshape(-1, 3), np.asarray(added, np.int64).reshape(-1, 3)])
        if not len(changed) or not n:
            return
        near = unique_tiles(changed, grow=1)
        slots = self.slots_of(near)
        keep = slots >= 0
        self._set_nbr_rows(slots[keep], near[keep])

    def _set_nbr_rows(self, slots: np.ndarray, coords: np.ndarray) -> None:
        if not len(slots):
            return
        nb = self.slots_of((coords[:, None, :] + OFFSETS[None]).reshape(-1, 3))
        self._nbr[slots] = nb.reshape(-1, NBR)

    # -- host access (tests, export) ----------------------------------------
    def voxel_coords(self) -> np.ndarray:
        """(n_active * 512, 3) voxel coordinates in the order the fields store active voxels."""
        local = np.arange(TILE_VOXELS)
        lijk = np.stack([local >> 6, (local >> 3) & 7, local & 7], -1)
        tiles = self.active_tiles()
        return (tiles[:, None, :] * TILE + lijk[None]).reshape(-1, 3)

    def voxel_index(self, ijk) -> np.ndarray:
        """Linear field index of each voxel ``(n, 3)``, or -1 where it is behind a closed side or its tile is
        inactive (the host twin of the kernels' ``index``)."""
        ijk = np.asarray(ijk, dtype=np.int64).reshape(-1, 3)
        out = np.full(len(ijk), -1, dtype=np.int64)
        shape = np.array(self.shape)
        inside = (((ijk >= 0) | ~self.closed_lo()[None]) & ((ijk < shape[None]) | ~self.closed_hi()[None])).all(1)
        if not self.n_active or not inside.any():
            return out
        t = ijk[inside] // TILE
        lin = tile_keys(t)
        tiles = self.active_tiles()
        act = tile_keys(tiles)
        order = np.argsort(act, kind="stable")
        pos = np.minimum(np.searchsorted(act[order], lin), len(act) - 1)
        hit = act[order][pos] == lin
        slots = self._active[order][pos].astype(np.int64)
        local = (ijk[inside] % TILE) @ np.array([64, 8, 1], dtype=np.int64)
        out[np.nonzero(inside)[0]] = np.where(hit, slots * TILE_VOXELS + local, -1)
        return out

    def field_numpy(self, name: str) -> np.ndarray:
        """The whole field (capacity * 512 values) on the host."""
        raise NotImplementedError

    def values(self, name: str) -> np.ndarray:
        """Active voxels of a field, in ``voxel_coords`` order."""
        f = self.field_numpy(name).reshape(-1, TILE_VOXELS)
        return f[self._active].reshape(-1) if self.n_active else np.zeros(0, f.dtype)

    def tile_values(self, name: str) -> np.ndarray:
        """(n_active, 8, 8, 8) blocks of a field, indexed [x, y, z] like the voxels."""
        return self.values(name).reshape(-1, TILE, TILE, TILE)

    def dense(self, name: str) -> np.ndarray:
        """The whole domain as a dense array (zeros where inactive). For tests and small grids."""
        out = np.zeros(tuple(t * TILE for t in self.tiles_shape), dtype=np.float32)
        box = np.array(self.tiles_shape)
        for t, block in zip(self.active_tiles(), self.tile_values(name), strict=True):
            if (t < 0).any() or (t >= box).any():
                continue  # past an open side: not in the box this view shows
            x, y, z = t * TILE
            out[x:x + TILE, y:y + TILE, z:z + TILE] = block
        return out[: self.shape[0], : self.shape[1], : self.shape[2]]

    def dense_blocks(self, name: str, data: np.ndarray) -> np.ndarray:
        """``data`` (a dense array) cut into the field's slot blocks (capacity, 8, 8, 8), current values kept in
        inactive slots."""
        full = np.zeros(tuple(t * TILE for t in self.tiles_shape), dtype=np.float32)
        full[: data.shape[0], : data.shape[1], : data.shape[2]] = data
        f = self.field_numpy(name).reshape(-1, TILE, TILE, TILE).copy()
        box = np.array(self.tiles_shape)
        for s, t in zip(self._active, self.active_tiles(), strict=True):
            if (t < 0).any() or (t >= box).any():
                continue
            x, y, z = t * TILE
            f[s] = full[x:x + TILE, y:y + TILE, z:z + TILE]
        return f


def _tile_components(act: np.ndarray) -> tuple[int, np.ndarray]:
    """Face-connected groups of active tiles (n, 3): (count, label of each tile). Tiles of different groups never
    share a voxel face, so gas cannot flow between them."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(act)
    a = act.astype(np.int64)
    a = a - a.min(axis=0)  # signed tile coordinates (no box): from 0
    ext = a.max(axis=0) + 2
    lin = (a[:, 0] * ext[1] + a[:, 1]) * ext[2] + a[:, 2]
    order = np.argsort(lin)
    sl = lin[order]
    rows, cols = [], []
    for step in (ext[1] * ext[2], ext[2], 1):
        q = lin + step
        pos = np.minimum(np.searchsorted(sl, q), n - 1)
        hit = sl[pos] == q
        # a +1 step along y or z must not wrap into the next row: the extent has one spare tile
        rows.append(np.nonzero(hit)[0])
        cols.append(order[pos[hit]])
    r, c = np.concatenate(rows), np.concatenate(cols)
    return connected_components(coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(n, n)), directed=False)


def sealed_pockets(tiles: HostTiles, kind: np.ndarray) -> list[int]:
    """Linear field indices of one FLUID voxel in every sealed pocket of FLUID (``kind``: the whole kind field,
    capacity * 512). A pocket that touches no AIR (gas walled in by colliders and closed domain sides, such as a
    few voxels trapped between wreck pieces) makes the Poisson system singular: its pressure is fixed only up to
    a constant, and when gas expands inside it (fire) the system has no answer at all, so CG runs off to NaN.
    The caller makes these voxels AIR: one per pocket pins its level and lets the expansion out. Labelling runs
    on the host over the bounding box of the active tiles (the tile bookkeeping is host-side too)."""
    act = tiles.active_tiles()
    if not len(act):
        return []
    # Label each face-connected group of tiles in its own box: two far plumes cost two small boxes, not the box
    # round both (the box grew with the distance, up to gigabytes). Same pockets as one box round everything.
    n, lab = _tile_components(act)
    slots = np.asarray(tiles._active)
    if n == 1:
        return _pockets_in(tiles, kind, slots, act)
    out: list[int] = []
    for k in range(n):
        m = lab == k
        out += _pockets_in(tiles, kind, slots[m], act[m])
    return sorted(out)


def _pockets_in(tiles: HostTiles, kind: np.ndarray, slots: np.ndarray, act: np.ndarray) -> list[int]:
    """The pockets of the tiles ``act`` (slots ``slots``), labelled over their bounding box."""
    from scipy import ndimage

    lo = act.min(axis=0) * TILE
    hi = (act.max(axis=0) + 1) * TILE
    box = np.zeros(tuple(hi - lo), dtype=np.int8)
    k = kind.reshape(-1, TILE, TILE, TILE)
    for s, t in zip(slots, act, strict=True):
        x, y, z = t * TILE - lo
        box[x:x + TILE, y:y + TILE, z:z + TILE] = k[s]
    # one voxel of padding: AIR (inactive tiles), or SOLID behind a closed domain side
    box = np.pad(box, 1, constant_values=0)
    shape = np.array(tiles.shape)
    for axis in range(3):  # open sides have no end: only closed ones are walls
        if lo[axis] == 0 and tiles.closed & (1 << (2 * axis)):
            box[(slice(None),) * axis + (0,)] = 2
        if hi[axis] >= shape[axis] and tiles.closed & (2 << (2 * axis)):
            box[(slice(None),) * axis + (slice(int(shape[axis] - lo[axis]) + 1, None),)] = 2
    fluid = box == 1
    lab, n = ndimage.label(fluid)
    if n == 0:
        return []
    open_ = np.unique(lab[ndimage.binary_dilation(box == 0) & fluid])
    sealed = np.setdiff1d(np.arange(1, n + 1), open_)
    if not len(sealed):
        return []
    out = []
    for pos in ndimage.minimum_position(lab, lab, sealed):
        i, j, c = np.array(pos) - 1 + lo
        s = tiles.slot_at(i // TILE, j // TILE, c // TILE)
        out.append(int(s * TILE**3 + ((i % TILE) << 6) + ((j % TILE) << 3) + (c % TILE)))
    return out


def limit_tiles(grid: HostTiles, wanted: np.ndarray, max_tiles: int) -> tuple[np.ndarray, bool]:
    """``wanted`` tiles cut to the ``max_tiles`` budget: tiles already active stay (dropping one would drop its gas),
    then new tiles in key order until the budget is spent. Returns the tiles and whether the budget cut any."""
    if len(wanted) <= max_tiles:
        return wanted, False
    keys = tile_keys(wanted)
    old = np.isin(keys, grid._lin)
    room = max(0, max_tiles - int(old.sum()))
    new = np.flatnonzero(~old)[:room]
    keep = np.sort(np.concatenate([np.flatnonzero(old), new]))
    return wanted[keep], True


def dropped_slots(grid: HostTiles, wanted: np.ndarray) -> np.ndarray:
    """Slots of the active tiles that ``wanted`` leaves out (the tiles ``set_tiles(wanted)`` will put to sleep)."""
    if not grid.n_active:
        return np.zeros(0, np.int32)
    gone = ~np.isin(grid._lin, tile_keys(wanted) if len(wanted) else np.zeros(0, np.int64))
    return grid._active[gone]


def level_span(tiles: np.ndarray, shape) -> int:
    """Voxel extent that decides how many multigrid levels a grid gets: the larger of the nominal box and the
    tiles' own extent (open sides let tiles spread past the box; a box-sized scene keeps the levels it had)."""
    s = int(np.max(shape))
    if not len(tiles):
        return s
    return max(s, int((tiles.max(0) - tiles.min(0) + 1).max()) * TILE)


def grow_tiles(grid: HostTiles, busy: np.ndarray, pad: int) -> np.ndarray:
    """``busy`` tiles ``(n, 3)`` grown ``pad`` times by their 26 neighbours, never past a closed side; unique, in key
    order (x-major)."""
    c = unique_tiles(busy)
    for _ in range(pad):  # (one at a time: a closed side stops the growth round it too)
        c = unique_tiles(c, grow=1)
        c = c[grid.inside(c)]
    return c.astype(np.int32)
