# SPDX-License-Identifier: GPL-3.0-or-later
"""Host side of the sparse tiled gas grid, shared by both gas engines (Warp ``grid.TileGrid`` and the Slang simkit
``gas.vk``): which 8 x 8 x 8 tiles are active, which slot each one holds, and the flat device map over the box
round them. No GPU code in here; an engine subclass keeps the fields and implements the hooks
``_grow_fields``, ``_zero_slots`` and ``_upload``. See ``grid.py`` for the layout.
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


class HostTiles:
    """Tile bookkeeping over an axis-aligned domain (no fields: an engine subclass holds them)."""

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
        self._top = np.full(self.blocks_shape, -1, dtype=np.int32)
        self._box_lo = np.zeros(3, np.int64)  # the device map's box, in tiles
        self._box = np.full((1, 1, 1), -1, dtype=np.int32)
        self._leaf = np.zeros((0, BLOCK_TILES), dtype=np.int32)  # per block: slot of each tile, or -1
        self._block_free: list[int] = []
        self._lin = np.zeros(0, dtype=np.int64)  # active tiles as linear indices, sorted (C order)
        self._coord = np.zeros((0, 3), dtype=np.int32)
        self._free: list[int] = []
        self._active = np.zeros(0, dtype=np.int32)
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
        a = np.maximum(a, 0)
        b = np.minimum(b, np.array(self.tiles_shape) - 1)
        if np.any(b < a):
            return np.zeros((0, 3), dtype=np.int32)
        axes = [np.arange(a[d], b[d] + 1) for d in range(3)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype(np.int32)

    def active_tiles(self) -> np.ndarray:
        """Coordinates of the active tiles, in slot-list order."""
        return self._coord[self._active].copy()

    def active_mask(self) -> np.ndarray:
        """Dense bool mask over every tile of the domain (tests and small grids only)."""
        m = np.zeros(self.tiles_shape, dtype=bool)
        if len(self._lin):
            m[np.unravel_index(self._lin, self.tiles_shape)] = True
        return m

    def _lin_of(self, coords: np.ndarray) -> np.ndarray:
        return np.ravel_multi_index(tuple(np.asarray(coords, np.int64).T), self.tiles_shape)

    def slot_at(self, tx: int, ty: int, tz: int) -> int:
        """Slot of tile (tx, ty, tz), or -1 when it is not active."""
        b = self._top[tx // BLOCK, ty // BLOCK, tz // BLOCK]
        if b < 0:
            return -1
        return int(self._leaf[b, (tx % BLOCK) * 256 + (ty % BLOCK) * 16 + tz % BLOCK])

    def index_bytes(self) -> int:
        """Host memory of the tile index (map, blocks, coordinates)."""
        return int(self._top.nbytes + self._leaf.nbytes + self._lin.nbytes + self._coord.nbytes + self._box.nbytes)

    # -- topology ----------------------------------------------------------
    def _grow(self, capacity: int) -> None:
        old = self.capacity
        if capacity <= old:
            return
        coord = np.zeros((capacity, 3), dtype=np.int32)
        coord[:old] = self._coord
        self._coord = coord
        self._free = sorted(set(self._free) | set(range(old, capacity)), reverse=True)  # pop() gives lowest
        self._grow_fields(old, capacity)
        self.capacity = capacity

    def set_tiles(self, wanted: np.ndarray) -> dict:
        """Make exactly the wanted tiles active: a bool mask over ``tiles_shape`` (small grids, tests) or tile
        coordinates ``(n, 3)`` (any size; what the solver passes).

        Tiles that stay keep their values; new tiles start at zero. Returns counts of added and removed
        tiles. Slot order is the tiles' order in the domain (C order), so a run is repeatable."""
        wanted = np.asarray(wanted)
        if wanted.dtype == bool:
            if wanted.shape != self.tiles_shape:
                raise ValueError(f"wanted mask is {wanted.shape}, grid has {self.tiles_shape} tiles")
            lin = np.flatnonzero(wanted.ravel()).astype(np.int64)
        else:
            c = wanted.reshape(-1, 3).astype(np.int64)
            if len(c) and (int(np.min(c)) < 0 or np.any(np.max(c, axis=0) >= np.array(self.tiles_shape))):
                raise ValueError("wanted tile outside the grid")
            lin = np.unique(self._lin_of(c)) if len(c) else np.zeros(0, np.int64)
        cur = self._lin
        removed = np.setdiff1d(cur, lin, assume_unique=True)
        added = np.setdiff1d(lin, cur, assume_unique=True)
        if not len(removed) and not len(added):
            return {"added": 0, "removed": 0, "active": self.n_active}
        rc = np.stack(np.unravel_index(removed, self.tiles_shape), 1) if len(removed) else np.zeros((0, 3), np.int64)
        freed = self._leaf_put(rc, -1)
        if len(freed):
            self._zero_slots(freed.astype(np.int32))
        self._free = sorted(set(self._free) | set(freed.tolist()), reverse=True)
        need = len(lin)
        if need > self.capacity:
            self._grow(max(need, int(self.capacity * 1.5) + 8))
        if len(added):
            slots = np.array([self._free.pop() for _ in range(len(added))], dtype=np.int32)  # lowest first
            ac = np.stack(np.unravel_index(added, self.tiles_shape), 1)
            self._coord[slots] = ac
            self._leaf_put(ac, slots)
        self._lin = lin
        wc = np.stack(np.unravel_index(lin, self.tiles_shape), 1) if len(lin) else np.zeros((0, 3), np.int64)
        self._active = self._leaf_get(wc).astype(np.int32)  # C order over the domain: repeatable
        self._update_box(wc, rc, ac if len(added) else None, slots if len(added) else None)
        self._upload(True)
        return {"added": int(len(added)), "removed": int(len(removed)), "active": self.n_active}

    def _leaf_get(self, c: np.ndarray) -> np.ndarray:
        if not len(c):
            return np.zeros(0, np.int32)
        b = self._top[c[:, 0] // BLOCK, c[:, 1] // BLOCK, c[:, 2] // BLOCK]
        return self._leaf[b, (c[:, 0] % BLOCK) * 256 + (c[:, 1] % BLOCK) * 16 + c[:, 2] % BLOCK]

    def _leaf_put(self, c: np.ndarray, slots) -> np.ndarray:
        """Write slots (or -1, freeing) for tiles ``c``; blocks are made and dropped as needed. Returns the
        slots that were there before."""
        if not len(c):
            return np.zeros(0, np.int32)
        bc = c // BLOCK
        b = self._top[bc[:, 0], bc[:, 1], bc[:, 2]]
        new = np.unique(bc[b < 0], axis=0)
        for blk in new:  # one per newly touched block (128 voxels a side), not per tile
            k = self._block_free.pop() if self._block_free else len(self._leaf)
            if k == len(self._leaf):
                self._leaf = np.concatenate([self._leaf, np.full((max(4, len(self._leaf)), BLOCK_TILES), -1, np.int32)])
                self._block_free = sorted(range(k + 1, len(self._leaf)), reverse=True)
            self._top[tuple(blk)] = k
        b = self._top[bc[:, 0], bc[:, 1], bc[:, 2]]
        loc = (c[:, 0] % BLOCK) * 256 + (c[:, 1] % BLOCK) * 16 + c[:, 2] % BLOCK
        old = self._leaf[b, loc].copy()
        self._leaf[b, loc] = slots
        if np.isscalar(slots) and slots < 0:  # drop blocks left empty
            for k in np.unique(b):
                if (self._leaf[k] < 0).all():
                    self._top[tuple(bc[b == k][0])] = -1
                    self._block_free.append(int(k))
            self._block_free.sort(reverse=True)
        return old

    def _update_box(self, active, removed, added, slots) -> None:
        """Keep the device map's box round the active tiles: write the changed tiles in place while they fit,
        else make a new box with a margin of a quarter of its size (so a growing plume rebuilds it rarely)."""
        if not len(active):
            self._box_lo = np.zeros(3, np.int64)
            self._box = np.full((1, 1, 1), -1, dtype=np.int32)
            return
        lo, hi = active.min(0), active.max(0) + 1
        blo, bhi = self._box_lo, self._box_lo + np.array(self._box.shape)
        if np.all(lo >= blo) and np.all(hi <= bhi) and self._box.size > 1:
            if len(removed):
                r = removed - blo
                self._box[r[:, 0], r[:, 1], r[:, 2]] = -1
            if added is not None:
                a = added - blo
                self._box[a[:, 0], a[:, 1], a[:, 2]] = slots
            return
        m = (hi - lo) // 4 + 2
        lo = np.maximum(lo - m, 0)
        hi = np.minimum(hi + m, np.array(self.tiles_shape))
        self._box_lo = lo.astype(np.int64)
        self._box = np.full(tuple(int(x) for x in hi - lo), -1, dtype=np.int32)
        c = active - lo
        self._box[c[:, 0], c[:, 1], c[:, 2]] = self._active

    # -- host access (tests, export) ----------------------------------------
    def voxel_coords(self) -> np.ndarray:
        """(n_active * 512, 3) voxel coordinates in the order the fields store active voxels."""
        local = np.arange(TILE_VOXELS)
        lijk = np.stack([local >> 6, (local >> 3) & 7, local & 7], -1)
        tiles = self.active_tiles()
        return (tiles[:, None, :] * TILE + lijk[None]).reshape(-1, 3)

    def voxel_index(self, ijk) -> np.ndarray:
        """Linear field index of each voxel ``(n, 3)``, or -1 where it is outside the domain or its tile is
        inactive (the host twin of the kernels' ``index``)."""
        ijk = np.asarray(ijk, dtype=np.int64).reshape(-1, 3)
        out = np.full(len(ijk), -1, dtype=np.int64)
        inside = np.all((ijk >= 0) & (ijk < np.array(self.shape)), axis=1)
        if not self.n_active or not inside.any():
            return out
        t = ijk[inside] // TILE
        lin = np.ravel_multi_index(tuple(t.T), self.tiles_shape)
        tiles = self.active_tiles()
        act = np.ravel_multi_index(tuple(tiles.T.astype(np.int64)), self.tiles_shape)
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
        for t, block in zip(self.active_tiles(), self.tile_values(name), strict=True):
            x, y, z = t * TILE
            out[x:x + TILE, y:y + TILE, z:z + TILE] = block
        return out[: self.shape[0], : self.shape[1], : self.shape[2]]

    def dense_blocks(self, name: str, data: np.ndarray) -> np.ndarray:
        """``data`` (a dense array) cut into the field's slot blocks (capacity, 8, 8, 8), current values kept in
        inactive slots."""
        full = np.zeros(tuple(t * TILE for t in self.tiles_shape), dtype=np.float32)
        full[: data.shape[0], : data.shape[1], : data.shape[2]] = data
        f = self.field_numpy(name).reshape(-1, TILE, TILE, TILE).copy()
        for s, t in zip(self._active, self.active_tiles(), strict=True):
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
    for axis in range(3):
        if lo[axis] == 0 and tiles.closed & (1 << (2 * axis)):
            box[(slice(None),) * axis + (0,)] = 2
        if hi[axis] >= shape[axis]:
            if tiles.closed & (2 << (2 * axis)):
                box[(slice(None),) * axis + (slice(int(shape[axis] - lo[axis]) + 1, None),)] = 2
            else:  # voxels past the domain's end in the last tile are outside: open air
                box[(slice(None),) * axis + (slice(int(shape[axis] - lo[axis]) + 1, None),)] = 0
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
