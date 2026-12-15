# SPDX-License-Identifier: GPL-3.0-or-later
"""Sparse tiled grid: the storage every gas solver works on.

Space is cut into tiles of 8 x 8 x 8 voxels. Only tiles where something happens (smoke, heat, fuel, a
source) hold memory. The tile index follows the smoke too (docs/SPARSE_SOLVERS.md): kernels look tiles up in
one flat map that covers only the box round the active tiles (plus a margin, so it is rebuilt rarely), not
the whole domain, so a 1 km domain at 10 cm with a campfire in it needs kilobytes, not 7.8 GB. On the host
the tiles' slots sit in two levels like OpenVDB's (blocks of 16 x 16 x 16 tiles, and one int per block).
A lookup in kernels is a single read on purpose: a second, dependent read (a two-level lookup on the device)
made every gas step 29 % slower. A tile is exactly an
OpenVDB / NanoVDB leaf node (same size, same voxel order inside it), so writing a VDB is a copy, not a
conversion.

The layout is plain Warp arrays, so the same kernels run on an RTX GPU and on the CPU:

* ``tile_map[tx - map_lo.x, ty - map_lo.y, tz - map_lo.z]`` is the slot of tile (tx, ty, tz), or -1 when it
  is inactive; tiles outside the map's box are inactive;
* ``slot_coord[slot]`` is the tile coordinate held in a slot;
* ``active[0:n_active]`` lists the slots in use, in a fixed order (so runs are repeatable);
* a field is one float array of ``capacity * 512`` values; voxel ``(i, j, k)`` of slot ``s`` sits at
  ``s * 512 + (i & 7) * 64 + (j & 7) * 8 + (k & 7)``, the VDB leaf order.

Which tiles are active is decided on the host between steps (``set_tiles``): tiles keep their slot while
they stay active, new tiles get free slots with zeroed values, and freed slots are zeroed. Capacity grows
when needed. Nothing here knows about smoke: storms, clouds, nebulae and spells use the same grid.
"""

from __future__ import annotations

import numpy as np
import warp as wp

TILE = 8
TILE_VOXELS = TILE**3
BLOCK = 16  # tiles per block side (an OpenVDB lower internal node)
BLOCK_TILES = BLOCK**3

# Voxel kinds for the pressure solve
AIR = 0  # outside the active region or open domain side: pressure 0 (smoke leaves freely)
FLUID = 1  # an unknown of the pressure solve
SOLID = 2  # inside a collider or a closed domain wall: no flow through its faces

# closed domain sides, as bits of ``GridView.closed``
LO_X, HI_X, LO_Y, HI_Y, LO_Z, HI_Z = 1, 2, 4, 8, 16, 32


@wp.struct
class GridView:
    """What a kernel needs to find voxels: pass ``grid.view`` to a launch."""

    tile_map: wp.array3d(dtype=wp.int32)  # slot per tile over the box round the active tiles, or -1
    map_lo: wp.vec3i  # tile coordinate of tile_map[0, 0, 0]
    slot_coord: wp.array(dtype=wp.vec3i)
    active: wp.array(dtype=wp.int32)
    origin: wp.vec3  # world position of the corner of voxel (0, 0, 0)
    dx: float
    inv_dx: float
    nx: int  # domain size in voxels
    ny: int
    nz: int
    closed: int  # closed domain sides (LO_X | HI_Z ...): solid walls instead of open air
    wind: wp.vec3  # uniform background air velocity; stored velocities are relative to it


@wp.func
def voxel_of(g: GridView, tid: int):
    """Linear index and voxel coordinate of thread ``tid`` of a launch over ``n_active * 512`` threads."""
    slot = g.active[tid // 512]
    local = tid % 512
    tc = g.slot_coord[slot]
    i = tc[0] * 8 + (local >> 6)
    j = tc[1] * 8 + ((local >> 3) & 7)
    k = tc[2] * 8 + (local & 7)
    return slot * 512 + local, i, j, k


@wp.func
def index(g: GridView, i: int, j: int, k: int) -> int:
    """Linear index of voxel (i, j, k), or -1 when it is outside the domain or in an inactive tile."""
    if i < 0 or j < 0 or k < 0 or i >= g.nx or j >= g.ny or k >= g.nz:
        return -1
    tx = (i >> 3) - g.map_lo[0]
    ty = (j >> 3) - g.map_lo[1]
    tz = (k >> 3) - g.map_lo[2]
    if tx < 0 or ty < 0 or tz < 0 or tx >= g.tile_map.shape[0] or ty >= g.tile_map.shape[1] or tz >= g.tile_map.shape[2]:
        return -1
    s = g.tile_map[tx, ty, tz]
    if s < 0:
        return -1
    return s * 512 + ((i & 7) << 6) + ((j & 7) << 3) + (k & 7)


@wp.func
def outside_kind(g: GridView, i: int, j: int, k: int) -> int:
    """Kind of a voxel outside the domain: SOLID behind a closed side, else AIR."""
    if i < 0 and (g.closed & 1) != 0:
        return 2
    if i >= g.nx and (g.closed & 2) != 0:
        return 2
    if j < 0 and (g.closed & 4) != 0:
        return 2
    if j >= g.ny and (g.closed & 8) != 0:
        return 2
    if k < 0 and (g.closed & 16) != 0:
        return 2
    if k >= g.nz and (g.closed & 32) != 0:
        return 2
    return 0


@wp.func
def kind_at(g: GridView, kind: wp.array(dtype=wp.int32), i: int, j: int, k: int) -> int:
    if i < 0 or j < 0 or k < 0 or i >= g.nx or j >= g.ny or k >= g.nz:
        return outside_kind(g, i, j, k)
    n = index(g, i, j, k)
    if n < 0:
        return 0
    return kind[n]


@wp.func
def value(g: GridView, f: wp.array(dtype=float), i: int, j: int, k: int) -> float:
    n = index(g, i, j, k)
    if n < 0:
        return 0.0
    return f[n]


@wp.func
def sample(g: GridView, f: wp.array(dtype=float), p: wp.vec3, offset: wp.vec3) -> float:
    """Trilinear sample of a field at world point ``p``. ``offset`` is where the values sit inside a
    voxel, in voxels: (0.5, 0.5, 0.5) for cell centres, (0, 0.5, 0.5) for x faces. Missing voxels read 0."""
    q = (p - g.origin) * g.inv_dx - offset
    fi = wp.floor(q[0])
    fj = wp.floor(q[1])
    fk = wp.floor(q[2])
    tx = q[0] - fi
    ty = q[1] - fj
    tz = q[2] - fk
    i = int(fi)
    j = int(fj)
    k = int(fk)
    c000 = value(g, f, i, j, k)
    c100 = value(g, f, i + 1, j, k)
    c010 = value(g, f, i, j + 1, k)
    c110 = value(g, f, i + 1, j + 1, k)
    c001 = value(g, f, i, j, k + 1)
    c101 = value(g, f, i + 1, j, k + 1)
    c011 = value(g, f, i, j + 1, k + 1)
    c111 = value(g, f, i + 1, j + 1, k + 1)
    c00 = wp.lerp(c000, c100, tx)
    c10 = wp.lerp(c010, c110, tx)
    c01 = wp.lerp(c001, c101, tx)
    c11 = wp.lerp(c011, c111, tx)
    return wp.lerp(wp.lerp(c00, c10, ty), wp.lerp(c01, c11, ty), tz)


@wp.func
def sample_range(g: GridView, f: wp.array(dtype=float), p: wp.vec3, offset: wp.vec3) -> wp.vec2:
    """Smallest and largest of the 8 values a trilinear sample at ``p`` blends (for limiters)."""
    q = (p - g.origin) * g.inv_dx - offset
    i = int(wp.floor(q[0]))
    j = int(wp.floor(q[1]))
    k = int(wp.floor(q[2]))
    lo = float(1.0e30)
    hi = float(-1.0e30)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                v = value(g, f, i + a, j + b, k + c)
                lo = wp.min(lo, v)
                hi = wp.max(hi, v)
    return wp.vec2(lo, hi)


CELL = wp.constant(wp.vec3(0.5, 0.5, 0.5))
FACE_X = wp.constant(wp.vec3(0.0, 0.5, 0.5))
FACE_Y = wp.constant(wp.vec3(0.5, 0.0, 0.5))
FACE_Z = wp.constant(wp.vec3(0.5, 0.5, 0.0))


@wp.func
def velocity(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float), p: wp.vec3) -> wp.vec3:
    """Air velocity at a world point: the staggered (face) components plus the domain's wind (stored
    velocities are what the gas does on top of the wind, so still air far from any smoke blows with it)."""
    return wp.vec3(sample(g, u, p, FACE_X), sample(g, v, p, FACE_Y), sample(g, w, p, FACE_Z)) + g.wind


@wp.func
def cell_centre(g: GridView, i: int, j: int, k: int) -> wp.vec3:
    return g.origin + wp.vec3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5) * g.dx


@wp.func
def face_centre(g: GridView, axis: int, i: int, j: int, k: int) -> wp.vec3:
    c = cell_centre(g, i, j, k)
    if axis == 0:
        c = c - wp.vec3(0.5 * g.dx, 0.0, 0.0)
    elif axis == 1:
        c = c - wp.vec3(0.0, 0.5 * g.dx, 0.0)
    else:
        c = c - wp.vec3(0.0, 0.0, 0.5 * g.dx)
    return c


@wp.kernel
def _zero_slots(slots: wp.array(dtype=wp.int32), f: wp.array(dtype=float)):
    t = wp.tid()
    f[slots[t // 512] * 512 + t % 512] = 0.0


@wp.kernel
def _zero_slots_int(slots: wp.array(dtype=wp.int32), f: wp.array(dtype=wp.int32)):
    t = wp.tid()
    f[slots[t // 512] * 512 + t % 512] = 0


class TileGrid:
    """A sparse grid over an axis-aligned domain. See the module notes for the layout."""

    def __init__(self, lo, hi, dx: float, device: str = "cpu", capacity: int = 64, closed: int = 0,
                 wind=(0.0, 0.0, 0.0)):
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)
        if dx <= 0 or np.any(hi <= lo):
            raise ValueError("grid needs dx > 0 and hi > lo on every axis")
        self.device = device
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
        self.fields: dict[str, wp.array] = {}
        self._int_fields: set[str] = set()
        self._grow(max(1, int(capacity)))
        self._upload(True)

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

    # -- fields ------------------------------------------------------------
    def add_field(self, name: str, dtype=float) -> wp.array:
        if name in self.fields:
            return self.fields[name]
        self.fields[name] = wp.zeros(self.capacity * TILE_VOXELS, dtype=dtype, device=self.device)
        if dtype is wp.int32:
            self._int_fields.add(name)
        return self.fields[name]

    def __getitem__(self, name: str) -> wp.array:
        return self.fields[name]

    def zero(self) -> None:
        for f in self.fields.values():
            f.zero_()

    # -- topology ----------------------------------------------------------
    def _grow(self, capacity: int) -> None:
        old = self.capacity
        if capacity <= old:
            return
        coord = np.zeros((capacity, 3), dtype=np.int32)
        coord[:old] = self._coord
        self._coord = coord
        self._free = sorted(set(self._free) | set(range(old, capacity)), reverse=True)  # pop() gives lowest
        for name, f in list(self.fields.items()):
            g = wp.zeros(capacity * TILE_VOXELS, dtype=f.dtype, device=self.device)
            if old:
                wp.copy(g, f, count=old * TILE_VOXELS)
            self.fields[name] = g
        self.capacity = capacity
        self.slot_coord = wp.array(self._coord, dtype=wp.vec3i, device=self.device)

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
            if len(c) and (c.min() < 0 or np.any(c.max(0) >= np.array(self.tiles_shape))):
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
            self._zero(freed.astype(np.int32))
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

    def _zero(self, slots: np.ndarray) -> None:
        s = wp.array(slots, dtype=wp.int32, device=self.device)
        for name, f in self.fields.items():
            k = _zero_slots_int if name in self._int_fields else _zero_slots
            wp.launch(k, len(slots) * TILE_VOXELS, [s, f], device=self.device)

    def _upload(self, changed: bool = True) -> None:
        if not changed:
            return
        self.tile_map = wp.array(self._box, dtype=wp.int32, device=self.device)
        self.slot_coord = wp.array(self._coord, dtype=wp.vec3i, device=self.device)
        self.active = wp.array(self._active if len(self._active) else np.zeros(1, np.int32), dtype=wp.int32,
                               device=self.device)
        v = GridView()
        v.tile_map = self.tile_map
        v.map_lo = wp.vec3i(*(int(x) for x in self._box_lo))
        v.slot_coord = self.slot_coord
        v.active = self.active
        v.origin = wp.vec3(*self.origin.astype(np.float32))
        v.dx = self.dx
        v.inv_dx = 1.0 / self.dx
        v.nx, v.ny, v.nz = self.shape
        v.closed = self.closed
        v.wind = wp.vec3(*self.wind)
        self.view = v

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

    def values(self, name: str) -> np.ndarray:
        """Active voxels of a field, in ``voxel_coords`` order."""
        f = self.fields[name].numpy().reshape(-1, TILE_VOXELS)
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

    def set_dense(self, name: str, data: np.ndarray) -> None:
        """Write a dense array into the active voxels of a field (tests and imports)."""
        full = np.zeros(tuple(t * TILE for t in self.tiles_shape), dtype=np.float32)
        full[: data.shape[0], : data.shape[1], : data.shape[2]] = data
        f = self.fields[name].numpy().reshape(-1, TILE, TILE, TILE)
        for s, t in zip(self._active, self.active_tiles(), strict=True):
            x, y, z = t * TILE
            f[s] = full[x:x + TILE, y:y + TILE, z:z + TILE]
        self.fields[name].assign(f.reshape(-1))
