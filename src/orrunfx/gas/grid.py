# SPDX-License-Identifier: GPL-3.0-or-later
"""Sparse tiled grid: the storage every gas solver works on.

Space is cut into tiles of 8 x 8 x 8 voxels. Only tiles where something happens (smoke, heat, fuel, a
source) hold memory. The tile index follows the smoke too (docs/SPARSE_SOLVERS.md): kernels look tiles up in
a hash of the active tiles' coordinates, so its size follows the tiles, not the space between them (a 1 km
domain at 10 cm with a campfire in it needs kilobytes, not 7.8 GB, and two fires far apart cost two fires).
On the host the tiles' slots sit in two levels like OpenVDB's (blocks of 16 x 16 x 16 tiles, and one int per
block). The gas engine (gas.slang) also keeps each slot's 26 neighbours, so a stencil lookup is one read;
this Warp grid, for the microsolver nodes, probes the hash every time. A tile is exactly an
OpenVDB / NanoVDB leaf node (same size, same voxel order inside it), so writing a VDB is a copy, not a
conversion.

The layout is plain Warp arrays, so the same kernels run on an RTX GPU and on the CPU:

* ``tile_hash`` holds 4 ints per entry (tile x, y, z, slot; slot -1 = empty), ``hmask + 1`` entries, linear
  probing from ``tile_hash(x, y, z) & hmask`` (``tiles.build_hash``); a tile that is not in it is inactive;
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

from .tiles import (AIR, BLOCK, BLOCK_TILES, FLUID, HI_X, HI_Y, HI_Z, LO_X, LO_Y, LO_Z, SOLID,  # noqa: F401  (re-exported)
                    TILE, TILE_VOXELS, HostTiles)


@wp.struct
class GridView:
    """What a kernel needs to find voxels: pass ``grid.view`` to a launch."""

    tile_hash: wp.array(dtype=wp.int32)  # 4 ints per entry: tile x, y, z, slot (-1 = empty)
    hmask: int  # entries - 1 (a power of two minus one)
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
def tile_hash(tx: int, ty: int, tz: int) -> wp.uint32:
    """``tiles.tile_hash`` (and gas.slang's): change all three together."""
    h = wp.uint32(tx) * wp.uint32(0x9E3779B1) + wp.uint32(ty) * wp.uint32(0x85EBCA77) + wp.uint32(tz) * wp.uint32(0xC2B2AE3D)
    h = h ^ (h >> wp.uint32(15))
    h = h * wp.uint32(0x2C1B3C6D)
    return h ^ (h >> wp.uint32(12))


@wp.func
def find_slot(g: GridView, tx: int, ty: int, tz: int) -> int:
    """Slot of tile (tx, ty, tz), or -1 when it is not active."""
    e = int(tile_hash(tx, ty, tz) & wp.uint32(g.hmask))
    for _ in range(g.hmask + 1):
        s = g.tile_hash[4 * e + 3]
        if s < 0:
            return -1
        if g.tile_hash[4 * e] == tx and g.tile_hash[4 * e + 1] == ty and g.tile_hash[4 * e + 2] == tz:
            return s
        e = (e + 1) & g.hmask
    return -1


@wp.func
def beyond(g: GridView, i: int, j: int, k: int) -> bool:
    """Behind a closed side of the domain (a wall). Open sides have no end: tiles grow past lo and hi there, to
    negative coordinates too, and a voxel in no active tile is open air (gas.slang ``beyond`` is the twin)."""
    if i < 0 and (g.closed & 1) != 0:
        return True
    if i >= g.nx and (g.closed & 2) != 0:
        return True
    if j < 0 and (g.closed & 4) != 0:
        return True
    if j >= g.ny and (g.closed & 8) != 0:
        return True
    if k < 0 and (g.closed & 16) != 0:
        return True
    if k >= g.nz and (g.closed & 32) != 0:
        return True
    return False


@wp.func
def index(g: GridView, i: int, j: int, k: int) -> int:
    """Linear index of voxel (i, j, k), or -1 when it is behind a closed side or in an inactive tile."""
    if beyond(g, i, j, k):
        return -1
    s = find_slot(g, i >> 3, j >> 3, k >> 3)
    if s < 0:
        return -1
    return s * 512 + ((i & 7) << 6) + ((j & 7) << 3) + (k & 7)


@wp.func
def outside_kind(g: GridView, i: int, j: int, k: int) -> int:
    """SOLID (2) behind a closed side, else AIR (0)."""
    if beyond(g, i, j, k):
        return 2
    return 0


@wp.func
def kind_at(g: GridView, kind: wp.array(dtype=wp.int32), i: int, j: int, k: int) -> int:
    if beyond(g, i, j, k):
        return 2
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


class TileGrid(HostTiles):
    """A sparse grid over an axis-aligned domain, fields in Warp arrays. See the module notes for the layout."""

    def __init__(self, lo, hi, dx: float, device: str = "cpu", capacity: int = 64, closed: int = 0,
                 wind=(0.0, 0.0, 0.0)):
        self.device = device
        self.fields: dict[str, wp.array] = {}
        self._int_fields: set[str] = set()
        super().__init__(lo, hi, dx, capacity=capacity, closed=closed, wind=wind)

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

    # -- engine hooks --------------------------------------------------------
    def _grow_fields(self, old: int, capacity: int) -> None:
        for name, f in list(self.fields.items()):
            g = wp.zeros(capacity * TILE_VOXELS, dtype=f.dtype, device=self.device)
            if old:
                wp.copy(g, f, count=old * TILE_VOXELS)
            self.fields[name] = g
        self.slot_coord = wp.array(self._coord, dtype=wp.vec3i, device=self.device)

    def _zero_slots(self, slots: np.ndarray) -> None:
        s = wp.array(slots, dtype=wp.int32, device=self.device)
        for name, f in self.fields.items():
            k = _zero_slots_int if name in self._int_fields else _zero_slots
            wp.launch(k, len(slots) * TILE_VOXELS, [s, f], device=self.device)

    def _upload(self, changed: bool = True) -> None:
        if not changed:
            return
        self.tile_hash = wp.array(self._hash.ravel(), dtype=wp.int32, device=self.device)
        self.slot_coord = wp.array(self._coord, dtype=wp.vec3i, device=self.device)
        self.active = wp.array(self._active if len(self._active) else np.zeros(1, np.int32), dtype=wp.int32,
                               device=self.device)
        v = GridView()
        v.tile_hash = self.tile_hash
        v.hmask = self.hcap - 1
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
    def field_numpy(self, name: str) -> np.ndarray:
        return self.fields[name].numpy()

    def set_dense(self, name: str, data: np.ndarray) -> None:
        """Write a dense array into the active voxels of a field (tests and imports)."""
        self.fields[name].assign(self.dense_blocks(name, data).reshape(-1))
