# SPDX-License-Identifier: GPL-3.0-or-later
"""simkit primitives recorded into a vkreplay.Recording: prefix sums and a stable radix sort of uint pairs
(shaders/scan.slang, shaders/sort.slang). Each primitive owns its scratch buffers, sized once for a capacity,
so a recording made with it can be submitted every substep. Counts known only on the GPU are read through
``n_ptr`` (sort) and bounded by the capacity."""

from __future__ import annotations

import struct

import numpy as np

from .device import SHADERS

TILE = 256
SCAN_TILE = 1024
_USE = None


def _usage():
    global _USE
    if _USE is None:
        import slangpy as spy

        _USE = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
    return _USE


def buffer(dev, nbytes: int, data=None):
    """A sim buffer (shader read/write, device address) of at least 16 bytes."""
    if data is not None:
        raw = np.ascontiguousarray(data).view(np.uint8).ravel()
        if raw.nbytes < 16:
            raw = np.concatenate([raw, np.zeros(16 - raw.nbytes, np.uint8)])
        return dev.create_buffer(size=raw.nbytes, usage=_usage(), data=raw)
    return dev.create_buffer(size=max(16, int(nbytes)), usage=_usage())


class Kernels:
    """The replay kernels of one shader module, loaded once per Replay."""

    _cache: dict = {}

    @classmethod
    def get(cls, rp, module: str, entries: tuple[str, ...]):
        key = (id(rp), module)
        if key not in cls._cache:
            mod = rp.device.load_module(str(SHADERS / module))
            cls._cache[key] = {e: rp.kernel(mod, e) for e in entries}
        return cls._cache[key]


class Scan:
    """Exclusive (or inclusive) prefix sum of up to ``capacity`` uints: ``record(rec, src, dst, n)``."""

    def __init__(self, rp, capacity: int):
        self.rp, self.capacity = rp, int(capacity)
        self.k = Kernels.get(rp, "scan.slang", ("scan_tiles", "scan_add"))
        self.levels = []  # per level: (tile sums buffer, scanned sums buffer, n of that level)
        n = self.capacity
        while True:
            tiles = -(-n // SCAN_TILE)
            self.levels.append((buffer(rp.device, 4 * tiles), buffer(rp.device, 4 * tiles), tiles))
            if tiles <= 1:
                break
            n = tiles

    def record(self, rec, src, dst, n: int, inclusive: bool = False) -> None:
        if n > self.capacity:
            raise ValueError(f"scan of {n} > capacity {self.capacity}")
        self._level(rec, src.device_address, dst.device_address, n, int(inclusive), 0)

    def _level(self, rec, src: int, dst: int, n: int, inclusive: int, lv: int) -> None:
        sums, scanned, _ = self.levels[lv]
        tiles = -(-n // SCAN_TILE)
        pk = struct.pack("<4Q2I", src, dst, sums.device_address, scanned.device_address, n, inclusive)
        rec.dispatch(self.k["scan_tiles"], tiles * TILE, pk)
        if tiles > 1:
            self._level(rec, sums.device_address, scanned.device_address, tiles, 0, lv + 1)
            rec.dispatch(self.k["scan_add"], tiles * TILE, pk)


class RadixSort:
    """Stable sort of (uint key, uint value) pairs by the low ``bits`` of the key, up to ``capacity`` pairs.
    ``record(rec, keys, vals, n, n_ptr=None)`` sorts in place (ping-pong through internal buffers, an even
    number of passes ends back in ``keys``/``vals``). ``n_ptr``: a buffer whose first uint is the live count
    (at most ``n``), for counts made on the GPU."""

    def __init__(self, rp, capacity: int):
        self.rp, self.capacity = rp, int(capacity)
        dev = rp.device
        self.k = Kernels.get(rp, "sort.slang", ("sort_tiles", "sort_scatter"))
        self.tiles = -(-self.capacity // TILE)
        cap = self.tiles * TILE
        self.keys_tmp, self.vals_tmp = buffer(dev, 4 * cap), buffer(dev, 4 * cap)
        self.keys_alt, self.vals_alt = buffer(dev, 4 * cap), buffer(dev, 4 * cap)
        self.counts, self.starts = buffer(dev, 4 * 16 * self.tiles), buffer(dev, 4 * 16 * self.tiles)
        self.scan = Scan(rp, 16 * self.tiles)

    def record(self, rec, keys, vals, n: int, bits: int = 32, n_ptr=None) -> None:
        if n > self.capacity:
            raise ValueError(f"sort of {n} > capacity {self.capacity}")
        passes = -(-bits // 4)
        passes += passes & 1  # even: the result lands back in keys/vals
        tiles = max(1, -(-n // TILE))
        bufs = [(keys, vals), (self.keys_alt, self.vals_alt)]
        np_addr = (n_ptr if n_ptr is not None else keys).device_address
        for p in range(passes):
            (ki, vi), (ko, vo) = bufs[p & 1], bufs[(p + 1) & 1]
            pk = struct.pack("<9Q4I", ki.device_address, vi.device_address, self.keys_tmp.device_address,
                             self.vals_tmp.device_address, self.counts.device_address, self.starts.device_address,
                             ko.device_address, vo.device_address, np_addr, n, 4 * p, tiles,
                             int(n_ptr is not None))
            rec.dispatch(self.k["sort_tiles"], tiles * TILE, pk)
            self.scan.record(rec, self.counts, self.counts, 16 * tiles)
            rec.dispatch(self.k["sort_scatter"], tiles * TILE, pk)


class HashGrid:
    """Warp's wp.HashGrid on simkit (shaders/hashgrid.slang): ``record_build(rec, points, n, cell_width)`` records
    the build (points: float3 packed buffer); kernels take ``HashGrid* grid`` in their push constants and get
    ``hg.info.device_address`` (push constants hold scalars and addresses only: a nested struct with addresses
    in a push-constant block faults on lavapipe)."""

    def __init__(self, rp, dim_x: int, dim_y: int, dim_z: int, capacity: int):
        self.rp, self.dims, self.capacity = rp, (int(dim_x), int(dim_y), int(dim_z)), int(capacity)
        dev = rp.device
        self.cells = dim_x * dim_y * dim_z
        self.k = Kernels.get(rp, "hashgrid_build.slang", ("hg_clear", "hg_keys", "hg_ranges"))
        self.keys, self.ids = buffer(dev, 4 * self.capacity), buffer(dev, 4 * self.capacity)
        self.cell_starts, self.cell_ends = buffer(dev, 4 * self.cells), buffer(dev, 4 * self.cells)
        self.sort = RadixSort(rp, self.capacity)
        self.info = buffer(dev, 40)
        self.cell_width = 1.0

    def _bits(self) -> int:
        return max(1, int(self.cells - 1).bit_length())

    def record_build(self, rec, points, n: int, cell_width: float) -> None:
        if n > self.capacity:
            raise ValueError(f"hash grid of {n} points > capacity {self.capacity}")
        self.cell_width = float(cell_width)
        self.info.copy_from_numpy(np.frombuffer(self.struct_bytes(), np.uint8).copy())
        pk = struct.pack("<5Q5if", points.device_address, self.keys.device_address, self.ids.device_address,
                         self.cell_starts.device_address, self.cell_ends.device_address, n, self.cells,
                         *self.dims, 1.0 / self.cell_width)
        rec.dispatch(self.k["hg_clear"], self.cells, pk)
        rec.dispatch(self.k["hg_keys"], n, pk)
        self.sort.record(rec, self.keys, self.ids, n, bits=self._bits())
        rec.dispatch(self.k["hg_ranges"], n, pk)

    def struct_bytes(self) -> bytes:
        """hashgrid.slang's HashGrid (3 addresses, dims, 1/cell width): 40 bytes."""
        return struct.pack("<3Q3if", self.cell_starts.device_address, self.cell_ends.device_address,
                           self.ids.device_address, *self.dims, 1.0 / self.cell_width)
