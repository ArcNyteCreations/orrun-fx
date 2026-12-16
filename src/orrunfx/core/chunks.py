# SPDX-License-Identifier: GPL-3.0-or-later
"""Chunks: the scale core's unit of work, memory and visibility (docs/NATIVE_CORE.md "Chunks").

Any per-element array (points, particles, splats, Gaussians) is cut into chunks of CHUNK = 65,536 elements, so
no Warp array comes near its 2^31 element limit and every decision below is made per chunk, not per element:

- ChunkTable keeps, on the device, each chunk's bounds (vec3 lo/hi), a state byte (ASLEEP, AWAKE, DIRTY) and
  a relevance byte (DORMANT, INFLUENCING, IN_VIEW). Solvers launch over ``awake_ids()`` only; views set the
  relevance with ``set_views`` (frustum planes plus an influence margin). Gas uses one 16^3 block per chunk
  (``ChunkTable.from_bounds``).
- ChunkedArray holds a host array chunk by chunk under a MemoryBudget; chunks that do not fit move to a
  spill file and come back when used, so a scene can be bigger than RAM. A full disk keeps chunks in RAM and
  says so instead of failing.
- ``plan_memory`` says up front whether a job fits in RAM, VRAM and free disk, so a user short on space hears
  it before hours of simulating, not after.

Sorting particles with ``native.morton_order`` before chunking makes index chunks compact in space.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import warp as wp

from . import native
from .lod import CHUNK  # noqa: F401  (defined beside the LOD, which needs no Warp)
ASLEEP, AWAKE, DIRTY = 0, 1, 2
DORMANT, INFLUENCING, IN_VIEW = 0, 1, 2


# -- device kernels ------------------------------------------------------------------------------------------
@wp.kernel
def _k_bounds(points: wp.array(dtype=wp.vec3), chunk: int, lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    c = i // chunk
    p = points[i]
    wp.atomic_min(lo, c, p)  # min and max are exact in any order: the result is repeatable
    wp.atomic_max(hi, c, p)


@wp.func
def _box_outside(lo: wp.vec3, hi: wp.vec3, plane: wp.vec4) -> bool:
    # the box corner furthest along the plane normal; outside when even that is behind the plane
    n = wp.vec3(plane[0], plane[1], plane[2])
    far = wp.vec3(wp.where(n[0] >= 0.0, hi[0], lo[0]), wp.where(n[1] >= 0.0, hi[1], lo[1]),
                  wp.where(n[2] >= 0.0, hi[2], lo[2]))
    return wp.dot(n, far) + plane[3] < 0.0


@wp.kernel
def _k_relevance(lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3), planes: wp.array(dtype=wp.vec4),
                 margin: float, out: wp.array(dtype=wp.uint8)):
    c = wp.tid()
    a = lo[c]
    b = hi[c]
    m = wp.vec3(margin, margin, margin)
    seen = True
    near = True
    for k in range(6):
        if _box_outside(a, b, planes[k]):
            seen = False
        if _box_outside(a - m, b + m, planes[k]):
            near = False
    r = wp.uint8(0)
    if seen:
        r = wp.uint8(2)
    elif near:
        r = wp.uint8(1)
    if r > out[c]:
        out[c] = r


def frustum_planes(view_proj: np.ndarray) -> np.ndarray:
    """The 6 inward planes (a, b, c, d: inside when a x + b y + c z + d >= 0) of a 4x4 view-projection
    matrix (column vectors, OpenGL clip space), normalised."""
    m = np.asarray(view_proj, dtype=np.float64)
    rows = [m[3] + m[0], m[3] - m[0], m[3] + m[1], m[3] - m[1], m[3] + m[2], m[3] - m[2]]
    out = np.array(rows)
    out /= np.linalg.norm(out[:, :3], axis=1, keepdims=True)
    return out.astype(np.float32)


class ChunkTable:
    """Per-chunk bounds, state and relevance of an n-element array, on ``device``."""

    def __init__(self, n: int, chunk: int = CHUNK, device: str = "cpu"):
        if chunk < 1:
            raise ValueError("chunk must be at least 1")
        self.n, self.chunk, self.device = int(n), int(chunk), device
        self.k = -(-self.n // self.chunk)
        k = max(self.k, 1)  # Warp arrays of length 0 cannot be launched over; slot 0 is unused then
        self.lo = wp.zeros(k, dtype=wp.vec3, device=device)
        self.hi = wp.zeros(k, dtype=wp.vec3, device=device)
        self.state = wp.full(k, AWAKE, dtype=wp.uint8, device=device)
        self.relevance = wp.zeros(k, dtype=wp.uint8, device=device)
        self.version = np.zeros(self.k, dtype=np.int64)  # bumped by mark_dirty: copy-on-write and caches

    @classmethod
    def from_bounds(cls, lo, hi, device: str = "cpu") -> ChunkTable:
        """A table whose chunks are given boxes (one gas block, one object, ...), one element each."""
        lo, hi = np.asarray(lo, np.float32).reshape(-1, 3), np.asarray(hi, np.float32).reshape(-1, 3)
        t = cls(len(lo), 1, device)
        if len(lo):
            t.lo.assign(lo)
            t.hi.assign(hi)
        return t

    def chunk_of(self, i):
        return np.asarray(i) // self.chunk

    def update_bounds(self, points) -> None:
        """Bounds from the points: a Warp vec3 array on the device (a kernel) or a numpy (n, 3) array (the
        compiled core, then one copy to the device)."""
        if self.k == 0:
            return
        if isinstance(points, wp.array):
            if len(points) != self.n:
                raise ValueError(f"{len(points)} points for a table of {self.n}")
            if points.device != self.lo.device:  # a kernel reading another device's memory crashes the process
                raise ValueError(f"points are on {points.device}, the chunk table on {self.lo.device}")
            self.lo.fill_(wp.vec3(np.inf, np.inf, np.inf))
            self.hi.fill_(wp.vec3(-np.inf, -np.inf, -np.inf))
            wp.launch(_k_bounds, self.n, [points, self.chunk, self.lo, self.hi], device=self.device)
            return
        p = np.asarray(points)
        if len(p) != self.n:
            raise ValueError(f"{len(p)} points for a table of {self.n}")
        lo, hi = native.chunk_bounds(p, self.chunk)
        self.lo.assign(lo)
        self.hi.assign(hi)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.lo.numpy()[: self.k], self.hi.numpy()[: self.k]

    # -- state ---------------------------------------------------------------------------------------
    def set_state(self, ids, value: int) -> None:
        s = self.state.numpy()
        s[np.asarray(ids, dtype=np.int64)] = value
        self.state.assign(s)

    def mark_dirty(self, ids) -> None:
        ids = np.unique(np.asarray(ids, dtype=np.int64))
        self.version[ids] += 1
        self.set_state(ids, DIRTY)

    def awake_ids(self) -> np.ndarray:
        """Chunk ids that are awake or dirty, in order (int32): what a solver launches over."""
        return np.flatnonzero(self.state.numpy()[: self.k] != ASLEEP).astype(np.int32)

    # -- views ---------------------------------------------------------------------------------------
    def set_views(self, view_projs, margin: float = 0.0) -> np.ndarray:
        """Relevance from the cameras: IN_VIEW when a chunk's box is inside any frustum, INFLUENCING when it
        is within ``margin`` of one (it can still reach the view: debris, smoke, a wave), else DORMANT.
        Returns the relevance per chunk."""
        self.relevance.zero_()
        if self.k:
            for vp in view_projs:
                planes = wp.array(frustum_planes(vp), dtype=wp.vec4, device=self.device)
                wp.launch(_k_relevance, self.k, [self.lo, self.hi, planes, float(margin), self.relevance],
                          device=self.device)
        return self.relevance.numpy()[: self.k]


# -- memory -------------------------------------------------------------------------------------------------
def free_ram() -> int:
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except ImportError:
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, ValueError, OSError):
            return 4 << 30  # unknown: assume a modest machine


def free_vram(device: str) -> int | None:
    if not str(device).startswith("cuda"):
        return None
    d = wp.get_device(device)
    return int(getattr(d, "free_memory", 0)) or None


class MemoryBudget:
    """How many bytes of chunks may stay in RAM; ChunkedArrays sharing it spill their least recently used
    chunks past the limit. Default: half the RAM free when it is made."""

    def __init__(self, limit: int | None = None):
        self.limit = int(limit if limit is not None else free_ram() // 2)
        self.used = 0
        self._arrays: list[ChunkedArray] = []

    def _add(self, a: ChunkedArray) -> None:
        self._arrays.append(a)

    def _charge(self, nbytes: int, keep: ChunkedArray | None = None) -> None:
        self.used += nbytes
        if self.used > self.limit:
            for a in self._arrays:
                a._evict(self.used - self.limit)
                if self.used <= self.limit:
                    break


def plan_memory(nbytes: int, device: str = "cpu", spill_dir: str | Path | None = None,
                budget: MemoryBudget | None = None) -> dict:
    """Where a job of ``nbytes`` can live: {"ram": fits, "vram": fits or None, "disk_free": bytes,
    "fits": bool, "reason": text}. Says plainly when neither RAM nor the spill disk can hold it."""
    ram = budget.limit - budget.used if budget else free_ram() // 2
    vram = free_vram(device)
    disk = shutil.disk_usage(Path(spill_dir or tempfile.gettempdir())).free
    fits_ram = nbytes <= ram
    fits = fits_ram or nbytes - ram <= disk * 0.9
    gib = 1 << 30
    reason = ("fits in RAM" if fits_ram else
              f"{(nbytes - ram) / gib:.1f} GB will be kept on disk" if fits else
              f"needs {nbytes / gib:.1f} GB: {ram / gib:.1f} GB RAM and {disk / gib:.1f} GB free disk are not enough; "
              "lower the detail, simulate a smaller region, or free disk space")
    return {"ram": fits_ram, "vram": None if vram is None else nbytes <= vram, "disk_free": int(disk),
            "fits": bool(fits), "reason": reason}


class ChunkedArray:
    """A host array of ``n`` rows held as chunks of ``chunk`` rows under a MemoryBudget. Chunks past the
    budget go to a spill file (scratch: it is not part of the crash-safe cache) and are read back when used.
    ``pin`` keeps chunks in RAM (in view, being simulated)."""

    def __init__(self, n: int, row_shape=(), dtype=np.float32, chunk: int = CHUNK,
                 budget: MemoryBudget | None = None, spill_dir: str | Path | None = None):
        self.n, self.chunk = int(n), int(chunk)
        self.row_shape, self.dtype = tuple(row_shape), np.dtype(dtype)
        self.k = -(-self.n // self.chunk)
        self.budget = budget or MemoryBudget()
        self.budget._add(self)
        self._ram: OrderedDict[int, np.ndarray] = OrderedDict()  # least recently used first
        self._dirty: set[int] = set()
        self._on_disk: set[int] = set()
        self._pinned: set[int] = set()
        self._spill_dir = Path(spill_dir) if spill_dir else None
        self._file = None
        self.warning: str | None = None  # set when the disk is full and chunks had to stay in RAM

    @classmethod
    def from_array(cls, a: np.ndarray, **kw) -> ChunkedArray:
        a = np.asarray(a)
        out = cls(len(a), a.shape[1:], a.dtype, **kw)
        for k in range(out.k):
            out[k] = a[k * out.chunk:(k + 1) * out.chunk]
        return out

    def rows(self, k: int) -> int:
        return min(self.chunk, self.n - k * self.chunk)

    def _row_bytes(self) -> int:
        return int(np.prod(self.row_shape, dtype=np.int64)) * self.dtype.itemsize

    def __len__(self) -> int:
        return self.k

    def __getitem__(self, k: int) -> np.ndarray:
        if not 0 <= k < self.k:
            raise IndexError(k)
        a = self._ram.get(k)
        if a is not None:
            self._ram.move_to_end(k)
            return a
        a = np.zeros((self.rows(k), *self.row_shape), self.dtype)
        if k in self._on_disk:
            f = self._spill()
            f.seek(k * self.chunk * self._row_bytes())
            f.readinto(memoryview(a).cast("B"))
        self._keep(k, a)
        return a

    def __setitem__(self, k: int, value) -> None:
        if not 0 <= k < self.k:
            raise IndexError(k)
        a = np.array(value, dtype=self.dtype, copy=True).reshape(self.rows(k), *self.row_shape)
        old = self._ram.pop(k, None)
        if old is not None:
            self.budget.used -= old.nbytes
        self._keep(k, a)
        self._dirty.add(k)

    def _keep(self, k: int, a: np.ndarray) -> None:
        self._ram[k] = a
        self.budget._charge(a.nbytes, self)

    def pin(self, ids) -> None:
        self._pinned = {int(i) for i in ids}

    def resident(self) -> list[int]:
        return list(self._ram)

    def to_array(self) -> np.ndarray:
        return np.concatenate([self[k] for k in range(self.k)]) if self.k else np.zeros((0, *self.row_shape), self.dtype)

    # -- spilling ------------------------------------------------------------------------------------
    def _spill(self):
        if self._file is None:
            d = self._spill_dir or Path(tempfile.gettempdir())
            d.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix="orrunfx-spill-", suffix=".bin", dir=d)
            os.close(fd)
            self._file = open(name, "r+b")  # noqa: SIM115 - lives as long as the array
            self._path = Path(name)
        return self._file

    def _evict(self, over: int) -> None:
        for k in list(self._ram):
            if over <= 0:
                return
            if k in self._pinned:
                continue
            a = self._ram[k]
            if k in self._dirty or k not in self._on_disk:
                try:
                    f = self._spill()
                    f.seek(k * self.chunk * self._row_bytes())
                    f.write(np.ascontiguousarray(a).data)
                    f.flush()
                except OSError as e:  # disk full or gone: keep it in RAM, never lose data
                    self.warning = f"could not move chunks to disk ({e.strerror or e}); they stay in RAM"
                    return
                self._on_disk.add(k)
                self._dirty.discard(k)
            del self._ram[k]
            self.budget.used -= a.nbytes
            over -= a.nbytes

    def close(self) -> None:
        for a in self._ram.values():
            self.budget.used -= a.nbytes
        self._ram.clear()
        if self._file is not None:
            self._file.close()
            self._path.unlink(missing_ok=True)
            self._file = None
        if self in self.budget._arrays:
            self.budget._arrays.remove(self)

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass
