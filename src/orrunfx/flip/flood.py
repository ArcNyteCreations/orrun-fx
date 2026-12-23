# SPDX-License-Identifier: GPL-3.0-or-later
"""Rivers and floods (docs/LIQUID.md "Rivers and floods"): water as one depth and speed per cell of a height map over
the ground, for as much of it as is wet (simkit/shaders/flood.slang has the method).

There is no box: the map grows by itself ahead of the water. ``ground(x, y)`` gives the ground's height for any
points (nan: none there, so water that gets there falls off).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from ..simkit.readback import fetch

ENTRIES = ("fd_open", "fd_start", "fd_clear", "fd_reduce", "fd_tick", "fd_flux", "fd_rate", "fd_step", "fd_map")
CHUNK = 1 << 22  # threads a dispatch
BLOCK = 32  # cells the map grows by
MARGIN = 8  # dry cells kept round the water
CFL = 0.24  # of a cell a wave may cross in a step (depths stay positive to a quarter)
BATCH = 4  # steps recorded in one submit
MOST = 1 << 24  # cells
LEAST = 0.005  # m of water that counts as there


@dataclass
class Shower:
    """Rain over a rectangle ``lo`` .. ``hi`` (x, y), ``rate`` in m/s."""

    lo: tuple[float, float]
    hi: tuple[float, float]
    rate: float


@dataclass
class Inlet:
    """Water put in (``rate`` m3/s over 0) or taken out (under 0) over a disc."""

    x: float
    y: float
    radius: float
    rate: float


class Flood:
    """``cell`` [m]; ``rough``: Manning's n [s/m^(1/3)] (a clean channel 0.03, a rocky brook 0.05); ``rain`` [m/s]."""

    def __init__(self, dev, rp, cell: float, ground, rough: float = 0.03, inlets=(), rain: float = 0.0, most: int = MOST):
        from ..simkit.prims import Kernels, buffer

        self.dev, self.rp, self.dx, self.ground = dev, rp, float(cell), ground
        self.rough, self.inlets, self.rain, self.most = float(rough), list(inlets), float(rain), int(most)
        self.showers: list = []  # rain over a part of the map (``rain``: over all of it)
        self.k = Kernels.get(rp, "flood.slang", ENTRIES)
        self._buffer = buffer
        self.first = np.zeros(2, np.int64)  # the map's first cell, counted from the world's origin
        self.nx = self.ny = 0
        self.datum = 0.0
        self.time = 0.0
        self.put_in = 0.0  # m3 the springs and the rain gave so far
        self.full = False  # the map wanted to grow past ``most``
        self.steps = 0
        self.speed = 0.0
        self.bufs: dict = {}
        self.bed = np.zeros((0, 0), np.float32)
        self.ckpt_u = np.zeros((0, 0, 3), np.float32)
        self.ckpt_lost = np.zeros((0, 0), np.float32)

    def open(self) -> None:
        """The map over its springs and showers."""
        r = [np.array([q.lo, q.hi]) for q in self.showers] + [np.array([[q.x - q.radius, q.y - q.radius], [q.x + q.radius, q.y + q.radius]]) for q in self.inlets if q.rate > 0]
        if r:
            self.cover(np.min([a[0] for a in r], 0), np.max([a[1] for a in r], 0))
            if not self.nx:
                raise ValueError(f"river: its springs and rain lie too far apart for a height map of {self.dx:g} m cells; "
                                 "raise River map cell, or make two rivers with a Liquid Solver each")

    def reset(self) -> None:
        """Dry again (the map is made anew at the next start)."""
        self.nx = self.ny = 0
        self.time = self.put_in = self.speed = 0.0
        self.full, self.steps = False, 0
        self.bed = np.zeros((0, 0))

    # -- the map ----------------------------------------------------------------------------------------------------
    @property
    def shape(self) -> tuple[int, int]:
        return self.nx, self.ny

    def centres(self) -> tuple[np.ndarray, np.ndarray]:
        return tuple((self.first[a] + np.arange(n) + 0.5) * self.dx for a, n in enumerate(self.shape))

    def cover(self, lo, hi) -> None:
        """The map over ``lo`` .. ``hi`` (x, y) at least, with room round it."""
        a = np.floor(np.asarray(lo, np.float64) / self.dx).astype(np.int64) - MARGIN
        b = np.ceil(np.asarray(hi, np.float64) / self.dx).astype(np.int64) + MARGIN
        if self.nx:
            a, b = np.minimum(a, self.first), np.maximum(b, self.first + self.shape)
        a, b = np.floor_divide(a, BLOCK) * BLOCK, -np.floor_divide(-b, BLOCK) * BLOCK
        if self.nx and (a == self.first).all() and (b == self.first + self.shape).all():
            return
        if int(np.prod(b - a)) > self.most:
            self.full = True
            return
        self._size(a, b)

    def _size(self, a, b) -> None:
        old = (self.first.copy(), self.shape, self.depths(), self.lost(), self.bed) if self.nx else None
        self.first, (self.nx, self.ny) = np.asarray(a, np.int64), (int(n) for n in b - a)
        u, lost, bed = np.zeros((*self.shape, 3), np.float32), np.zeros(self.shape, np.float32), np.full(self.shape, np.nan)
        new = np.ones(self.shape, bool)
        if old is not None:
            s = tuple(slice(int(q), int(q + n)) for q, n in zip(old[0] - self.first, old[1], strict=True))
            u[s], lost[s], bed[s], new[s] = old[2], old[3], old[4], False
        x, y = self.centres()
        i = np.argwhere(new)
        bed[new] = self.ground(x[i[:, 0]], y[i[:, 1]])
        if old is None:
            self.datum = float(np.nanmean(bed)) if np.isfinite(bed).any() else 0.0
        self.bed = bed.astype(np.float32) if old is None else bed
        self.bed = self.bed.astype(np.float64)
        self._allocate(u, lost)

    def _allocate(self, u: np.ndarray, lost: np.ndarray) -> None:
        n, f = self.nx * self.ny, (self.nx + 1) * (self.ny + 1)
        for name, m in (("u", 3 * n), ("u0", 3 * n), ("bed", n), ("fx", 4 * f), ("fy", 4 * f), ("src", n), ("lost", n),
                        ("rough", n), ("map", 4 * n), ("mapw", n), ("old", n), ("red", 8), ("clock", 4), ("info", 64)):
            self.bufs[name] = self._buffer(self.dev, 4 * m)
        void = ~np.isfinite(self.bed)
        low = (float(np.nanmin(self.bed)) if (~void).any() else 0.0) - 1.0
        self._put("bed", np.where(void, low, self.bed) - self.datum)
        self._put("rough", np.where(void, -1.0, self.rough))
        self._put("u", u)
        self._put("lost", lost)
        self._put("mapw", np.zeros(n))
        self.void = void
        self.set_inlets(self.inlets, self.rain)
        self._map(0.0)

    def _put(self, name: str, a) -> None:
        self.bufs[name].copy_from_numpy(np.ascontiguousarray(a, np.float32).view(np.uint8).ravel())

    def _get(self, name: str, n: int) -> np.ndarray:
        return fetch(self.dev, self.bufs[name], 4 * n).view(np.float32).copy()

    def reground(self) -> None:
        """Read the ground again (it was dug into, or something stands on it now); the water stays."""
        x, y = np.meshgrid(*self.centres(), indexing="ij")
        self.bed = np.asarray(self.ground(x.ravel(), y.ravel()), np.float64).reshape(self.shape)
        self._allocate(self.depths(), self.lost())

    def set_inlets(self, inlets, rain: float) -> None:
        """Springs, drains and rain from now on."""
        self.inlets, self.rain = list(inlets), float(rain)
        x, y = self.centres()
        src = np.zeros(self.shape)
        for q in self.inlets:
            d = np.hypot(x[:, None] - q.x, y[None] - q.y)
            w = np.clip((q.radius - d) / self.dx + 0.5, 0.0, 1.0) * ~self.void
            if w.sum() <= 0 and d.size and d.min() < 2 * self.dx:  # smaller than a cell: the nearest one
                w[np.unravel_index(np.argmin(d), d.shape)] = 1.0
            if w.sum() > 0:
                src += q.rate * w / (w.sum() * self.dx**2)
        self.src = src
        for q in self.showers:
            on = (np.abs(x - 0.5 * (q.lo[0] + q.hi[0])) <= 0.5 * (q.hi[0] - q.lo[0]))[:, None] & (
                np.abs(y - 0.5 * (q.lo[1] + q.hi[1])) <= 0.5 * (q.hi[1] - q.lo[1]))[None]
            src += q.rate * (on & ~self.void)
        self._put("src", src)
        self._write_info()

    def _write_info(self) -> None:
        b = self.bufs
        raw = struct.pack("<13Q2i4f", *[b[k].device_address for k in ("u", "u0", "bed", "fx", "fy", "src", "lost", "rough",
                                                                     "map", "mapw", "old", "red", "clock")],
                          self.nx, self.ny, self.dx, CFL, self.rain, self.datum)
        b["info"].copy_from_numpy(np.frombuffer(raw.ljust(256, b"\0"), np.uint8).copy())

    # -- stepping ---------------------------------------------------------------------------------------------------
    def _go(self, rec, name: str, count: int, arg: float = 0.0) -> None:
        at = self.bufs["info"].device_address
        for o in range(0, max(count, 1), CHUNK):
            rec.dispatch(self.k[name], min(CHUNK, count - o), struct.pack("<Qfi", at, arg, o), barrier=o + CHUNK >= count)

    def run(self, dt: float) -> int:
        """Advance ``dt`` seconds; returns the steps taken."""
        self.time += dt
        if not self.nx:
            return 0
        left, start, total = float(dt), True, 0
        since = 0.0  # seconds since ``old`` was kept
        while True:
            n, f = self.nx * self.ny, (self.nx + 1) * (self.ny + 1)
            rec = self.rp.record()
            if start:
                self._go(rec, "fd_open", 1, left)
                self._go(rec, "fd_start", n)
                start, since, before = False, 0.0, 0
            for _ in range(BATCH):
                self._go(rec, "fd_clear", 1)
                self._go(rec, "fd_reduce", n)
                self._go(rec, "fd_tick", 1)
                for stage in (0.0, 1.0):
                    self._go(rec, "fd_flux", f)
                    self._go(rec, "fd_rate", n)
                    self._go(rec, "fd_step", n, stage)
            rec.end()
            rec.submit()
            rec.free()
            clock = self._get("clock", 3)
            red = self.bufs["red"].to_numpy().view(np.uint32)[:5]
            went, left = left - float(clock[1]), float(clock[1])
            since += went
            self.put_in += went * (float(self.src[self.src > 0].sum()) + self.rain * float((~self.void).sum())) * self.dx**2
            total += int(clock[2]) - before
            before = int(clock[2])
            if total > 200_000:
                raise RuntimeError("flood: the water moves too fast to follow")
            if left <= 0.0:
                self._map(since)
            if red[3] > 0:  # keep dry cells round the water
                a, b = red[1:3].astype(np.int64), red[3:5].astype(np.int64)
                if (a < MARGIN // 2).any() or (b > np.array(self.shape) - MARGIN // 2).any():
                    was = self.shape
                    self.cover((self.first + a) * self.dx, (self.first + b) * self.dx)
                    start = self.shape != was
            if left <= 0.0:
                break
        self.steps = total
        self.speed = float(red[:1].view(np.float32)[0])
        return total

    def _map(self, dt: float) -> None:
        rec = self.rp.record()
        self._go(rec, "fd_map", self.nx * self.ny, dt)
        rec.end()
        rec.submit()
        rec.free()

    # -- reading ----------------------------------------------------------------------------------------------------
    def depths(self) -> np.ndarray:
        """(nx, ny, 3): depth, depth x speed."""
        return self._get("u", 3 * self.nx * self.ny).reshape(self.nx, self.ny, 3)

    def lost(self) -> np.ndarray:
        """(nx, ny) metres of water drained or fallen off the edge, per cell."""
        return self._get("lost", self.nx * self.ny).reshape(self.shape)

    def read_map(self) -> np.ndarray:
        """(nx, ny, 4): surface height, speed (x, y), depth."""
        return self._get("map", 4 * self.nx * self.ny).reshape(self.nx, self.ny, 4)

    def set_level(self, x: float, y: float, level: float, half=None) -> None:
        """A lake: water up to ``level`` in the hollow round (x, y), as far as it reaches without running over. Where the
        ground does not hold it (it would reach further than 8 times ``half``, the half sizes of its box, from the
        middle), only the box is filled, and its water runs out."""
        from scipy.ndimage import label

        self.cover((x, y), (x, y))
        while True:
            under = np.where(self.void, True, self.bed < level)
            part, _ = label(under)
            i = tuple(np.floor(np.array([x, y]) / self.dx).astype(np.int64) - self.first)
            if not ((0 <= np.array(i)) & (np.array(i) < self.shape)).all() or not part[i]:  # (off a full map, or dry)
                return
            wet = part == part[i]
            w = np.argwhere(wet)
            a, b = w.min(0), w.max(0) + 1
            if half is not None:
                mid, half = np.array([x, y]), np.asarray(half, np.float64)
                if (np.maximum(mid - (self.first + a) * self.dx, (self.first + b) * self.dx - mid) > 8.0 * half.max()).any():
                    self.cover(mid - half, mid + half)
                    cx, cy = self.centres()
                    wet = (np.abs(cx[:, None] - x) <= half[0]) & (np.abs(cy[None] - y) <= half[1])
                    break
            if self.full or ((a >= 2).all() and (b <= np.array(self.shape) - 2).all()):
                break
            self.cover((self.first + a - BLOCK) * self.dx, (self.first + b + BLOCK) * self.dx)
        u = self.depths()
        have = np.where(wet & ~self.void, np.maximum(level - np.nan_to_num(self.bed), 0.0), 0.0)
        more = np.maximum(have - u[..., 0], 0.0)
        self.put_in += float(more.astype(np.float64).sum()) * self.dx**2
        u[..., 0] += more
        self._put("u", u)
        self._map(0.0)

    def volume(self) -> float:
        return float(self.depths()[..., 0].astype(np.float64).sum()) * self.dx**2 if self.nx else 0.0

    def before_checkpoint(self) -> None:
        if self.nx:
            self.ckpt_u, self.ckpt_lost = self.depths(), self.lost()

    def after_restore(self) -> None:
        if self.nx:
            self._allocate(self.ckpt_u, self.ckpt_lost)
