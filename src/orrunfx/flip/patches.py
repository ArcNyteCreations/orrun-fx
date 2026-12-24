# SPDX-License-Identifier: GPL-3.0-or-later
"""Patches of full water that place themselves in open water (docs/LIQUID.md "Open water").

Open water (the sea's wave sum, a river's height map: a *source*) is cheap wherever nothing happens in it. ``Patches``
joins a ``FlipCore`` to it where something does: square tiles of simulated water are switched on round the things in or
about to enter the water, follow them, and go off again a while after they have left. There is no box to place or size.

- A tile that comes on is filled at once with water that moves as the source says; the two cells round the patches are
  filled again every substep, so water flows in and out (flip.slang, ``fo_*``).
- A tile that goes off is first eased to the source's motion, so nothing pops.
- Each tile has its own floor: deep enough for the waves, and for what floats in it.
- Each patch (tiles that touch) keeps the source's level: what is missing flows in through its sides. It is counted on
  tiles with nothing solid in them, since a floating thing takes the place of water.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from .ocean import CATCH_UP, G, LAYER, LEVELS, Ocean, OceanTank, in_chunks

ENTRIES = ("fo_tick", "fo_spare", "fo_want", "fo_place", "fo_fill", "fo_have")
CELLS = 8  # cells a tile is wide (or a multiple, over a coarse height map)
ROUND = 12  # cells of water kept round a thing, at least
LOOK = 0.4  # s: things are met this long before they reach the water, and led by it
LINGER = 2.0  # s a tile stays after what it was for has left
CLOSE = 1.0  # s it is then eased back over
UNDER = 4  # cells of water kept under what floats
WAVES = 2.25  # wave heights of water kept under still water (docs/plans/large-water.md: deeper changes nothing)
OFF = 1.0e30
AT_ONCE = 1 << 16  # cells filled in one pass


@dataclass
class Need:
    """Water wanted in ``lo`` .. ``hi`` (x, y), down to ``floor`` (z); ``solid``: something solid is in ``slo`` .. ``shi``."""

    lo: tuple[float, float]
    hi: tuple[float, float]
    floor: float
    slo: tuple[float, float] | None = None
    shi: tuple[float, float] | None = None


class Sea:
    """The sea as a source of water: ``ocean``'s waves about still water at ``level``."""

    is_map = False

    def __init__(self, ocean: Ocean, level: float = 0.0):
        self.ocean, self.level = ocean, float(level)
        self.wave = ocean.wave_height()

    def base(self, dx: float) -> float:
        """Depth of water simulated under the waves."""
        return max(WAVES * self.wave, 6 * dx)

    def lowest(self) -> float:
        return self.level - self.ocean.depth if self.ocean.depth > 0 else -math.inf

    def crest(self, lo, hi) -> float:
        return self.level + 0.9 * self.wave  # (higher crests are rare, and the layer still reaches 1.5 wave heights)

    def begin(self, bufs, time: float, deep: float) -> float:
        """The tables at ``time`` into the buffers; the water's top speed."""
        tables = self.ocean.tables(time, deep)
        eta, vel = tables
        bufs["eta"].copy_from_numpy(eta.view(np.uint8).ravel())
        bufs["vel"].copy_from_numpy(vel.view(np.uint8).ravel())
        self.read = OceanTank.sampler(self.ocean, time, deep, tables=tables)
        return float(sum(np.sqrt((v[0] ** 2).sum(-1)).max() for v in vel))

    def look(self, time: float):
        """surface(xy) at any time."""
        read = OceanTank.sampler(self.ocean, time, 1.0)
        return lambda xy: self.level + read(np.column_stack([xy, np.zeros(len(xy))]), True)

    def seen(self, time: float):
        """``look`` for the eye: smooth between the tables' places, where the solver's straight lines show as facets."""
        read = self.ocean.smooth(time)
        return lambda xy: self.level + read(xy)

    def surface(self, xy: np.ndarray) -> np.ndarray:
        """The surface's z at places, as of the last ``begin``."""
        return self.level + self.read(np.column_stack([xy, np.zeros(len(xy))]), True)

    def height(self, xy: np.ndarray, time: float) -> np.ndarray:
        """The water's surface at any time."""
        return self.look(time)(xy)

    def current(self, xy: np.ndarray) -> np.ndarray:
        """(m, 3) how the water there drifts: waves only swing to and fro."""
        return np.zeros((len(xy), 3))

    def volume(self, tiles: np.ndarray, floor: np.ndarray, size: float) -> np.ndarray:
        """Water over ``floor`` in each tile (its number from 0, 0 on), as of the last ``begin``."""
        g = (np.arange(4) + 0.5) / 4
        at = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(1, -1, 2)
        z = self.surface(((tiles[:, None, :] + at) * size).reshape(-1, 2)).reshape(len(tiles), -1)
        return np.maximum(z - floor[:, None], 0.0).mean(1) * size * size


class Patches:
    """Joins ``core`` (no particles yet; its origin on whole tiles) to ``source``. ``most``: particles there may be."""

    def __init__(self, core, source, reach: float = 0.0, most: int = 8_000_000, time: float = 0.0, tile_cells: int = CELLS):
        from ..simkit.prims import Kernels, buffer

        self.core, self.source, self.reach, self.most = core, source, float(reach), int(most)
        self.t0 = float(time)
        dx = core.dx
        self.cells = int(tile_cells)
        self.size = self.cells * dx  # of a tile [m]
        self.width = self.size
        self.rate = 4.0 * math.sqrt(G / self.width)
        self.k = Kernels.get(core.rp, "flip.slang", ENTRIES)
        self._buffer = buffer
        self.bufs = {}
        o = getattr(source, "ocean", None)
        if o is not None:
            p, n = len(o.patches), o.n
            for name, m in (("eta", p * n * n), ("vel", p * LEVELS * n * n * 3)):
                self.bufs[name] = buffer(core.dev, 4 * m)
        self.bufs["count"] = buffer(core.dev, 16)
        self._places = self._parts = 0  # room for places in the layer, and for particles
        self._now = SimpleNamespace(layer=np.zeros((0, 3), np.int32), written=False)  # (made again from the tiles, so not checkpointed)
        core.bufs["ocean_info"] = buffer(core.dev, 256)
        core.ocean = self
        self.reset()

    # -- state ------------------------------------------------------------------------------------------------------
    def reset(self) -> None:
        self.time, self.calls, self.missing, self.speed = self.t0, 0, 0, 0.0
        self.at = np.zeros(2, np.int64)  # the window's first tile
        self.floor = np.full((0, 0), OFF)  # per tile of the window: its floor, over 1e29: off
        self.calm = np.zeros((0, 0))  # s since it was last asked for
        self.solid = np.zeros((0, 0), bool)  # something solid is in it
        self.high = np.zeros((0, 0), np.int64)  # over a map: the cell its layer reaches up to, per tile and round them
        self.inflow = np.zeros(0)
        self.have = np.zeros(0)  # particles in each patch's counted tiles after the last call
        self.fresh = True  # ``have`` is not known yet
        self.short = 0  # things left without full water for want of room
        self._todo: list = []
        self._changed = self._tiles_new = True
        if self.core.n:
            self.core.write("flag", np.full(self.core.n, 2, np.uint32))

    @property
    def on(self) -> np.ndarray:
        return self.floor < 0.1 * OFF

    @property
    def active(self) -> bool:
        return bool(self.on.any())

    def tiles(self) -> np.ndarray:
        """(m, 2) the active tiles; tile (i, j) covers i .. i + 1 and j .. j + 1 times ``size``."""
        return np.argwhere(self.on) + self.at

    def bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        t = self.tiles()
        return (t.min(0) * self.size, (t.max(0) + 1) * self.size) if len(t) else None

    # -- where water is wanted --------------------------------------------------------------------------------------
    def need(self, lo, hi, vel) -> Need | None:
        """The water a thing in the box ``lo`` .. ``hi`` moving at ``vel`` asks for; None: it does not touch any."""
        lo, hi, vel = (np.asarray(a, np.float64) for a in (lo, hi, vel))
        dx, s = self.core.dx, self.source
        size = hi - lo
        ahead = vel * LOOK
        g = -float(self.core.gravity[2])
        low = float(lo[2] + min(ahead[2], 0.0) - 0.5 * max(g, 0.0) * LOOK**2)
        round_ = max(self.reach, ROUND * dx, float(size[:2].max()))
        a = np.minimum(lo[:2], lo[:2] + ahead[:2]) - round_
        b = np.maximum(hi[:2], hi[:2] + ahead[:2]) + round_
        crest = s.crest(a, b)
        if not low < crest:
            return None
        still = min(crest, s.level) if s.level is not None else crest
        base = s.base(dx)
        if hi[2] < still - 2.0 * base - 1.5 * float(size[2]):  # sunk: out of reach of the waves and of any view
            return None
        floor = min(still - base, float(lo[2] + min(ahead[2], 0.0)) - UNDER * dx)
        return Need(tuple(a), tuple(b), max(floor, s.lowest()), tuple(lo[:2] - dx), tuple(hi[:2] + dx))

    def aim(self, needs: list[Need], dt: float) -> None:
        """Switch tiles on where ``needs`` ask for water and off where nothing has for a while."""
        T, dx = self.size, self.core.dx
        rects = []
        for q in needs:
            a = np.floor(np.asarray(q.lo) / T + 1e-9).astype(np.int64)
            b = np.maximum(np.ceil(np.asarray(q.hi) / T - 1e-9).astype(np.int64), a + 1)
            rects.append((a, b, self._snap(q.floor)))
        self._window(rects)
        want = np.full(self.floor.shape, OFF)
        solid = np.zeros(self.floor.shape, bool)
        self.short = 0
        room = self.most - int(self._estimate(self.floor))
        for q, (a, b, f) in zip(needs, rects, strict=True):
            i, j = a - self.at, b - self.at
            w, high = want[i[0]:j[0], i[1]:j[1]], None
            if self.source.is_map:  # over a sloping ground each tile has its own floor
                t = np.stack(np.meshgrid(np.arange(a[0], b[0]), np.arange(a[1], b[1]), indexing="ij"), -1).reshape(-1, 2)
                bed, enough, high = self.source.floors(t, T, dx)
                f = np.maximum(bed, np.minimum(enough, f)).reshape(w.shape)
                f = float(self.core.origin[2]) + np.floor((f - float(self.core.origin[2])) / dx + 1e-6) * dx
            now = np.minimum(np.minimum(self.floor[i[0]:j[0], i[1]:j[1]], w), OFF)
            high = self._top() if high is None else high.reshape(w.shape)
            more = (np.where(now < 0.1 * OFF, now, high) - f).clip(0.0).sum() * T * T * 8.0 / dx**3
            if more > room:
                self.short += 1
                continue
            room -= int(more)
            np.minimum(w, f, out=w)
            if q.slo is not None:
                c = np.floor(np.asarray(q.slo) / T).astype(np.int64) - self.at
                d = np.floor(np.asarray(q.shi) / T).astype(np.int64) - self.at + 1
                c, d = np.maximum(c, 0), np.minimum(d, self.floor.shape)
                solid[c[0]:d[0], c[1]:d[1]] = True
        if self.source.is_map:  # water comes and goes inside these, which full water would not see: it stays out
            for i in self.source.kept_out(T) - self.at:
                if (i >= 0).all() and (i < want.shape).all():
                    want[i[0], i[1]] = OFF
        asked = want < 0.1 * OFF
        was = self.on
        calm = np.where(asked, 0.0, self.calm + dt)
        keep = was & (asked | (calm < LINGER + CLOSE))
        floor = np.where(asked, np.minimum(want, self.floor), np.where(keep, self.floor, OFF))
        if not np.array_equal(solid, self.solid):
            self.solid, self._tiles_new = solid, True
        if (calm > LINGER)[keep].any() or (self.calm > LINGER)[keep].any():
            self._tiles_new = True
        self.calm = calm
        if not np.array_equal(floor, self.floor):
            self._todo.append((floor, self.floor.copy(), self.at.copy()))
            self.floor = floor
            self._changed = self.fresh = True

    def _snap(self, z: float) -> float:
        """The cell plane at or under ``z``."""
        o = float(self.core.origin[2])
        return o + math.floor((z - o) / self.core.dx + 1e-6) * self.core.dx

    def _top(self) -> float:
        return self.source.level if self.source.level is not None else self.source.highest()

    def _estimate(self, floor) -> float:
        on = floor < 0.1 * OFF
        if not on.any():
            return 0.0
        wave = getattr(self.source, "wave", 0.0)
        t = np.argwhere(on) + self.at
        if self.source.is_map:
            v = self.source.volume(t, floor[on], self.size)
        else:
            v = (self.source.level + 0.5 * wave - floor[on]) * self.size**2
        return 8.0 * float(v.sum()) / self.core.dx**3

    def _window(self, rects) -> None:
        """The window over every active tile and every rectangle asked for."""
        on = np.argwhere(self.on)
        lo = [r[0] for r in rects] + ([on.min(0) + self.at] if len(on) else [])
        hi = [r[1] for r in rects] + ([on.max(0) + 1 + self.at] if len(on) else [])
        if not lo:
            self.at, shape = np.zeros(2, np.int64), (0, 0)
        else:
            a, b = np.min(lo, 0) - 1, np.max(hi, 0) + 1
            if (a >= self.at).all() and (b <= self.at + self.floor.shape).all() and self.floor.size <= 4 * np.prod(b - a) + 256:
                return
            a, b = a - 3, b + 3
            shape = tuple(int(v) for v in b - a)
            if shape[0] * shape[1] > 16_000_000:
                raise ValueError("open water: the things floating in it are too far apart for one water solver")
        out = []
        for arr, fill in ((self.floor, OFF), (self.calm, 0.0), (self.solid, False)):
            new = np.full(shape, fill, arr.dtype)
            if len(on) and shape != (0, 0):
                s = on + self.at - a
                new[s[:, 0], s[:, 1]] = arr[on[:, 0], on[:, 1]]
            out.append(new)
        if shape != (0, 0):
            self.at = a
        self.floor, self.calm, self.solid = out
        self.high = np.zeros((0, 0), np.int64)
        self._changed = True

    # -- the core calls these (flip/core.py run) ----------------------------------------------------------------------
    def begin(self, dt: float) -> bool:
        """Ready for the next ``dt`` seconds; False: nothing to simulate."""
        if not self.active and not self._todo:
            return False
        dx = self.core.dx
        self.deep = self._top() + 1.5 * getattr(self.source, "wave", 0.0) - float(self.floor[self.on].min()) + LAYER * dx if self.active else dx
        self.speed = self.source.begin(self.bufs, self.time + 0.5 * dt, self.deep)
        if not self.active:  # the last tiles went
            self._todo.clear()
            self._changed = False
            self.core.write("flag", np.full(self.core.n, 2, np.uint32))
            self._now.written = False
            self.have = np.zeros(0)
            return False
        if self.source.is_map:
            self._follow()
        if (self._todo or self._changed) and self._now.written:  # the layer round the old tiles goes, or it would lie double in the new ones
            rec = self.core.rp.record()
            self._go(rec, "fo_spare", self.core.n)
            rec.end()
            rec.submit()
            rec.free()
        if self._changed:
            self._build()
        self._level(dt)
        self._write_info(len(self._now.layer))
        if self._todo:
            self._fill()
        self.rewind()
        return True

    def _follow(self) -> None:
        """The layer round the tiles reaches over the river's surface: build it again when that has risen or sunk."""
        on = np.pad(self.on, 2)
        near = np.any([np.roll(on, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)], 0)[1:-1, 1:-1]
        k = np.argwhere(near)
        high = np.zeros(near.shape, np.int64)
        z = self.source.tops((k - 1 + self.at + 0.5) * self.size, self.size)
        high[k[:, 0], k[:, 1]] = np.ceil((z - self.core.origin[2]) / self.core.dx).astype(np.int64) + 1
        if self.high.shape != high.shape or ((high > self.high) | (high < self.high - 1)).any():
            self.high, self._changed = high, True

    def _build(self) -> None:
        """The patches (tiles that touch) and the layer of cells round them, for the tiles as they are now."""
        from scipy.ndimage import label

        self.part, n = label(self.on, np.ones((3, 3)))
        self.part -= 1
        if n != len(self.inflow):
            self.inflow = np.zeros(n)
        self._now.layer = self._cells(self.on, None)
        self._room(8 * len(self._now.layer))
        self.bufs["cells"].copy_from_numpy(self._padded(self._now.layer))
        self._changed = False
        self._tiles_new = True

    def _cells(self, on: np.ndarray, was) -> np.ndarray:
        """``was`` None: the cells of the layer round the active tiles and under their floors. Else: the cells of
        tiles that are new since the floors ``was`` (from the window's own corner), or deeper. (m, 3), counted from the
        core's origin."""
        dx, C_, o = self.core.dx, self.cells, self.core.origin
        F = np.where(self.on, np.round((self.floor - o[2]) / dx), 1e9)
        F = np.pad(F, 1, constant_values=1e9)
        nx, ny = on.shape
        near = np.zeros((nx + 2, ny + 2), bool)
        if was is None:
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    near |= np.roll(F < 1e8, (i, j), (0, 1))
        else:
            near[1:-1, 1:-1] = on & (self.floor < was - 0.5 * dx)
        k = np.argwhere(near)
        if not len(k):
            return np.zeros((0, 3), np.int32)
        own = F[k[:, 0], k[:, 1]]
        first = (k - 1 + self.at) * C_ - np.round(np.asarray(o[:2]) / dx).astype(np.int64)
        top = self.high[k[:, 0], k[:, 1]] if self.source.is_map else (
            np.full(len(k), math.ceil((self.source.level + 1.5 * self.source.wave - o[2]) / dx) + 1))
        if was is not None:
            w = np.pad(was, 1, constant_values=OFF)[k[:, 0], k[:, 1]]
            lo = np.repeat(own[:, None, None], C_, 1).repeat(C_, 2)
            end = np.where(w < 0.1 * OFF, np.round((w - o[2]) / dx), top)
            hi = np.repeat(end[:, None, None], C_, 1).repeat(C_, 2)
        else:
            lo = np.full((len(k), C_, C_), 1e9)
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    f = F[np.clip(k[:, 0] + i, 0, nx + 1), np.clip(k[:, 1] + j, 0, ny + 1)][:, None, None]
                    a = slice(0, LAYER) if i < 0 else slice(C_ - LAYER, C_) if i > 0 else slice(None)
                    b = slice(0, LAYER) if j < 0 else slice(C_ - LAYER, C_) if j > 0 else slice(None)
                    lo[:, a, b] = np.minimum(lo[:, a, b], np.where(f < 1e8, f - LAYER, 1e9))
            hi = np.where(own < 1e8, own, top)[:, None, None] * np.ones((1, C_, C_))
        n = np.clip(hi - lo, 0, None).astype(np.int64)
        idx = np.nonzero(n.ravel())[0]
        if not len(idx):
            return np.zeros((0, 3), np.int32)
        q, i, j = np.unravel_index(idx, n.shape)
        n, lo = n.ravel()[idx], lo.ravel()[idx].astype(np.int64)
        r = np.repeat(np.arange(len(idx)), n)
        z = np.arange(len(r)) - np.repeat(np.cumsum(n) - n, n) + lo[r]
        return np.stack([(first[q, 0] + i)[r], (first[q, 1] + j)[r], z], 1).astype(np.int32)

    def _room(self, places: int) -> None:
        """Buffers for ``places`` places and for the core's particles."""
        from ..simkit.prims import Scan

        c, b = self.core, self.bufs
        want = 8 * len(self._now.layer) + self._estimate(self.floor)
        if c.n < 1.05 * want + 1024:
            c.grow(int(1.4 * want) + 4096)
        if places > self._places:
            self._places = int(1.5 * places) + 1024
            for name in ("want", "want_sum", "place"):
                b[name] = self._buffer(c.dev, 4 * self._places)
            b["cells"] = self._buffer(c.dev, 12 * (self._places // 8 + 1))
            self.scan_want = Scan(c.rp, self._places)
            c._drop_recordings()
        if c.n != self._parts:
            self._parts = c.n
            for name in ("spare", "spare_sum"):
                b[name] = self._buffer(c.dev, 4 * c.n)
            self.scan_spare = Scan(c.rp, c.n)
            c._drop_recordings()

    def _tile_rows(self) -> np.ndarray:
        rows = np.zeros((*self.floor.shape, 4), np.float32)
        rows[..., 0] = np.where(self.on, self.floor, 1e30)
        rows[..., 1] = np.maximum(self.part, 0)
        rows[..., 2] = np.where(self.on, np.clip((self.calm - LINGER) / CLOSE, 0.0, 1.0), 0.0)
        rows[..., 3] = self._counted()
        return rows

    def _counted(self) -> np.ndarray:
        """The tiles a patch's level is read on: those with nothing solid in them (all of them where there is no such)."""
        clean = self.on & ~self.solid
        some = np.bincount(self.part[clean], minlength=len(self.inflow)) > 0
        return clean | (self.on & ~some[np.maximum(self.part, 0)])

    def _level(self, dt: float) -> None:
        """What has to flow in through each patch's sides for it to keep the source's level."""
        t = np.argwhere(self.on)
        part = self.part[self.on]
        want = self.source.volume(t + self.at, self.floor[self.on], self.size)
        n = len(self.inflow)
        counted = self._counted()[self.on]
        total, seen = (np.bincount(part[m], want[m], n) for m in (np.ones(len(part), bool), counted))
        if self.fresh:
            self.inflow = np.zeros(n)
        else:
            short = (seen - self.have * self.core.dx**3 / 8.0) * total / np.maximum(seen, 1e-9)
            on = np.pad(self.on, 1)
            sides = sum((~np.roll(on, s, a) & on)[1:-1, 1:-1].astype(int) for a in (0, 1) for s in (1, -1))[self.on]
            deep = want / self.size**2
            area = sides * self.size * deep + (self.size**2 if self._open_floor() else 0.0)
            gates = np.maximum(np.bincount(part, area, n), 1e-9)
            most = 0.5 * np.sqrt(G * np.maximum(total / np.maximum(np.bincount(part, minlength=n) * self.size**2, 1e-9), 1e-3))
            self.inflow = np.clip(short / max(CATCH_UP, 2.0 * dt) / gates, -most, most)
        self.speed += float(np.abs(self.inflow).max(initial=0.0))

    def _open_floor(self) -> bool:
        return not self.source.is_map and not float(self.floor[self.on].min()) <= self.source.lowest() + 0.5 * self.core.dx

    def _write_info(self, cells: int) -> None:
        c, b, s = self.core, self.bufs, self.source
        rows = self._tile_rows()
        if "tiles" not in b or b["tiles"].size < rows.nbytes:
            b["tiles"] = self._buffer(c.dev, 2 * rows.nbytes)
            self._tiles_new = True
        if self._tiles_new:
            b["tiles"].copy_from_numpy(rows.view(np.uint8).ravel())
            self._tiles_new = False
        n = len(self.inflow)
        if "flow" not in b or b["flow"].size < 4 * n:
            b["flow"], b["have"] = self._buffer(c.dev, 8 * n + 64), self._buffer(c.dev, 8 * n + 64)
        b["flow"].copy_from_numpy(self.inflow.astype(np.float32).view(np.uint8).ravel())
        o = getattr(s, "ocean", None)
        sizes = ([q.size for q in o.patches] + [1.0] * 3)[:3] if o is not None else [1.0] * 3
        z = c._dummy
        raw = struct.pack("<9Q4i14f2i5Q4i4f4i", *[b.get(k, z).device_address for k in (
            "eta", "vel", "spare", "spare_sum", "want", "want_sum", "place", "cells", "count")],
            o.n if o is not None else 0, len(o.patches) if o is not None else 0, LEVELS, 8 * cells, *sizes,
            0.0, 0.0, 0.0, 0.0, 0.0, float(s.level or 0.0), self.deep, o.depth if o is not None else 0.0, self.width,
            self.rate, 0.0, int(self._open_floor()), 1,
            *[b.get(k, z).device_address for k in ("tiles", "have", "flow", "map", "mapw")],
            int(self.at[0]), int(self.at[1]), *self.floor.shape, self.size, *(s.corner if s.is_map else (0.0, 0.0)),
            s.cell if s.is_map else 1.0, *(s.shape if s.is_map else (2, 2)), int(s.is_map), self._places)
        c.bufs["ocean_info"].copy_from_numpy(np.frombuffer(raw, np.uint8).copy())
        c._write_info()
        self._now.written = True

    def _fill(self) -> None:
        """Water into the tiles that came on, and into what became deeper."""
        c = self.core
        first, at = self._todo[0][1], self._todo[0][2]  # (the floors before everything still to do)
        self._todo.clear()
        was = np.full(self.floor.shape, OFF)
        on = np.argwhere(first < 0.1 * OFF)
        s = on + at - self.at
        ok = ((s >= 0) & (s < self.floor.shape)).all(1)
        was[s[ok, 0], s[ok, 1]] = first[on[ok, 0], on[ok, 1]]
        cells = self._cells(self.on, was)
        if not len(cells):
            return
        self._room(8 * min(len(cells), AT_ONCE))
        c._walls_now()
        for a in range(0, len(cells), AT_ONCE):
            part = cells[a : a + AT_ONCE]
            self.bufs["cells"].copy_from_numpy(self._padded(part))
            self._write_info(len(part))
            self.bufs["count"].copy_from_numpy(np.array([0x40000000 + self.calls * 4096 + a, 0, 0, 0], np.uint32).view(np.uint8))
            rec = c.rp.record()
            self.record(rec)
            rec.end()
            rec.submit()
            self.missing += int(self.bufs["count"].to_numpy().view(np.uint32)[1])
            rec.free()
        self.bufs["cells"].copy_from_numpy(self._padded(self._now.layer))
        self._write_info(len(self._now.layer))

    def _padded(self, cells: np.ndarray) -> np.ndarray:
        full = np.zeros(self.bufs["cells"].size // 4, np.int32)
        full[: cells.size] = cells.ravel()
        return full.view(np.uint8)

    def refit(self) -> None:
        """The core has more particles than when this call began."""
        self._room(0)
        self._write_info(len(self._now.layer))

    def rewind(self) -> None:
        self.bufs["count"].copy_from_numpy(np.array([(self.calls * 4096) & 0x3FFFFFFF, 0, 0, 0], np.uint32).view(np.uint8))

    def record(self, rec) -> None:
        c, b = self.core, self.bufs
        rec.dispatch(self.k["fo_tick"], 1, c._push())
        self._go(rec, "fo_spare", c.n)
        self._go(rec, "fo_want", self._places)
        self.scan_spare.record(rec, b["spare"], b["spare_sum"], c.n)
        self.scan_want.record(rec, b["want"], b["want_sum"], self._places)
        self._go(rec, "fo_place", self._places)
        self._go(rec, "fo_fill", c.n)

    _go = in_chunks

    def end(self, dt: float) -> None:
        self.time += dt
        self.calls += 1
        if not self.active:
            return
        self.missing += int(self.bufs["count"].to_numpy().view(np.uint32)[1])
        c, n = self.core, len(self.inflow)
        self.bufs["have"].copy_from_numpy(np.zeros(self.bufs["have"].size, np.uint8))
        rec = c.rp.record()
        self._go(rec, "fo_have", c.n)
        rec.end()
        rec.submit()
        self.have = self.bufs["have"].to_numpy().view(np.uint32)[:n].astype(np.float64)
        rec.free()
        self.fresh = False

    # -- checkpoints -----------------------------------------------------------------------------------------------
    def after_restore(self) -> None:
        self._todo = []
        self._changed = self._tiles_new = True
        self._now.written = False
        self._places = self._parts = 0  # its buffers may be of another size than the saved run's
        if self.active:  # the info block as the last step left it: the next one retires the layer by it
            self._build()
            self._write_info(len(self._now.layer))

    def holds(self, centre: np.ndarray, half: np.ndarray) -> np.ndarray:
        """Which boxes are in simulated water: their middle over an active tile, their top over its floor."""
        i = np.floor(centre[:, :2] / self.size).astype(np.int64) - self.at
        ok = ((i >= 0) & (i < self.floor.shape)).all(1)
        out = np.zeros(len(centre), bool)
        out[ok] = centre[ok, 2] + half[ok, 2] > self.floor[i[ok, 0], i[ok, 1]]
        return out

    # -- drawing -----------------------------------------------------------------------------------------------------
    def cell_mask(self) -> tuple[np.ndarray, np.ndarray]:
        """(first cell, mask of the cell columns that are simulated), with a margin of a tile."""
        m = np.pad(self.on, 1)
        return (self.at - 1) * self.cells, np.repeat(np.repeat(m, self.cells, 0), self.cells, 1)

    def sheet(self, extent: float, lo=(0.0, 0.0), hi=(0.0, 0.0), most: int = 560, top=None,
              widest: float = np.inf, draw=None):
        """The source's surface now, ``extent`` metres round ``lo`` .. ``hi`` and the patches (flip/sheet.py)."""
        from .sheet import build

        surface = self.source.seen(self.time)
        lo, hi = np.asarray(lo, np.float64)[:2], np.asarray(hi, np.float64)[:2]
        first, mask, b = np.zeros(2, np.int64), None, self.bounds()
        if b is not None:
            lo, hi = np.minimum(lo, b[0]), np.maximum(hi, b[1])
            first, mask = self.cell_mask()
        return build(surface, self.core.dx, lo - extent, hi + extent, first, mask, top, most, widest, draw)
