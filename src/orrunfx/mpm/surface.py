# SPDX-License-Identifier: GPL-3.0-or-later
"""MPM material as a brick store (unified/bricks.py): its surface rendered directly, like any field object, with
no mesh in between (docs/MPM.md, "Surfaces").

The distance is Zhu and Bridson's particle surface on the sims' GPU (``shaders/mpm_surface.slang``, neighbours
through simkit's hash grid). ``store`` builds the bricks there too: ``BrickStore.from_distance``'s sparse build
(the same levels, cull, quantisation and keep rule) as compute passes, so only the kept bricks come back to the
host, in the store format the Rust core, the renderers and saving read. ``reference_store`` is that build run by
``from_distance`` itself over ``distance`` (the tests' twin). Every frame of one solver uses the same grid (origin
and levels fixed by the domain), so stores of successive frames line up brick for brick.
"""

from __future__ import annotations

import math
import struct
from types import SimpleNamespace

import numpy as np

from ..simkit.prims import HashGrid, Kernels, Scan, buffer
from ..simkit.readback import fetch
from .core import CHUNK

SUBMIT = 1 << 20  # most threads that search neighbours in one submit: Windows resets a GPU after 2 s on one
PART = 1 << 19  # most bricks whose corners are held at once: 256 MB in each of two buffers
SEARCH = ("surf_eval", "surf_rest", "surf_aniso", "bb_cull", "bb_corners")  # the kernels that do
KERNEL_RADIUS = 2.0  # spacings
PARTICLE_RADIUS = 0.6  # spacings: the surface sits this far out from the outer particles' centres
LIPSCHITZ = 1.5
ENTRIES = ("surf_eval", "surf_rest", "surf_aniso", "bb_top", "bb_cull", "bb_compact", "bb_corners", "bb_keep", "bb_gather", "bb_last",
           "bb_kids")
BUILD_FMT = "<9Q7f8i"  # shaders/mpm_surface.slang BuildArgs
BUILD_BYTES = 144
BAND_CELLS = 4.0  # unified.bricks.BAND
PARTICLE_RADIUS_ANISO = 0.7  # spacings: the smoothed centres sit inside the outer particles (Yu-Turk shrink)
SMOOTH = 0.5  # Yu-Turk lambda: how far each centre steps towards its neighbours' mean
FLAKE_KERNEL = 1.3  # spacings a flake of snow that came apart reaches: only what nearly touches it joins it
STRETCH = 3.0  # most kernel stretch (largest / smallest spread); kernels reach STRETCH^(2/3) R at most
NEIGHBOURS = 12  # fewer within R (about 33 inside): a round kernel
REST_CHANNEL = "rest_offset"  # a store's level-0 voxel channel: offset to the material's place at rest [m]
REST_RATE = 2  # cells per sample (4^3 per brick)
FAR = 8.0  # spacings out to which the nearest particle is looked for (past R)  # the particle distance is not exactly 1-Lipschitz: tracers step this much shorter


class ParticleSurface:
    """The surface of one MpmCore's particles ``first`` .. ``first + count`` (default all: one body is one range).
    ``cell``: the store's finest cell (default half a particle spacing). ``radius`` (spacings): how far out of the
    smoothed centres the surface sits (default PARTICLE_RADIUS_ANISO; less under render grains, which then show).
    ``kernel`` (spacings): how far the smoothing reaches (default KERNEL_RADIUS; wider closes small pits).
    ``smooth`` (Yu-Turk lambda): how far centres step towards their neighbours' mean (default SMOOTH).
    ``loose``: the particles may crowd closer than ``spacing`` (foam).
    ``flakes``: a pour's snow (materials.record's ``closes``): what came apart as it fell is drawn as flakes and clumps."""

    def __init__(self, core, domain_lo, domain_hi, spacing: float, cell: float | None = None, first: int = 0,
                 count: int | None = None, aniso: bool = True, radius: float | None = None, kernel: float | None = None,
                 smooth: float = SMOOTH, loose: bool = False, flakes: bool = False):
        from ..unified.bricks import BAND, BRICK

        self.core = core
        self.first = int(first)
        self.n = int(core.n - first if count is None else count)
        self.x_addr = core.bufs["x"].device_address + 12 * self.first
        self.spacing = float(spacing)
        self.cell = float(cell) if cell else 0.5 * self.spacing
        self.R = (kernel or KERNEL_RADIUS) * self.spacing
        self.smooth, self.loose = float(smooth), bool(loose)
        self.r = (radius if radius is not None else PARTICLE_RADIUS_ANISO if aniso else PARTICLE_RADIUS) * self.spacing
        self.rho0 = 4.0 * math.pi * self.R ** 3 * 16.0 / 315.0 / self.spacing ** 3
        lo, hi = np.asarray(domain_lo, np.float64), np.asarray(domain_hi, np.float64)
        ext = float((hi - lo).max())
        self.levels = max(1, int(math.ceil(math.log2(max(ext / (BRICK * self.cell), 1.0)))))
        ctop = self.cell * (1 << (self.levels - 1))
        self.origin = lo - (BAND + 1) * ctop - BRICK * ctop
        self.bounds = (lo, hi)
        self.deep = 2.0 * BAND * self.cell
        self.far = FAR * self.spacing
        dims = np.clip(np.ceil((hi - lo) / self.R).astype(int) + 2, 1, 128)
        self.grid = HashGrid(core.rp, *[int(d) for d in dims], max(self.n, 1))
        dims = np.clip(np.ceil((hi - lo) / self.far).astype(int) + 2, 3, 128)  # (3: a query's cells are all different)
        self.wide = HashGrid(core.rp, *[int(d) for d in dims], max(self.n, 1))
        self.aniso = bool(aniso)
        self.reach = self.R * (STRETCH ** (2.0 / 3.0) if self.aniso else 1.0)
        self.xbar = buffer(core.dev, 12 * max(self.n, 1))
        self.G = buffer(core.dev, 36 * max(self.n, 1))
        self.flakes = bool(flakes and aniso)
        self.size = buffer(core.dev, 4 * max(self.n, 1)) if self.flakes else self.G
        self.plast_addr = core.bufs["plast"].device_address + 8 * self.first if self.flakes else self.x_addr
        self.aargs = buffer(core.dev, 96)
        self.k = Kernels.get(core.rp, "mpm_surface.slang", ENTRIES)
        self.args = buffer(core.dev, 128)
        self._pts = None
        self._out = None
        self._rest = None
        self.evaluated = 0
        self._cap = 0  # candidates the build buffers hold
        self._corners = 0  # bricks the corner buffers hold
        self._ensure_corners(1)
        self._bargs = [buffer(core.dev, BUILD_BYTES) for _ in range(4)]
        self._count = buffer(core.dev, 16)

    def _ensure(self, m: int) -> None:
        if self._pts is None or self._pts.size < 12 * m:
            cap = max(m, 1 << 16)
            self._pts = buffer(self.core.dev, 12 * cap)
            self._out = buffer(self.core.dev, 4 * cap)

    def distance(self, p: np.ndarray) -> np.ndarray:
        """phi at points (m, 3) [m] (the grid must have been built for the current particles)."""
        p = np.ascontiguousarray(p, np.float32).reshape(-1, 3)
        m = len(p)
        if not m:
            return np.zeros(0)
        self._ensure(m)
        pts, out = self._pts, self._out
        assert pts is not None and out is not None  # sized by _ensure
        pts.copy_from_numpy(p.view(np.uint8).ravel())
        self._surf_args(m, pts, out)
        self._go([("surf_eval", m, self.args.device_address)])
        self.evaluated += m
        return fetch(self.core.dev, out, 4 * m).view(np.float32).astype(np.float64)

    def rest_offsets(self, p: np.ndarray) -> np.ndarray:
        """Per point (m, 3) the offset to where its material was at rest (surf_rest; build_grid first)."""
        p = np.ascontiguousarray(p, np.float32).reshape(-1, 3)
        m = len(p)
        if not m:
            return np.zeros((0, 3), np.float32)
        self._ensure(m)
        if self._rest is None or self._rest.size < 12 * m:
            self._rest = buffer(self.core.dev, 12 * max(m, 1 << 16))
        pts = self._pts
        assert pts is not None
        pts.copy_from_numpy(p.view(np.uint8).ravel())
        self._surf_args(m, pts, self._out, self._rest)
        self._go([("surf_rest", m, self.args.device_address)])
        self._surf_args()
        return fetch(self.core.dev, self._rest, 12 * m).view(np.float32).reshape(m, 3).copy()

    def _surf_args(self, m: int = 0, pts=None, out=None, rest=None) -> None:
        x0 = self.core.bufs["x0"].device_address + 12 * self.first
        raw = struct.pack("<4Q i 5f Q i f 4Q 2i Q", self.xbar.device_address if self.aniso else self.x_addr,
                          self.grid.info.device_address, (self.core.bufs["x"] if pts is None else pts).device_address,
                          (self._count if out is None else out).device_address, m, self.R, self.r, self.rho0,
                          self.deep, self.far, self.G.device_address, int(self.aniso), self.reach, self.x_addr, x0,
                          (self._count if rest is None else rest).device_address, self.wide.info.device_address, int(self.loose),
                          int(self.flakes), self.size.device_address)
        self.args.copy_from_numpy(np.frombuffer(raw, np.uint8).copy())

    def build_grid(self) -> None:
        """The hash grid over the particles; with ``aniso``, then their smoothed centres and kernels (surf_aniso)
        and the grid again over the centres."""
        rec = self.core.rp.record()
        n = max(self.n, 1)
        self.grid.record_build(rec, SimpleNamespace(device_address=self.x_addr), n, self.R)
        if self.aniso:
            raw = struct.pack("<4Q i 3f 2i 2Q f i", self.x_addr, self.grid.info.device_address, self.xbar.device_address,
                              self.G.device_address, self.n, self.R, self.smooth, STRETCH, NEIGHBOURS,
                              int(self.flakes), self.plast_addr, self.size.device_address, FLAKE_KERNEL * self.spacing, 0)
            self.aargs.copy_from_numpy(np.frombuffer(raw, np.uint8).copy())
            rec.end()
            rec.submit()
            rec.free()
            self._go([("surf_aniso", n, self.args.device_address)])
            rec = self.core.rp.record()
            self.grid.record_build(rec, self.xbar, n, self.R)
        self.wide.record_build(rec, self.xbar if self.aniso else SimpleNamespace(device_address=self.x_addr), n, self.far)
        rec.end()
        rec.submit()
        rec.free()

    def _box(self, x: np.ndarray | None):
        if x is None:
            x = self.core.read("x")[self.first:self.first + self.n]
        lo = np.maximum(x.min(0) - 2 * self.reach, self.bounds[0])
        hi = np.minimum(x.max(0) + 2 * self.reach, self.bounds[1])
        return lo, hi

    def reference_store(self, name: str = "", x: np.ndarray | None = None):
        """``store``'s bricks built on the host by ``BrickStore.from_distance`` over ``distance`` (slow; tests)."""
        from ..unified.bricks import BrickStore

        if self.n == 0:
            return None
        lo, hi = self._box(x)
        self.build_grid()
        return BrickStore.from_distance(self.distance, (lo, hi), self.cell, levels=self.levels,
                                        lipschitz=LIPSCHITZ, origin=self.origin, dense_top=False, name=name,
                                        edges=None)

    def _ensure_build(self, n: int) -> None:
        if n <= self._cap:
            return
        cap = max(n, 2 * self._cap, 4096)
        dev = self.core.dev
        self._ca, self._cb = buffer(dev, 12 * cap), buffer(dev, 12 * cap)
        self._flags, self._offs, self._dmin = buffer(dev, 4 * cap), buffer(dev, 4 * cap), buffer(dev, 4 * cap)
        self._scan = Scan(self.core.rp, cap)
        self._cap = cap

    def _ensure_corners(self, m: int) -> None:
        """Room for ``m`` bricks' corner values, PART at most: spray blown wide has millions of bricks to look at, and one
        buffer for all of them is more than a graphics card hands out."""
        if m > self._corners:
            self._corners = min(max(m, 2 * self._corners, 4096), PART)
            self._sdf, self._sdf_out = (buffer(self.core.dev, 512 * self._corners) for _ in range(2))

    def _bargs_for(self, slot: int, cand, out, n: int, cl: float, reach: float = 0.0, keep_d: float = 0.0,
                   top=(0, 0, 0, 1, 1, 1), at: int = 0, to: int = 0) -> int:
        """``at``: the first candidate; ``to``: where in ``out`` the first kept one goes."""
        raw = struct.pack(BUILD_FMT, self.args.device_address, cand.device_address + 12 * at, out.device_address + 12 * to,
                          self._flags.device_address, self._offs.device_address, self._sdf.device_address,
                          self._sdf_out.device_address, self._dmin.device_address + 4 * at, self._count.device_address,
                          *[float(v) for v in self.origin], cl, BAND_CELLS, reach, keep_d, int(n),
                          *[int(v) for v in top], 0)
        b = self._bargs[slot]
        b.copy_from_numpy(np.frombuffer(raw.ljust(BUILD_BYTES, b"\0"), np.uint8).copy())
        return b.device_address

    def _go(self, steps) -> None:
        """Run ``steps`` [(kernel, threads, args address) or ("scan", n)], those that search neighbours a part per submit."""
        rec = self.core.rp.record()
        for st in steps:
            if st[0] == "scan":
                self._scan.record(rec, self._flags, self._offs, st[1])
                continue
            k, threads, addr = st
            part = SUBMIT if k in SEARCH else CHUNK
            for off in range(0, max(threads, 1), part):
                rec.dispatch(self.k[k], min(part, threads - off), struct.pack("<3Q2i", self.args.device_address, addr, self.aargs.device_address, off, 0))
                if threads > part and k in SEARCH:
                    rec.end()
                    rec.submit()
                    rec.free()
                    rec = self.core.rp.record()
        rec.end()
        rec.submit()
        rec.free()

    def _run(self, steps) -> int:
        """``_go``, then count[0]."""
        self._go(steps)
        return int(self._count.to_numpy().view(np.uint32)[0])

    def store(self, name: str = "", x: np.ndarray | None = None, rest: bool = False):
        """The particles' surface now, as a sparse brick store built on the GPU (None when there are no particles).
        ``rest``: with the voxel channel REST_CHANNEL on level 0 (offsets to the material's places at rest, every
        REST_RATE cells), which the Lit view reads its textures through."""
        from ..unified.bricks import BAND, BRICK, KEEP, BrickStore, Level, VoxelChannel, morton

        if self.n == 0:
            return None
        lo, hi = self._box(x)
        self.build_grid()
        self._surf_args()
        store = BrickStore(np.asarray(self.origin, np.float64), self.cell, band=BAND, lipschitz=LIPSCHITZ,
                           dense_top=False, name=name)
        top = self.levels - 1
        ctop = self.cell * (1 << top)
        side = BRICK * ctop
        b0 = np.floor((lo - BAND * ctop - self.origin) / side).astype(np.int64)
        b1 = np.floor((hi + BAND * ctop - self.origin) / side).astype(np.int64)
        dims = b1 - b0 + 1
        n = int(np.prod(dims))
        self._ensure_build(n)
        a = self._bargs_for(0, self._ca, self._ca, n, ctop, top=(*b0, *dims))
        self._run([("bb_top", n, a)])
        built = []
        for lv in range(top, -1, -1):
            cl = self.cell * (1 << lv)
            m = 0
            if n:
                self._ensure_build(n)  # (keeps _ca's content only when it does not grow: n fits, see below)
                reach = LIPSCHITZ * (math.sqrt(3) * 0.5 * BRICK * cl + KEEP * cl)
                a = self._bargs_for(0, self._ca, self._cb, n, cl, reach=reach)
                m = self._run([("bb_cull", n, a), ("scan", n), ("bb_compact", n, a), ("bb_last", 1, a)])
            k, sdfs = 0, []
            self._ensure_corners(m)
            for at in range(0, m, PART):
                q = min(PART, m - at)
                a = self._bargs_for(1, self._cb, self._ca, q, cl, keep_d=KEEP * cl, at=at, to=k)
                got = self._run([("bb_corners", 128 * q, a), ("bb_keep", q, a), ("scan", q), ("bb_gather", 128 * q, a),
                                 ("bb_last", 1, a)])
                # only what was kept: the buffers have room for the largest level of any frame so far
                sdfs.append(fetch(self.core.dev, self._sdf_out, 512 * got).reshape(got, 512).copy())
                k += got
            coord = fetch(self.core.dev, self._ca, 12 * k).view(np.int32).reshape(k, 3).copy()
            sdf = sdfs[0] if len(sdfs) == 1 else np.concatenate([np.zeros((0, 512), np.uint8), *sdfs])
            order = np.argsort(morton(coord), kind="stable")
            built.append(Level(coord[order], sdf[order]))
            n = 8 * k if lv else 0
            if n:
                if n > self._cap:  # grow, keeping the kept coords the children come from
                    keep = fetch(self.core.dev, self._ca, 12 * k).copy()
                    self._ensure_build(n)
                    self._ca.copy_from_numpy(keep)
                a = self._bargs_for(2, self._ca, self._cb, k, cl)
                self._run([("bb_kids", 8 * k, a)])
                self._ca, self._cb = self._cb, self._ca
        store.levels = built[::-1]
        if rest and len(store.levels) and len(store.levels[0]):
            ch = VoxelChannel(REST_CHANNEL, "f32", 3, rate=REST_RATE)
            store.add_channel(ch, 0.0)  # every level holds the channel (saving and resampling read them all);
            pts = store.sample_points(ch, 0).reshape(-1, 3)  # only level 0 is textured, so only it is measured
            store.levels[0].voxels[ch.name] = ch.encode(self.rest_offsets(pts).reshape(len(store.levels[0]),
                                                                                      ch.side ** 3, 3))
        return store


class _Points:
    """What ParticleSurface reads of an MpmCore (device, replay, the "x" buffer, n), for plain points."""

    def __init__(self, points: np.ndarray, dev=None):
        from ..simkit import device as simdev
        from ..simkit.vkreplay import Replay

        self.dev = dev if dev is not None else simdev.sim_device()
        self.rp = Replay(self.dev)
        p = np.ascontiguousarray(points, np.float32).reshape(-1, 3)
        self.n = len(p)
        self.bufs = {"x": buffer(self.dev, max(12 * self.n, 16))}
        self.bufs["x0"] = self.bufs["x"]  # (rest places: plain points have none)
        if self.n:
            self.bufs["x"].copy_from_numpy(p.view(np.uint8).ravel())
        self._p = p

    def read(self, name: str) -> np.ndarray:
        return self._p.copy()


def points_store(points: np.ndarray, spacing: float, name: str = "", aniso: bool = True, dev=None):
    """The surface of a particle liquid (or any particle set), ``spacing`` apart, as a brick store: the same
    Zhu and Bridson surface on the sims' GPU as an MPM body's (``ParticleSurface``), over plain points (the SPH
    fluid's positions from a frame). None for no points."""
    p = np.asarray(points, np.float32).reshape(-1, 3)
    if not len(p):
        return None
    pad = 4.0 * spacing
    surf = ParticleSurface(_Points(p, dev), p.min(0) - pad, p.max(0) + pad, float(spacing), aniso=aniso)
    return surf.store(name, x=p)
