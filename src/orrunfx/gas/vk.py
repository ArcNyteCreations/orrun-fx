# SPDX-License-Identifier: GPL-3.0-or-later
"""The gas engine on the sims' Vulkan device (``simkit/shaders/gas.slang``): a fixed chain of steps (``VkGasSolver.step``),
which the gas nodes (core/gas_nodes.py) also run one at a time. docs/PYRO.md describes the methods. No Warp in here.

Tile bookkeeping is the shared host code (``gas.tiles``). A step is planned on the host as a list of dispatches,
each with its own argument record in an arena, recorded into one command buffer and submitted. The host reads
back only what it decides on: which tiles hold gas (wake and sleep), the Courant number (flux substeps), the
pressure kinds (sealed pockets) and the conjugate-gradient flag (four iterations per submit, guarded on the GPU,
so the iteration count and answer match a solve that checked after every iteration).
"""

from __future__ import annotations

import functools
import logging

import math
import struct
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from .settings import ADVECTION, BOX, CAPSULES, GRID, SIDES, VELOCITY_ADVECTION, SPHERE, Channel, GasSettings, Source  # noqa: F401  (re-exported)
from .tiles import (TILE, TILE_VOXELS, HostTiles, dropped_slots, grow_tiles, level_span, limit_tiles, sealed_pockets,
                    tile_keys, unique_tiles)

ENTRIES = ("gas_put_ints", "gas_probe_index", "gas_zero_slots", "gas_copy", "gas_fill", "gas_scale", "gas_advect", "gas_maccormack", "gas_advect_flux",
           "gas_diffuse", "gas_buoyancy", "gas_add_velocity", "gas_curl", "gas_confine", "gas_mask", "gas_mask_fire", "gas_combust", "gas_burn_air", "gas_undilute", "gas_molecular",
           "gas_grow", "gas_diffuse_mass", "gas_advect_mass", "gas_fill_space", "gas_bed", "gas_advect_flux_all", "gas_light_push", "gas_keep_pressure", "gas_prolong", "gas_restrict", "gas_swirl", "gas_swell",
           "gas_turbulence", "gas_emit_scalar", "gas_emit_velocity", "gas_centre_velocity", "gas_sgs_viscosity",
           "gas_diffuse_var", "gas_inflow_turbulence", "gas_kinds", "gas_enforce_solid",
           "gas_divergence", "gas_subtract_gradient", "gas_centre_component", "gas_tile_reduce", "gas_reduce",
           "pg_apply", "pg_residual", "pg_jacobi", "pg_coarsen_kind", "pg_axpy",
           "pg_xpay", "pg_scalar", "pg_stencil", "pg_start", "pg_sweep", "pg_restrict_residual", "pg_prolong_sweep",
           "pg_coarsest", "pg_apply_dot", "pg_advance", "pg_reduce", "gas_rasterize_boxes", "gas_rasterize_fields", "gas_box_drag",
           "gas_burn_surface", "gas_burn_update", "gas_fm_pull", "gas_fm_change", "gas_fm_strain")
ARGS = 288  # bytes per argument record (gas.slang Args)
GRID_BYTES = 112
BOXF = 16
PARTF = 24
# scalar slots of a solve (Args.sc)
RZ, PAP, ALPHA, BETA, RZ_NEW, RES, BNORM, TARGET = range(8)
CG_BLOCK = 4  # conjugate-gradient iterations per submit
CHILDREN = np.stack(np.meshgrid(*([np.arange(2)] * 3), indexing="ij"), -1).reshape(-1, 3)  # x * 4 + y * 2 + z

log = logging.getLogger(__name__)


SUBGRID = ("none", "deardorff")
# Most substeps one step may take. Air that blew up (a flow map past its stable range) would otherwise ask for
# millions and fill memory: the 4090 plume ran out of device memory, and a merge-queue runner was killed.
MAX_SUBSTEPS = 64
FUEL_PURE = 19.0  # fuel units in undiluted fuel gas (gas.slang FUEL_PURE)
BED_FUEL = 8.7  # and in what hot wood gives off (14 MJ/kg)
SWIRL_GAIN = 1.75  # noise potential to swirl speed, measured: gives the rms the energy asks for (test_split.py)
SWIRL_TURN = 0.3  # how fast swirls change as they are carried (share of the gas speed over their size)
DIFFUSE_STEPS = 12  # most explicit mixing steps a gas step is split into (GasSettings.molecular)
FILL_SHARE = 0.7  # of a mismatch between a voxel and the gas in it that one step makes good (GasSettings.light_gas)
FINE_NU = 0.5 ** (4.0 / 3.0)  # eddy viscosity left below half-size voxels (energy falls as size^(2/3))
HOT_NU = 3.0e-4  # m^2/s: air's own viscosity near a flame's temperature
FM_COURANT = 1.5  # most cells a flow-map step may carry velocity (the ring gates run at 1)
FM_PARTS = ("u", "v", "w", "fu", "fv", "fw")  # per flow-map step: midpoint velocity, then the change f
CP_AIR = 1005.0  # J/(kg K)
R_AIR = 287.05  # J/(kg K)


BED_RIM = 0.4  # share of its half-size over which a patchy box bed dies away (gas.slang bed_taper)
# fields a step fills in every awake tile before it reads them (and that are zero in the sleeping ones): no checkpoint needs them
SCRATCH = frozenset(("u2", "v2", "w2", "rhs", "tmp_a", "tmp_b", "tmp_c", "cx", "cy", "cz", "cmag", "conf_mask", "pcg_r", "pcg_z",
                     "pcg_p", "pcg_ap", "pcg_rows", "mg_t"))


def _is_state(name: str) -> bool:
    return name not in SCRATCH and not name.startswith("flux_")


def air_density(ambient: float) -> float:
    """Air at one atmosphere and ``ambient`` kelvin [kg/m^3]."""
    return 101325.0 / (R_AIR * max(float(ambient), 1.0))


def source_volume(src, origin, dx: float, shape=None, closed: int = 63, patchy: float = 0.0) -> float:
    """The emitter's volume [m^3] as the emission kernel covers it: the sum over the domain's voxels (``shape``,
    voxel counts between the closed sides ``closed``; None = unbounded) of its coverage clamp(0.5 - sdf / dx, 0, 1) times dx^3 (gas.slang
    gas_emit_scalar), so the heat poured in is exactly the asked-for kW whatever the voxel size, also when the
    source pokes out of the domain (the part outside pours nothing). ``patchy``: a fuel bed's noise, which makes a box
    die away towards its rim (gas_bed's bed_taper)."""
    return _covered(int(src.shape), tuple(map(float, src.transform)), tuple(map(float, src.size)),
                    tuple(map(float, origin)), float(dx), None if shape is None else tuple(map(int, shape)), int(closed),
                    float(patchy) if src.shape == BOX else 0.0, src.field)


@functools.lru_cache(maxsize=256)  # a source that stands still is asked about every step
def _covered(kind: int, transform: tuple, size: tuple, origin: tuple, dx: float, shape, closed: int, patchy: float,
             field=None) -> float:
    c = np.array(transform[:3])
    q = np.array(transform[3:7])
    h = np.array(size)
    r = float(h[0]) if kind == 0 else float(np.linalg.norm(h))
    org = np.asarray(origin, np.float64)
    lo = np.floor((c - r - dx - org) / dx).astype(int)
    hi = np.ceil((c + r + dx - org) / dx).astype(int)
    if shape is not None:  # cut at the closed sides only: past an open side there is gas too
        for a in range(3):
            if closed & (1 << (2 * a)):
                lo[a] = max(lo[a], 0)
            if closed & (2 << (2 * a)):
                hi[a] = min(hi[a], int(shape[a]))
        if np.any(hi <= lo):
            return 0.0
    ax = [org[a] + (np.arange(lo[a], hi[a]) + 0.5) * dx for a in range(3)]
    p = np.stack(np.meshgrid(*ax, indexing="ij"), -1) - c
    u, w = -q[:3], q[3]  # rotate into the source's frame (qrot with the conjugate)
    t = 2.0 * np.cross(u, p)
    p = p + w * t + np.cross(u, t)
    if kind == 0:
        d = np.linalg.norm(p, axis=-1) - h[0]
    elif kind == GRID and field is not None:
        d = field.sample(p)
    else:
        e = np.abs(p) - h
        d = np.linalg.norm(np.maximum(e, 0.0), axis=-1) + np.minimum(e.max(-1), 0.0)
    cv = np.clip(0.5 - d / dx, 0.0, 1.0)
    if patchy > 0.0:
        rim = (np.abs(p[..., 0] / h[0]) ** 2.5 + np.abs(p[..., 1] / h[1]) ** 2.5) ** 0.4
        cv *= 1.0 + min(patchy, 1.0) * (np.clip((1.0 - rim) / BED_RIM, 0.0, 1.0) - 1.0)
    return float(cv.sum() * dx**3)


def plume_diameter(q_kw: float, ambient: float) -> float:
    """D* = (Q / (rho cp T sqrt g))^(2/5), the plume's own length scale [m] (FDS validation guide)."""
    return (q_kw * 1000.0 / (air_density(ambient) * CP_AIR * ambient * math.sqrt(9.81))) ** 0.4


def inflow_speed(src, settings) -> float:
    """The speed the inflow turbulence intensity is a fraction of: the source's push, else a heat source's
    sqrt(g D*), else the free-fall speed over the source's size."""
    v = float(np.linalg.norm(src.velocity)) + abs(src.speed)
    if v > 0.0:
        return v
    if src.heat_release > 0.0:
        return math.sqrt(9.81 * plume_diameter(src.heat_release, settings.ambient))
    return math.sqrt(9.81 * float(max(src.size)))


class Runner:
    """One Replay on the sim device, the gas kernels and the scratch every recording shares."""

    def __init__(self, dev=None):
        from ..simkit import device as simdev
        from ..simkit.mailbox import Mailbox
        from ..simkit.prims import Kernels, buffer
        from ..simkit.vkreplay import Replay

        self.dev = dev if dev is not None else simdev.sim_device()
        self.rp = Replay(self.dev)
        self.k = Kernels.get(self.rp, "gas.slang", ENTRIES)
        self.buffer = lambda nbytes, data=None: buffer(self.dev, nbytes, data)
        self.dummy = self.buffer(0, np.zeros(1024, np.float32))
        self.flags = self.buffer(0, np.zeros(16, np.int32))  # int: 0 cg flag, 1 cg iterations, 2 always 0
        self.sc = self.buffer(0, np.zeros(64, np.float32))
        self._arena = self.buffer(0)  # (never None: a checkpoint would keep that as a value, and miss it once there is one)
        self._arena_n = 0
        self.box = Mailbox(self.dev)
        self.held = None  # a plan of index updates waiting to go with the next work (VkGasSolver.step), else None
        self.holding = False
        self.timing: dict | None = None  # kernel -> [GPU ms, dispatches]: every dispatch goes alone while it is set
        self.spare: dict[int, list] = {}  # Plan.scratch buffers no plan is using, by size
        self.submits = 0
        self.gpu_ms = 0.0
        self.wait_s = 0.0

    def addr(self, b) -> int:
        return int(b.device_address)

    def plan(self) -> Plan:
        return Plan(self)

    def hold(self) -> None:
        """From here to ``release`` index updates wait and go with the next work instead of alone."""
        self.holding = True

    def release(self) -> None:
        self.holding = False
        if self.held is not None:
            self.plan().run()

    def close(self) -> None:
        self.box.close()
        if self.rp is not None:
            self.rp.close()
            self.rp = None


class Plan:
    """Dispatches planned in order, then recorded into one command buffer and submitted."""

    def __init__(self, r: Runner):
        self.r = r
        self.items: list[tuple] = []
        self.lent: list[tuple] = []  # (size, buffer) that go back to the runner once this has run
        self.sends: list[tuple] = []  # (buffer, bytes) written before the first dispatch
        self.asks: list[tuple] = []  # (buffer, size) read after the last
        self.keep: list = []  # buffers made for this plan: alive until it has run (dispatches hold only addresses)

    def add(self, kernel: str, threads: int, grid=0, p=(), s=(), i=(), g2=0, guard: bool = False,
            out=None) -> None:
        """``out``: all this dispatch writes, for one that reads nothing earlier dispatches wrote (only uploads): such
        dispatches next to each other then run side by side unless they write the same buffer."""
        r = self.r
        ptrs = [r.addr(r.dummy)] * 16
        for q, x in enumerate(p):
            ptrs[q] = x if isinstance(x, int) else r.addr(x)
            if not isinstance(x, int):
                self.keep.append(x)
        fl = list(s) + [0.0] * (16 - len(s))
        il = [int(x) for x in i] + [0] * (16 - len(i))
        flag = r.addr(r.flags) + (0 if guard else 8)
        rec = struct.pack("<16Q16f16i4Q", *ptrs, *fl, *il, g2 or r.addr(r.dummy), flag, r.addr(r.flags) + 4,
                          r.addr(r.sc))
        self.items.append((kernel, int(threads), int(grid) or r.addr(r.dummy), rec,
                           None if out is None else frozenset(r.addr(b) for b in out)))

    def _waits(self) -> list[bool]:
        """After which dispatches the next one has to wait."""
        waits, busy = [], frozenset()
        for it, nxt in zip(self.items, [*self.items[1:], None], strict=False):
            busy = busy | it[4] if it[4] is not None else None
            free = busy is not None and nxt is not None and nxt[4] is not None and not (busy & nxt[4])
            waits.append(not free)
            if not free:
                busy = frozenset()
        return waits

    def upload(self, buf, data: np.ndarray) -> None:
        """Write ``data`` to the start of ``buf`` before anything in this plan runs."""
        self.sends.append((buf, np.frombuffer(np.ascontiguousarray(data).tobytes(), np.uint8)))

    def read(self, buf, nbytes: int) -> None:
        """Have ``run`` return the first ``nbytes`` of ``buf`` as they are once this plan has run."""
        self.asks.append((buf, int(nbytes)))

    def scratch(self, data: np.ndarray):
        """A buffer of ``data`` for this plan alone, taken from the runner's spare ones."""
        size = max(256, 1 << (4 * len(data) - 1).bit_length()) if len(data) else 256
        spare = self.r.spare.setdefault(size, [])
        buf = spare.pop() if spare else self.r.buffer(size)
        self.lent.append((size, buf))
        self.upload(buf, data)
        return buf

    def later(self) -> None:
        """Run with the next plan while the runner holds (its writes only touch what nothing in flight reads), else now."""
        r = self.r
        if not r.holding:
            self.run()
            return
        if r.held is None:
            r.held = Plan(r)
        for mine, his in ((self.items, r.held.items), (self.keep, r.held.keep), (self.sends, r.held.sends),
                          (self.lent, r.held.lent)):
            his.extend(mine)
        self.items, self.keep, self.sends, self.lent = [], [], [], []

    def run(self) -> list[np.ndarray]:
        r = self.r
        held, r.held = r.held, None
        if held is not None:
            self.items, self.keep, self.sends = held.items + self.items, held.keep + self.keep, held.sends + self.sends
            self.lent = held.lent + self.lent
        if not self.items and not self.sends and not self.asks:
            return []
        n = len(self.items)
        if r._arena.size < ARGS * n:  # the buffer's own size: a restore brings back _arena_n
            # from the checkpointed run, not the buffer that went with it
            r._arena_n = max(n, 2 * r._arena_n, 256)
            r._arena = r.buffer(ARGS * r._arena_n)
        base = r.addr(r._arena)
        assert r.rp is not None
        last: dict[int, np.ndarray] = {}  # copies in one submit run in any order: one per buffer, the newest on top
        for b, x in self.sends:
            h = int(b.native_handle.value)
            old = last.get(h)
            last[h] = x if old is None or len(old) <= len(x) else np.concatenate([x, old[len(x):]])
        sends = [(h, 0, x) for h, x in last.items()]
        if n:
            sends.append((int(r._arena.native_handle.value), 0, np.frombuffer(b"".join(it[3] for it in self.items), np.uint8)))
        waits = self._waits()
        parts = [range(n)] if r.timing is None else [range(q, q + 1) for q in range(n)] or [range(0)]
        for some in parts:
            rec = r.rp.record()
            try:
                if some is parts[0] and sends:
                    r.box.send(rec, sends)
                for q in some:
                    kernel, threads, grid = self.items[q][:3]
                    rec.dispatch(r.k[kernel], threads, struct.pack("<QQ", grid, base + ARGS * q),
                                 barrier=waits[q] or r.timing is not None)
                if some is parts[-1] and self.asks:
                    r.box.collect(rec, [(int(b.native_handle.value), 0, m) for b, m in self.asks])
                rec.end()
                t = time.perf_counter()
                rec.submit()
                r.wait_s += time.perf_counter() - t
                r.submits += 1
                ms = rec.gpu_ms()
                r.gpu_ms += ms
                if r.timing is not None and len(some):
                    a = r.timing.setdefault(self.items[some[0]][0], [0.0, 0])
                    a[0] += ms
                    a[1] += 1
            finally:
                rec.free()
        out = r.box.read([m for _, m in self.asks]) if self.asks else []
        for size, b in self.lent:
            r.spare[size].append(b)
        self.items, self.keep, self.sends, self.asks, self.lent = [], [], [], [], []
        return out


class VkGrid(HostTiles):
    """A ``HostTiles`` whose fields are sim-device buffers (float32 or int32, capacity * 512 each)."""

    def __init__(self, runner: Runner, lo, hi, dx: float, capacity: int = 64, closed: int = 0, wind=(0.0, 0.0, 0.0)):
        self.r = runner
        self.fields: dict = {}
        self._dtypes: dict = {}
        self.info = runner.buffer(GRID_BYTES)
        # device copies of the index: name -> (buffer, host copy as uploaded); not walked by checkpoints
        self._dev = SimpleNamespace(d={})
        self._act = None
        self.upload_bytes = 0  # index bytes written after the first upload of each array (partial uploads)
        super().__init__(lo, hi, dx, capacity=capacity, closed=closed, wind=wind)

    @property
    def device(self) -> str:
        return "vulkan"

    def add_field(self, name: str, dtype=np.float32):
        if name not in self.fields:
            self.fields[name] = self.r.buffer(self.capacity * TILE_VOXELS * 4)
            self._dtypes[name] = np.dtype(dtype)
            self.clear(name)
        return self.fields[name]

    def __getitem__(self, name: str):
        return self.fields[name]

    def clear(self, name: str) -> None:
        self.fields[name].copy_from_numpy(np.zeros(self.capacity * TILE_VOXELS, self._dtypes[name]))

    def zero(self) -> None:
        for name in self.fields:
            self.clear(name)

    @property
    def addr(self) -> int:
        return int(self.info.device_address)

    # -- engine hooks --------------------------------------------------------
    def _grow_fields(self, old: int, capacity: int) -> None:
        n = capacity * TILE_VOXELS
        for name, b in list(self.fields.items()):  # one field at a time: only one is held twice
            nb = self.r.buffer(n * 4)
            pl = self.r.plan()
            pl.add("gas_grow", n, p=(b, nb), i=(old * TILE_VOXELS, n))
            pl.run()
            self.fields[name] = nb

    def _zero_slots(self, slots: np.ndarray) -> None:
        if not len(slots) or not self.fields:
            return
        pl = self.r.plan()
        sb = pl.scratch(np.asarray(slots, np.int32))
        fields = list(self.fields.values())
        for q in range(0, len(fields), 15):
            some = fields[q:q + 15]
            pl.add("gas_zero_slots", len(slots) * TILE_VOXELS, p=(sb, *some), i=(len(slots), len(some)), out=some)
        pl.later()

    def _put(self, name: str, data: np.ndarray, pl: Plan):
        """Bring the device copy of an index array up to ``data``: a new buffer when its size changed, else only
        the changed ints (one scatter dispatch, recorded into ``pl``). Returns the buffer."""
        data = np.ascontiguousarray(data, np.int32).ravel()
        old = self._dev.d.get(name)
        if old is None or len(old[1]) != len(data):
            buf = self.r.buffer(0, data if len(data) else np.zeros(1, np.int32))
            self._dev.d[name] = (buf, data.copy())
            return buf
        buf, host = old
        idx = np.flatnonzero(host != data).astype(np.int32)
        if len(idx):
            self.upload_bytes += 8 * len(idx)
            vals = data[idx]
            pl.add("gas_put_ints", len(idx), p=(pl.scratch(idx), pl.scratch(vals), buf), i=(len(idx),), out=[buf])
            host[idx] = vals
        return buf

    def _upload(self, changed: bool = True) -> None:
        if not changed:
            return
        r = self.r
        pl = r.plan()
        hb = self._put("hash", self._hash, pl)
        nb = self._put("nbr", self._nbr, pl)
        cb = self._put("coord", self._coord, pl)
        if self._act is None or self._act.size < 4 * len(self._active):
            self._act = r.buffer(4 * max(64, 2 * len(self._active)))
        if len(self._active):
            pl.upload(self._act, self._active.astype(np.int32))  # in domain order
        o = self.origin.astype(np.float32)
        raw = struct.pack("<4Q6i8f", r.addr(hb), r.addr(nb), r.addr(cb), r.addr(self._act),
                          self.hcap - 1, *self.shape, self.closed, self.n_active,
                          float(o[0]), float(o[1]), float(o[2]), self.dx, 1.0 / self.dx, *self.wind)
        pl.upload(self.info, np.frombuffer(raw.ljust(GRID_BYTES, b"\0"), np.uint8))
        pl.later()

    def centre_component(self, name: str, axis: int) -> np.ndarray:
        """A staggered velocity component averaged to voxel centres, wind included, as (n, 8, 8, 8) blocks."""
        # into the solver's scratch field: a field of its own would join the checkpoints, which a fresh solver
        # (resume in a new process) has no slot for
        scratch = "tmp_a" if "tmp_a" in self.fields else "_export"
        out = self.fields[scratch] if scratch in self.fields else self.add_field(scratch)
        pl = self.r.plan()
        pl.add("gas_centre_component", self.threads, self.addr, p=(self.fields[name], out), i=(axis,))
        pl.run()
        return self.tile_values(scratch)

    def centre_velocity(self, rows: np.ndarray) -> list[np.ndarray]:
        """``centre_component`` of u, v and w for some of the active tiles, with one wait for the GPU: three (n, 8, 8, 8) blocks."""
        names = ("tmp_a", "tmp_b", "tmp_c")
        if not self.n_active or any(t not in self.fields for t in names):
            return [self.centre_component(c, a)[rows] for a, c in enumerate("uvw")]
        pl = self.r.plan()
        for a, (c, t) in enumerate(zip("uvw", names, strict=True)):
            pl.add("gas_centre_component", self.threads, self.addr, p=(self.fields[c], self.fields[t]), i=(a,), out=[self.fields[t]])
            pl.read(self.fields[t], self.capacity * TILE_VOXELS * 4)
        return [b.view(np.float32).reshape(-1, 8, 8, 8)[self._active[rows]] for b in pl.run()]

    # -- host access ---------------------------------------------------------
    def field_numpy(self, name: str) -> np.ndarray:
        from ..simkit.readback import fetch

        raw = fetch(self.r.dev, self.fields[name], self.capacity * TILE_VOXELS * 4)
        return raw.view(self._dtypes[name])

    def set_field(self, name: str, data: np.ndarray) -> None:
        self.fields[name].copy_from_numpy(np.ascontiguousarray(data, self._dtypes[name]).ravel())

    def set_dense(self, name: str, data: np.ndarray) -> None:
        self.set_field(name, self.dense_blocks(name, data).reshape(-1))


class Level:
    def __init__(self, grid: VkGrid):
        self.grid = grid
        for name in ("x", "b", "t"):
            grid.add_field(name)
        grid.add_field("kind", np.int32)
        grid.add_field("rows", np.int32)  # the matrix's rows (pg_stencil)


class VkPressure:
    """Conjugate gradients with a multigrid V-cycle preconditioner (MGPCG) on a VkGrid.

    ``operator``: the kernels that apply the matrix and take its residual, and the buffers they read past the usual
    ones (from p4 on). A solver whose matrix differs from the plain 7-point one on the diagonal (weather's air of
    falling density, weather/vk.py) names its own; the multigrid preconditioner stays the plain one."""

    operator: tuple = ("pg_apply", "pg_residual", ())

    def __init__(self, grid: VkGrid, tolerance: float = 1.0e-4, max_iterations: int = 200, smooth: int = 2,
                 coarse_iterations: int = 40, omega: float = 2.0 / 3.0, multigrid: bool = True):
        self.grid = grid
        self.r = grid.r
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.smooth = smooth
        self.coarse_iterations = coarse_iterations
        self.omega = omega
        self.multigrid = multigrid
        self._lv = SimpleNamespace(levels=[], key=None)  # not walked by checkpoints: rebuilt from the tiles
        self.last_iterations = 0
        self.last_residual = 0.0
        self.pinned = 0
        self.pockets = True  # look for sealed pockets every solve; False where the domain cannot have one
        if multigrid and smooth < 2:
            raise ValueError("the multigrid cycle smooths at least twice")
        for name in ("pcg_r", "pcg_z", "pcg_p", "pcg_ap", "mg_t"):
            grid.add_field(name)
        grid.add_field("pcg_rows", np.int32)
        self._tiles = SimpleNamespace(buf=None, n=0)

    def _build_levels(self, pl: Plan, kind) -> None:
        """Coarse levels for the current fine tiles. They persist and follow the fine tiles (``set_tiles``, so only
        changed tiles cost anything); each level keeps a child table (8 fine slots per coarse slot) and a parent
        table (coarse slot per fine slot) for the transfers between levels."""
        g = self.grid
        key = (g.n_active, g.active_tiles().tobytes())
        if key != self._lv.key:
            self._lv.key = key
            want = []
            tiles = g.active_tiles()
            shape = np.array(g.shape)
            dx = g.dx
            while self.multigrid and len(tiles) > 1 and level_span(tiles, shape) > 2 * TILE:
                tiles = unique_tiles(tiles >> 1).astype(tiles.dtype)
                shape = (shape + 1) // 2
                dx *= 2.0
                want.append((tiles, shape.copy(), dx))
                if len(want) >= 8:
                    break
            levels = self._lv.levels[: len(want)]
            for q, (tiles, shape, dx) in enumerate(want):
                if q < len(levels):
                    levels[q].grid.set_tiles(tiles)
                    continue
                hi = g.origin + shape * dx
                cg = VkGrid(self.r, g.origin, hi, dx, capacity=len(tiles), closed=g.closed, wind=g.wind)
                if cg.shape != tuple(int(s) for s in shape):
                    raise RuntimeError("coarse grid size mismatch")
                lvl = Level(cg)
                cg.set_tiles(tiles)
                levels.append(lvl)
            self._lv.levels = levels
            tp = self.r.plan()
            fine = g
            for lvl in levels:
                cg = lvl.grid
                parent = np.full(fine.capacity, -1, np.int32)
                parent[fine._active] = cg.slots_of(fine.active_tiles() >> 1)
                child = np.full((cg.capacity, 8), -1, np.int32)
                ct = cg.active_tiles().astype(np.int64)
                child[cg._active] = fine.slots_of((2 * ct[:, None, :] + CHILDREN[None]).reshape(-1, 3)).reshape(-1, 8)
                lvl.parent = cg._put("parent", parent, tp)  # indexed by the finer level's slots
                lvl.child = cg._put("child", child, tp)
                fine = cg
            tp.later()
        pl.add("pg_stencil", g.threads, g.addr, p=(kind, g["pcg_rows"]))
        fine, fk = g, kind
        for lvl in self.levels:
            cg = lvl.grid
            pl.add("pg_coarsen_kind", cg.threads, cg.addr, p=(fk, cg["kind"], lvl.child), g2=fine.addr)
            pl.add("pg_stencil", cg.threads, cg.addr, p=(cg["kind"], cg["rows"]))
            fine, fk = cg, cg["kind"]

    @property
    def levels(self) -> list:
        return self._lv.levels

    def forget_levels(self) -> None:
        self._lv.levels, self._lv.key = [], None

    def _sweeps(self, pl, grid, rows, x, b, tmp, count: int) -> None:
        """``count`` Jacobi sweeps on what ``x`` holds (``tmp`` when ``count`` is odd), leaving the result in ``x``."""
        a, o = (tmp, x) if count % 2 else (x, tmp)
        for _ in range(count):
            pl.add("pg_sweep", grid.threads, grid.addr, p=(rows, a, b, o), s=(self.omega,), guard=True)
            a, o = o, a

    def _solve_coarsest(self, pl, grid, rows, x, b, tmp) -> None:
        """``coarse_iterations`` sweeps from zero: one dispatch when the level fits in 2 x 2 x 2 tiles."""
        tiles = grid.active_tiles().astype(np.int64)
        off = tiles - tiles.min(0)
        if off.max() < 2:
            slots = np.full(8, -1, np.int64)
            slots[off @ (4, 2, 1)] = grid._active
            pl.add("pg_coarsest", 512, grid.addr, p=(rows, b, x), s=(self.omega,), i=(self.coarse_iterations, *slots),
                   guard=True)
            return
        pl.add("gas_fill", grid.threads, grid.addr, p=(tmp if self.coarse_iterations % 2 else x,), s=(0.0,), guard=True)
        self._sweeps(pl, grid, rows, x, b, tmp, self.coarse_iterations)

    def _precondition(self, pl, r, z, kind) -> None:
        g = self.grid
        if not self.multigrid:
            pl.add("gas_fill", g.threads, g.addr, p=(z,), s=(0.0,), guard=True)
            pl.add("pg_jacobi", g.threads, g.addr, p=(kind, z, r, g["mg_t"]), s=(1.0,), guard=True)
            pl.add("gas_copy", g.threads, g.addr, p=(g["mg_t"], z), guard=True)
            return
        self._cycle(pl, 0, g, g["pcg_rows"], z, r, g["mg_t"])

    def _cycle(self, pl, li: int, g: VkGrid, rows, x, b, tmp) -> None:
        """A V-cycle from zero for A x = b on ``g``, the level above ``levels[li]``."""
        if li == len(self.levels):
            self._solve_coarsest(pl, g, rows, x, b, tmp)
            return
        more = self.smooth - 2  # pg_start makes the first two
        pl.add("pg_start", g.threads, g.addr, p=(rows, b, tmp if more % 2 else x), s=(self.omega,), guard=True)
        self._sweeps(pl, g, rows, x, b, tmp, more)
        lvl = self.levels[li]
        c = lvl.grid
        pl.add("pg_restrict_residual", c.threads, c.addr, p=(rows, x, b, c["rows"], c["b"], lvl.child), g2=g.addr,
               guard=True)
        self._cycle(pl, li + 1, c, c["rows"], c["x"], c["b"], c["t"])
        pl.add("pg_prolong_sweep", g.threads, g.addr, p=(rows, x, b, tmp, c["x"], lvl.parent), s=(self.omega,),
               guard=True)
        if (self.smooth - 1) % 2 == 0:  # an even number of sweeps to go starts from x
            pl.add("gas_copy", g.threads, g.addr, p=(tmp, x), guard=True)
        self._sweeps(pl, g, rows, x, b, tmp, self.smooth - 1)

    def _tilebuf(self):
        n = max(self.grid.n_active, 64)
        if self._tiles.buf is None or self._tiles.n < n:
            self._tiles.buf, self._tiles.n = self.r.buffer(4 * n), n
        return self._tiles.buf

    def _reduce(self, pl, what: int, a, b, slot: int, guard: bool) -> None:
        g = self.grid
        tb = self._tilebuf()
        pl.add("gas_tile_reduce", g.n_active * 64, g.addr, p=(a, b, b, b, tb), i=(what, 1), guard=guard)
        pl.add("gas_reduce", 64, g.addr, p=(tb,), i=(g.n_active, 0 if what == 3 else 1, slot, int(guard)),
               guard=guard)

    def solve(self, kind, rhs, p, pockets: bool = True, pl: Plan | None = None) -> dict:
        """Solve A p = rhs over FLUID voxels, starting from the values already in ``p``. ``pockets`` False: the caller
        knows no gas can be sealed in, which saves reading the voxel kinds back. ``pl``: work to send along first (only without ``pockets``)."""
        g = self.grid
        if g.threads == 0:
            return {"iterations": 0, "residual": 0.0}
        kn = g.field_numpy("kind") if pockets and self.pockets and kind is g["kind"] else None
        self.pinned = 0
        if kn is not None:
            pins = sealed_pockets(g, kn)
            if pins:
                kn[pins] = 0
                g.set_field("kind", kn)
                self.pinned = len(pins)
        pl = pl or self.r.plan()
        self._build_levels(pl, kind)
        r, z, q, ap = g["pcg_r"], g["pcg_z"], g["pcg_p"], g["pcg_ap"]
        n = g.threads
        k_apply, k_residual, extra = self.operator
        pl.add(k_residual, n, g.addr, p=(kind, p, rhs, r, *extra))
        self._reduce(pl, 4, rhs, rhs, BNORM, False)
        self._reduce(pl, 4, r, r, RES, False)
        pl.add("pg_scalar", 1, s=(self.tolerance,), i=(2, BNORM, RES, TARGET), guard=True)  # writes the flag
        self._precondition(pl, r, z, kind)
        pl.add("gas_copy", n, g.addr, p=(z, q), guard=True)
        self._reduce(pl, 3, r, z, RZ, True)
        tb = self._tilebuf()
        block = min(max(self.last_iterations, 1), 2 * CG_BLOCK)  # as many as last time, with the set-up in one submit
        while True:
            for _ in range(block):
                if k_apply == "pg_apply":
                    pl.add("pg_apply_dot", g.n_active * 64, g.addr, p=(g["pcg_rows"], q, ap, tb), guard=True)
                else:
                    pl.add(k_apply, n, g.addr, p=(kind, q, ap, ap, *extra), guard=True)
                    pl.add("gas_tile_reduce", g.n_active * 64, g.addr, p=(q, ap, ap, ap, tb), i=(3, 1), guard=True)
                pl.add("pg_reduce", 64, g.addr, p=(tb,), i=(g.n_active, 0, PAP, RZ, ALPHA), guard=True)
                pl.add("pg_advance", g.n_active * 64, g.addr, p=(q, p, ap, r, tb), i=(ALPHA,), guard=True)
                pl.add("pg_reduce", 64, g.addr, p=(tb,), i=(g.n_active, 1, RES, TARGET, self.max_iterations), guard=True)
                self._precondition(pl, r, z, kind)
                pl.add("gas_tile_reduce", g.n_active * 64, g.addr, p=(r, z, z, z, tb), i=(3, 1), guard=True)
                pl.add("pg_reduce", 64, g.addr, p=(tb,), i=(g.n_active, 2, RZ_NEW, RZ, BETA), guard=True)
                pl.add("pg_xpay", n, g.addr, p=(z, q), i=(BETA,), guard=True)
            pl.read(self.r.flags, 8)
            pl.read(self.r.sc, 256)
            fl, sc = pl.run()
            fl, sc = fl.view(np.int32), sc.view(np.float32)
            if fl[0] != 0:
                break
            block = CG_BLOCK // 2
        it = int(fl[1])
        self.last_iterations = it
        self.last_residual = float(sc[RES]) / max(float(sc[BNORM]), 1e-30)
        return {"iterations": it, "residual": self.last_residual}


@dataclass
class VkCombustion:
    ignition: float = 350.0
    ignition_range: float = 150.0
    burn_rate: float = 8.0
    heat: float = 1600.0
    max_temperature: float = 2200.0
    soot: float = 0.4
    flame: float = 4.0
    expansion: float = 1.2

    def __call__(self, solver, pl: Plan, dt: float) -> None:
        g = solver.cg
        solver.uses_expansion = True
        pl.add("gas_combust", g.threads, g.addr, p=(g["fuel"], g["temperature"], g["density"], g["flame"],
                                                     g["expansion"]),
               s=(self.ignition, max(self.ignition_range, 1e-3), self.burn_rate, self.heat, self.max_temperature,
                  self.soot, self.flame, self.expansion, dt))


@dataclass
class VkOxygenCombustion:
    """Fuel burns with the air it meets and stops when that runs out; soot glows and burns off (gas_burn_air)."""

    ignition: float = 350.0
    ignition_range: float = 150.0
    heat: float = 1600.0
    max_temperature: float = 2250.0  # rise of fuel and air in perfect proportion [K]
    soot: float = 0.4  # share of the soot that escapes the flame and stays as smoke
    expansion: float = 1.0  # 1 = the real swelling of heated gas
    soot_rate: float = 60.0  # ppm/s in hot fuel short of air
    soot_burn: float = 150.0  # 1/s at 1800 K where there is air
    radiation: float = 0.3  # share of the thin-gas loss: a voxel holds sheets of soot far thinner than itself

    def __call__(self, solver, pl: Plan, dt: float) -> None:
        g = solver.cg
        solver.uses_expansion = True
        nu = "nu_t" in g.fields
        pl.add("gas_burn_air", g.threads, g.addr,
               p=(g["fuel"], g["temperature"], g["density"], g["flame"], g["expansion"], g["burnt"],
                  g["nu_t" if nu else "tmp_a"]),
               s=(self.ignition, max(self.ignition_range, 1e-3), self.heat, self.max_temperature, self.soot,
                  0.0 if solver.by_mass else self.expansion, dt, max(solver.s.ambient, 1.0), self.soot_rate, self.soot_burn,
                  max(solver.s.subgrid_cv, 1e-3), abs(float(np.linalg.norm(solver.s.gravity))), self.radiation),
               i=(int(nu),))


@dataclass
class VkTurbulence:
    strength: float = 1.0
    size: float = 0.25
    speed: float = 1.0
    heat_scale: float = 1.0 / 300.0
    seed: int = 0

    def __call__(self, solver, pl: Plan, dt: float) -> None:
        if self.strength <= 0.0:
            return
        g = solver.grid
        has_flame = "flame" in solver.channels
        flame = g["flame"] if has_flame else g["temperature"]
        pl.add("gas_turbulence", g.threads, g.addr, p=(g["temperature"], flame, g["u"], g["v"], g["w"]),
               s=(self.strength, 1.0 / max(self.size, 1e-4), self.speed, self.heat_scale, solver.time, dt),
               i=(int(has_flame), self.seed))


class VkGasSolver:
    """A sparse gas on the sim device: named channels (smoke, heat, fuel), sources, reactions, forces and colliders."""

    def __init__(self, settings: GasSettings, channels: list[Channel] | None = None, dev=None, runner: Runner | None = None):
        """``runner``: one to share, which stays open when this closes."""
        self.s = settings
        self._shared = runner is not None
        self.r = runner if runner is not None else Runner(dev)
        self.lost: dict[str, float] = {}  # channel sums put to sleep with their tiles (value x m^3), see update_tiles
        self.budget_hit = False  # the max_tiles budget stopped the gas spreading at least once
        self.device = "vulkan"
        self.grid = VkGrid(self.r, settings.lo, settings.hi, settings.dx, capacity=64, closed=settings.closed,
                           wind=settings.wind)
        g = self.grid
        # the grid the channels live on: the air's own, or one of half its voxel size (settings.split). With a split
        # the air's grid keeps coarse copies of the channels, for lift, drag and whoever reads the gas coarsely
        self.cg = g
        if settings.split:
            if settings.velocity_advection != "maccormack" or settings.scalar_advection != "conservative":
                raise ValueError("split needs conservative scalar advection and maccormack velocity")
            self.cg = VkGrid(self.r, g.origin, g.origin + np.array(g.shape) * g.dx, 0.5 * g.dx, capacity=64,
                             closed=settings.closed, wind=settings.wind)
            for name in ("u", "v", "w", "nu_t", "expansion", "tmp_c"):
                self.cg.add_field(name)
            if settings.subgrid != "none" or settings.molecular:
                g.add_field("nu_sgs")
        self._carried = np.zeros(3)  # how far the fine swirls have been carried by the gas [m]
        self._turned = 0.0  # and how many times they have turned over
        self.channels: dict[str, Channel] = {}
        for name in ("u", "v", "w", "u2", "v2", "w2", "solid", "su", "sv", "sw", "pressure", "rhs", "expansion",
                     "tmp_a", "tmp_b", "tmp_c", "cx", "cy", "cz", "cmag", "conf_mask"):
            g.add_field(name)
        if settings.subgrid not in SUBGRID:
            raise ValueError(f"subgrid must be one of {', '.join(SUBGRID)}")
        if settings.subgrid != "none" or settings.molecular:
            g.add_field("nu_t")
        if settings.velocity_advection not in VELOCITY_ADVECTION:
            raise ValueError(f"velocity_advection must be one of {', '.join(VELOCITY_ADVECTION)}")
        self.flow_map = settings.velocity_advection == "flow_map"
        self._fm_k = 0  # steps taken in the current flow-map cycle
        self._fm_dt = 0.0  # the cycle's step (a cycle needs one fixed step)
        self._fm_strain = 0.0  # the cycle's strain so far (settings.flow_map_strain)
        self._fm_n = 1  # substeps per step() (Courant under 1 for the flow map)
        if self.flow_map:
            if settings.flow_map_steps < 1:
                raise ValueError("flow_map_steps must be at least 1")
            for name in ("u0", "v0", "w0"):  # velocity at the cycle's start
                g.add_field(name)
            for st in range(settings.flow_map_steps):  # midpoint velocity and the change each step made
                for c in FM_PARTS:
                    g.add_field(f"fm{st}_{c}")
        g.add_field("kind", np.int32)
        if settings.light_gas:
            if self.flow_map:
                raise ValueError("light_gas needs maccormack velocity")
            for name in ("p_now", "p_last"):
                g.add_field(name)
            self.cg.add_field("mass")  # the gas's density over ambient air's, less 1 (0 where nothing is)
        self._dt_last = 0.0
        self._moved = 0.0  # voxels the gas may have travelled since its tiles were last chosen, and in the last step
        self._courant = 0.0
        self._fed = np.zeros(0)  # where the active sources were then
        self._child = SimpleNamespace(key=None, held=())  # what the child table was made from (_coarse_copies)
        self._push = 1.0  # how much harder than ambient air the lightest gas is pushed (light_gas)
        for c in channels or [Channel("density"), Channel("temperature", threshold=0.5)]:
            self.add_channel(c)
        self.pressure = VkPressure(g, settings.pressure_tolerance, settings.pressure_iterations,
                                   multigrid=settings.multigrid)
        if settings.split:  # a coarser goal and coarsest level: same motion to 4 digits for two thirds of the dispatches
            self.pressure.tolerance = max(settings.pressure_tolerance, 1.0e-3)
            self.pressure.coarse_iterations = 8
        self.sources: list[Source] = []
        self.reactions: list = []  # callables (solver, plan, dt)
        self.forces: list = []
        self.colliders: list = []  # callables (solver, plan): rasterize into solid/su/sv/sw
        self.uses_expansion = False
        self.fuel_heat = 1600.0  # K one unit of fuel heats its voxel by (sources' fire_power)
        self.flame_rise = 2250.0  # K a perfect mixture of fuel and air heats by (the fire_power beds' embers)
        self.last_flux_substeps = 0
        self.time = 0.0
        self.steps = 0
        self.last: dict = {}
        self._solids = True
        self._tb = SimpleNamespace(buf=None, n=0)
        self._ckpt_slots()

    def _ckpt_slots(self) -> None:
        """Empty checkpoint arrays, one per field: a fresh solver must hold every path a checkpoint has, so a
        restore finds them (it swaps in the saved arrays, whatever their size)."""
        self.ckpt = {name: np.zeros(0, np.int32 if name == "kind" else np.float32) for name in self.grid.fields}
        if self.cg is not self.grid:
            self.ckpt.update({"fine_" + name: np.zeros(0, np.float32) for name in self.cg.fields})
        self.ckpt = {name: a for name, a in self.ckpt.items() if _is_state(name.removeprefix("fine_"))}

    def close(self) -> None:
        if not self._shared:
            self.r.close()

    # -- checkpoints (core/checkpoint.py walks numpy arrays and numbers, not sim-device buffers) -------------------
    def before_checkpoint(self) -> None:
        self.ckpt = {name: self.grid.field_numpy(name) for name in self.grid.fields if _is_state(name)}
        if self.cg is not self.grid:
            self.ckpt.update({"fine_" + name: self.cg.field_numpy(name) for name in self.cg.fields if _is_state(name)})

    def after_restore(self) -> None:
        for g, pre in ((self.grid, ""), (self.cg, "fine_")):
            if pre and g is self.grid:
                break
            g.reindex()
            for name in list(g.fields):
                g.fields[name] = self.r.buffer(g.capacity * TILE_VOXELS * 4)
                if pre + name in self.ckpt:
                    g.set_field(name, self.ckpt[pre + name])
                else:  # zero, as in every sleeping tile: a step swaps u2 with u, so what is left there is wind once it wakes
                    g.clear(name)
            g._dev.d = {}  # the index arrays came back from the checkpoint: upload them whole
            g._upload(True)
        self.pressure.forget_levels()

    def nonfinite(self) -> int:
        n = 0
        for name in ("u", "v", "w", *self.channels):
            n += int((~np.isfinite((self.cg if name in self.channels else self.grid).values(name))).sum())
        return n

    def add_channel(self, c: Channel) -> None:
        self.channels[c.name] = c
        self.lost.setdefault(c.name, 0.0)  # every channel from the start: a checkpoint's paths never change
        self.grid.add_field(c.name)
        self.cg.add_field(c.name)
        if hasattr(self, "ckpt"):
            self._ckpt_slots()

    def __getitem__(self, name: str):
        return self.grid[name]

    def reset(self) -> None:
        for g in {id(x): x for x in (self.grid, self.cg)}.values():
            g.set_tiles(np.zeros((0, 3), dtype=np.int32))
            g.zero()
        self._carried = np.zeros(3)
        self._turned = 0.0
        self.time = 0.0
        self.steps = 0
        self._fm_k = 0
        self._fm_n = 1
        self._fm_dt = 0.0

    # -- per-tile read-outs ----------------------------------------------------
    def _tile_values(self, what: int, fields, grid=None) -> np.ndarray:
        return self._tile_table([(what, fields)], grid)[0]

    def _tile_table(self, asks: list, grid=None, pl: Plan | None = None) -> np.ndarray:
        """One number per active tile for each (what, fields) asked, all in one submit: (asks, tiles). With ``pl`` that
        submit is the plan's, which runs first."""
        g = grid or self.grid
        n, m = g.n_active, len(asks)
        if self._tb.buf is None or self._tb.n < n * m:
            self._tb.n = max(n * m, 64)
            self._tb.buf = self.r.buffer(4 * self._tb.n)
        pl = pl or self.r.plan()
        for q, (what, fields) in enumerate(asks):
            f = list(fields) + [fields[0]] * (4 - len(fields))
            pl.add("gas_fm_strain" if what < 0 else "gas_tile_reduce", n * 64, g.addr,
                   p=(*f, self.r.addr(self._tb.buf) + 4 * n * q), i=(what, len(fields)))
        pl.read(self._tb.buf, 4 * n * m)
        return pl.run()[0].view(np.float32).reshape(m, n)

    def wanted_tiles(self) -> np.ndarray:
        g = self.cg
        parts = []
        n = g.n_active
        if n:
            tiles = g.active_tiles()
            most = self._tile_table([(0, [g[c]]) for c in self.channels], g)
            keep = most > np.array([[c.threshold] for c in self.channels.values()])
            parts.append(tiles[keep.any(0)])
        for src in self.sources:
            if src.active:
                parts += [g.tiles_in_box(lo, hi) for lo, hi in src.boxes()]
        for f in self.forces:  # forces that act where something is (cloth pushing the air: gas/coupling.py)
            for lo, hi in getattr(f, "boxes", lambda pad: [])(2.0 * g.dx):
                parts.append(g.tiles_in_box(lo, hi))
        busy = np.concatenate(parts).astype(np.int64) if parts else np.zeros((0, 3), np.int64)
        pad = self._pads[0]
        if len(busy) and pad > 0:
            return grow_tiles(g, busy, pad)
        return busy.astype(np.int32)

    @property
    def _pads(self) -> tuple[int, int]:
        """Tiles kept awake round the gas on its own grid, and round those on the air's. With a split it is the air
        that needs the margin (the edge of the awake air pulls on a plume): one fine tile of still gas is enough."""
        return (min(self.s.pad, 1), max(self.s.pad, 1)) if self.cg is not self.grid else (self.s.pad, 0)

    def _tiles_hold(self) -> bool:
        """Whether the awake tiles still serve: with a split, nothing has moved half their margin since they were
        chosen (``_moved``: voxels the fastest gas travelled, kept by flux_substeps) and the sources stay put."""
        if self.cg is self.grid or not self.cg.n_active:
            return False
        now = np.array([x for src in self.sources if src.active for x in (*src.transform, *src.size, src.shape,
                        *(src.field.data if src.shape == CAPSULES else ()))], np.float64)
        same = np.array_equal(now, self._fed)
        self._fed = now
        acts = any(hasattr(f, "boxes") for f in self.forces) or any(hasattr(r, "watch") for r in self.reactions)
        return same and not acts and self._moved + self._courant <= 0.5 * TILE * self._pads[0]

    def update_tiles(self) -> dict:
        """Wake the tiles the next step needs and put the rest to sleep. What sleeps is under every channel's
        threshold; its sum is added to ``lost`` (per channel, in value x m^3) so culling stays measurable. Past
        the ``max_tiles`` budget the gas stops spreading (``budget_hit``, one warning), it never crashes."""
        g = self.cg
        if self._tiles_hold():
            return {"added": 0, "removed": 0, "active": g.n_active}
        self._moved = 0.0
        wanted, hit = limit_tiles(g, self.wanted_tiles(), self.s.max_tiles)
        if hit and not self.budget_hit:
            log.warning("gas: %d active tiles is the budget (max_tiles); the gas stops spreading", self.s.max_tiles)
        self.budget_hit |= hit
        gone = dropped_slots(g, wanted)
        if len(gone):
            mask = np.isin(g._active, gone)
            sums = self._tile_table([(5, [g[c]]) for c in self.channels], g)[:, mask].astype(np.float64).sum(1)
            for c, x in zip(self.channels, sums, strict=True):
                self.lost[c] += float(x) * g.dx**3
        out = g.set_tiles(wanted)
        if g is not self.grid:  # the air reaches a tile further than the gas in it
            under = unique_tiles(np.asarray(wanted, np.int64).reshape(-1, 3) >> 1)
            self.grid.set_tiles(grow_tiles(self.grid, under, self._pads[1]) if len(under) else np.zeros((0, 3), np.int32))
        return out

    def max_speed(self) -> float:
        g = self.grid
        if not g.n_active:
            return 0.0
        return float(self._tile_values(1, [g["u"], g["v"], g["w"]]).max())

    def max_strain(self, prefix: str = "") -> float:
        """The largest strain rate (1/s, Frobenius norm) in the air: of ``u, v, w`` or of the fields so prefixed."""
        g = self.grid
        if not g.n_active:
            return 0.0
        return float(self._tile_values(-1, [g[prefix + c] for c in "uvw"]).max()) / g.dx

    def flux_substeps(self, dt: float, pl: Plan | None = None) -> int:
        g = self.cg
        if not g.n_active:
            return 1
        c = float(self._tile_table([(2, [g["u"], g["v"], g["w"]])], g, pl).max()) * dt / g.dx
        if not math.isfinite(c):
            return MAX_SUBSTEPS
        self._courant = c
        self._moved += c
        return min(MAX_SUBSTEPS, max(1, math.ceil(c / max(self.s.courant, 1e-3))))

    def passes(self, dt: float) -> int:
        """``flux_substeps`` with no most: the gas nodes take as many as fast gas asks for."""
        g = self.grid
        fastest = float(self._tile_values(2, [g["u"], g["v"], g["w"]]).max()) * dt / g.dx
        return max(1, math.ceil(fastest / max(self.s.courant, 1e-3)))

    # -- step -------------------------------------------------------------------
    def step(self, dt: float) -> dict:
        if self.flow_map:
            # The leapfrog midpoint carries velocity 2 dt and the maps trace dt per step: past a Courant number
            # of a few that grows without bound (a plume at dx 0.012 with 1/48 s steps blew up on the 4090), where
            # MacCormack only smears. So a long step is split into steps under FM_COURANT.
            speed = self.max_speed() + float(np.linalg.norm(self.s.wind))
            c = speed * dt / (FM_COURANT * self.grid.dx)
            n = min(MAX_SUBSTEPS, max(1, math.ceil(c - 1e-9))) if math.isfinite(c) else MAX_SUBSTEPS
            if n < self._fm_n < 2 * n:
                n = self._fm_n  # keep the step size while it is safe: each new one closes the cycle early
            self._fm_n = n
            for _ in range(n):
                info = self._step_flow_map(dt / n)
            return info
        self.r.hold()
        try:
            return self._step(dt)
        finally:
            self.r.release()

    def _step(self, dt: float) -> dict:
        self.update_tiles()
        g = self.grid
        n = g.threads
        if n == 0:
            self.time += dt
            self.steps += 1
            self.last = {"active_tiles": 0, "pressure_iterations": 0}
            return self.last
        pl = self.r.plan()
        self._emit(pl, dt)
        conservative = self.s.scalar_advection == "conservative"
        split = self.cg is not g
        if split:
            self._fine_air(pl, dt)
        if conservative:
            sub = self.flux_substeps(dt, pl)
        self._advect(pl, dt, sub if conservative else 0)
        if conservative:
            cg = self.cg
            for c in self.channels.values():
                if c.intensive and not self.by_mass:
                    pl.add("gas_undilute", cg.threads, cg.addr, p=(cg[c.name], cg["expansion"]), s=(dt,))
        pl.add("gas_fill", self.cg.threads, self.cg.addr, p=(self.cg["expansion"],), s=(0.0,))
        for r in self.reactions:
            r(self, pl, dt)
        if self.by_mass:
            cg, self.uses_expansion = self.cg, True
            pl.add("gas_fill_space", cg.threads, cg.addr, p=(cg["mass"], cg["temperature"], cg["expansion"]),
                   s=(max(self.s.ambient, 1.0), FILL_SHARE / dt))
        if split:
            self._coarse_copies(pl)
        self._forces(pl, dt)
        self._walls(pl)
        if self.s.light_gas and "temperature" in self.channels:
            amb = max(self.s.ambient, 1.0)
            self._push = 1.0 + max(float(self._tile_table([(0, [g["temperature"]])], g, pl).max()), 0.0) / amb
            back = dt / self._dt_last if self._dt_last > 0.0 else 0.0
            pl.add("gas_light_push", n, g.addr, p=(g["kind"], g["p_now"], g["p_last"], g["temperature"], g["u"], g["v"], g["w"]),
                   s=(amb, self._push, dt, back, *(self.s.buoyancy * float(x) for x in self.s.gravity)))
        pl.add("gas_divergence", n, g.addr, p=(g["kind"], g["u"], g["v"], g["w"], g["expansion"], g["rhs"]),
               i=(int(self.uses_expansion),))
        sealed = self._sealed(pl)
        if sealed:
            pl.run()
        info = self.pressure.solve(g["kind"], g["rhs"], g["pressure"], sealed, pl)
        if self.s.light_gas:
            pl.add("gas_keep_pressure", n, g.addr, p=(g["pressure"], g["p_now"], g["p_last"]), s=(1.0 / (dt * self._push),))
            self._dt_last = dt
        pl.add("gas_subtract_gradient", n, g.addr, p=(g["kind"], g["pressure"], g["u"], g["v"], g["w"]))
        pl.add("gas_enforce_solid", n, g.addr, p=(g["kind"], g["su"], g["sv"], g["sw"], g["u"], g["v"], g["w"]))
        for c in self.channels.values():
            if c.decay > 0.0:
                pl.add("gas_scale", self.cg.threads, self.cg.addr, p=(self.cg[c.name],),
                       s=(math.exp(-c.decay * dt),))
        pl.run()
        self.time += dt
        self.steps += 1
        self.last = {"active_tiles": self.cg.n_active, "pressure_iterations": info["iterations"],
                     "pressure_residual": info["residual"]}
        return self.last

    # -- fine gas over coarser air (settings.split) -------------------------------------------------------------
    def _fine_air(self, pl: Plan, dt: float) -> None:
        """The air's velocity on the fine faces, plus the swirls the coarse voxels cannot hold, and how fast each
        fine voxel's gas swells with exactly those faces (its shares and temperature are not thinned by it)."""
        g, f, s = self.grid, self.cg, self.s
        for axis, name in enumerate(("u", "v", "w")):
            pl.add("gas_prolong", f.threads, f.addr, p=(g[name], f[name]), s=(1.0,), i=(axis,), g2=g.addr)
        if "nu_sgs" in g.fields:
            pl.add("gas_prolong", f.threads, f.addr, p=(g["nu_sgs"], f["nu_t"]), s=(FINE_NU,), i=(3,), g2=g.addr)
        if s.detail > 0.0 and s.subgrid != "none":
            # u' = sqrt(2/3 (1 - 2^(-2/3)) k), sqrt(k) = nu / (C_v dx) on the coarse grid; a swirl is 2 coarse voxels
            size = 2.0 * g.dx
            per_nu = math.sqrt(2.0 / 3.0 * (1.0 - 0.5 ** (2.0 / 3.0))) / (s.subgrid_cv * g.dx * FINE_NU)
            drift, speed = self._gas_drift(pl)
            self._carried = self._carried + dt * drift
            self._turned += dt * SWIRL_TURN * speed / size
            pl.add("gas_swirl", f.threads, f.addr, p=(f["u"], f["v"], f["w"], f["nu_t"]),
                   s=(s.detail * SWIRL_GAIN * per_nu * size, 1.0 / size, self._turned, *(float(x) for x in self._carried)),
                   i=(s.seed + 101,))
        if not self.by_mass:
            pl.add("gas_swell", f.threads, f.addr, p=(f["u"], f["v"], f["w"], f["expansion"]))

    def _gas_drift(self, pl: Plan) -> tuple[np.ndarray, float]:
        """Mean velocity of the hot gas (weighted by its heat), wind included, and its size [m/s]."""
        g = self.grid
        if "temperature" not in self.channels:
            return np.array(self.s.wind, float), float(np.linalg.norm(self.s.wind))
        t = g["temperature"]
        heat, *carried = self._tile_table([(5, [t]), *((3, [t, g[c]]) for c in "uvw")], pl=pl).astype(np.float64).sum(1)
        if not heat > 1e-6:
            return np.array(self.s.wind, float), float(np.linalg.norm(self.s.wind))
        d = np.array(carried) / heat + self.s.wind
        return d, float(np.linalg.norm(d))

    def _coarse_copies(self, pl: Plan) -> None:
        """Channels and expansion averaged onto the air's voxels."""
        g, f = self.grid, self.cg
        key = (id(g._active), id(f._active), g.capacity, f.capacity)  # (set_tiles makes new arrays when tiles change)
        if key != self._child.key or "fine_child" not in g._dev.d:
            child = np.full((g.capacity, 8), -1, np.int32)
            ct = g.active_tiles().astype(np.int64)
            child[g._active] = f.slots_of((2 * ct[:, None, :] + CHILDREN[None]).reshape(-1, 3)).reshape(-1, 8)
            cp = self.r.plan()
            g._put("fine_child", child, cp)
            cp.later()
            self._child = SimpleNamespace(key=key, held=(g._active, f._active))  # held: so that an id is not reused
        cb = g._dev.d["fine_child"][0]
        for name in ("expansion", *self.channels):
            amb = max(self.s.ambient, 1.0) if name == "temperature" else 0.0
            pl.add("gas_restrict", g.threads, g.addr, p=(f[name], g[name], cb), s=(amb,), g2=f.addr)

    # -- flow-map velocity (Leapfrog Flow Maps, Sun et al. 2025) ----------------------------------------------
    def _step_flow_map(self, dt: float) -> dict:
        """One step with flow-map velocity. Step s of a cycle makes the projected leapfrog midpoint velocity
        u_{s+1/2} (u_{s-3/2} carried 2 dt by u_{s-1/2}; the first two steps start it with dt/2 and dt), keeps it
        and the change forces, sources and subgrid mixing made, and carries smoke, heat and fuel with it. After
        ``flow_map_steps`` steps (or when the step size changes) ``_fm_reinit`` rebuilds the velocity from the
        cycle's start through the whole flow map. ``u, v, w`` hold the newest velocity throughout.

        Tiles change only between cycles (a tile woken mid-cycle would have no history and no start velocity):
        mid-cycle the set only grows, and only after closing the cycle early, when gas or a source reaches past
        the tiles kept round it (one pad tile is 8 voxels, more than a cycle carries gas at a Courant number
        near 1)."""
        g = self.grid
        wanted = self.wanted_tiles()
        if self._fm_k and len(wanted):
            if not np.isin(tile_keys(wanted), g._lin).all():
                self._fm_reinit()
        if self._fm_k == 0:
            g.set_tiles(wanted)
        n = g.threads
        if n == 0:
            self._fm_k = 0
            self.time += dt
            self.steps += 1
            self.last = {"active_tiles": 0, "pressure_iterations": 0}
            return self.last
        if self._fm_k and abs(dt - self._fm_dt) > 1e-6 * self._fm_dt:
            self._fm_reinit()  # a cycle needs one step size: close it at the old one
        k = self._fm_k
        pl = self.r.plan()
        if k == 0:
            self._fm_dt = dt
            for a, b in zip(("u", "v", "w"), ("u0", "v0", "w0"), strict=True):
                pl.add("gas_copy", n, g.addr, p=(g[a], g[b]))
        h = (0.5 * dt, dt, 2.0 * dt)[min(k, 2)]
        src = ("u0", "v0", "w0") if k == 0 else tuple(f"fm{max(k - 2, 0)}_{c}" for c in "uvw")
        vel = ("u0", "v0", "w0") if k == 0 else tuple(f"fm{k - 1}_{c}" for c in "uvw")
        for axis, (a, out) in enumerate(zip(src, ("u2", "v2", "w2"), strict=True)):
            self._fm_advect(pl, vel, a, axis, h, g[out])
        for name in ("u", "v", "w"):
            g.fields[name], g.fields[name + "2"] = g.fields[name + "2"], g.fields[name]
        change = tuple(g[f"fm{k}_{c}"] for c in ("fu", "fv", "fw"))
        for a, b in zip(("u", "v", "w"), change, strict=True):
            pl.add("gas_copy", n, g.addr, p=(g[a], b))
        self._emit(pl, dt)
        pl.add("gas_fill", n, g.addr, p=(g["expansion"],), s=(0.0,))
        for r in self.reactions:
            r(self, pl, dt)
        self._forces(pl, h, scalar_dt=dt)
        pl.add("gas_fm_change", n, g.addr, p=(g["u"], g["v"], g["w"], *change), s=(1.0 / h,))
        self._walls(pl)
        info = self._project(pl)
        for a in ("u", "v", "w"):
            pl.add("gas_copy", n, g.addr, p=(g[a], g[f"fm{k}_{a}"]))
        # smoke, heat and fuel ride on the midpoint velocity over [t, t + dt]
        if self.s.scalar_advection == "conservative":
            pl.run()
            self._advect_scalars_flux(pl, self.flux_substeps(dt), dt)
        else:
            for c in self.channels.values():
                self._advect_field(pl, c.name, 3, dt, c.nonneg, g["tmp_c"])
                pl.add("gas_copy", n, g.addr, p=(g["tmp_c"], g[c.name]))
        for c in self.channels.values():
            if c.decay > 0.0:
                pl.add("gas_scale", n, g.addr, p=(g[c.name],), s=(math.exp(-c.decay * dt),))
        pl.run()
        self._fm_k = k + 1
        limit = self.s.flow_map_strain
        if limit > 0.0:
            last = self.max_strain(f"fm{k}_") * dt
            self._fm_strain = last if k == 0 else self._fm_strain + last
        # (the next step is taken to strain as much as this one, so the cycle ends before it passes the limit)
        if self._fm_k >= self.s.flow_map_steps or (limit > 0.0 and not self._fm_strain + last <= limit):
            info = self._fm_reinit()
        self.time += dt
        self.steps += 1
        self.last = {"active_tiles": g.n_active, "pressure_iterations": info["iterations"],
                     "pressure_residual": info["residual"], "flow_map_step": self._fm_k}
        return self.last

    def _fm_advect(self, pl: Plan, vel: tuple, src: str, axis: int, h: float, out) -> None:
        """MacCormack (or first order) transport of one velocity component by the velocity ``vel``."""
        g = self.grid
        u, v, w = (g[x] for x in vel)
        if not self.s.maccormack:
            pl.add("gas_advect", g.threads, g.addr, p=(u, v, w, g[src], out), s=(h,), i=(axis,))
            return
        fwd, back = g["tmp_a"], g["tmp_b"]
        pl.add("gas_advect", g.threads, g.addr, p=(u, v, w, g[src], fwd), s=(h,), i=(axis,))
        pl.add("gas_advect", g.threads, g.addr, p=(u, v, w, fwd, back), s=(-h,), i=(axis,))
        pl.add("gas_maccormack", g.threads, g.addr, p=(u, v, w, g[src], fwd, back, out), s=(h,), i=(axis, 0))

    def _project(self, pl: Plan) -> dict:
        """Make u, v, w divergence free (less the expansion reactions asked for); runs the plan."""
        g, n = self.grid, self.grid.threads
        pl.add("gas_divergence", n, g.addr, p=(g["kind"], g["u"], g["v"], g["w"], g["expansion"], g["rhs"]),
               i=(int(self.uses_expansion),))
        pl.run()
        info = self.pressure.solve(g["kind"], g["rhs"], g["pressure"], self._sealed())
        pl.add("gas_subtract_gradient", n, g.addr, p=(g["kind"], g["pressure"], g["u"], g["v"], g["w"]))
        pl.add("gas_enforce_solid", n, g.addr, p=(g["kind"], g["su"], g["sv"], g["sw"], g["u"], g["v"], g["w"]))
        return info

    def _fm_reinit(self) -> dict:
        """End a flow-map cycle: carry the cycle's start velocity u0 through the backward map of its m steps
        (covector pullback; forces and the gauge term grad |u|^2/2 carried along, so the projection is left only
        the real pressure, which is 0 at open sides), correct it once with the forward map (BFECC, clamped),
        project, and start a new cycle. Scratch: u2 v2 w2 (pullback), cx cy cz (error), tmp_a b c (carried forces)."""
        g, n, m = self.grid, self.grid.threads, self._fm_k
        self._fm_k = 0
        if m == 0 or n == 0:
            return {"iterations": 0, "residual": 0.0}
        tab = np.array([self.r.addr(g[f"fm{st}_{c}"]) for st in range(m) for c in FM_PARTS], np.uint64)
        tb = self.r.buffer(0, tab)
        pl = self.r.plan()
        u0 = tuple(g[x] for x in ("u0", "v0", "w0"))
        adv = tuple(g[x] for x in ("u2", "v2", "w2"))
        err = tuple(g[x] for x in ("cx", "cy", "cz"))
        fsum = tuple(g[x] for x in ("tmp_a", "tmp_b", "tmp_c"))
        dt, clamp = self._fm_dt, int(self.s.flow_map_clamp)
        for axis in range(3):
            pl.add("gas_fm_pull", n, g.addr, p=(tb, *u0, adv[axis], fsum[axis]), s=(dt,), i=(axis, m, 0, clamp))
        for axis in range(3):
            pl.add("gas_fm_pull", n, g.addr, p=(tb, *adv, err[axis], u0[axis]), s=(dt,), i=(axis, m, 1, clamp))
        for axis, name in enumerate(("u", "v", "w")):
            pl.add("gas_fm_pull", n, g.addr, p=(tb, *err, g[name], fsum[axis], adv[axis]), s=(dt,),
                   i=(axis, m, 2, clamp))
        pl.add("gas_enforce_solid", n, g.addr, p=(g["kind"], g["su"], g["sv"], g["sw"], g["u"], g["v"], g["w"]))
        info = self._project(pl)
        pl.run()
        return info

    def _emit(self, pl: Plan, dt: float) -> None:
        g, cg = self.grid, self.cg
        for src in self.sources:
            if not src.active:
                continue
            pose = [float(x) for x in src.transform] + [float(x) for x in src.size]
            freq = 1.0 / max(src.noise_size, 1e-4)
            field = [] if src.field is None else [src.field.on(self.r, lambda data: self.r.buffer(0, data))]
            at4 = lambda *p, f=field: (*p, *[self.r.dummy] * (4 - len(p)), *f)  # noqa: E731  (the shape's field is p4)
            if src.mode == 2:  # takes away what the gas carries and leaves still-moving air
                for name in (*self.channels, *(("mass",) if self.by_mass else ())):
                    pl.add("gas_emit_scalar", cg.threads, cg.addr, p=at4(cg[name]),
                           s=(*pose, 0.0, dt, src.noise, freq, self.time), i=(src.shape, 2, src.seed))
                continue
            for name, amount in src.values.items():
                if name == "temperature" and src.fire_power > 0.0 and self.by_mass:
                    continue  # that of the gas it gives off (gas_bed)
                if name in self.channels and amount != 0.0:
                    pl.add("gas_emit_scalar", cg.threads, cg.addr, p=at4(cg[name]),
                           s=(*pose, float(amount), dt, src.noise, freq, self.time), i=(src.shape, src.mode, src.seed))
            if any(src.velocity) or any(src.spin) or src.push_out or src.speed:
                out = struct.unpack("<3i", struct.pack("<3f", src.push_out, src.speed, src.fan))
                pl.add("gas_emit_velocity", g.threads, g.addr, p=at4(g["u"], g["v"], g["w"]),
                       s=(*pose, *src.velocity, *src.spin), i=(src.shape, *out))
            vol = (source_volume(src, cg.origin, cg.dx, cg.shape, cg.closed)
                   if src.heat_release > 0.0 and "temperature" in self.channels else 0.0)
            if vol > 0.0:  # (a source smaller than a voxel between voxel centres, or outside the domain, pours nothing)
                # kelvin a second that pours heat_release in over the shape's volume, as the solver keeps heat:
                # rho_ambient cp dT per unit volume (the flux a plane sees is rho_a cp int dT w dA)
                rate = src.heat_release * 1000.0 / (air_density(self.s.ambient) * CP_AIR * vol)
                mass = (cg["mass"],) if self.by_mass else ()  # thin hot gas warms more from the same heat
                pl.add("gas_emit_scalar", cg.threads, cg.addr, p=at4(cg["temperature"], *mass),
                       s=(*pose, rate, dt, 0.0, 1.0, self.time), i=(src.shape, 1, src.seed, len(mass)))
            if src.fire_power > 0.0 and "burnt" in self.channels:
                # a bed or wick gives off hot gas of a fixed mixture (BED_FUEL, the rest cannot burn, no air)
                v = source_volume(src, cg.origin, cg.dx, cg.shape, cg.closed, src.noise if self.by_mass else 0.0)
                if v > 0.0 and self.by_mass:  # exactly as much as holds fire_power
                    bed = max(src.values.get("temperature", 0.0), 0.0)
                    held = air_density(self.s.ambient) * CP_AIR * (self.fuel_heat * BED_FUEL + bed)
                    bits = struct.unpack("<2i", struct.pack("<2f", self.fuel_heat, self.flame_rise))
                    pl.add("gas_bed", cg.threads, cg.addr, p=at4(cg["mass"], cg["temperature"], cg["fuel"], cg["burnt"]),
                           s=(*pose, src.fire_power * 1000.0 / (held * v), dt, src.noise, freq, self.time, bed),
                           i=(src.shape, src.seed, *bits))
                elif v > 0.0:  # just fast enough to carry fire_power out of its top
                    for name, amount, noise in (("fuel", BED_FUEL, src.noise), ("burnt", 1.0 - BED_FUEL / FUEL_PURE, 0.0)):
                        pl.add("gas_emit_scalar", cg.threads, cg.addr, p=at4(cg[name]),
                               s=(*pose, amount, dt, noise, freq, self.time), i=(src.shape, 0, src.seed))
                    if not any(src.velocity) and not src.speed:
                        hot = self.s.ambient + max(src.values.get("temperature", 0.0), 0.0)
                        area = v / (2.0 * src.size[2] if src.shape != SPHERE else 4.0 / 3.0 * src.size[0])
                        held = air_density(self.s.ambient) * CP_AIR * self.fuel_heat * BED_FUEL * self.s.ambient / hot
                        rise = src.fire_power * 1000.0 / (area * held * (1.0 - 0.25 * src.noise))
                        pl.add("gas_emit_velocity", g.threads, g.addr, p=at4(g["u"], g["v"], g["w"]),
                               s=(*pose, 0.0, 0.0, rise, *src.spin), i=(src.shape,))
            if src.inflow_turbulence > 0.0:
                speed = inflow_speed(src, self.s)
                length = 2.0 * float(max(src.size))
                pl.add("gas_inflow_turbulence", g.threads, g.addr, p=at4(g["u"], g["v"], g["w"]),
                       s=(*pose, src.inflow_turbulence * speed, 1.0 / length, self.time * speed / length,
                          0.5 * float(max(src.size))), i=(src.shape, src.seed))

    def _advect_field(self, pl: Plan, name: str, axis: int, dt: float, nonneg: bool, out) -> None:
        g = self.grid
        u, v, w = g["u"], g["v"], g["w"]
        src = g[name]
        if not self.s.maccormack:
            pl.add("gas_advect", g.threads, g.addr, p=(u, v, w, src, out), s=(dt,), i=(axis,))
            return
        fwd, back = g["tmp_a"], g["tmp_b"]
        pl.add("gas_advect", g.threads, g.addr, p=(u, v, w, src, fwd), s=(dt,), i=(axis,))
        pl.add("gas_advect", g.threads, g.addr, p=(u, v, w, fwd, back), s=(-dt,), i=(axis,))
        pl.add("gas_maccormack", g.threads, g.addr, p=(u, v, w, src, fwd, back, out), s=(dt,), i=(axis, int(nonneg)))

    def _advect_velocity(self, pl: Plan, dt: float) -> None:
        g = self.grid
        for axis, name in enumerate(("u", "v", "w")):
            self._advect_field(pl, name, axis, dt, False, g[name + "2"])

    def _advect(self, pl: Plan, dt: float, sub: int) -> None:
        """Carry the velocity and every channel along the flow: the channels in ``sub`` steps that keep their totals, or
        (0) each looking back along the flow as the velocity does."""
        g = self.grid
        self._advect_velocity(pl, dt)
        if sub:
            self._advect_scalars_flux(pl, sub, dt)
        else:
            for c in self.channels.values():
                self._advect_field(pl, c.name, 3, dt, c.nonneg, g["tmp_c"])
                pl.add("gas_copy", g.threads, g.addr, p=(g["tmp_c"], g[c.name]))
        for name in ("u", "v", "w"):
            self._swap(name, name + "2")

    @property
    def by_mass(self) -> bool:
        """Channels move and mix by mass, not volume (GasSettings.light_gas; all of them fit one dispatch)."""
        return (self.s.light_gas and self.s.scalar_advection == "conservative" and "temperature" in self.channels
                and len(self.channels) <= 5)

    @property
    def shares(self) -> set:
        """Channels that are a part or property of the gas and so ride on its mass (by_mass)."""
        return {c.name for c in self.channels.values() if c.intensive or c.name == "temperature"}

    def _swap(self, a: str, b: str, grid=None) -> None:
        """Field ``a`` was just written into scratch ``b``: trade buffers instead of copying back."""
        f = (grid or self.grid).fields
        f[a], f[b] = f[b], f[a]

    def _advect_scalars_flux(self, pl: Plan, sub: int, dt: float) -> None:
        g = self.cg
        h = dt / sub
        u, v, w = g["u"], g["v"], g["w"]
        by_mass = self.by_mass
        names = ["mass", *self.channels] if by_mass else list(self.channels)
        for at in range(0, len(names), 6):
            some = names[at:at + 6]
            for q in range(len(some)):
                g.add_field(f"flux_{q}")
            below = sum(int(c != "mass" and self.channels[c].nonneg) << q for q, c in enumerate(some))
            for step in range(sub):
                if step and step % MAX_SUBSTEPS == 0:
                    pl.run()  # (a submit that runs too long loses the graphics card)
                src = [g[c] for c in some]
                dst = [g[f"flux_{q}"] for q in range(len(some))]
                pad = [src[0]] * (6 - len(some))
                if by_mass:
                    shares = sum(int(c in self.shares) << q for q, c in enumerate(some))
                    pl.add("gas_advect_mass", g.threads, g.addr,
                           p=(u, v, w, *src, *pad, *dst), s=(h,), i=(len(some), below, shares))
                else:
                    pl.add("gas_advect_flux_all", g.threads, g.addr, p=(u, v, w, *src, *pad, *dst), s=(h,),
                           i=(len(some), below))
                for q, c in enumerate(some):
                    self._swap(c, f"flux_{q}", g)
        self.last_flux_substeps = sub

    def _forces(self, pl: Plan, dt: float, scalar_dt: float | None = None) -> None:
        self._lift(pl, dt)
        self._swirl(pl, dt)
        for f in self.forces:
            f(self, pl, dt)
        if self.s.subgrid == "deardorff" or self.s.molecular:
            self._subgrid(pl, dt, scalar_dt)

    def _lift(self, pl: Plan, dt: float) -> None:
        """Hot gas rises, heavy smoke sinks."""
        g, s, n = self.grid, self.s, self.grid.threads
        if "temperature" in self.channels or "density" in self.channels:
            temp = g["temperature"] if "temperature" in self.channels else g["tmp_a"]
            dens = g["density"] if "density" in self.channels else g["tmp_b"]
            if "temperature" not in self.channels:
                pl.add("gas_fill", n, g.addr, p=(temp,), s=(0.0,))
            if "density" not in self.channels:
                pl.add("gas_fill", n, g.addr, p=(dens,), s=(0.0,))
            pl.add("gas_buoyancy", n, g.addr, p=(temp, dens, g["u"], g["v"], g["w"]),
                   s=(*s.gravity, max(s.ambient, 1.0), 0.0 if s.light_gas else s.buoyancy, s.smoke_weight, dt))

    def _swirl(self, pl: Plan, dt: float, everywhere: bool = False) -> None:
        """Vorticity confinement, where there is smoke or heat (clear air stays calm) or ``everywhere``."""
        g, s, n = self.grid, self.s, self.grid.threads
        fire = s.flame_vorticity if "temperature" in self.channels else 0.0
        if s.vorticity > 0.0 or fire > 0.0:
            names = [c for c in ("density", "temperature", "flame") if c in self.channels]
            if everywhere or not names:
                pl.add("gas_fill", n, g.addr, p=(g["conf_mask"],), s=(1.0,))
            else:
                pl.add("gas_mask", n, g.addr, p=(g[names[0]], g[names[1]] if len(names) > 1 else g[names[0]],
                                                 g["conf_mask"]), s=(1.0, 1.0 / 50.0))
            if fire > 0.0:
                pl.add("gas_mask_fire", n, g.addr, p=(g["conf_mask"], g["temperature"]), s=(s.vorticity, fire))
            pl.add("gas_curl", n, g.addr, p=(g["u"], g["v"], g["w"], g["cx"], g["cy"], g["cz"], g["cmag"]))
            pl.add("gas_confine", n, g.addr, p=(g["cx"], g["cy"], g["cz"], g["cmag"], g["conf_mask"], g["u"], g["v"],
                                                g["w"]), s=(1.0 if fire > 0.0 else s.vorticity, dt))

    def _subgrid(self, pl: Plan, dt: float, scalar_dt: float | None = None) -> None:
        """Deardorff eddy viscosity (gas.slang): velocity diffuses with nu_t, heat, smoke and fuel with
        nu_t / Pr_t. Explicit, so nu_t is capped where one step would overshoot (6 nu dt / dx^2 < 1).
        ``scalar_dt``: the scalars' step where it differs from the velocity's (flow-map leapfrog steps)."""
        g, s, n = self.grid, self.s, self.grid.threads
        inv_pr = 1.0 / max(s.prandtl_t, 1e-3)
        sdt = dt if scalar_dt is None else scalar_dt
        if scalar_dt is None:
            nu_max = 0.95 * g.dx * g.dx / (6.0 * dt * max(1.0, inv_pr))
        else:
            nu_max = 0.95 * g.dx * g.dx / (6.0 * max(dt, sdt * inv_pr))
        # molecular mixing of hot thin flames asks for more than one explicit step: split it (at most DIFFUSE_STEPS)
        sub = 1
        if s.molecular:
            sub = min(DIFFUSE_STEPS, max(1, math.ceil(HOT_NU / nu_max)))
            nu_max *= sub
            dt, sdt = dt / sub, sdt / sub
        if s.subgrid == "none":
            pl.add("gas_fill", n, g.addr, p=(g["nu_t"],), s=(0.0,))
        pl.add("gas_centre_velocity", n, g.addr, p=(g["u"], g["v"], g["w"], g["cx"], g["cy"], g["cz"]))
        if s.subgrid != "none":
            pl.add("gas_sgs_viscosity", n, g.addr, p=(g["cx"], g["cy"], g["cz"], g["nu_t"]), s=(s.subgrid_cv, nu_max))
        if self.cg is not g:  # the fine grid's share comes from the eddies alone
            pl.add("gas_copy", n, g.addr, p=(g["nu_t"], g["nu_sgs"]))
        if s.molecular and "temperature" in self.channels:
            pl.add("gas_molecular", n, g.addr, p=(g["nu_t"], g["temperature"]), s=(s.ambient, nu_max, 1.0))
        k = dt / (g.dx * g.dx)
        by_mass = self.by_mass
        for axis, name in enumerate(("u", "v", "w")):
            for _ in range(sub):
                if by_mass:
                    pl.add("gas_diffuse_mass", n, g.addr, p=(g["nu_t"], g["temperature"], *[g[name]] * 4, *[g["tmp_a"]] * 4),
                           s=(k, 1.0, s.ambient), i=(axis, 1))
                else:
                    pl.add("gas_diffuse_var", n, g.addr, p=(g[name], g["nu_t"], g["tmp_a"]), s=(k, 1.0), i=(axis,))
                self._swap(name, "tmp_a")
        if self.cg is not g:
            self._fine_mixing(pl, dt * sub, inv_pr)
            return
        self._mix_channels(pl, g, sdt / (g.dx * g.dx), inv_pr, sub, "tmp_a")

    def _mix_channels(self, pl: Plan, g: VkGrid, k: float, inv_pr: float, sub: int, scratch: str) -> None:
        """``sub`` mixing steps of every channel that mixes, by mass where hot gas is light."""
        names = [c.name for c in self.channels.values() if c.diffuses]
        shares = [c for c in names if c in self.shares] if self.by_mass else []
        for at in range(0, len(shares), 4):
            some = shares[at:at + 4]
            for q in range(len(some)):
                g.add_field(f"flux_{q}")
            for _ in range(sub):
                src, dst = [g[c] for c in some], [g[f"flux_{q}"] for q in range(len(some))]
                pad = 4 - len(some)
                pl.add("gas_diffuse_mass", g.threads, g.addr,
                       p=(g["nu_t"], g["mass"], *src, *src[:1] * pad, *dst), s=(k, inv_pr, 0.0),
                       i=(3, len(some)))
                for q, c in enumerate(some):
                    self._swap(c, f"flux_{q}", g)
        for c in names:
            if c in shares:
                continue
            for _ in range(sub):
                pl.add("gas_diffuse_var", g.threads, g.addr, p=(g[c], g["nu_t"], g[scratch]), s=(k, inv_pr), i=(3,))
                self._swap(c, scratch, g)

    def _fine_mixing(self, pl: Plan, dt: float, inv_pr: float) -> None:
        """The channels' subgrid and molecular mixing on the fine grid."""
        g, f, s = self.grid, self.cg, self.s
        nu_max = 0.95 * f.dx * f.dx / (6.0 * dt * max(1.0, inv_pr))
        sub = min(DIFFUSE_STEPS, max(1, math.ceil(HOT_NU / nu_max))) if s.molecular else 1
        pl.add("gas_prolong", f.threads, f.addr, p=(g["nu_sgs"], f["nu_t"]), s=(FINE_NU,), i=(3,), g2=g.addr)
        if s.molecular and "temperature" in self.channels:
            pl.add("gas_molecular", f.threads, f.addr, p=(f["nu_t"], f["temperature"]), s=(s.ambient, nu_max * sub, 1.0))
        self._mix_channels(pl, f, dt / sub / (f.dx * f.dx), inv_pr, sub, "tmp_c")

    def _walls(self, pl: Plan) -> None:
        g, n = self.grid, self.grid.threads
        for name in ("solid", "su", "sv", "sw"):
            pl.add("gas_fill", n, g.addr, p=(g[name],), s=(0.0,))
        before = len(pl.items)
        for c in self.colliders:
            c(self, pl)
        self._solids = len(pl.items) != before
        pl.add("gas_kinds", n, g.addr, p=(g["solid"], g["kind"]))
        pl.add("gas_enforce_solid", n, g.addr, p=(g["kind"], g["su"], g["sv"], g["sw"], g["u"], g["v"], g["w"]))

    def _sealed(self, pl: Plan | None = None) -> bool:
        """Whether gas could be shut in: only by six closed sides or by solids that reach the active tiles (else it
        meets the open air outside them). Reading the voxel kinds back and labelling them costs more than the solve."""
        return self.s.closed == 63 or (
            self._solids and float(self._tile_table([(0, [self.grid["solid"]])], pl=pl).max()) > 0.0)

    # -- read-out -------------------------------------------------------------
    def divergence(self) -> np.ndarray:
        g = self.grid
        pl = self.r.plan()
        pl.add("gas_divergence", g.threads, g.addr, p=(g["kind"], g["u"], g["v"], g["w"], g["expansion"], g["tmp_a"]),
               i=(0,))
        pl.run()
        return -g.values("tmp_a") / (g.dx * g.dx)

    def total(self, name: str) -> float:
        g = self.cg if name in self.channels else self.grid
        return float(g.values(name).astype(np.float64).sum() * g.dx**3)

    def centre_velocity(self) -> np.ndarray:
        """(n_active * 512, 3) velocity at voxel centres, wind included (export and display)."""
        g = self.grid
        out = []
        for axis, name in enumerate(("u", "v", "w")):
            pl = self.r.plan()
            pl.add("gas_centre_component", g.threads, g.addr, p=(g[name], g["tmp_a"]), i=(axis,))
            pl.run()
            out.append(g.values("tmp_a"))
        return np.stack(out, -1)


@dataclass
class VkBoxes:
    """Boxes (rigid bodies, keyframed props) as solids that move the gas round them: BOXF floats each."""

    records: np.ndarray = field(default_factory=lambda: np.zeros((0, BOXF), np.float32))

    @staticmethod
    def pack(transform: np.ndarray, half: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        rec = np.zeros((len(transform), BOXF), np.float32)
        rec[:, 0:7] = np.asarray(transform, np.float32).reshape(-1, 7)
        rec[:, 7:10] = np.asarray(half, np.float32).reshape(-1, 3)
        rec[:, 10:16] = np.asarray(velocity, np.float32).reshape(-1, 6)
        return rec


class VkBurning:
    """Burning solids (gas/burning.py): wood that catches from hot gas, chars in
    and gives off fuel. State (alight, char depth) stays in numpy between steps (a few floats per solid)."""

    def __init__(self, heat: float = 1600.0, ambient: float = 293.15):
        from .burning import AIR_HEAT_CAPACITY, EMBER

        self.heat, self.ambient = heat, ambient
        self.air_c, self.ember = AIR_HEAT_CAPACITY, EMBER
        self.sets: dict = {}  # source -> SimpleNamespace(pose, planes, prange, burn, alight, char)

    def watch(self, source: str, cols) -> None:
        if cols is None or getattr(cols, "burn", None) is None or cols.planes is None:
            self.sets.pop(source, None)
            return
        old = self.sets.get(source)
        burn = np.asarray(cols.burn.numpy(), np.float32).reshape(-1, 4)
        planes = np.asarray(cols.planes.numpy(), np.float32).reshape(-1, 4)
        prange = np.asarray(cols.plane_range.numpy(), np.int32).reshape(-1, 2)
        poses = VkBoxes.pack(cols.transform.numpy(), np.zeros((cols.count, 3)), np.zeros((cols.count, 6)))
        if old is not None and len(old.alight) == cols.count:
            old.burn, old.planes, old.prange, old.poses = burn, planes, prange, poses
            return
        z = np.zeros(cols.count, np.float32)
        self.sets[source] = SimpleNamespace(burn=burn, planes=planes, prange=prange, poses=poses, alight=z.copy(),
                                            char=z.copy())

    def reset(self) -> None:
        for s in self.sets.values():
            s.alight[:] = 0.0
            s.char[:] = 0.0

    def __call__(self, solver, pl: Plan, dt: float) -> None:
        g = solver.cg
        if not g.n_active or not self.sets:
            return
        r = solver.r
        fuel_per_heat = 1.0 / (self.air_c * g.dx * self.heat)
        for s in self.sets.values():
            n = len(s.alight)
            bufs = [r.buffer(0, s.poses), r.buffer(0, s.planes), r.buffer(0, s.prange), r.buffer(0, s.burn),
                    r.buffer(0, s.alight), r.buffer(0, np.zeros(n, np.uint32)), g["temperature"], g["fuel"], r.buffer(0, s.char)]
            if solver.by_mass:
                bufs.append(g["mass"])
            sv = (self.ambient, fuel_per_heat, self.ember, dt)
            pl.add("gas_burn_surface", g.threads, g.addr, p=bufs, s=sv, i=(n, int(solver.by_mass)))
            pl.add("gas_burn_update", n, g.addr, p=bufs, s=sv, i=(n,))
            pl.run()
            s.alight = bufs[4].to_numpy().view(np.float32)[:n].copy()
            s.char = bufs[8].to_numpy().view(np.float32)[:n].copy()

    def stats(self) -> dict:
        alight = burned = 0
        deepest = 0.0
        for s in self.sets.values():
            can = s.burn[:, 0] > 0
            alight += int((s.alight > 0).sum())
            burned += int(((s.char >= s.burn[:, 3]) & can & (s.char > 0)).sum())
            deepest = max(deepest, float(s.char.max(initial=0.0)))
        return {"alight": alight, "burned_through": burned, "char_depth": deepest}

    def alight(self, source: str) -> np.ndarray:
        s = self.sets.get(source)
        return np.zeros(0, bool) if s is None else s.alight > 0

    def char(self, source: str) -> np.ndarray:
        """Char depth (m) of each solid of ``source``."""
        s = self.sets.get(source)
        return np.zeros(0, np.float32) if s is None else s.char.copy()
