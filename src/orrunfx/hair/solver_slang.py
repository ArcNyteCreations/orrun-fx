# SPDX-License-Identifier: GPL-3.0-or-later
"""The fibre solver on the sims' Vulkan device (kernels in simkit/shaders/hair.slang; hair/solver.py has the method).

A substep is one recorded command buffer: fibres, hair touching hair, cloth over hair, wet hair. The kernels read one
struct (``_info``) with every address and number, written before each step, so a recording is made again only when a
part of the pass is switched on or its buffers' sizes change. Air is sampled where the gas keeps it
(shaders/hair_gas.slang), a Warp gas or liquid is copied over.
"""

from __future__ import annotations

import contextlib
import struct
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..simkit import device as simdev
from ..simkit.prims import HashGrid, Kernels, Mesh, buffer
from ..simkit.readback import fetch
from ..coupling.forces import FEELS
from .cloth_contact import ClothBase
from .contact import ContactParams
from .heat import CHAR_FULL, CHAR_TIME, SINGE_ON, Heat
from .solver import AIR_VISCOSITY, WHO, FibreSolver
from .wet import CLUMP_TIME, Wet

ENTRIES = ("hr_fibre", "hr_wake", "hr_box_clear", "hr_box", "hr_lattice", "hr_cells", "hr_scatter", "hr_rest_packing",
           "hr_excess", "hr_gather", "hr_cloth_time", "hr_cloth_move", "hr_cloth_push", "hr_soak", "hr_clump",
           "hr_clump_add")
GAS_ENTRIES = ("hair_wind", "hair_heat")
INFO = struct.Struct("<52Q16i56f")
PUSH = struct.Struct("<Q2i")
CELL_BYTES = 56
MAX_CELLS = 1 << 19  # of the hair-on-hair grid; a groom spread further apart gets coarser cells
UNIT = 2.0**30


class SimArray:
    """An array on the sims' device that reads like a Warp array: ``numpy``, ``assign``, ``shape``. ``keep``: state a
    checkpoint has to hold (scratch and constants are left out)."""

    def __init__(self, dev, data, width: int, keep: bool = True):
        self.dtype = np.int32 if width == 0 else np.float32
        self.width = max(width, 1)
        a = np.ascontiguousarray(data, self.dtype)
        self.shape = (a.size // self.width,)
        self.buf = SimpleNamespace(dev=dev, b=buffer(dev, a.nbytes, a if a.size else None))  # a type checkpoints do not walk
        self.dims: tuple = ()  # a grid's shape
        self.keep, self.saved = keep, np.zeros(0, self.dtype)  # (an array from the start: a restore fills arrays only)

    @property
    def address(self) -> int:
        return int(self.buf.b.device_address)

    def numpy(self) -> np.ndarray:
        a = np.asarray(fetch(self.buf.dev, self.buf.b, 4 * self.shape[0] * self.width), np.uint8).view(self.dtype).copy()
        return a.reshape(-1, self.width) if self.width > 1 else a

    def assign(self, data) -> None:
        raw = np.ascontiguousarray(data, self.dtype).ravel().view(np.uint8)
        if raw.nbytes != 4 * self.shape[0] * self.width:
            raise ValueError(f"{raw.nbytes} bytes for an array of {self.shape[0]} x {self.width}")
        if raw.nbytes:
            size = self.buf.b.size
            self.buf.b.copy_from_numpy(np.concatenate([raw, np.zeros(size - raw.nbytes, np.uint8)]))

    def zero_(self) -> None:
        self.assign(np.zeros(self.shape[0] * self.width, self.dtype))

    def before_checkpoint(self) -> None:
        self.saved = self.numpy() if self.keep else self.saved

    def after_restore(self) -> None:
        if self.saved.size:
            self.assign(self.saved)


class SlangHairGrid:
    """Hair touching hair (hair/contact.py has the method): the arrays of the grid pass, which runs in the substep."""

    def __init__(self, solver: SlangFibreSolver, params: ContactParams, radius: np.ndarray, seg: np.ndarray):
        self.p = params
        n = solver.S * solver.n
        share = np.zeros((solver.S, solver.n))
        share[:, :-1] += seg / 2
        share[:, 1:] += seg / 2
        vol = np.pi * radius.reshape(share.shape) ** 2 * share
        self.vol = solver._arr(vol.ravel(), 1)
        self.vol_scale = 2.0**36 / max(float(vol.max(initial=0.0)), 1e-30)
        self.h = float(params.cell) or max(4.0 * (float(seg.mean()) if seg.size else 0.01), 1e-4)
        self.rho0, self.ratio, self.rho_ref = solver._zeros(n, 1), solver._zeros(n, 1), 1.0
        dev = solver.sim.dev
        self.buf = SimpleNamespace(cell=buffer(dev, CELL_BYTES * MAX_CELLS), box=buffer(dev, 24), lattice=buffer(dev, 48))
        self.solver = SimpleNamespace(s=solver)

    def record(self, go, rec) -> None:
        """The points onto the grid."""
        s = self.solver.s
        n = s.S * s.n
        go("hr_box_clear", 1)
        go("hr_box", n)
        go("hr_lattice", 1)
        rec.dispatch_indirect(s.sim.k["hr_cells"], self.buf.lattice, 32, PUSH.pack(s.sim.info.device_address, 0, 0))
        go("hr_scatter", n)

    def measure(self, x=None) -> None:
        """Remember the groom's packing now (call before the first step)."""
        self.rho0.zero_()
        self.solver.s._run("rest")
        r0 = self.rho0.numpy()
        self.rho_ref = float(np.mean(r0[r0 > 0])) if np.any(r0 > 0) else 1.0

    def packing(self, x=None) -> np.ndarray:
        """How packed hair is at each point now, against the groom (1 = as groomed; 0 for clamped points)."""
        self.solver.s._run("packing")
        out = self.ratio.numpy().astype(np.float64)
        out[self.solver.s.mass.numpy() == 0.0] = 0.0
        return out


class SlangClothContact(ClothBase):
    """Cloth over hair (hair/cloth_contact.py has the method); it takes its buffers from the solver it is used in."""

    def __init__(self, device: str = "", friction: float = 0.3):
        self.friction = float(friction)
        self.nc, self.nt = 0, 0
        self.a: Any = None  # base, vel, pts, prev, half, tri, J (int64), hits, tau
        self.mesh: Any = None
        self._reach = 0.01
        self._j_scale = 1.0

    def set_surface(self, points, velocities, triangles, thickness) -> None:
        from ..core.limits import index32

        tri = index32(triangles, "cloth contact triangles", ravel=True)
        self.nt = len(tri) // 3
        if not self.nt:
            self.mesh = None
            return
        dev = simdev.sim_device()
        P, V = np.ascontiguousarray(points, np.float32), np.ascontiguousarray(velocities, np.float32)
        half = 0.5 * np.asarray(thickness, np.float32)
        if self.mesh is None or self.a["tri"].shape[0] != len(tri) or self.nc != len(P):
            self.nc = len(P)
            self.a = {k: SimArray(dev, v, w) for k, v, w in (
                ("base", P, 3), ("vel", V, 3), ("pts", P, 3), ("prev", P, 3), ("half", half, 1), ("tri", tri, 0),
                ("J", np.zeros(6 * self.nc, np.int32), 0), ("hits", np.zeros(1), 0), ("tau", np.zeros(1), 1))}
            self.mesh = SimpleNamespace(bvh=None)
        else:
            self.a["base"].assign(P)
            self.a["vel"].assign(V)
            self.a["half"].assign(half)
            for k in ("J", "hits", "tau"):
                self.a[k].zero_()
        self._reach = float(np.max(thickness, initial=0.0)) + 0.01

    def after_restore(self) -> None:
        if self.mesh is not None:
            self.mesh.bvh = None  # built again, over the restored points

    def bind(self, solver: SlangFibreSolver) -> None:
        if self.mesh.bvh is None:
            rp = solver.sim.rp
            self.mesh.bvh = Mesh(rp, self.nt)
            rec = rp.record()
            self.mesh.bvh.record_build(rec, self.a["pts"].buf.b, self.a["tri"].buf.b, self.nt)
            rec.end().submit()
            rec.free()
        self._j_scale = solver.m_scale

    def forces(self) -> np.ndarray | None:
        tau = float(self.a["tau"].numpy()[0]) if self.mesh is not None else 0.0
        if tau <= 0.0:
            return None
        j = self.a["J"].numpy().view(np.int64).astype(np.float64) / self._j_scale
        return (j.reshape(-1, 3) / tau).astype(np.float32)

    @property
    def hits(self) -> int:
        return int(self.a["hits"].numpy()[0]) if self.a else 0


class SlangWet(Wet):
    """Wet hair (hair/wet.py has the method): the arrays; the passes run in the substep."""

    def _engine(self, solver) -> None:
        self.near = SimpleNamespace(grid=HashGrid(solver.sim.rp, 64, 64, 64, solver.S * solver.n))


class SlangFibreSolver(FibreSolver):
    def __init__(self, *args, **kw):
        from ..simkit.vkreplay import Replay

        dev = simdev.sim_device()
        rp = Replay(dev)
        self.sim = SimpleNamespace(dev=dev, rp=rp, k=Kernels.get(rp, "hair.slang", ENTRIES), info=buffer(dev, INFO.size),
                                   recs={}, dummy=buffer(dev, 64, np.zeros(16, np.float32)), liquid=None, made_for=None,
                                   blow=None)
        super().__init__(*args, **kw)
        self.sim.band = buffer(dev, 24 * self.S * self.n)

    def __del__(self):
        sim = getattr(self, "sim", None)
        if sim is not None and sim.rp is not None:
            with contextlib.suppress(ImportError):  # the interpreter is shutting down: the driver frees it all
                sim.rp.close()
            sim.rp = None

    def _arr(self, data, width: int):
        return SimArray(self.sim.dev, data, width)

    def _grid3(self, values):
        v = np.asarray(values, np.float32)
        out = SimArray(self.sim.dev, v.ravel(), 1, keep=False)
        out.dims = v.shape
        return out

    def _make_grid(self, params, radius, seg):
        return SlangHairGrid(self, params, radius, seg)

    def _make_wet(self):
        return SlangWet(self, self._dens, self._P0[:, 0], self.dry_time)

    @property
    def m_scale(self) -> float:
        """Fixed-point scale of sums of point masses: a wet hair weighs up to twice what it did dry."""
        if getattr(self, "_m_scale", None) is None:
            self._m_scale = 2.0**35 / max(float(self.mass.numpy().max(initial=0.0)), 1e-30)
        return self._m_scale

    # -- the kernels' struct ----------------------------------------------------------------------------------------
    def _write_info(self, h: float, wake: bool, sleep_on: bool, has_wind: bool) -> None:
        p, b, g, c, w = self.p, self.body, self.grid, self.cloth, self.wet
        liq: Any = self.liquid
        none = int(self.sim.dummy.device_address)
        ad = lambda a: a.address if a is not None else none  # noqa: E731
        bf = lambda a: int(a.device_address)  # noqa: E731
        on = c is not None and c.mesh is not None
        lq = self.sim.liquid if liq is not None else None
        ptr = [*(ad(a) for a in (self.x, self.v, self._x_old, self._corr, self._y, self._rhs)), bf(self.sim.band)
               if hasattr(self.sim, "band") else none,
               *(ad(a) for a in (self.x_rest, self.rest_len, self.rest_b, self.mass, self.radius, self.bend_k, self.hold_k,
                                 self.root_rest_n, self.root_pos, self.root_rot, self.root_rest_pos, self.root_rest_rot,
                                 self._sdf, self._wind_pt, self._air_k0, self._vane, self._rest_vn,
                                 *(getattr(self, k, None) for k in ("asleep", "quiet", "_slept_pos", "_slept_rot")),
                                 self._slept_wind)),
               *((bf(g.buf.cell), bf(g.buf.box), bf(g.buf.lattice), ad(g.vol), ad(g.rho0), ad(g.ratio)) if g is not None else [none] * 6),
               *((*(ad(c.a[k]) for k in ("base", "vel", "pts", "prev", "tri", "half")), bf(c.mesh.bvh.info),
                  *(ad(c.a[k]) for k in ("J", "hits", "tau"))) if on else [none] * 10),
               *((ad(w.wet), ad(w.phi), ad(w._rho_f), bf(w.near.grid.info)) if w is not None else [none] * 4),
               *((bf(lq.x), bf(lq.v), bf(lq.grid.info)) if lq is not None else [none] * 3)]  # fmt: skip
        hc = self.p.hair_contact or ContactParams()
        old = self._body_old
        i = (self.S, self.n, int(p.iterations), int(b is not None), int(has_wind), int(sleep_on), int(wake), int(lq is not None),
             *self._sdf.dims, MAX_CELLS, c.nc if on else 0, 0, 0, 0)
        f = (h, *p.gravity, *p.wind, p.drag, p.damping, p.dftl, p.stretch, p.contact,
             *(b.origin if b is not None else (0.0, 0.0, 0.0)), b.voxel if b is not None else 1.0,
             *self.body_pos, p.gap, *self.body_rot, *old[0], p.friction, *old[1],
             p.air, AIR_VISCOSITY, p.sleep_speed, p.quiet_time, p.wind_wake, g.h if g is not None else 1.0, hc.friction, hc.volume,
             hc.squash, g.rho_ref if g is not None else 1.0, self.m_scale, self.m_scale / 64.0,
             g.vol_scale if g is not None else 1.0, c._reach if on else 0.0, c.friction if on else 0.0, self.m_scale,
             *((liq.h, liq.mass, liq.density) if lq is not None else (1.0, 0.0, 1.0)), w.dry_time if w is not None else 0.0,
             w.reach if w is not None else 1.0, 1.0 - float(np.exp(-h / CLUMP_TIME)), 0.0, 0.0)
        self.sim.info.copy_from_numpy(np.frombuffer(INFO.pack(*ptr, *i, *(float(q) for q in f)), np.uint8).copy())

    # -- recordings -------------------------------------------------------------------------------------------------
    def _recording(self, what: str, first: bool, sleep_on: bool, times: int = 1):
        c, w = self.cloth, self.wet
        g: Any = self.grid
        water: Any = self.liquid
        on = c is not None and c.mesh is not None
        lq: Any = self.sim.liquid if w is not None and self.liquid is not None else None
        key = (what, (first, times), sleep_on, id(c.mesh.bvh) if on else 0, w is not None, id(lq.grid) if lq is not None else 0,
               g is not None and g.p.volume > 0.0)
        rec = self.sim.recs.get(key)
        if rec is not None:
            return rec
        for k in [k for k in self.sim.recs if k[0] == what and k[3:] != key[3:]]:  # made for buffers that are gone
            self.sim.recs.pop(k).free()
        self.sim.made_for = (c.mesh.bvh if on else None, lq)  # held, so that no later one gets the same id in its place
        rec = self.sim.rp.record()
        n, k, at = self.S * self.n, self.sim.k, self.sim.info.device_address

        def go(name: str, threads: int) -> None:
            rec.dispatch(k[name], threads, PUSH.pack(at, int(first), 0))

        if what != "step":
            g.record(go, rec)
            go("hr_rest_packing" if what == "rest" else "hr_excess", n)
            rec.end()
            self.sim.recs[key] = rec
            return rec
        for _ in range(times):
            if w is not None:
                if lq is not None and first:  # the water stands still between two of its own steps
                    lq.grid.record_build(rec, lq.x, lq.n, water.h)
                go("hr_soak", n)
            go("hr_fibre", self.S)
            if g is not None:
                g.record(go, rec)
                if g.p.volume > 0.0:
                    go("hr_excess", n)
                go("hr_gather", n)
            if on:
                go("hr_cloth_time", 1)
                go("hr_cloth_move", c.nc)
                c.mesh.bvh.record_refit(rec)
                go("hr_cloth_push", n)
            if w is not None:
                w.near.grid.record_build(rec, self.x.buf.b, n, w.reach)
                go("hr_clump", n)
                go("hr_clump_add", n)
            if sleep_on and (g is not None or on):
                go("hr_wake", self.S)
        rec.end()
        self.sim.recs[key] = rec
        return rec

    def _run(self, what: str) -> None:
        self._write_info(0.0, False, False, False)
        self._recording(what, True, False).submit()

    # -- stepping ---------------------------------------------------------------------------------------------------
    def _sample_air(self, field, h: float) -> None:
        """Wind at the points, and the heat they take from a hot gas (hair/heat.py)."""
        gas = getattr(field, "gas", None)
        if gas is None:  # Warp arrays (gas.coupling.GasField)
            self._sample_warp(field, h)
            return
        g, r, n = gas.grid, gas.r, self.S * self.n
        if "hair_wind" not in r.k:
            r.k.update(Kernels.get(r.rp, "hair_gas.slang", GAS_ENTRIES))
        pl = r.plan()
        b = lambda a: a.buf.b  # noqa: E731
        f = self.air_forces
        blown = f is not None and f.has_air(WHO)
        pl.add("hair_wind", n, g.addr, p=(g["u"], g["v"], g["w"], b(self.x), b(self._wind_pt), *((f.buffer(r.dev), *([] if self.wet is None else [b(self.wet.phi)])) if blown else ())),
               i=(n, WHO if blown else 0, FEELS["smoke"], int(self.wet is not None), self.force_row))
        if "temperature" in gas.channels:
            if self.heat is None:
                self.heat = Heat(self, self._dens)
            pl.add("hair_heat", n, g.addr, p=(g["temperature"], b(self.x), b(self.v), b(self._wind_pt), b(self.radius),
                                             b(self.heat._rho_c), b(self.heat.T), b(self.heat.char)),
                   s=(h, SINGE_ON, CHAR_FULL, CHAR_TIME), i=(n,))
        pl.run()

    def _reader(self):
        """What reads the force objects at the points."""
        from ..coupling.forces_gpu import PointForces

        if self.sim.blow is None or self.sim.blow.field is not self.air_forces:
            self.sim.blow = PointForces(self.sim.dev, self.air_forces, WHO, rp=self.sim.rp)
        return self.sim.blow

    def _blow(self) -> None:
        """The wind of force objects at the points, where no gas is coupled."""
        self._reader().run("fp_wind", self.S * self.n, x=self.x.buf.b, out=self._wind_pt.buf.b, row=self.force_row,
                           v=None if self.wet is None else self.wet.phi.buf.b, rows=int(self.wet is not None))

    def _sample_warp(self, field, h: float) -> None:
        import warp as wp

        from .air import sample_wind

        dev = field.u.device
        vec: Any = lambda a: wp.array(a.numpy(), dtype=wp.vec3, device=dev)  # noqa: E731
        x, wind = vec(self.x), wp.zeros(self.S * self.n, dtype=wp.vec3, device=dev)
        sample_wind(field, x, wind)
        self._wind_pt.assign(wind.numpy() + self._force_wind(self.x.numpy()))
        if field.temperature is None:
            return
        if self.heat is None:
            self.heat = Heat(self, self._dens)
        flt = lambda a: wp.array(a.numpy(), dtype=float, device=dev)  # noqa: E731
        T, char = flt(self.heat.T), flt(self.heat.char)
        self.heat.launch(field, x, vec(self.v), wind, flt(self.radius), flt(self.heat._rho_c), h, T, char)
        self.heat.T.assign(T.numpy())
        self.heat.char.assign(char.numpy())

    def _take_liquid(self) -> None:
        """The liquid's particles now, on this device (the SPH solver is on Warp; the FLIP water is here already)."""
        liq: Any = self.liquid
        lq: Any = self.sim.liquid
        core = getattr(liq, "core", None)
        if core is not None and getattr(core, "ocean", None) is not None:  # it keeps spare particles that are no water
            pos, vel, gone = core.read("x"), core.read("v"), core.read("flag") == 2
            pos[gone] = np.column_stack([1e6 + np.arange(int(gone.sum())) % 65536, np.zeros((int(gone.sum()), 2))])
            if lq is None or lq.n != core.n or lq.x is core.bufs["x"]:
                dev = self.sim.dev
                self.sim.liquid = SimpleNamespace(n=core.n, x=buffer(dev, pos.nbytes, pos), v=buffer(dev, vel.nbytes, vel),
                                                  grid=HashGrid(self.sim.rp, 64, 64, 64, core.n))
            else:
                lq.x.copy_from_numpy(pos.view(np.uint8).ravel())
                lq.v.copy_from_numpy(vel.view(np.uint8).ravel())
            return
        if core is not None:
            x, v = core.bufs["x"], core.bufs["v"]
            if lq is None or lq.n != core.n or lq.x is not x or lq.v is not v:
                self.sim.liquid = SimpleNamespace(n=core.n, x=x, v=v, grid=HashGrid(self.sim.rp, 64, 64, 64, core.n))
            return
        x, v = liq.x.numpy().astype(np.float32), liq.v.numpy().astype(np.float32)
        if lq is None or lq.n != len(x):
            dev = self.sim.dev
            self.sim.liquid = SimpleNamespace(n=len(x), x=buffer(dev, x.nbytes, x), v=buffer(dev, v.nbytes, v),
                                              grid=HashGrid(self.sim.rp, 64, 64, 64, len(x)))
        elif len(x):
            lq.x.copy_from_numpy(x)
            lq.v.copy_from_numpy(v)

    def step(self, dt: float) -> None:
        """Advance ``dt`` seconds in ``substeps`` substeps."""
        p, b, field = self.p, self.body, self.air_field
        blown = field is not None or self.air_forces is not None
        h = dt / p.substeps
        world = (tuple(p.gravity), tuple(p.wind), float(p.air))
        wake = self._world is not None and world != self._world
        self._world = world
        if self.cloth is not None and self.cloth.mesh is not None:
            self.cloth.bind(self)
        if self.wet is not None and self.liquid is not None:
            self._take_liquid()
        for k in range(p.substeps):
            pushed = self._pushed()
            sleep_on = p.sleep and self.heat is None and self.wet is None and not pushed
            moved = b is not None and (not np.array_equal(self.body_pos, self._body_old[0])
                                       or not np.array_equal(self.body_rot, self._body_old[1]))
            if field is not None:
                self._sample_air(field, h)
            elif blown:
                self._blow()
            if pushed:
                self._reader().run("fp_kick", self.S * self.n, x=self.x.buf.b, v=self.v.buf.b, dt=h, row=self.force_row)
            if k < 2 or blown:  # from the third substep on, nothing in it changes
                self._write_info(h, wake or moved, sleep_on, blown)
            rest = p.substeps - k if k >= 2 and not blown else 1  # the ones left are all alike: one submit
            self._recording("step", k == 0, sleep_on, rest).submit()
            wake = False
            self._body_old = (self.body_pos.copy(), self.body_rot.copy())
            if rest > 1:
                break
        if self.heat is not None:
            self.heat.shrivel(self)
        if self.wet is not None:
            self.wet.carry(self)
        self.time += dt
