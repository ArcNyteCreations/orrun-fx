# SPDX-License-Identifier: GPL-3.0-or-later
"""Water and MPM material in a gas, both ways (docs/COUPLING_SIMS.md; kernels in simkit/shaders/gas_mix.slang).

``Mixture`` hangs on a ``VkGasSolver``: as a force it gives loose grains, flakes and droplets their drag and the air
the opposite impulse; as a collider it makes voxels packed with material into walls that move with it. It reads and
pushes the particles where they are, in their own sim's buffers (all sims share one device). It keeps no state
between steps, so checkpoints have nothing to save.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..coupling.forces import FEELS
from ..coupling.sediment import GRAIN, ICE, QUARTZ
from .tiles import TILE_VOXELS

ENTRIES = ("gas_mix_mark", "gas_mix_clear", "gas_mix_volume", "gas_mix_p2g", "gas_mix_faces", "gas_mix_g2p",
           "gas_mix_walls")
ACC = 13  # gas_mix.slang
AIR_VISCOSITY = 1.81e-5  # Pa s, 20 C
IMPULSE_SCALE = 2.0**32
FILL = 1.4  # where voxels are about as small as the particles' spacing, each one's cube is this much larger: packed
# material, whose particles are not on a lattice, then has no holes for smoke to seep into


def grain_record(m, spacing: float) -> tuple[float, float, float, float]:
    """The air's floats of a material: density of a grain, 1 / its size, a particle's mass."""
    grain = {"sand": QUARTZ, "snow": ICE, "cam_clay": ICE}.get(m.kind)
    size = GRAIN[m.kind] if grain else spacing  # mud and jelly fly as lumps
    return grain or m.density, 1.0 / size, m.density * spacing**3, 0.0


class Mixture:
    def __init__(self):
        # name -> how to read its particles; Vulkan handles, so not a type checkpoints walk into
        self._in = SimpleNamespace(sources={}, bufs=None, live=False, stats=None,
                                   shares={})  # name -> N s: what the air changed its loose material's momentum by last
        self.density = 1.2  # kg/m^3 of air
        self.impulse = 0.0  # N s the air and the material gave each other in the last step (sum of sizes)
        self.packed = 0  # voxels that were walls in the last step
        self.carries = False  # the last step gave loose material its air
        self.wind = None  # coupling.forces.ForceField: the wind where the gas is not simulated

    def sources(self) -> set[str]:
        """The solvers whose loose material this gas moves."""
        return set(self._in.sources)

    def add_material(self, name: str, solver) -> None:
        """An MPM solver's bodies."""
        spacing = 0.5 * solver.c.dx
        rec = np.array([grain_record(m, spacing) for m in solver.materials] or [(1.0, 1.0, 0.0, 0.0)], np.float32)
        self._in.sources[name] = SimpleNamespace(solver=solver, kind=0, tag="mat", side=spacing, rec=rec, buf=None)

    def add_water(self, name: str, solver) -> None:
        """A liquid solver's water: its body is a wall, its spray droplets feel the air (theirs replaces the
        still-air drag the water gives them on its own)."""
        c = solver.c
        side = 0.5 * c.dx
        rec = np.array([(c.density, 1.0 / (0.5 * c.dx), c.density * side**3, 0.0)], np.float32)
        self._in.sources[name] = SimpleNamespace(solver=solver, kind=1, tag="flag", side=side, rec=rec, buf=None)

    def shares(self) -> dict:
        """N s the air changed each source's loose material's momentum by in the last step."""
        return self._in.shares

    def _still_air(self, on: bool) -> None:
        """Water's own drag on its spray: only in steps where the air's (below) does not run."""
        for s in self._in.sources.values():
            if s.kind == 1:
                s.solver.c.set_still_air(on)

    def reset(self) -> None:
        self._still_air(True)
        self.impulse, self.packed = 0.0, 0
        self._in.live = self.carries = False

    # -- the gas step's hooks ---------------------------------------------------------------------------------------
    def _args(self, solver, src, dt: float, share: float):
        g, b = solver.grid, self._in.bufs
        core = src.solver.c
        who = FEELS["water" if src.kind == 1 else "sand"]
        blown = self.wind is not None and self.wind.has_air(who)
        side = src.side * (FILL if g.dx < 2.0 * src.side else 1.0)
        p = (core.bufs["x"], core.bufs["v"], core.bufs[src.tag], src.buf, b.pmap, b.acc, b.tiles, g["u"], g["v"], g["w"],
             g["solid"], g["su"], g["sv"], g["sw"], b.dv, b.stats)
        # a larger cube holds more, at the material's density: only then is it as full as what it stands for
        s = (side, side**3, dt, share, self.density, AIR_VISCOSITY, 2.0**40 / g.dx**3,
             2.0**34 / (self.density * g.dx**3))
        return p, s, (core.n, src.kind, b.n, src.place, who if blown else 0, len(src.rec) - 1)

    def _weigh(self, src) -> None:
        """Write whose weights the forces take for a source's particles into its records."""
        if self.wind is None:
            return
        if src.kind == 1:  # water's bodies share one record; after it, which particles are whose: first, end, row
            rows = [(a, 1 << 30 if b is None else b, self.wind.row(n), 0.0) for n, (a, b) in src.solver.ranges.items()]
            rec = np.array([src.rec[0], *rows], np.float32)
        else:
            rec = src.rec.copy()
            if src.solver.bodies:
                rec[:, 3] = [self.wind.row(b) for b in src.solver.bodies]
        if not np.array_equal(rec, src.rec):
            src.rec, src.buf = rec, None

    def force(self, solver, pl, dt: float) -> None:
        """Drag between the air and loose material, and the sums ``walls`` reads. ``dt`` is how long the velocity
        change made here is felt (a flow map's leapfrog steps are longer than the step they stand for)."""
        from ..simkit.prims import Kernels
        from .vk import air_density

        st, g, r = self._in, solver.grid, solver.r
        st.live = self.carries = False
        srcs = [s for s in st.sources.values() if s.solver.c.n]
        self._still_air(True)
        if not srcs or not g.n_active:
            return
        self.density = air_density(solver.s.ambient)
        r.k.update(Kernels.get(r.rp, "gas_mix.slang", ENTRIES))
        for k, s in enumerate(srcs):
            s.place = k
            self._weigh(s)
            if s.buf is None:
                s.buf = r.buffer(0, s.rec)
        marks = r.buffer(0, np.zeros(g.capacity, np.uint32))
        mark = r.plan()
        for s in srcs:
            mark.add("gas_mix_mark", s.solver.c.n, g.addr, p=(s.solver.c.bufs["x"], s.solver.c.bufs["v"],
                                                              s.solver.c.bufs[s.tag], s.buf, marks, marks),
                     s=(s.side * FILL,), i=(s.solver.c.n, s.kind))
        mark.run()
        tiles = np.flatnonzero(marks.to_numpy().view(np.uint32)[: g.capacity]).astype(np.int32)
        n = len(tiles)
        if not n:
            return
        pmap = np.full(g.capacity, -1, np.int32)
        pmap[tiles] = np.arange(n, dtype=np.int32)
        old = st.bufs
        cap = old.cap if old is not None and old.cap >= n else max(2 * n, 16)
        fresh = old is None or old.cap < n
        st.bufs = SimpleNamespace(
            cap=cap, n=n, pmap=r.buffer(0, pmap), tiles=r.buffer(0, tiles),
            acc=r.buffer(8 * ACC * TILE_VOXELS * cap) if fresh else old.acc,
            dv=r.buffer(12 * TILE_VOXELS * cap) if fresh else old.dv, stats=r.buffer(0, np.zeros(4 + 2 * len(srcs), np.uint32)))
        share = solver._fm_dt / dt if solver.flow_map else 1.0
        args = [(s, *self._args(solver, s, dt, share)) for s in srcs]
        _, p, sv, iv = args[0]
        pl.add("gas_mix_clear", n * TILE_VOXELS * ACC, g.addr, p=p, s=sv, i=iv)
        for kernel in ("gas_mix_volume", "gas_mix_p2g"):
            for _, q, sq, iq in args:
                pl.add(kernel, iq[0], g.addr, p=q, s=sq, i=iq)
        pl.add("gas_mix_faces", n * TILE_VOXELS, g.addr, p=p, s=sv, i=iv)
        for _, q, sq, iq in args:
            wind = r.addr(self.wind.buffer(r.dev)) if self.wind is not None and iq[4] else 0
            pl.add("gas_mix_g2p", iq[0], g.addr, p=q, s=sq, i=iq, g2=wind)
        st.live, st.wall = True, (p, sv, iv)
        self.carries = True
        self._still_air(False)

    def walls(self, solver, pl) -> None:
        st = self._in
        if st.live:
            g = solver.grid
            pl.add("gas_mix_walls", st.bufs.n * TILE_VOXELS, g.addr, p=st.wall[0], s=st.wall[1], i=st.wall[2])

    def finish(self) -> None:
        """After the gas's step has run: what was exchanged, and the particles' new top speed for their own sims."""
        from ..mpm.core import key_float

        st = self._in
        if not st.live:
            self.impulse, self.packed, st.shares = 0.0, 0, {}
            return
        raw = st.bufs.stats.to_numpy()
        self.impulse = float(raw.view(np.int64)[0]) / IMPULSE_SCALE
        st.shares = {n: float(raw.view(np.int64)[2 + s.place]) / IMPULSE_SCALE for n, s in st.sources.items()
                       if s.solver.c.n}
        key, self.packed = int(raw.view(np.uint32)[2]), int(raw.view(np.uint32)[3])
        if key:
            speed = key_float(key)
            for s in st.sources.values():
                s.solver.c.max_speed = max(s.solver.c.max_speed, speed)
        st.live = False
