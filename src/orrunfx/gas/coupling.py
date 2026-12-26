# SPDX-License-Identifier: GPL-3.0-or-later
"""Gas <-> other solvers: colliders block and stir the gas, the gas drags bodies, others sample its wind.

The kernels are in simkit/shaders (gas.slang, gas_mix.slang); solvers/gas.py runs them.

* ``gas_rasterize_boxes``: oriented boxes (rigid bodies, keyframed props) become SOLID voxels; the faces
  around them take the box's own velocity (moving and spinning), so a falling crate pushes smoke aside and
  drags a wake behind it.
* ``gas_rasterize_fields``: field parts (docs/FIELD_MODELING.md FS4) become solid voxels straight from their
  distance volumes, with no mesh.
* ``gas_box_drag``: the gas pushes back on each box with quadratic air drag, 1/2 rho Cd A |v| v, using the
  gas velocity around the box and the air's density at its temperature (hot air is thinner). A blast
  throws light debris; heavy wreckage barely notices.
* ``PointImpulses``: cloth pushing the air (two-way cloth in gas): each cloth point's
  drag impulse goes into the faces round it with the weights the cloth sampled the air with.
* ``GasField``: what a cloth or particle solver needs to sample the gas velocity anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from .grid import GridView, velocity

AIR_DENSITY = 1.2  # kg/m^3 at ambient temperature


@dataclass
class GasField:
    """A gas velocity field other solvers can sample (Warp arrays, read in their own kernels)."""

    view: GridView
    u: wp.array
    v: wp.array
    w: wp.array
    temperature: wp.array | None = None  # K above ambient at cell centres, when the gas carries it (singeing)


@wp.kernel
def k_sample_velocity(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float),
                      p: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    """The air's velocity at points (cloth drag)."""
    i = wp.tid()
    out[i] = velocity(g, u, v, w, p[i])


class PointImpulses:
    """A gas force (``VkGasSolver.forces``): impulses [N s] at points, handed in by
    ``add``, go into the air at the next gas step as a velocity change ``J / (rho dx^3)`` spread over the faces
    round each point (momentum conserved: the faces' weights sum to one). ``boxes`` keeps the tiles under the
    points active, so cloth moving through clear air stirs it."""

    def __init__(self):
        # arrays, not a list of them: a checkpoint keeps what waits here for the next gas step
        self._p = np.zeros((0, 3), np.float32)
        self._j = np.zeros((0, 3), np.float32)

    def add(self, points, impulses) -> None:
        if points is None or impulses is None or len(points) == 0:
            return
        self._p = np.concatenate([self._p, np.asarray(points, np.float32).reshape(-1, 3)])
        self._j = np.concatenate([self._j, np.asarray(impulses, np.float32).reshape(-1, 3)])

    def boxes(self, pad: float) -> list:
        return [(self._p.min(0) - pad, self._p.max(0) + pad)] if len(self._p) else []

    def _take(self):
        p, j = self._p, self._j
        self._p, self._j = p[:0].copy(), j[:0].copy()
        return (p, j) if len(p) else None

    def __call__(self, solver, pl, dt) -> None:
        got = self._take()
        if got is None:
            return
        p, j = got
        g = solver.grid
        scale = 1.0 / (AIR_DENSITY * float(g.dx) ** 3)
        from ..simkit.prims import Kernels
        from .tiles import TILE_VOXELS

        r = solver.r
        r.k.update(Kernels.get(r.rp, "gas_mix.slang", ("gas_push_mark", "gas_push_add", "gas_push_faces")))
        pts, push = r.buffer(0, np.ascontiguousarray(p)), r.buffer(0, np.ascontiguousarray(j))
        marks = r.buffer(0, np.zeros(g.capacity, np.uint32))
        mark = r.plan()
        mark.add("gas_push_mark", len(p), g.addr, p=(pts, push, pts, pts, pts, marks), i=(len(p),))
        mark.run()
        tiles = np.flatnonzero(marks.to_numpy().view(np.uint32)[: g.capacity]).astype(np.int32)
        n = len(tiles)
        if not n:
            return
        pmap = np.full(g.capacity, -1, np.int32)
        pmap[tiles] = np.arange(n, dtype=np.int32)
        at = (pts, push, pts, pts, r.buffer(0, pmap), r.buffer(0, np.zeros(3 * TILE_VOXELS * n, np.int64)),
              r.buffer(0, tiles), g["u"], g["v"], g["w"])
        for kernel, count in (("gas_push_add", len(p)), ("gas_push_faces", n * TILE_VOXELS)):
            pl.add(kernel, count, g.addr, p=at, s=(scale, 2.0**34), i=(len(p), 0, n))
