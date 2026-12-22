# SPDX-License-Identifier: GPL-3.0-or-later
"""Gas <-> other solvers: colliders block and stir the gas, the gas drags bodies, others sample its wind.

* ``k_rasterize_boxes``: oriented boxes (rigid bodies, keyframed props) become SOLID voxels; the faces
  around them take the box's own velocity (moving and spinning), so a falling crate pushes smoke aside and
  drags a wake behind it.
* ``k_rasterize_fields``: field parts (docs/FIELD_MODELING.md FS4) become solid voxels straight from their
  distance volumes, with no mesh.
* ``k_box_drag``: the gas pushes back on each box with quadratic air drag, 1/2 rho Cd A |v| v, using the
  gas velocity around the box and the air's density at its temperature (hot air is thinner). A blast
  throws light debris; heavy wreckage barely notices.
* ``k_point_impulse`` / ``PointImpulses``: cloth pushing the air (two-way cloth in gas): each cloth point's
  drag impulse goes into the faces round it with the weights the cloth sampled the air with.
* ``GasField``: what a cloth or particle solver needs to sample the gas velocity anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import warp as wp

from ..coupling.field_sdf import field_query, frame_velocity
from .grid import CELL, GridView, cell_centre, face_centre, index, sample, velocity, voxel_of

AIR_DENSITY = 1.2  # kg/m^3 at ambient temperature
BOX_DRAG = 1.05  # drag coefficient of a cube face-on


@dataclass
class GasField:
    """A gas velocity field other solvers can sample (Warp arrays, read in their own kernels)."""

    view: GridView
    u: wp.array
    v: wp.array
    w: wp.array
    temperature: wp.array | None = None  # K above ambient at cell centres, when the gas carries it (singeing)


@wp.func
def inside_box(xf: wp.transform, half: wp.vec3, p: wp.vec3) -> bool:
    q = wp.transform_point(wp.transform_inverse(xf), p)
    return wp.abs(q[0]) <= half[0] and wp.abs(q[1]) <= half[1] and wp.abs(q[2]) <= half[2]


@wp.func
def box_velocity(xf: wp.transform, qd: wp.spatial_vector, p: wp.vec3) -> wp.vec3:
    return wp.spatial_top(qd) + wp.cross(wp.spatial_bottom(qd), p - wp.transform_get_translation(xf))


@wp.kernel
def k_rasterize_boxes(g: GridView, count: int, xf: wp.array(dtype=wp.transform), half: wp.array(dtype=wp.vec3),
                      qd: wp.array(dtype=wp.spatial_vector), solid: wp.array(dtype=float),
                      su: wp.array(dtype=float), sv: wp.array(dtype=float), sw: wp.array(dtype=float)):
    n, i, j, k = voxel_of(g, wp.tid())
    c = cell_centre(g, i, j, k)
    for b in range(count):
        t = xf[b]
        h = half[b]
        if inside_box(t, h, c):
            solid[n] = 1.0
        # a face is a wall face when the cell on either side is inside: give it the box's velocity there
        for axis in range(3):
            below = c
            if axis == 0:
                below = c - wp.vec3(g.dx, 0.0, 0.0)
            elif axis == 1:
                below = c - wp.vec3(0.0, g.dx, 0.0)
            else:
                below = c - wp.vec3(0.0, 0.0, g.dx)
            if inside_box(t, h, c) or inside_box(t, h, below):
                vel = box_velocity(t, qd[b], face_centre(g, axis, i, j, k))
                if axis == 0:
                    su[n] = vel[0]
                elif axis == 1:
                    sv[n] = vel[1]
                else:
                    sw[n] = vel[2]


@wp.kernel
def k_rasterize_fields(g: GridView, count: int, vols: wp.array(dtype=wp.uint64), xf: wp.array(dtype=wp.transform),
                       qd: wp.array(dtype=wp.spatial_vector), lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3),
                       band: wp.array(dtype=float), solid: wp.array(dtype=float), su: wp.array(dtype=float),
                       sv: wp.array(dtype=float), sw: wp.array(dtype=float)):
    """Field parts (FS4) as solid voxels: a cell whose centre is inside a part's field is solid, and the faces
    round it take the part's velocity, as for boxes. Read straight from the field, so a hole cut in the part
    opens for the smoke on the next frame."""
    n, i, j, k = voxel_of(g, wp.tid())
    c = cell_centre(g, i, j, k)
    for b in range(count):
        inside = field_query(vols[b], xf[b], lo[b], hi[b], band[b], c)[0] < 0.0
        if inside:
            solid[n] = 1.0
        for axis in range(3):
            below = c
            if axis == 0:
                below = c - wp.vec3(g.dx, 0.0, 0.0)
            elif axis == 1:
                below = c - wp.vec3(0.0, g.dx, 0.0)
            else:
                below = c - wp.vec3(0.0, 0.0, g.dx)
            if inside or field_query(vols[b], xf[b], lo[b], hi[b], band[b], below)[0] < 0.0:
                vel = frame_velocity(xf[b], qd[b], face_centre(g, axis, i, j, k))
                if axis == 0:
                    su[n] = vel[0]
                elif axis == 1:
                    sv[n] = vel[1]
                else:
                    sw[n] = vel[2]


@wp.kernel
def k_box_drag(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float),
               temp: wp.array(dtype=float), ambient: float, xf: wp.array(dtype=wp.transform),
               half: wp.array(dtype=wp.vec3), qd: wp.array(dtype=wp.spatial_vector), mass: wp.array(dtype=float),
               has_mass: int, dt: float, scale: float, force: wp.array(dtype=wp.vec3), torque: wp.array(dtype=wp.vec3)):
    """Air drag on each box from the gas flowing round it (one thread per box, no atomics)."""
    b = wp.tid()
    t = xf[b]
    h = half[b]
    c = wp.transform_get_translation(t)
    r = wp.transform_get_rotation(t)
    gap = 1.5 * g.dx
    vg = wp.vec3(0.0)
    heat = float(0.0)
    for q in range(6):
        axis = q // 2
        sgn = float(1.0)
        if q % 2 == 1:
            sgn = -1.0
        local = wp.vec3(0.0)
        local[axis] = sgn * (h[axis] + gap)
        p = c + wp.quat_rotate(r, local)
        vg = vg + velocity(g, u, v, w, p)
        heat = heat + sample(g, temp, p, CELL)
    vg = vg / 6.0
    heat = wp.max(heat / 6.0, 0.0)
    rho = 1.2 * ambient / (ambient + heat)
    vr = vg - wp.spatial_top(qd[b])
    s = wp.length(vr)
    f = wp.vec3(0.0)
    if s > 1.0e-6:
        d = vr / s
        # projected area: each face pair's area times how squarely the flow meets it
        area = float(0.0)
        for axis in range(3):
            e = wp.vec3(0.0)
            e[axis] = 1.0
            n_w = wp.quat_rotate(r, e)
            a = 4.0 * h[(axis + 1) % 3] * h[(axis + 2) % 3]
            area = area + a * wp.abs(wp.dot(n_w, d))
        f = 0.5 * rho * 1.05 * area * s * vr * scale
        if has_mass != 0:
            m = mass[b]
            if m > 0.0:
                # never more than half the impulse that would bring the body to the gas speed in one step
                cap = 0.5 * m * s / wp.max(dt, 1.0e-6)
                fl = wp.length(f)
                if fl > cap:
                    f = f * (cap / fl)
    force[b] = f
    torque[b] = wp.vec3(0.0)


@wp.kernel
def k_sample_velocity(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float),
                      p: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    """The air's velocity at points (cloth drag)."""
    i = wp.tid()
    out[i] = velocity(g, u, v, w, p[i])


@wp.func
def _splat_face(g: GridView, f: wp.array(dtype=float), p: wp.vec3, offset: wp.vec3, x: float):
    q = (p - g.origin) * g.inv_dx - offset
    fi = wp.floor(q[0])
    fj = wp.floor(q[1])
    fk = wp.floor(q[2])
    tx = q[0] - fi
    ty = q[1] - fj
    tz = q[2] - fk
    for c in range(8):
        oi = c & 1
        oj = (c >> 1) & 1
        ok = (c >> 2) & 1
        n = index(g, int(fi) + oi, int(fj) + oj, int(fk) + ok)
        if n >= 0:
            wx = 1.0 - tx + float(oi) * (2.0 * tx - 1.0)
            wy = 1.0 - ty + float(oj) * (2.0 * ty - 1.0)
            wz = 1.0 - tz + float(ok) * (2.0 * tz - 1.0)
            wp.atomic_add(f, n, wx * wy * wz * x)


@wp.kernel
def k_point_impulse(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float),
                    p: wp.array(dtype=wp.vec3), j: wp.array(dtype=wp.vec3), scale: float):
    i = wp.tid()
    J = j[i] * scale
    _splat_face(g, u, p[i], wp.vec3(0.0, 0.5, 0.5), J[0])
    _splat_face(g, v, p[i], wp.vec3(0.5, 0.0, 0.5), J[1])
    _splat_face(g, w, p[i], wp.vec3(0.5, 0.5, 0.0), J[2])


AIR_DENSITY = 1.2  # kg/m^3 (the box drag's cold air)


class PointImpulses:
    """A gas force (``GasSolver.forces`` / ``VkGasSolver.forces``): impulses [N s] at points, handed in by
    ``add``, go into the air at the next gas step as a velocity change ``J / (rho dx^3)`` spread over the faces
    round each point (momentum conserved: the faces' weights sum to one). ``boxes`` keeps the tiles under the
    points active, so cloth moving through clear air stirs it."""

    def __init__(self):
        import numpy as np

        # arrays, not a list of them: a checkpoint keeps what waits here for the next gas step
        self._p = np.zeros((0, 3), np.float32)
        self._j = np.zeros((0, 3), np.float32)

    def add(self, points, impulses) -> None:
        import numpy as np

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

    def __call__(self, solver, *args) -> None:
        got = self._take()
        if got is None:
            return
        p, j = got
        g = solver.grid
        scale = 1.0 / (AIR_DENSITY * float(g.dx) ** 3)
        if len(args) == 2:  # simkit engine: (plan, dt)
            import numpy as np

            from ..simkit.prims import Kernels
            from .tiles import TILE_VOXELS

            pl, r = args[0], solver.r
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
            return
        d = solver.device
        wp.launch(k_point_impulse, len(p), [g.view, g["u"], g["v"], g["w"], wp.array(p, dtype=wp.vec3, device=d),
                                            wp.array(j, dtype=wp.vec3, device=d), scale], device=d)
