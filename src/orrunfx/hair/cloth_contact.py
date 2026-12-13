# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth over hair (docs/HAIR.md, H7c): fibres stay on their side of a garment and slide under it.

The cloth solver hands over its garments and straps as one mesh at each handover (``surface()``: points,
velocities, triangles, thickness). Between handovers the mesh moves on with those velocities, so a hood pulled
down in one handover sweeps the hair in every hair substep. After each fibre substep every free point is checked
against a Warp BVH of the mesh: a point closer than half the cloth's thickness plus its own radius is put back
on the side of the cloth it started the substep on (the cloth is open and two-sided, so "inside" is only where
it came from), and its velocity takes the cloth's along the normal and loses ``friction`` of the rest.

One way: the cloth does not feel the hair yet (two-way comes as a lagged force on the VBD cloth, and as a
second ZOZO pass against the hair's volume).
"""

from __future__ import annotations

import numpy as np
import warp as wp

GAP = 0.3e-3  # m kept between a fibre and the cloth, on top of both their thicknesses


@wp.kernel
def _advance(base: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3), tau: float, out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out[i] = base[i] + tau * vel[i]


@wp.kernel
def _push(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), prev: wp.array(dtype=wp.vec3), tri: wp.array(dtype=wp.int32), half: wp.array(dtype=float), vel: wp.array(dtype=wp.vec3),
          x: wp.array(dtype=wp.vec3), x_old: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
          mass: wp.array(dtype=float), radius: wp.array(dtype=float), reach: float, dt: float, friction: float,
          hits: wp.array(dtype=wp.int32)):
    p = wp.tid()
    if mass[p] == 0.0:
        return
    xp = x[p]
    q = wp.mesh_query_point_no_sign(mesh, xp, reach)
    if not q.result:
        return
    c = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    a = pts[tri[q.face * 3]]
    b = pts[tri[q.face * 3 + 1]]
    cc = pts[tri[q.face * 3 + 2]]
    nf = wp.cross(b - a, cc - a)
    ln = wp.length(nf)
    if ln < 1.0e-20:
        return
    n = nf / ln
    h = half[q.face] + radius[p] + GAP
    d_new = wp.dot(xp - c, n)
    # Did the point cross the cloth this substep? Cast from where it started, carried along with the cloth's own
    # motion there (a cloth sweeping past a still point crosses it too), to where it is now. A crossing puts it
    # back on the side it came from; otherwise it keeps its side, so folds and layers never flip it.
    i0 = tri[q.face * 3]
    i1 = tri[q.face * 3 + 1]
    i2 = tri[q.face * 3 + 2]
    w = 1.0 - q.u - q.v
    xo = x_old[p] + (c - (q.u * prev[i0] + q.v * prev[i1] + w * prev[i2]))
    dv = xp - xo
    L = wp.length(dv)
    target = xp
    moved = False
    s = 1.0
    if L > 1.0e-9:
        r = wp.mesh_query_ray(mesh, xo, dv / L, L)
        if r.result:
            nh = r.normal
            s = -wp.sign(wp.dot(dv, nh))
            target = xo + r.t * (dv / L) + s * nh * (half[r.face] + radius[p] + GAP)
            n = nh
            moved = True
    if not moved:
        if d_new < 0.0:
            s = -1.0
        if s * d_new >= h:
            return
        target = xp + (h - s * d_new) * s * n
    corr = target - xp
    x[p] = target
    vc = q.u * vel[tri[q.face * 3]] + q.v * vel[tri[q.face * 3 + 1]] + (1.0 - q.u - q.v) * vel[tri[q.face * 3 + 2]]
    vi = v[p] + corr / dt
    rel = vi - vc
    vn = wp.dot(rel, n)
    vt = rel - vn * n
    if s * vn < 0.0:
        vn = 0.0
    v[p] = vc + vn * n + vt * (1.0 - friction)
    wp.atomic_add(hits, 0, 1)


class ClothContact:
    """A cloth mesh fibres collide with, moved on between handovers by its velocities."""

    def __init__(self, device: str, friction: float = 0.3):
        self.device = device
        self.friction = float(friction)
        self.mesh = None
        self._hits = wp.zeros(1, dtype=wp.int32, device=device)
        self._tau = 0.0

    def set_surface(self, points: np.ndarray, velocities: np.ndarray, triangles: np.ndarray,
                    thickness: np.ndarray) -> None:
        d = self.device
        tri = np.ascontiguousarray(triangles, np.int32).ravel()
        if not len(tri):
            self.mesh = None
            return
        P = np.ascontiguousarray(points, np.float32)
        same = self.mesh is not None and self._tri.shape[0] == tri.shape[0] and self._base.shape[0] == len(P)
        if not same:
            self._tri = wp.array(tri, dtype=wp.int32, device=d)
            self._base = wp.array(P, dtype=wp.vec3, device=d)
            self._vel = wp.array(np.ascontiguousarray(velocities, np.float32), dtype=wp.vec3, device=d)
            self._half = wp.array(0.5 * np.asarray(thickness, np.float32), dtype=float, device=d)
            self._pts = wp.array(P, dtype=wp.vec3, device=d)
            self._prev = wp.array(P, dtype=wp.vec3, device=d)
            self.mesh = wp.Mesh(points=self._pts, indices=self._tri)
        else:
            self._base.assign(P)
            self._vel.assign(np.ascontiguousarray(velocities, np.float32))
            self._half.assign(0.5 * np.asarray(thickness, np.float32))
        self._reach = float(np.max(thickness, initial=0.0)) + 0.01
        self._tau = 0.0
        self._hits.zero_()

    @property
    def hits(self) -> int:
        """Fibre point pushes since the last handover (for stats and tests; reads back from the device)."""
        return int(self._hits.numpy()[0])

    def apply(self, x: wp.array, x_old: wp.array, v: wp.array, mass: wp.array, radius: wp.array, dt: float) -> None:
        if self.mesh is None:
            return
        self._tau += dt
        wp.copy(self._prev, self._pts)
        wp.launch(_advance, self._base.shape[0], [self._base, self._vel, self._tau, self._pts], device=self.device)
        self.mesh.refit()
        wp.launch(_push, x.shape[0], [self.mesh.id, self._pts, self._prev, self._tri, self._half, self._vel, x, x_old, v, mass, radius,
                                      self._reach, float(dt), self.friction, self._hits], device=self.device)
