# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth over hair (docs/HAIR.md, H7c): fibres stay on their side of a garment and slide under it.

The cloth solver hands over its garments and straps as one mesh at each handover (``surface()``: points,
velocities, triangles, thickness). Between handovers the mesh moves on with those velocities, so a hood pulled
down in one handover sweeps the hair in every hair substep. After each fibre substep every free point is checked
against a Warp BVH of the mesh: a point closer than half the cloth's thickness plus its own radius is put back
on the side of the cloth it started the substep on (the cloth is open and two-sided, so "inside" is only where
it came from), and its velocity takes the cloth's along the normal and loses ``friction`` of the rest.

Two-way (H7c-2, coupling rule cloth <-> hair "lagged"): every push also records the momentum the fibre lost
against the cloth, spread on the triangle's corners, and ``forces()`` hands its mean over the handover back to the
cloth, which adds it as an outside force until the next handover. So a hood rests on the hair instead of pressing
through it to the scalp. Only the VBD cloth takes it; ZOZO stays one way (a second pass against the hair's volume
is the plan there).
"""

from __future__ import annotations

import numpy as np
import warp as wp

from ..core.limits import index32

GAP = 0.3e-3  # m kept between a fibre and the cloth, on top of both their thicknesses
FRICTION = 0.3  # fibre against cloth (and the cloth against the hair's volume, two way)


@wp.kernel
def _advance(base: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3), tau: float, out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out[i] = base[i] + tau * vel[i]


@wp.kernel
def _push(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), prev: wp.array(dtype=wp.vec3), tri: wp.array(dtype=wp.int32), half: wp.array(dtype=float), vel: wp.array(dtype=wp.vec3),
          x: wp.array(dtype=wp.vec3), x_old: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
          mass: wp.array(dtype=float), radius: wp.array(dtype=float), reach: float, dt: float, friction: float,
          hits: wp.array(dtype=wp.int32), J: wp.array(dtype=wp.vec3)):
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
    f = q.face
    bu = q.u
    bv = q.v
    if L > 1.0e-9:
        r = wp.mesh_query_ray(mesh, xo, dv / L, L)
        if r.result:
            nh = r.normal
            s = -wp.sign(wp.dot(dv, nh))
            target = xo + r.t * (dv / L) + s * nh * (half[r.face] + radius[p] + GAP)
            n = nh
            moved = True
            f = r.face
            bu = r.u
            bv = r.v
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
    # The cloth's share (two-way, lagged): the momentum the fibre point lost against it, counting only the speed
    # it came in with (its velocity relative to the cloth before the push), never the position fix, so an overlap
    # found late is not fired back into the cloth as a kick. Resting hair hands over its weight, m g, per substep.
    rel0 = vi - corr / dt - vc
    vn0 = wp.dot(rel0, n)
    jn = wp.vec3(0.0)
    if s * vn0 < 0.0:
        jn = vn0 * n
    imp = mass[p] * (jn + friction * (rel0 - vn0 * n))
    w0 = 1.0 - bu - bv
    wp.atomic_add(J, tri[f * 3], bu * imp)
    wp.atomic_add(J, tri[f * 3 + 1], bv * imp)
    wp.atomic_add(J, tri[f * 3 + 2], w0 * imp)


class ClothBase:
    """A cloth mesh fibres collide with, moved on between handovers by its velocities, on the engine its hair uses."""

    def set_surface(self, points, velocities, triangles, thickness) -> None:
        raise NotImplementedError

    def forces(self) -> np.ndarray | None:
        """The mean force (N) the fibres pressed on each cloth point since the last handover, indexed like the
        points given to ``set_surface`` (two-way: handed to the cloth, which feels it one handover late)."""
        raise NotImplementedError

    @property
    def hits(self) -> int:
        """Fibre point pushes since the last handover (for stats and tests; reads back from the device)."""
        raise NotImplementedError


def ClothContact(device: str, friction: float = FRICTION, engine: str | None = None) -> ClothBase:  # noqa: N802
    """The cloth contact of an engine (None: the one a ``FibreSolver`` gets here)."""
    from .solver import engine_class

    if engine_class(engine).__name__ == "SlangFibreSolver":
        from .solver_slang import SlangClothContact

        return SlangClothContact(device, friction)
    return WarpClothContact(device, friction)


class WarpClothContact(ClothBase):

    def __init__(self, device: str, friction: float = FRICTION):
        self.device = device
        self.friction = float(friction)
        self.mesh = None
        self._hits = wp.zeros(1, dtype=wp.int32, device=device)
        self._tau = 0.0
        self._J = None

    def set_surface(self, points: np.ndarray, velocities: np.ndarray, triangles: np.ndarray,
                    thickness: np.ndarray) -> None:
        d = self.device
        tri = index32(triangles, "cloth contact triangles", ravel=True)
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
        if self._J is None or self._J.shape[0] != len(P):
            self._J = wp.zeros(len(P), dtype=wp.vec3, device=d)
        else:
            self._J.zero_()

    def forces(self) -> np.ndarray | None:
        if self.mesh is None or self._tau <= 0.0:
            return None
        return self._J.numpy() / self._tau

    @property
    def hits(self) -> int:
        return int(self._hits.numpy()[0])

    def apply(self, x: wp.array, x_old: wp.array, v: wp.array, mass: wp.array, radius: wp.array, dt: float) -> None:
        if self.mesh is None:
            return
        self._tau += dt
        wp.copy(self._prev, self._pts)
        wp.launch(_advance, self._base.shape[0], [self._base, self._vel, self._tau, self._pts], device=self.device)
        self.mesh.refit()
        wp.launch(_push, x.shape[0], [self.mesh.id, self._pts, self._prev, self._tri, self._half, self._vel, x, x_old, v, mass, radius,
                                      self._reach, float(dt), self.friction, self._hits, self._J], device=self.device)
