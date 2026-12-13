# SPDX-License-Identifier: GPL-3.0-or-later
"""Device side of field colliders (``interfaces.FieldColliders``, docs/FIELD_MODELING.md FS4).

One lookup per point and part: the point goes into the part's own frame, and a trilinear sample of the part's
sparse distance volume gives distance and gradient together. No mesh, no BVH: a part with 200 cutters costs the
same per lookup as a box.
"""

from __future__ import annotations

import warp as wp


@wp.func
def field_query(vol: wp.uint64, xf: wp.transform, lo: wp.vec3, hi: wp.vec3, band: float, p: wp.vec3) -> wp.vec4:
    """(signed distance, world normal) of world point ``p`` from one field collider. Clear of the stored band it
    reads (band, 0, 0, 0)."""
    q = wp.transform_point(wp.transform_inverse(xf), p)
    if q[0] < lo[0] or q[1] < lo[1] or q[2] < lo[2] or q[0] > hi[0] or q[1] > hi[1] or q[2] > hi[2]:
        return wp.vec4(band, 0.0, 0.0, 0.0)
    g = wp.vec3()
    d = wp.volume_sample_grad_f(vol, wp.volume_world_to_index(vol, q), wp.Volume.LINEAR, g)
    gl = wp.length(g)
    if gl < 1.0e-20:
        return wp.vec4(d, 0.0, 0.0, 0.0)
    n = wp.quat_rotate(wp.transform_get_rotation(xf), g / gl)
    return wp.vec4(d, n[0], n[1], n[2])


@wp.func
def field_distance(vol: wp.uint64, xf: wp.transform, lo: wp.vec3, hi: wp.vec3, band: float, p: wp.vec3) -> float:
    """Signed distance alone (a cheaper read than ``field_query``, for points that are usually clear)."""
    q = wp.transform_point(wp.transform_inverse(xf), p)
    if q[0] < lo[0] or q[1] < lo[1] or q[2] < lo[2] or q[0] > hi[0] or q[1] > hi[1] or q[2] > hi[2]:
        return band
    return wp.volume_sample_f(vol, wp.volume_world_to_index(vol, q), wp.Volume.LINEAR)


@wp.func
def frame_velocity(xf: wp.transform, qd: wp.spatial_vector, p: wp.vec3) -> wp.vec3:
    """Velocity of the frame's material at world point ``p``."""
    return wp.spatial_top(qd) + wp.cross(wp.spatial_bottom(qd), p - wp.transform_get_translation(xf))


@wp.func
def field_push(
    i: int, x: wp.array[wp.vec3], v: wp.array[wp.vec3], r: float, mu: float, count: int,
    vols: wp.array[wp.uint64], xf: wp.array[wp.transform], qd: wp.array[wp.spatial_vector],
    lo: wp.array[wp.vec3], hi: wp.array[wp.vec3], band: wp.array[float],
):
    """Keep point ``i`` at least ``r`` outside every field part, one way: it leaves along the normal with the
    part's velocity there and keeps its slide, less Coulomb friction (as ``k_mesh_collide`` does for skin)."""
    for b in range(count):
        p = x[i]
        if field_distance(vols[b], xf[b], lo[b], hi[b], band[b], p) >= r:
            continue
        h = field_query(vols[b], xf[b], lo[b], hi[b], band[b], p)
        d = h[0]
        n = wp.vec3(h[1], h[2], h[3])
        if d >= r or wp.length_sq(n) < 0.5:
            continue
        x[i] = p + n * (r - d)
        vs = frame_velocity(xf[b], qd[b], p)
        vr = v[i] - vs
        vn = wp.dot(vr, n)
        if vn < 0.0:
            vt = vr - vn * n
            lt = wp.length(vt)
            slow = wp.max(0.0, lt + mu * vn)  # vn < 0: friction takes mu * |vn| off the slide
            if lt > 1.0e-9:
                vt = vt * (slow / lt)
            v[i] = vs + vt


@wp.kernel
def k_field_push(
    x: wp.array[wp.vec3], v: wp.array[wp.vec3], r: float, mu: float, count: int,
    vols: wp.array[wp.uint64], xf: wp.array[wp.transform], qd: wp.array[wp.spatial_vector],
    lo: wp.array[wp.vec3], hi: wp.array[wp.vec3], band: wp.array[float],
):
    field_push(wp.tid(), x, v, r, mu, count, vols, xf, qd, lo, hi, band)


@wp.kernel
def k_field_push_free(
    x: wp.array[wp.vec3], v: wp.array[wp.vec3], inv_mass: wp.array[float], radius: wp.array[float], skin: float,
    mu: float, count: int, vols: wp.array[wp.uint64], xf: wp.array[wp.transform], qd: wp.array[wp.spatial_vector],
    lo: wp.array[wp.vec3], hi: wp.array[wp.vec3], band: wp.array[float],
):
    """``k_field_push`` for points with their own radius (plus ``skin``) that may be pinned (inverse mass 0:
    cloth held in place)."""
    i = wp.tid()
    if inv_mass[i] > 0.0:
        field_push(i, x, v, radius[i] + skin, mu, count, vols, xf, qd, lo, hi, band)


def push_args(cols) -> list:
    """The kernel arguments after the radius and friction, for one FieldColliders."""
    return [cols.count, cols.volumes, cols.transform, cols.velocity, cols.lower, cols.upper, cols.band]
