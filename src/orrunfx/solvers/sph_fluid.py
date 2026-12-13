# SPDX-License-Identifier: GPL-3.0-or-later
"""Placeholder fluid: weakly compressible SPH in Warp.

Phase 1 only needs a fluid that pushes and is pushed. Production liquids
(FLIP / phase-field FLIP) replace this in phase 4.

Coupling: receives box colliders from other solvers. Particles that enter a
box are projected back to its surface and lose their inward relative
velocity; the momentum change is summed per body as the reaction force
(buoyancy, drag and splash impact all come out of this one exchange).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import warp as wp

from ..coupling.field_sdf import field_query, k_field_push, push_args
from ..coupling.interfaces import BoxColliders, FieldColliders, ForceBatch, MeshColliders
from ..scene.scene import Scene

# Fast or bit-exact re-runs on GPU is chosen per scene; core/determinism.py sets this module's option.


@wp.func
def poly6(r2: float, h: float) -> float:
    h2 = h * h
    if r2 >= h2:
        return 0.0
    d = h2 - r2
    return 315.0 / (64.0 * wp.pi * wp.pow(h, 9.0)) * d * d * d


@wp.func
def spiky_grad(r: wp.vec3, rl: float, h: float) -> wp.vec3:
    if rl >= h or rl < 1.0e-9:
        return wp.vec3(0.0)
    d = h - rl
    return (-45.0 / (wp.pi * wp.pow(h, 6.0)) * d * d / rl) * r


@wp.func
def visc_lap(rl: float, h: float) -> float:
    if rl >= h:
        return 0.0
    return 45.0 / (wp.pi * wp.pow(h, 6.0)) * (h - rl)


@wp.func
def table(tab: wp.array[float], d: float, h: float) -> float:
    # linear lookup of a wall table sampled on [0, h]
    n = tab.shape[0]
    u = wp.clamp(d / h, 0.0, 1.0) * float(n - 1)
    k = wp.min(int(u), n - 2)
    f = u - float(k)
    return tab[k] * (1.0 - f) + tab[k + 1] * f


@wp.func
def table2(tab: wp.array2d[float], d1: float, d2: float, h: float) -> float:
    # bilinear lookup of an edge table sampled on [0, h] x [0, h]
    n = tab.shape[0]
    u = wp.clamp(d1 / h, 0.0, 1.0) * float(n - 1)
    w = wp.clamp(d2 / h, 0.0, 1.0) * float(n - 1)
    i = wp.min(int(u), n - 2)
    j = wp.min(int(w), n - 2)
    fu = u - float(i)
    fw = w - float(j)
    a = tab[i, j] * (1.0 - fu) + tab[i + 1, j] * fu
    b = tab[i, j + 1] * (1.0 - fu) + tab[i + 1, j + 1] * fu
    return a * (1.0 - fw) + b * fw


@wp.func
def wall_normal(k: int) -> wp.vec3:
    # inward normal of wall k: 0 x-lo, 1 x-hi, 2 y-lo, 3 y-hi, 4 floor
    if k < 2:
        return wp.vec3(1.0 - 2.0 * float(k), 0.0, 0.0)
    if k < 4:
        return wp.vec3(0.0, 1.0 - 2.0 * float(k - 2), 0.0)
    return wp.vec3(0.0, 0.0, 1.0)


@wp.func
def wall_dists(xi: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> wp.spatial_vector:
    # distances to floor and four walls (the top is open), packed in a 6-vector
    return wp.spatial_vector(xi[0] - lo[0], hi[0] - xi[0], xi[1] - lo[1], hi[1] - xi[1], xi[2] - lo[2], 1.0e6)


@wp.kernel
def k_density(
    grid: wp.uint64, x: wp.array[wp.vec3], mass: float, h: float, rho0: float, stiff: float,
    lo: wp.vec3, hi: wp.vec3, wall_w: wp.array[float], edge_w: wp.array2d[float],
    rho: wp.array[float], p: wp.array[float],
):
    i = wp.tid()
    xi = x[i]
    s = float(0.0)
    # tank walls act like a layer of fluid particles (ghost density)
    wd = wall_dists(xi, lo, hi)
    for k in range(5):
        if wd[k] < h:
            s += table(wall_w, wd[k], h)
            # where two walls meet, both half-space ghost layers cover the quarter-space
            # behind the edge, so it was counted twice: remove it once (inclusion-exclusion)
            for l in range(k + 1, 5):
                if wd[l] < h and (k / 2 != l / 2 or l == 4):
                    s -= table2(edge_w, wd[k], wd[l], h)
    q = wp.hash_grid_query(grid, xi, h)
    for j in q:
        d = xi - x[j]
        s += poly6(wp.dot(d, d), h)
    r = wp.max(mass * s, 1.0e-6)
    rho[i] = r
    # Tait equation, clamped to avoid tensile clumping
    p[i] = wp.max(stiff * (wp.pow(r / rho0, 7.0) - 1.0), 0.0)


@wp.kernel
def k_forces(
    grid: wp.uint64, x: wp.array[wp.vec3], v: wp.array[wp.vec3], rho: wp.array[float], p: wp.array[float],
    mass: float, h: float, mu: float, g: wp.vec3, lo: wp.vec3, hi: wp.vec3, wall_g: wp.array[float],
    edge_g: wp.array2d[float], alpha: float, c0: float,
    a: wp.array[wp.vec3],
):
    i = wp.tid()
    xi = x[i]
    acc = g
    # pressure from the walls, mirroring this particle's own pressure onto the ghost layer
    wd = wall_dists(xi, lo, hi)
    pw = 2.0 * p[i] / (rho[i] * rho[i]) * mass
    for k in range(5):
        if wd[k] < h:
            acc += pw * table(wall_g, wd[k], h) * wall_normal(k)
            for l in range(k + 1, 5):
                if wd[l] < h and (k / 2 != l / 2 or l == 4):
                    acc -= pw * table2(edge_g, wd[k], wd[l], h) * wall_normal(k)
                    acc -= pw * table2(edge_g, wd[l], wd[k], h) * wall_normal(l)
    q = wp.hash_grid_query(grid, xi, h)
    for j in q:
        if j != i:
            d = xi - x[j]
            rl = wp.length(d)
            pij = p[i] / (rho[i] * rho[i]) + p[j] / (rho[j] * rho[j])
            # Monaghan artificial viscosity: damps approaching pairs, keeps WCSPH stable
            vd = wp.dot(v[i] - v[j], d)
            if vd < 0.0:
                pij += -alpha * c0 * h * vd / (0.5 * (rho[i] + rho[j]) * (rl * rl + 0.01 * h * h))
            acc -= mass * pij * spiky_grad(d, rl, h)
            acc += mu * mass * (v[j] - v[i]) / (rho[j] * rho[i]) * visc_lap(rl, h)
    a[i] = acc


@wp.kernel
def k_integrate(
    x: wp.array[wp.vec3], v: wp.array[wp.vec3], a: wp.array[wp.vec3], dt: float, vmax: float,
    lo: wp.vec3, hi: wp.vec3, r: float, e: wp.array[float], pin: float, held: wp.array[wp.vec3],
):
    i = wp.tid()
    if e[i] < pin:  # frozen (hardened liquid): it stays where it set, a wall for the liquid still moving
        x[i] = held[i]
        v[i] = wp.vec3(0.0)
        return
    vi = v[i] + a[i] * dt
    sp = wp.length(vi)
    if sp > vmax:
        vi = vi * (vmax / sp)
    xi = x[i] + vi * dt
    # tank walls: clamp and kill the outward normal velocity
    for k in range(3):
        if xi[k] < lo[k] + r:
            xi[k] = lo[k] + r
            if vi[k] < 0.0:
                vi[k] = 0.0
        if xi[k] > hi[k] - r and k < 2:  # open top
            xi[k] = hi[k] - r
            if vi[k] > 0.0:
                vi[k] = 0.0
    x[i] = xi
    v[i] = vi
    held[i] = xi  # where it stays if it sets


@wp.kernel
def k_hold(x: wp.array[wp.vec3], v: wp.array[wp.vec3], e: wp.array[float], pin: float, held: wp.array[wp.vec3]):
    # set liquid is not pushed by colliders either
    i = wp.tid()
    if e[i] < pin:
        x[i] = held[i]
        v[i] = wp.vec3(0.0)


@wp.func
def temp_of(e: float, tm: float, c: float, cl: float, lat: float) -> float:
    # enthalpy [J/kg, 0 = solid at the melting point, lat = liquid at it] to temperature
    if e < 0.0:
        return tm + e / c
    if e > lat:
        return tm + (e - lat) / cl
    return tm


@wp.func
def cond_of(e: float, ks: float, kl: float, lat: float) -> float:
    # conductivity: the solid's, the liquid's, in between while it freezes
    f = wp.clamp(e / lat, 0.0, 1.0)
    return ks * (1.0 - f) + kl * f


@wp.kernel
def k_heat(
    grid: wp.uint64, x: wp.array[wp.vec3], rho: wp.array[float], e: wp.array[float], mass: float, h: float,
    spacing: float, rho0: float, deficit: float, lo: wp.vec3, hi: wp.vec3, cond: float, cond_l: float, c: float,
    c_l: float, lat: float, tm: float, t_air: float, h_air: float, emis: float, h_wall: float, dt: float, out: wp.array[float],
):
    i = wp.tid()
    xi = x[i]
    ti = temp_of(e[i], tm, c, c_l, lat)
    ki = cond_of(e[i], cond, cond_l, lat)
    de = float(0.0)
    # conduction between particles (Cleary and Monaghan's SPH heat flux, one material)
    q = wp.hash_grid_query(grid, xi, h)
    for j in q:
        if j != i:
            d = xi - x[j]
            rl = wp.length(d)
            tj = temp_of(e[j], tm, c, c_l, lat)
            kj = cond_of(e[j], cond, cond_l, lat)
            gw = wp.dot(d, spiky_grad(d, rl, h))
            de += mass / (rho[i] * rho[j]) * 4.0 * ki * kj / (ki + kj) * (ti - tj) * gw / (rl * rl + 0.01 * h * h)
    # the free surface: a particle short of neighbours (walls count as full) is open to the air by the share of
    # a flat surface's shortfall it has; it loses heat by convection and radiation there
    s2 = spacing * spacing
    open_area = s2 * wp.max(1.0 - rho[i] / rho0, 0.0) / deficit
    t4 = ti * ti * ti * ti - t_air * t_air * t_air * t_air
    loss = open_area * (h_air * (ti - t_air) + emis * 5.670374419e-8 * t4)
    # walls and floor it rests on take heat by contact
    wd = wall_dists(xi, lo, hi)
    for k in range(5):
        if wd[k] < 0.75 * spacing:
            loss += s2 * h_wall * (ti - t_air)
    out[i] = e[i] + dt * (de - loss / mass)


@wp.kernel
def k_mesh_collide(x: wp.array[wp.vec3], v: wp.array[wp.vec3], mesh: wp.uint64, r: float, mu: float):
    """Keep particles outside a deforming mesh (a character's skin), one way: the particle leaves the surface
    with the skin's velocity along the normal and keeps its slide, less Coulomb friction."""
    i = wp.tid()
    p = x[i]
    res = wp.mesh_query_point_sign_normal(mesh, p, 4.0 * r)
    if not res.result:
        return
    cp = wp.mesh_eval_position(mesh, res.face, res.u, res.v)
    d = p - cp
    dist = wp.length(d)
    n = wp.normalize(wp.mesh_eval_face_normal(mesh, res.face))
    if res.sign < 0.0:
        dist = -dist
    elif dist > 1.0e-9:
        n = d / dist
    if dist >= r:
        return
    x[i] = cp + n * r
    vs = wp.mesh_eval_velocity(mesh, res.face, res.u, res.v)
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
def k_field_heat(
    x: wp.array[wp.vec3], e: wp.array[float], reach: float, area: float, h_wall: float, mass: float, dt: float,
    tm: float, c: float, c_l: float, lat: float, count: int, vols: wp.array[wp.uint64], xf: wp.array[wp.transform],
    lo: wp.array[wp.vec3], hi: wp.array[wp.vec3], band: wp.array[float], temp: wp.array[float],
):
    """Liquid against a field mould (FS4): a particle touching a part with a temperature gives it heat by
    contact, ``h_wall`` over its share of the wall (``area``), as the tank walls take it."""
    i = wp.tid()
    for b in range(count):
        if temp[b] <= 0.0:
            continue
        h = field_query(vols[b], xf[b], lo[b], hi[b], band[b], x[i])
        if h[0] < reach and h[0] < band[b] and wp.length_sq(wp.vec3(h[1], h[2], h[3])) > 0.5:  # touching, not "clear"
            ti = temp_of(e[i], tm, c, c_l, lat)
            e[i] = e[i] - dt * area * h_wall * (ti - temp[b]) / mass


@wp.func
def _box_hit(
    i: int, b: int, x: wp.array[wp.vec3], v: wp.array[wp.vec3], mass: float, inv_dt: float, r: float,
    xf: wp.array[wp.transform], he: wp.array[wp.vec3], bv: wp.array[wp.spatial_vector],
    bmass: wp.array[float], body: wp.array[wp.int32], force: wp.array[wp.vec3], torque: wp.array[wp.vec3], hits: wp.array[float],
):
    T = xf[b]
    c = wp.transform_get_translation(T)
    R = wp.transform_get_rotation(T)
    lp = wp.quat_rotate_inv(R, x[i] - c)
    e = he[b] + wp.vec3(r)
    if wp.abs(lp[0]) < e[0] and wp.abs(lp[1]) < e[1] and wp.abs(lp[2]) < e[2]:
        # push out through the nearest face
        ax = int(0)
        best = e[0] - wp.abs(lp[0])
        for k in range(1, 3):
            dk = e[k] - wp.abs(lp[k])
            if dk < best:
                best = dk
                ax = k
        n_l = wp.vec3(0.0)
        n_l[ax] = wp.sign(lp[ax])
        lp[ax] = wp.sign(lp[ax]) * e[ax]
        xn = c + wp.quat_rotate(R, lp)
        n = wp.quat_rotate(R, n_l)
        # body velocity at this point
        w = wp.spatial_bottom(bv[b])
        vb = wp.spatial_top(bv[b]) + wp.cross(w, xn - c)
        vrel = v[i] - vb
        vn = wp.dot(vrel, n)
        vnew = v[i]
        if vn < 0.0:
            # inelastic hit shared by particle and body: a body much lighter than a
            # particle hardly slows it (and gets pushed aside) instead of stopping it dead
            share = 1.0
            mb = bmass[b]
            if mb > 0.0:
                share = mb / (mb + mass)
            vnew = v[i] - share * vn * n
        dv = vnew - v[i]
        # particle momentum gained = body momentum lost
        f = -mass * dv * inv_dt
        bi = body[b]
        wp.atomic_add(force, bi, f)
        wp.atomic_add(torque, bi, wp.cross(xn - c, f))
        wp.atomic_add(hits, bi, 1.0)
        x[i] = xn
        v[i] = vnew


@wp.func
def _next_collider(bvh: wp.uint64, p: wp.vec3, after: int, count: int) -> int:
    """The lowest collider index above ``after`` whose bounds hold ``p``, or ``count``. Visiting colliders this
    way keeps the order of a plain loop over all of them, so results are bit-identical to it."""
    best = count
    q = wp.bvh_query_aabb(bvh, p, p)
    k = int(0)
    while wp.bvh_query_next(q, k):
        if k > after and k < best:
            best = k
    return best


@wp.kernel
def k_box_collide(
    x: wp.array[wp.vec3], v: wp.array[wp.vec3], mass: float, inv_dt: float, r: float,
    count: int, xf: wp.array[wp.transform], he: wp.array[wp.vec3], bv: wp.array[wp.spatial_vector],
    bmass: wp.array[float], body: wp.array[wp.int32], force: wp.array[wp.vec3], torque: wp.array[wp.vec3], hits: wp.array[float],
    bvh: wp.uint64, use_bvh: int,
):
    i = wp.tid()
    if use_bvh == 0:
        for b in range(count):
            _box_hit(i, b, x, v, mass, inv_dt, r, xf, he, bv, bmass, body, force, torque, hits)
        return
    b = _next_collider(bvh, x[i], -1, count)
    while b < count:
        _box_hit(i, b, x, v, mass, inv_dt, r, xf, he, bv, bmass, body, force, torque, hits)
        b = _next_collider(bvh, x[i], b, count)


@wp.func
def _inside_hull(p: wp.vec3, T2: wp.transform, planes: wp.array[wp.vec4], pr2: wp.vec2i) -> bool:
    lq = wp.quat_rotate_inv(wp.transform_get_rotation(T2), p - wp.transform_get_translation(T2))
    d2 = float(-1.0e30)
    for k2 in range(pr2[1]):
        q2 = planes[pr2[0] + k2]
        d2 = wp.max(d2, wp.dot(wp.vec3(q2[0], q2[1], q2[2]), lq) - q2[3])
    return d2 < 0.0


@wp.func
def _hull_hit(
    i: int, b: int, x: wp.array[wp.vec3], v: wp.array[wp.vec3], mass: float, inv_dt: float, r: float,
    count: int, xf: wp.array[wp.transform], planes: wp.array[wp.vec4], prange: wp.array[wp.vec2i],
    bv: wp.array[wp.spatial_vector], bmass: wp.array[float], body: wp.array[wp.int32], force: wp.array[wp.vec3],
    torque: wp.array[wp.vec3], hits: wp.array[float], lo: wp.vec3, hi: wp.vec3, bvh: wp.uint64, use_bvh: int,
):
    T = xf[b]
    c = wp.transform_get_translation(T)
    R = wp.transform_get_rotation(T)
    lp = wp.quat_rotate_inv(R, x[i] - c)
    pr = prange[b]
    depth = float(-1.0e30)
    n_l = wp.vec3(0.0, 0.0, 1.0)
    for k in range(pr[1]):
        pl = planes[pr[0] + k]
        nk = wp.vec3(pl[0], pl[1], pl[2])
        dk = wp.dot(nk, lp) - pl[3] - r  # < 0 inside the padded face
        if dk > depth:
            depth = dk
            n_l = nk
    if depth < 0.0:
        best = float(-1.0e30)  # least deep of the faces that open into the tank, clear of other solids
        n_b = n_l
        tank = float(-1.0e30)  # least deep of the faces that open into the tank
        n_t = n_l
        for k in range(pr[1]):
            pl = planes[pr[0] + k]
            nk = wp.vec3(pl[0], pl[1], pl[2])
            dk = wp.dot(nk, lp) - pl[3] - r
            xk = c + wp.quat_rotate(R, lp - dk * nk)
            ok = xk[2] >= lo[2] + 0.5 * r
            for a in range(2):
                ok = ok and xk[a] >= lo[a] + 0.5 * r and xk[a] <= hi[a] - 0.5 * r
            if ok and dk > tank:
                tank = dk
                n_t = nk
            if ok and dk > best:
                free = int(1)
                if use_bvh == 0:
                    for b2 in range(count):
                        if b2 != b and free == 1 and _inside_hull(xk, xf[b2], planes, prange[b2]):
                            free = int(0)
                else:
                    q = wp.bvh_query_aabb(bvh, xk, xk)
                    b2 = int(0)
                    while wp.bvh_query_next(q, b2):
                        if b2 != b and free == 1 and _inside_hull(xk, xf[b2], planes, prange[b2]):
                            free = int(0)
                if free == 1:
                    best = dk
                    n_b = nk
        if best > -1.0e29:
            depth = best
            n_l = n_b
        elif tank > -1.0e29:
            depth = tank
            n_l = n_t
        # else no face opens into the tank: the nearest, as before
        lp = lp - depth * n_l
        xn = c + wp.quat_rotate(R, lp)
        n = wp.quat_rotate(R, n_l)
        w = wp.spatial_bottom(bv[b])
        vb = wp.spatial_top(bv[b]) + wp.cross(w, xn - c)
        vrel = v[i] - vb
        vn = wp.dot(vrel, n)
        vnew = v[i]
        if vn < 0.0:
            share = 1.0
            mb = bmass[b]
            if mb > 0.0:
                share = mb / (mb + mass)
            vnew = v[i] - share * vn * n
        dv = vnew - v[i]
        f = -mass * dv * inv_dt
        bi = body[b]
        wp.atomic_add(force, bi, f)
        wp.atomic_add(torque, bi, wp.cross(xn - c, f))
        wp.atomic_add(hits, bi, 1.0)
        x[i] = xn
        v[i] = vnew


@wp.kernel
def k_hull_collide(
    x: wp.array[wp.vec3], v: wp.array[wp.vec3], mass: float, inv_dt: float, r: float,
    count: int, xf: wp.array[wp.transform], planes: wp.array[wp.vec4], prange: wp.array[wp.vec2i],
    bv: wp.array[wp.spatial_vector], bmass: wp.array[float], body: wp.array[wp.int32], force: wp.array[wp.vec3],
    torque: wp.array[wp.vec3], hits: wp.array[float], lo: wp.vec3, hi: wp.vec3, bvh: wp.uint64, use_bvh: int,
):
    """As k_box_collide, for convex solids given by their face planes: a particle closer than its radius to
    every face is inside; it leaves through the face it is least deep behind, of the faces that let it out
    into the tank and not into another solid. (A thin shard lying on the floor with a particle under it:
    leaving through the bottom face puts the particle under the floor, the tank puts it back inside the
    shard, and it is trapped there; the same between two shards lying one on the other.)"""
    i = wp.tid()
    if use_bvh == 0:
        for b in range(count):
            _hull_hit(i, b, x, v, mass, inv_dt, r, count, xf, planes, prange, bv, bmass, body, force, torque, hits, lo,
                      hi, bvh, use_bvh)
        return
    b = _next_collider(bvh, x[i], -1, count)
    while b < count:
        _hull_hit(i, b, x, v, mass, inv_dt, r, count, xf, planes, prange, bv, bmass, body, force, torque, hits, lo, hi,
                  bvh, use_bvh)
        b = _next_collider(bvh, x[i], b, count)


@wp.kernel
def k_collider_bounds(xf: wp.array[wp.transform], radius: wp.array[float], lowers: wp.array[wp.vec3],
                      uppers: wp.array[wp.vec3]):
    """A box round each collider holding every point the collide kernels act on: the sphere about the
    collider's origin that holds its shape grown by the particle radius (``padded_radius``)."""
    b = wp.tid()
    c = wp.transform_get_translation(xf[b])
    e = wp.vec3(radius[b])
    lowers[b] = c - e
    uppers[b] = c + e


@wp.kernel
def k_scale(f: wp.array[wp.vec3], t: wp.array[wp.vec3], s: float):
    i = wp.tid()
    f[i] = f[i] * s
    t[i] = t[i] * s


@wp.kernel
def k_added_mass(
    hits: wp.array[float], k: float, he: wp.array[wp.vec3], body: wp.array[wp.int32], r: float, spacing: float,
    rho0: float, out: wp.array[float],
):
    # Added mass of each box: the fluid in its (particle-inflated) volume, times the wetted
    # fraction of its surface (particle contacts per substep vs. a fully covered surface).
    b = wp.tid()
    e = he[b] + wp.vec3(r)
    area = 8.0 * (e[0] * e[1] + e[1] * e[2] + e[0] * e[2])
    full = wp.max(area / (spacing * spacing), 1.0)
    wet = wp.clamp(hits[body[b]] / (k * full), 0.0, 1.0)
    out[body[b]] = rho0 * 8.0 * e[0] * e[1] * e[2] * wet


BVH_MIN_COLLIDERS = 8  # below this a plain loop over the colliders is as fast


def padded_radius(cols: BoxColliders, r: float) -> np.ndarray:
    """Per collider, the distance from its origin to the farthest point a particle of radius ``r`` counts as
    touching it: a box's corner grown by r on each axis, or the farthest vertex of a convex piece whose faces
    are all moved out by r (sharp corners reach far past r). Slightly enlarged, so float rounding never drops
    a contact the plain loop would make."""
    he = cols.half_extents.numpy().astype(np.float64)
    if cols.planes is None:
        return np.linalg.norm(he + r, axis=1) * 1.001 + 1e-6
    planes = cols.planes.numpy().astype(np.float64)
    rng = cols.plane_range.numpy()
    out = np.zeros(cols.count)
    for b in range(cols.count):
        pl = planes[rng[b, 0]:rng[b, 0] + rng[b, 1]]
        n, d = pl[:, :3], pl[:, 3] + r
        i, j, k = np.array(list(itertools.combinations(range(len(pl)), 3))).T
        A = np.stack([n[i], n[j], n[k]], 1)
        ok = np.abs(np.linalg.det(A)) > 1e-9
        v = np.linalg.solve(A[ok], np.stack([d[i], d[j], d[k]], 1)[ok][..., None])[..., 0]
        v = v[(v @ n.T <= d + 1e-7 * (1 + np.abs(d))).all(1)]  # vertices of the grown solid
        out[b] = np.linalg.norm(v, axis=1).max() if len(v) else np.linalg.norm(he[b]) * 2 + r
    return out * 1.001 + 1e-6


def plan_births(emit, mass: float, spacing: float, tank) -> tuple[np.ndarray, np.ndarray]:
    """Turn timed liquid (rows of time, x, y, z, mass) into particles of the solver's ``mass``: each row adds its
    mass to a running total and a particle is born each time the total passes another particle's mass, so the
    liquid made equals the mass emitted to within half a particle over the whole run. A row worth several
    particles spreads them on a small lattice of the particle spacing around its point (inside the tank).
    Returns birth times (sorted) and positions."""
    rows = np.asarray(emit, np.float64).reshape(-1, 5)
    if not len(rows):
        return np.zeros(0), np.zeros((0, 3))
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    times, pos = [], []
    total, made = 0.0, 0
    for t, x, y, z, m in rows:
        total += m
        k = int(np.floor(total / mass + 0.5)) - made  # round the running total, not each row
        if k <= 0:
            continue
        side = int(np.ceil(k ** (1.0 / 3.0) - 1e-9))
        g = (np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 3)[:k]
             - 0.5 * (side - 1)) * spacing
        p = np.asarray([x, y, z]) + g
        if tank is not None:
            p = np.clip(p, np.asarray(tank.lo) + 0.5 * spacing, np.asarray(tank.hi) - 0.5 * spacing)
        times.extend([t] * k)
        pos.extend(p.tolist())
        made += k
    return np.asarray(times), np.asarray(pos, np.float64).reshape(-1, 3)


def _free_spot(p: np.ndarray, live: np.ndarray, spacing: float, lo: np.ndarray, hi: np.ndarray):
    """``p`` if no live particle is within 0.6 spacing of it, else the first free spot one spacing away (up
    first, then sideways, then down), else None."""
    p = np.clip(p, lo, hi)
    near = live[np.all(np.abs(live - p) < 2.0 * spacing, axis=1)] if len(live) else live
    if not len(near) or np.min(np.linalg.norm(near - p, axis=1)) >= 0.6 * spacing:
        return p
    for d in ((0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (1, 1, 1), (-1, -1, 1), (0, 0, -1)):
        q = np.clip(p + spacing * np.asarray(d, np.float64) / np.linalg.norm(d), lo, hi)
        if np.min(np.linalg.norm(near - q, axis=1)) >= 0.6 * spacing:
            return q
    return None


class SPHFluidSolver:
    offscreen_policies = ("catch_up",)  # besides freeze (core/activity.py)

    def __init__(self, name: str = "fluid", substeps: int = 48, stiffness_c: float = 5.0, alpha: float = 0.1):
        self.name = name
        self.alpha = alpha
        self.substeps = substeps
        self.stiffness_c = stiffness_c  # speed of sound = c * sqrt(2 g H)
        self._colliders: dict[str, BoxColliders] = {}
        self._reactions: dict[str, tuple[wp.array, wp.array, int]] = {}
        self._hits: dict[str, wp.array] = {}
        self._inf_mass: dict[str, wp.array] = {}
        self._out: dict[str, ForceBatch] = {}
        self._meshes: dict[str, MeshColliders] = {}  # deforming bodies (characters), one way
        self._fields: dict[str, FieldColliders] = {}  # field parts (FS4), one way
        self._bvh: dict[str, tuple] = {}  # per collider source: bounds and their BVH
        self._radius: dict[int, tuple] = {}

    def build(self, scene: Scene, device: str) -> None:
        self.device = device
        fluids = [f for f in scene.fluids if f.solver == self.name]
        if len(fluids) != 1:
            raise ValueError("phase-1 SPH solver supports exactly one fluid block")
        f = fluids[0]
        if scene.tank is None:
            raise ValueError("phase-1 SPH solver needs a tank")
        self.spacing = f.spacing
        self.h = 2.0 * f.spacing
        self.radius = 0.5 * f.spacing
        self.rho0 = f.density
        self.mu = f.viscosity
        self.g = wp.vec3(*scene.settings.gravity)
        self.lo = wp.vec3(*scene.tank.lo)
        self.hi = wp.vec3(*scene.tank.hi)
        rng = np.random.default_rng(scene.settings.seed)
        axes = [np.arange(f.lo[k] + self.radius, f.hi[k] - self.radius + 1e-9, f.spacing) for k in range(3)]
        pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        pts += rng.uniform(-0.01, 0.01, pts.shape) * f.spacing  # break lattice symmetry, seeded
        self._init_x = pts.astype(np.float32)
        self.n0 = len(pts)
        # mass so that an interior particle on the lattice has density rho0
        self.mass = self.rho0 / self._lattice_kernel_sum()
        self._births = plan_births(getattr(f, "emit", ()), self.mass, f.spacing, scene.tank)
        cap = self.n0 + len(self._births[0])
        w, gr = self._wall_tables()
        self.wall_w = wp.array(w, dtype=float, device=device)
        self.wall_g = wp.array(gr, dtype=float, device=device)
        ew, eg = self._edge_tables()
        self.edge_w = wp.array(ew, dtype=float, device=device)
        self.edge_g = wp.array(eg, dtype=float, device=device)
        # speed of sound from the deepest possible column: any gravity direction, and never
        # zero (without gravity the fluid still needs pressure to keep its volume)
        depth = max(max(b - a for a, b in zip(f.lo, f.hi, strict=True)), 4.0 * f.spacing)
        if len(self._births[0]):  # emitted liquid falls from where it is born to the tank floor
            depth = max(depth, float(self._births[1][:, 2].max()) - float(scene.tank.lo[2]))
        g = max(float(np.linalg.norm(scene.settings.gravity)), 9.81)
        # a block that starts moving (fluid carried in a falling vessel) hits at least that fast
        v0 = np.asarray(getattr(f, "velocity", (0.0, 0.0, 0.0)), float)
        self._init_v = v0.astype(np.float32)
        c = self.stiffness_c * max(math.sqrt(2.0 * g * depth), float(np.linalg.norm(v0)))
        self.stiff = self.rho0 * c * c / 7.0
        self.c0 = c
        self.vmax = 0.5 * c
        # largest stable substep (CFL); the scheduler adds substeps when a frame is longer
        self.max_dt = 0.25 * self.h / c
        dim = max(8, int(round(max(np.array(scene.tank.hi) - np.array(scene.tank.lo)) / self.h)))
        self.grid = wp.HashGrid(dim, dim, dim, device=device)
        # buffers hold every particle the run will ever have; kernels see the first n (the live ones)
        self._x = wp.zeros(cap, dtype=wp.vec3, device=device)  # zeros: unborn entries stay finite
        self._v = wp.zeros(cap, dtype=wp.vec3, device=device)
        self._a = wp.zeros(cap, dtype=wp.vec3, device=device)
        self._rho = wp.zeros(cap, dtype=float, device=device)
        self._p = wp.zeros(cap, dtype=float, device=device)
        self._heat_setup(f, cap)
        self.reset()

    def _heat_setup(self, f, cap: int) -> None:
        """Hot liquid that cools and hardens (FS3): a fluid block with a material and a temperature carries heat
        per particle (enthalpy, so the latent heat holds it at the melting point while it freezes); a particle
        that has given up half its latent heat is solid and stays put. Without them the liquid never freezes."""
        self.heat = getattr(f, "material", "none") not in ("", "none") and float(getattr(f, "temperature", 0.0)) > 0.0
        self._e = wp.zeros(cap, dtype=float, device=self.device)  # every particle's enthalpy [J/kg]
        self._e2 = wp.zeros(cap, dtype=float, device=self.device)
        self._held = wp.zeros(cap, dtype=wp.vec3, device=self.device)  # where a set particle stays
        self.pin = -1.0e30  # below this enthalpy a particle is frozen (never, without heat)
        self._tf = np.full(cap, np.inf)  # when each particle froze [s]
        if not self.heat:
            self.e_start = 0.0
            return
        from ..destruction.materials import structural

        m = structural(f.material)
        if m.melting_point <= 0 or m.specific_heat <= 0 or m.latent_heat <= 0 or m.conductivity <= 0:
            raise ValueError(f"{f.material} has no melting point or heat values: it cannot pour and harden")
        self.mat = m
        self.t_air = float(getattr(f, "ambient", 293.15))
        self.h_air = float(getattr(f, "convection", 10.0))
        self.emis = float(getattr(f, "emissivity", 0.3))
        self.h_wall = float(getattr(f, "contact", 2000.0))
        t0 = float(f.temperature)
        c, lat, tm = m.specific_heat, m.latent_heat, m.melting_point
        self.c_liq = m.liquid_specific_heat or c
        self.k_liq = m.liquid_conductivity or m.conductivity
        self.e_start = lat + self.c_liq * (t0 - tm) if t0 >= tm else c * (t0 - tm)
        self.pin = 0.5 * lat
        # a particle on a flat free surface of the lattice misses this share of its neighbours' density
        k, s, half = int(math.ceil(self.h / self.spacing)), 0.0, 0.0
        for i in range(-k, k + 1):
            for j in range(-k, k + 1):
                for l in range(-k, k + 1):
                    r2 = (i * i + j * j + l * l) * self.spacing**2
                    if r2 < self.h**2:
                        w = (self.h**2 - r2) ** 3
                        s += w
                        half += w if l > 0 else 0.0
        self.deficit = half / s

    e = property(lambda self: self._live(self._e))

    # the live particles: views of the first n entries (n grows as emitted liquid is born)
    def _live(self, buf: wp.array) -> wp.array:
        # Warp refuses an empty slice (0:0): no live particles is an empty array of the same type
        return buf[: self.n] if self.n else wp.empty(0, dtype=buf.dtype, device=self.device)

    x = property(lambda self: self._live(self._x))
    v = property(lambda self: self._live(self._v))
    a = property(lambda self: self._live(self._a))
    rho = property(lambda self: self._live(self._rho))
    p = property(lambda self: self._live(self._p))

    def _lattice_kernel_sum(self) -> float:
        s, k = 0.0, int(math.ceil(self.h / self.spacing))
        for i in range(-k, k + 1):
            for j in range(-k, k + 1):
                for l in range(-k, k + 1):
                    r2 = (i * i + j * j + l * l) * self.spacing**2
                    if r2 < self.h**2:
                        s += 315.0 / (64.0 * math.pi * self.h**9) * (self.h**2 - r2) ** 3
        return s

    def _wall_tables(self, n: int = 33):
        """Ghost-layer sums for a flat wall: poly6 weight and spiky-gradient normal component.

        A particle at distance d from the wall sees a half-space lattice of
        ghost particles at depths (k + 0.5) * spacing behind the wall.
        """
        h, sp = self.h, self.spacing
        k = int(math.ceil(h / sp)) + 1
        lat = np.arange(-k, k + 1) * sp
        gx, gy = np.meshgrid(lat, lat, indexing="ij")
        gx, gy = gx.ravel(), gy.ravel()
        w, g = np.zeros(n), np.zeros(n)
        for t, d in enumerate(np.linspace(0.0, h, n)):
            for layer in range(k):
                dz = d + (layer + 0.5) * sp
                r2 = gx**2 + gy**2 + dz**2
                r = np.sqrt(r2)
                m = r < h
                w[t] += np.sum(315.0 / (64.0 * math.pi * h**9) * (h**2 - r2[m]) ** 3)
                # magnitude of the gradient along the wall normal (pointing into the fluid)
                g[t] += np.sum(45.0 / (math.pi * h**6) * (h - r[m]) ** 2 * dz / r[m])
        return w.astype(np.float32), g.astype(np.float32)

    def _edge_tables(self, n: int = 17):
        """Ghost sums for the quarter-space behind two perpendicular walls.

        Returns the poly6 weight and the gradient component along the first
        wall's normal; the second component is the same table transposed.
        """
        h, sp = self.h, self.spacing
        k = int(math.ceil(h / sp)) + 1
        lat = np.arange(-k, k + 1) * sp
        w, g = np.zeros((n, n)), np.zeros((n, n))
        ds = np.linspace(0.0, h, n)
        for a, d1 in enumerate(ds):
            for b, d2 in enumerate(ds):
                for i in range(k):
                    for j in range(k):
                        u = d1 + (i + 0.5) * sp
                        v = d2 + (j + 0.5) * sp
                        r2 = u * u + v * v + lat**2
                        r = np.sqrt(r2)
                        m = r < h
                        w[a, b] += np.sum(315.0 / (64.0 * math.pi * h**9) * (h**2 - r2[m]) ** 3)
                        g[a, b] += np.sum(45.0 / (math.pi * h**6) * (h - r[m]) ** 2 * u / r[m])
        return w.astype(np.float32), g.astype(np.float32)

    def reset(self) -> None:
        self.n = self.n0
        self.born = 0  # emitted particles born so far (they are the next entries after the block's)
        self.clock = 0.0  # seconds simulated (births are timed by it)
        self.x.assign(self._init_x)
        self._e.fill_(self.e_start)
        self._tf[:] = np.inf
        if np.any(self._init_v):
            self.v.assign(np.tile(self._init_v, (self.n, 1)))
        else:
            self.v.zero_()
        for f, t, _ in self._reactions.values():
            f.zero_()
            t.zero_()
        self._reactions = {k: (f, t, 0) for k, (f, t, _) in self._reactions.items()}
        for h in self._hits.values():
            h.zero_()
        self.frozen = False  # dormant off screen (core/activity.py): not stepped, state kept
        self.missed = 0.0  # seconds frozen under policy catch_up, still to simulate
        self.frozen_frames = 0
        self.catch_up_steps = 0
        self._policy = "freeze"

    # -- activity regions (core/activity.py) ------------------------------------------------------------
    def regions(self):
        """The whole liquid as one region (one neighbour grid; chunks come with the compiled core's particle
        store): the particles' box and their fastest speed."""
        from ..core.activity import Regions

        if not self.n:
            return Regions.empty()
        x, v = self.x.numpy(), self.v.numpy()
        sp = float(np.sqrt((v.astype(np.float64) ** 2).sum(1).max()))
        return Regions(x.min(0)[None].astype(float) - self.h, x.max(0)[None].astype(float) + self.h, np.array([sp]))

    def set_relevance(self, levels, policy: str = "freeze") -> bool:
        """Dormant: not stepped (freeze, catch_up). Returns whether the frame now runs other kernels."""
        was = self.frozen
        self.frozen = levels is not None and len(levels) > 0 and int(levels[0]) == 0
        self._policy = policy
        if policy != "catch_up":
            self.missed = 0.0
        return was != self.frozen

    def catch_up(self, budget: float) -> float:
        """Relevant again after catch_up: simulate up to ``budget`` seconds of the missed time at the stable step
        (``max_dt``), with the colliders where they are now. Returns the time still missed."""
        t = min(self.missed, budget)
        if t <= 0.0 or self.frozen:
            return self.missed
        n = max(1, math.ceil(t / self.max_dt - 1e-9))
        for _ in range(n):
            self._step(t / n)
        for src, (f, tq, _) in self._reactions.items():  # pushes over time the bodies did not step: dropped
            f.zero_()
            tq.zero_()
            self._hits[src].zero_()
            self._reactions[src] = (f, tq, 0)
        self.catch_up_steps += n
        self.missed = max(0.0, self.missed - t)
        return self.missed

    def end_frame(self, frame_dt: float) -> bool:
        """Between frames (host; a replayed frame graph runs no Python): count the time frozen and let emitted
        liquid in. Returns True when particles were born (the frame now launches over more of them)."""
        if self.frozen:
            self.frozen_frames += 1
            if self._policy == "catch_up":
                self.missed += frame_dt
        self.clock += frame_dt
        if self.heat and self.n:  # note when each particle froze (host, between frames)
            new = (self.e.numpy() < self.pin) & ~np.isfinite(self._tf[: self.n])
            self._tf[: self.n][new] = self.clock
        return self._emit()

    def _emit(self) -> bool:
        """Birth every planned particle whose time has come. One that would land on a live particle (a drop
        melted where the last one has not fallen from yet) is moved to the nearest free spot around it, or waits
        a frame: two particles on one spot would blow the pressure up."""
        times, pos = self._births
        if self.born >= len(times) or times[self.born] > self.clock + 1e-9:
            return False
        live = self.x.numpy().astype(np.float64)
        new = []
        sp = self.spacing
        lo = np.array(list(self.lo), np.float64) + self.radius
        hi = np.array(list(self.hi), np.float64) - self.radius
        while self.born + len(new) < len(times) and times[self.born + len(new)] <= self.clock + 1e-9:
            p = pos[self.born + len(new)]
            spot = _free_spot(p, np.concatenate([live, np.asarray(new).reshape(-1, 3)]), sp, lo, hi)
            if spot is None:
                break  # keeps its place in the queue: the next frame tries again
            new.append(spot)
        if not new:
            return False
        k = len(new)
        x = self._x.numpy()
        v = self._v.numpy()
        x[self.n:self.n + k] = np.asarray(new, np.float32)
        v[self.n:self.n + k] = self._init_v
        self._x.assign(x)
        self._v.assign(v)
        self.n += k
        self.born += k
        return True

    def step(self, dt: float) -> None:
        if not self.frozen:  # frozen: nothing to launch (a frame graph is recorded again on every change)
            self._step(dt)

    def _step(self, dt: float) -> None:
        d = self.device
        if self.n == 0:  # an emitter whose liquid is not born yet
            return
        self.grid.build(self.x, self.h)
        wp.launch(k_density, self.n, [self.grid.id, self.x, self.mass, self.h, self.rho0, self.stiff, self.lo, self.hi, self.wall_w, self.edge_w, self.rho, self.p], device=d)
        wp.launch(k_forces, self.n, [self.grid.id, self.x, self.v, self.rho, self.p, self.mass, self.h, self.mu, self.g, self.lo, self.hi, self.wall_g, self.edge_g, self.alpha, self.c0, self.a], device=d)
        if self.heat:
            m = self.mat
            wp.launch(k_heat, self.n, [self.grid.id, self.x, self.rho, self.e, self.mass, self.h, self.spacing, self.rho0,
                                       self.deficit, self.lo, self.hi, m.conductivity, self.k_liq, m.specific_heat,
                                       self.c_liq, m.latent_heat, m.melting_point, self.t_air, self.h_air, self.emis, self.h_wall, dt, self._e2],
                      device=d)
            wp.copy(self._e, self._e2, count=self.n)
        wp.launch(k_integrate, self.n, [self.x, self.v, self.a, dt, self.vmax, self.lo, self.hi, self.radius, self.e,
                                        self.pin, self._live(self._held)], device=d)
        for src, cols in self._colliders.items():
            f, t, k = self._reactions[src]
            bvh, use = self._collider_bvh(src, cols)
            if cols.planes is not None:  # real convex shapes (fracture pieces)
                wp.launch(
                    k_hull_collide, self.n,
                    [self.x, self.v, self.mass, 1.0 / dt, self.radius, cols.count, cols.transform, cols.planes,
                     cols.plane_range, cols.velocity, self._collider_mass(src, cols), cols.body, f, t, self._hits[src],
                     self.lo, self.hi, bvh, use],
                    device=d,
                )
            else:
                wp.launch(
                    k_box_collide, self.n,
                    [self.x, self.v, self.mass, 1.0 / dt, self.radius, cols.count, cols.transform, cols.half_extents,
                     cols.velocity, self._collider_mass(src, cols), cols.body, f, t, self._hits[src], bvh, use],
                    device=d,
                )
            self._reactions[src] = (f, t, k + 1)
        for m in self._meshes.values():
            wp.launch(k_mesh_collide, self.n, [self.x, self.v, m.mesh.id, self.radius, m.friction], device=d)
        for fc in self._fields.values():
            wp.launch(k_field_push, self.n, [self.x, self.v, self.radius + fc.thickness, fc.friction, *push_args(fc)],
                      device=d)
            if self.heat:
                m = self.mat
                wp.launch(k_field_heat, self.n,
                          [self.x, self.e, self.radius + fc.thickness + 0.5 * self.spacing, self.spacing * self.spacing,
                           self.h_wall, self.mass, dt, m.melting_point, m.specific_heat, self.c_liq, m.latent_heat,
                           fc.count, fc.volumes, fc.transform, fc.lower, fc.upper, fc.band, fc.temperature],
                          device=d)
        if self.heat and (self._colliders or self._meshes or self._fields):
            wp.launch(k_hold, self.n, [self.x, self.v, self.e, self.pin, self._live(self._held)], device=d)

    def _collider_bvh(self, src: str, cols: BoxColliders) -> tuple[int, int]:
        """A BVH over the colliders' bounds, refit every substep, so each particle visits only the colliders it
        could touch (docs/SPARSE_SOLVERS.md). Few colliders keep the plain loop. Either way the results are
        bit-identical: a skipped collider is one the particle is not inside."""
        if cols.count < BVH_MIN_COLLIDERS:
            return 0, 0
        b = self._bvh.get(src)
        if b is None or b[0].shape[0] != cols.count:
            lo = wp.zeros(cols.count, dtype=wp.vec3, device=self.device)
            hi = wp.zeros(cols.count, dtype=wp.vec3, device=self.device)
            self._bounds(cols, lo, hi)
            b = (lo, hi, wp.Bvh(lo, hi))
            self._bvh[src] = b
        else:
            self._bounds(cols, b[0], b[1])
            b[2].refit()
        return b[2].id, 1

    def _bounds(self, cols: BoxColliders, lo: wp.array, hi: wp.array) -> None:
        key = id(cols.half_extents), id(cols.planes)
        if self._radius.get(id(lo), (None,))[0] != key:  # shapes never change; work their radii out once
            rad = wp.array(padded_radius(cols, self.radius).astype(np.float32), dtype=float, device=self.device)
            self._radius[id(lo)] = (key, rad)
        wp.launch(k_collider_bounds, cols.count, [cols.transform, self._radius[id(lo)][1], lo, hi], device=self.device)

    def graph_safe(self) -> bool:
        """A frame of this solver can be captured and replayed: no host reads, fixed buffers."""
        return True

    def stats(self) -> dict:
        if self.n == 0:  # a block that seeds no particles (e.g. it sits entirely outside the tank)
            return {"particles": 0, "mean_density": 0.0, "surface_height": 0.0, "emitted": 0,
                    "to_emit": int(len(self._births[0])), "liquid_mass": 0.0}
        x = self.x.numpy()
        rho = self.rho.numpy()
        return {
            "particles": int(self.n),
            "emitted": int(self.born),
            "to_emit": int(len(self._births[0]) - self.born),
            "liquid_mass": float(self.n * self.mass),
            "mean_density": float(rho.mean()),
            "surface_height": float(np.percentile(x[:, 2], 99)),
            "frozen": self.frozen,
            "frozen_frames": self.frozen_frames,
            **(self._heat_stats() if self.heat else {}),
            "catch_up_steps": self.catch_up_steps,
        }

    def _heat_stats(self) -> dict:
        if not self.n:
            return {"mean_temperature": 0.0, "hottest": 0.0, "solid_mass": 0.0}
        t = self.temperatures()
        solid = np.isfinite(self._tf[: self.n])
        return {"mean_temperature": float(t.mean()), "hottest": float(t.max()), "solid_mass": float(solid.sum() * self.mass)}

    def temperatures(self) -> np.ndarray:
        """Every live particle's temperature [K] (the block's own when it carries no heat)."""
        if not self.heat:
            return np.zeros(self.n)
        m = self.mat
        e = self.e.numpy().astype(np.float64)
        return np.where(e < 0, m.melting_point + e / m.specific_heat,
                        np.where(e > m.latent_heat, m.melting_point + (e - m.latent_heat) / self.c_liq,
                                 m.melting_point))

    def freeze_times(self) -> np.ndarray:
        """When each live particle froze [s of the shot], inf if it is still liquid."""
        return self._tf[: self.n].copy()

    # -- coupling ------------------------------------------------------------
    def set_colliders(self, source: str, colliders: BoxColliders | MeshColliders) -> None:
        if isinstance(colliders, MeshColliders):
            self._meshes[source] = colliders
            return
        if isinstance(colliders, FieldColliders):
            self._fields[source] = colliders
            return
        self._colliders[source] = colliders
        if source not in self._reactions:
            z = lambda: wp.zeros(colliders.count, dtype=wp.vec3, device=self.device)  # noqa: E731
            self._reactions[source] = (z(), z(), 0)
            self._hits[source] = wp.zeros(colliders.count, dtype=float, device=self.device)

    def _collider_mass(self, source: str, cols: BoxColliders) -> wp.array:
        if cols.mass is not None:
            return cols.mass
        if source not in self._inf_mass or len(self._inf_mass[source]) != cols.count:
            self._inf_mass[source] = wp.zeros(cols.count, dtype=float, device=self.device)  # 0 = immovable
        return self._inf_mass[source]

    def reaction_forces(self, source: str) -> ForceBatch | None:
        if source not in self._reactions:
            return None
        f, t, k = self._reactions[source]
        if k == 0:
            return None
        # average over the substeps since the last pull, hand out copies, restart accumulation.
        # The copies go into buffers kept per source, so a captured frame allocates nothing.
        if source not in self._out:
            self._out[source] = ForceBatch(wp.empty_like(f), wp.empty_like(t), wp.zeros(len(f), dtype=float, device=self.device))
        out = self._out[source]
        wp.launch(k_scale, len(f), [f, t, 1.0 / k], device=self.device)
        wp.copy(out.force, f)
        wp.copy(out.torque, t)
        cols, hits = self._colliders[source], self._hits[source]
        out.added_mass.zero_()  # bodies this fluid does not touch get no added mass
        wp.launch(k_added_mass, cols.count, [hits, float(k), cols.half_extents, cols.body, self.radius, self.spacing,
                                             self.rho0, out.added_mass], device=self.device)
        f.zero_()
        t.zero_()
        hits.zero_()
        self._reactions[source] = (f, t, 0)
        return out

    # -- data out ---------------------------------------------------------------
    def state_arrays(self) -> list:
        return [self._x, self._v, self._e] if self.heat else [self._x, self._v]

    def liquid_field(self):
        """The water as a read-only field for other solvers (hair getting wet; coupling rule mode "field")."""
        from ..coupling.liquid import LiquidField

        if getattr(self, "x", None) is None:
            return None
        return LiquidField(self.grid.id, self.x, self.v, float(self.h), float(self.mass), float(self.rho0))

    def positions(self) -> np.ndarray:
        return self.x.numpy()
