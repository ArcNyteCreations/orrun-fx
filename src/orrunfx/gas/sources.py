# SPDX-License-Identifier: GPL-3.0-or-later
"""Emitters: write smoke, heat, fuel and velocity into the grid from simple shapes.

A shape is a signed distance (sphere or box, posed by a transform so it can ride on a rigid body).
Coverage is smoothed over one voxel, so an emitter moving or resized between frames does not flicker
on voxel boundaries. Moving Perlin noise breaks the emission up.
"""

from __future__ import annotations

import warp as wp

from .grid import GridView, cell_centre, face_centre, voxel_of

from .settings import BOX, CAPSULES, GRID, SPHERE  # noqa: F401  (re-exported)


def field_on(src, device) -> wp.array:
    """The array a source's shape is read from (one number when it has none)."""
    f = src.field
    if f is None:
        return wp.zeros(1, dtype=float, device=device)
    return f.on(("warp", str(device)), lambda data: wp.array(data, dtype=float, device=device))


@wp.func
def grid_sdf(f: wp.array(dtype=float), q: wp.vec3) -> float:
    """Distances over the shape's box (gas/shape.py Field), as gas.slang reads them."""
    n = wp.vec3(f[0], f[1], f[2])
    ax, ay, az = q[0] / f[3] + 0.5 * (n[0] - 1.0), q[1] / f[4] + 0.5 * (n[1] - 1.0), q[2] / f[5] + 0.5 * (n[2] - 1.0)
    cx, cy, cz = wp.clamp(ax, 0.0, n[0] - 1.0), wp.clamp(ay, 0.0, n[1] - 1.0), wp.clamp(az, 0.0, n[2] - 1.0)
    lo = wp.vec3(wp.min(wp.floor(cx), n[0] - 2.0), wp.min(wp.floor(cy), n[1] - 2.0), wp.min(wp.floor(cz), n[2] - 2.0))
    w = wp.vec3(cx - lo[0], cy - lo[1], cz - lo[2])
    nx = int(n[0])
    row = nx * int(n[1])
    o = 8 + int(lo[0]) + nx * int(lo[1]) + row * int(lo[2])
    a = wp.lerp(wp.lerp(f[o], f[o + 1], w[0]), wp.lerp(f[o + nx], f[o + nx + 1], w[0]), w[1])
    k = o + row
    b = wp.lerp(wp.lerp(f[k], f[k + 1], w[0]), wp.lerp(f[k + nx], f[k + nx + 1], w[0]), w[1])
    return wp.lerp(a, b, w[2]) + wp.length(wp.vec3((ax - cx) * f[3], (ay - cy) * f[4], (az - cz) * f[5]))


@wp.func
def capsules_sdf(f: wp.array(dtype=float), p: wp.vec3) -> float:
    d = float(1.0e30)
    for c in range(int(f[0])):
        r = 8 + 8 * c
        a = wp.vec3(f[r], f[r + 1], f[r + 2])
        ab = wp.vec3(f[r + 3] - a[0], f[r + 4] - a[1], f[r + 5] - a[2])
        t = wp.clamp(wp.dot(p - a, ab) / wp.max(wp.dot(ab, ab), 1.0e-12), 0.0, 1.0)
        d = wp.min(d, wp.length(p - a - t * ab) - f[r + 6])
    return d


@wp.func
def in_frame(xf: wp.transform, p: wp.vec3) -> wp.vec3:
    return wp.transform_point(wp.transform_inverse(xf), p)


@wp.func
def shape_sdf(shape: int, xf: wp.transform, size: wp.vec3, p: wp.vec3, field: wp.array(dtype=float)) -> float:
    if shape == 3:
        return capsules_sdf(field, p)
    q = in_frame(xf, p)
    if shape == 0:
        return wp.length(q) - size[0]
    if shape == 2:
        return grid_sdf(field, q)
    d = wp.vec3(wp.abs(q[0]) - size[0], wp.abs(q[1]) - size[1], wp.abs(q[2]) - size[2])
    outside = wp.length(wp.vec3(wp.max(d[0], 0.0), wp.max(d[1], 0.0), wp.max(d[2], 0.0)))
    inside = wp.min(wp.max(d[0], wp.max(d[1], d[2])), 0.0)
    return outside + inside


@wp.func
def coverage(g: GridView, shape: int, xf: wp.transform, size: wp.vec3, p: wp.vec3,
             noise: float, noise_freq: float, seed: int, time: float, field: wp.array(dtype=float)) -> float:
    c = wp.clamp(0.5 - shape_sdf(shape, xf, size, p, field) * g.inv_dx, 0.0, 1.0)
    if c > 0.0 and noise > 0.0:
        state = wp.rand_init(seed)
        q = p * noise_freq + wp.vec3(0.0, 0.0, -1.3 * time * noise_freq)
        nz = 0.5 + 0.5 * wp.noise(state, wp.vec4(q[0], q[1], q[2], 0.7 * time))
        c = c * wp.clamp(1.0 - noise + 2.0 * noise * nz, 0.0, 1.0)
    return c


@wp.kernel
def k_emit_scalar(g: GridView, f: wp.array(dtype=float), shape: int, xf: wp.transform, size: wp.vec3,
                  amount: float, mode: int, dt: float, noise: float, noise_freq: float, seed: int, time: float,
                  field: wp.array(dtype=float)):
    """mode 0 ("max"): f = max(f, amount * coverage); mode 1 ("add"): f += amount * coverage * dt;
    mode 2 ("remove"): f fades to nothing with coverage."""
    n, i, j, k = voxel_of(g, wp.tid())
    c = coverage(g, shape, xf, size, cell_centre(g, i, j, k), noise, noise_freq, seed, time, field)
    if c <= 0.0:
        return
    if mode == 2:
        f[n] = f[n] * (1.0 - c)
    elif mode == 0:
        f[n] = wp.max(f[n], amount * c)
    else:
        f[n] = f[n] + amount * c * dt


@wp.kernel
def k_emit_velocity(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float),
                    shape: int, xf: wp.transform, size: wp.vec3, vel: wp.vec3, spin: wp.vec3,
                    speed: float, fan: float, field: wp.array(dtype=float)):
    """Inside the source the gas takes the source's velocity (its push plus the body's motion and spin)."""
    n, i, j, k = voxel_of(g, wp.tid())
    centre = wp.transform_get_translation(xf)
    for axis in range(3):
        p = face_centre(g, axis, i, j, k)
        c = wp.clamp(0.5 - shape_sdf(shape, xf, size, p, field) * g.inv_dx, 0.0, 1.0)
        if c > 0.0:
            target = vel + wp.cross(spin, p - centre) - g.wind  # stored relative to the wind
            if speed != 0.0:
                q = in_frame(xf, p)
                fanned = wp.vec3(fan * q[0] / wp.max(size[0], 1.0e-6), fan * q[1] / wp.max(size[1], 1.0e-6), 1.0)
                target = target + wp.transform_vector(xf, wp.normalize(fanned)) * speed
            if axis == 0:
                u[n] = wp.lerp(u[n], target[0], c)
            elif axis == 1:
                v[n] = wp.lerp(v[n], target[1], c)
            else:
                w[n] = wp.lerp(w[n], target[2], c)
