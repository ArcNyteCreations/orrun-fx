# SPDX-License-Identifier: GPL-3.0-or-later
"""Fibre solver (phase H2): guide fibres that bend like the material they are made of, hold their groom,
never stretch, and rest on the body without jitter.

One Warp thread runs one fibre, walking its points in order, so a fibre's constraints are solved
root to tip in one pass (Gauss-Seidel along the fibre converges fast for chains) and 20k fibres fill a GPU.
Per substep:

1. predict: gravity, air drag toward the wind, roots move with the skin (the first two points are
   clamped to the follicle's frame, so a fibre leaves the skin at its groomed angle);
2. iterate: style hold (each point pulled toward its groomed place carried by the root's motion, the
   "ghost rest shape" of Augmented Mass-Spring, ICCV 2025), bending, stretch, body contact;
3. a last root-to-tip pass makes every segment exactly its length (follow-the-leader with the
   velocity correction off: it only ever removes energy), then velocities, damping
   and friction on the body.

Bending is a compliant XPBD constraint on the second difference of three points against the groomed
shape's (expressed in a frame carried down the fibre), with compliance l^3 / (E I): the stiffness of
a real rod of the fibre's radius and Young's modulus, so a straight fibre sags like Euler-Bernoulli
says (the gate checks it). Bodies are signed distance grids that move rigidly; the anatomical rig's
deforming body query replaces them when it lands (docs/HAIR.md, H2 and coordination).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from .contact import ContactParams, HairGrid
from .kinds import KINDS
from .strands import Strands

GRAVITY = (0.0, 0.0, -9.81)
AIR_DENSITY = 1.2  # kg/m^3
AIR_VISCOSITY = 1.5e-5  # m^2/s, kinematic, at room temperature
PLATE_CD = 1.2  # drag coefficient of a flat plate face-on (feather vanes, scales)


@wp.func
def _sdf_sample(sdf: wp.array3d(dtype=wp.float32), origin: wp.vec3, voxel: float, p: wp.vec3):
    """Trilinear distance and its gradient (central differences of the trilinear field) at local point p."""
    q = (p - origin) / voxel
    nx = sdf.shape[0]
    ny = sdf.shape[1]
    nz = sdf.shape[2]
    fx = wp.clamp(q[0], 0.0, float(nx - 1) - 1.0e-4)
    fy = wp.clamp(q[1], 0.0, float(ny - 1) - 1.0e-4)
    fz = wp.clamp(q[2], 0.0, float(nz - 1) - 1.0e-4)
    i = int(fx)
    j = int(fy)
    k = int(fz)
    i = wp.min(i, nx - 2)
    j = wp.min(j, ny - 2)
    k = wp.min(k, nz - 2)
    tx = fx - float(i)
    ty = fy - float(j)
    tz = fz - float(k)
    c000 = sdf[i, j, k]
    c100 = sdf[i + 1, j, k]
    c010 = sdf[i, j + 1, k]
    c110 = sdf[i + 1, j + 1, k]
    c001 = sdf[i, j, k + 1]
    c101 = sdf[i + 1, j, k + 1]
    c011 = sdf[i, j + 1, k + 1]
    c111 = sdf[i + 1, j + 1, k + 1]
    c00 = c000 + (c100 - c000) * tx
    c10 = c010 + (c110 - c010) * tx
    c01 = c001 + (c101 - c001) * tx
    c11 = c011 + (c111 - c011) * tx
    c0 = c00 + (c10 - c00) * ty
    c1 = c01 + (c11 - c01) * ty
    d = c0 + (c1 - c0) * tz
    # analytic gradient of the trilinear cell
    gx = ((c100 - c000) * (1.0 - ty) + (c110 - c010) * ty) * (1.0 - tz) + ((c101 - c001) * (1.0 - ty) + (c111 - c011) * ty) * tz
    gy = ((c010 - c000) * (1.0 - tx) + (c110 - c100) * tx) * (1.0 - tz) + ((c011 - c001) * (1.0 - tx) + (c111 - c101) * tx) * tz
    gz = c1 - c0
    g = wp.vec3(gx, gy, gz) / voxel
    # outside the grid: add the distance to the grid (keeps far points from reading the edge as the body)
    out = wp.vec3(q[0] - fx, q[1] - fy, q[2] - fz) * voxel
    return d + wp.length(out), g


@wp.func
def _frame_n(nprev: wp.vec3, c: wp.vec3):
    n = nprev - wp.dot(nprev, c) * c
    ln = wp.length(n)
    if ln < 1.0e-8:
        a = wp.vec3(1.0, 0.0, 0.0)
        if wp.abs(c[0]) > 0.9:
            a = wp.vec3(0.0, 1.0, 0.0)
        n = wp.cross(c, a)
        ln = wp.length(n)
    return n / ln


@wp.kernel
def _substep(
    x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), x_old: wp.array(dtype=wp.vec3),
    corr: wp.array(dtype=wp.vec3), y: wp.array(dtype=wp.vec3), rhs: wp.array(dtype=wp.vec3),
    a0: wp.array(dtype=float), a1: wp.array(dtype=float), a2: wp.array(dtype=float),
    l1: wp.array(dtype=float), l2: wp.array(dtype=float), dg: wp.array(dtype=float),
    x_rest: wp.array(dtype=wp.vec3), rest_len: wp.array(dtype=float), rest_b: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float), radius: wp.array(dtype=float), bend_k: wp.array(dtype=float),
    hold_k: wp.array(dtype=float), root_rest_n: wp.array(dtype=wp.vec3),
    root_pos: wp.array(dtype=wp.vec3), root_rot: wp.array(dtype=wp.quat),
    root_rest_pos: wp.array(dtype=wp.vec3), root_rest_rot: wp.array(dtype=wp.quat),
    n: int, dt: float, gravity: wp.vec3, wind: wp.vec3, drag: float, damping: float, iters: int, dftl: float,
    stretch_k: float, contact_k: float,
    sdf: wp.array3d(dtype=wp.float32), sdf_origin: wp.vec3, sdf_voxel: float, has_body: int,
    body_pos: wp.vec3, body_rot: wp.quat, body_pos_old: wp.vec3, body_rot_old: wp.quat,
    gap: float, friction: float,
    wind_pt: wp.array(dtype=wp.vec3), has_wind_pt: int, air_k0: wp.array(dtype=float), air: float, nu: float,
    vane: wp.array(dtype=float), rest_vn: wp.array(dtype=wp.vec3),
    sleep_on: int, asleep: wp.array(dtype=wp.int32), quiet: wp.array(dtype=float), slept_pos: wp.array(dtype=wp.vec3),
    slept_rot: wp.array(dtype=wp.quat), sleep_speed: float, quiet_time: float, wake_all: int,
    slept_wind: wp.array(dtype=wp.vec3), wind_wake: float,
):
    s = wp.tid()
    base = s * n
    if sleep_on != 0 and asleep[s] != 0:
        # a sleeping fibre stays exactly where it is until its follicle moves or the world around it changes
        moved = wp.length(root_pos[s] - slept_pos[s]) > 1.0e-7 or wp.abs(wp.dot(root_rot[s], slept_rot[s])) < 1.0 - 1.0e-6
        if has_wind_pt != 0 and not moved:  # the gas wind round it changed (a gust, a passing plume)
            for i in range(n):
                if wp.length(wind_pt[base + i] - slept_wind[base + i]) > wind_wake:
                    moved = True
        if wake_all == 0 and not moved:
            return
        asleep[s] = 0
        quiet[s] = 0.0
    R = root_rot[s] * wp.quat_inverse(root_rest_rot[s])
    rp = root_pos[s]
    rrp = root_rest_pos[s]
    inv_body = wp.quat_inverse(body_rot)
    idt2 = 1.0 / (dt * dt)
    # The solve works around the fibre's own root (o), not the world origin: float32 positions of hair far from
    # the origin (a creature across a town) would otherwise lose the sub-micrometre steps a substep makes.
    o = x[base]
    rpl = rp - o
    bpl = body_pos - o
    if air > 0.0 and vane[base + n - 1] > 0.0:
        # a feather's vane (or a scale) faces the air: its normal now, carried down the fibre in the same frame
        # as bending, kept in rhs until the solve needs it
        nprev = wp.quat_rotate(R, root_rest_n[s])
        for i in range(n):
            p = base + i
            c = wp.vec3(0.0)
            if i == 0:
                c = x[p + 1] - x[p]
            elif i == n - 1:
                c = x[p] - x[p - 1]
            else:
                c = x[p + 1] - x[p - 1]
            c = wp.normalize(c)
            nn = _frame_n(nprev, c)
            r = rest_vn[p]
            rhs[p] = wp.normalize(r[0] * c + r[1] * nn + r[2] * wp.cross(c, nn))
            nprev = nn
    for i in range(n):
        p = base + i
        x_old[p] = x[p]
        corr[p] = wp.vec3(0.0)
        if mass[p] == 0.0:  # clamped root points follow the follicle
            x[p] = rpl + wp.quat_rotate(R, x_rest[p] - rrp)
            y[p] = x[p]
        else:
            wa = wind
            if has_wind_pt != 0:  # moving air sampled from a gas solver (hair/air.py)
                wa = wind + wind_pt[p]
            vi = v[p] + dt * (gravity + drag * (wa - v[p]))
            if air > 0.0:
                # real air drag on a thin cylinder: force per length 1/2 rho Cd d |u| u, Cd(Re) from White's fit
                # 1 + 10 Re^(-2/3); taken implicitly, since thin hair in a gust is drag dominated (k dt >> 1)
                # (the drag is taken at the speed after it, by two fixed-point passes, so a falling hair settles
                # at exactly its terminal speed)
                vr = vi - wa
                sp = wp.length(vr)
                for _pass in range(2):
                    re = wp.max(sp * 2.0 * radius[p] / nu, 0.1)
                    ka = air * air_k0[p] * (1.0 + 10.0 * wp.pow(re, -2.0 / 3.0)) * sp
                    sp = wp.length(vr) / (1.0 + dt * ka)
                vi = wa + vr / (1.0 + dt * ka)
                if vane[p] > 0.0:
                    # flat-plate drag on the vane, square to it: 1/2 rho Cd W |u_n| u_n, solved exactly
                    # (the quadratic q |u'|^2 + |u'| = |u_n|)
                    nv = rhs[p]
                    un = wp.dot(vi - wa, nv)
                    q = dt * air * vane[p]
                    au = (wp.sqrt(1.0 + 4.0 * q * wp.abs(un)) - 1.0) / (2.0 * q)
                    vi = vi - (un - wp.sign(un) * au) * nv
            y[p] = (x[p] - o) + dt * vi
            x[p] = y[p]
    for it in range(iters):
        # -- assemble one fibre's banded system (the same matrix for x, y and z)
        for i in range(n):
            p = base + i
            mi = mass[p] * idt2
            a0[p] = mi
            a1[p] = 0.0
            a2[p] = 0.0
            rhs[p] = mi * y[p]
            kh = hold_k[p]
            if kh > 0.0:  # style hold toward the groomed place carried by the root
                a0[p] = a0[p] + kh
                rhs[p] = rhs[p] + kh * (rpl + wp.quat_rotate(R, x_rest[p] - rrp))
        nprev = wp.quat_rotate(R, root_rest_n[s])
        for i in range(1, n - 1):  # bending: stencil (1, -2, 1) toward the groomed second difference
            p = base + i
            c = wp.normalize(x[p + 1] - x[p - 1])
            nn = _frame_n(nprev, c)
            b = wp.cross(c, nn)
            rb = rest_b[p]
            t = rb[0] * c + rb[1] * nn + rb[2] * b
            w = bend_k[p]
            a0[p - 1] = a0[p - 1] + w
            a0[p] = a0[p] + 4.0 * w
            a0[p + 1] = a0[p + 1] + w
            a1[p - 1] = a1[p - 1] - 2.0 * w
            a1[p] = a1[p] - 2.0 * w
            a2[p - 1] = a2[p - 1] + w
            rhs[p - 1] = rhs[p - 1] + w * t
            rhs[p] = rhs[p] - 2.0 * w * t
            rhs[p + 1] = rhs[p + 1] + w * t
            nprev = nn
        for i in range(n - 1):  # stretch: each segment toward its rest length along its current direction
            p = base + i
            d = x[p + 1] - x[p]
            L = wp.length(d)
            dd = wp.vec3(0.0)
            if L > 1.0e-12:
                dd = d / L
            w = stretch_k * (mass[p] + mass[p + 1] + 1.0e-12) * idt2
            a0[p] = a0[p] + w
            a0[p + 1] = a0[p + 1] + w
            a1[p] = a1[p] - w
            rhs[p] = rhs[p] - w * rest_len[p] * dd
            rhs[p + 1] = rhs[p + 1] + w * rest_len[p] * dd
        if has_body != 0:  # contact: a stiff pull to just outside the body
            for i in range(n):
                p = base + i
                if mass[p] > 0.0:
                    lp = wp.quat_rotate(inv_body, x[p] - bpl)
                    dist, gr = _sdf_sample(sdf, sdf_origin, sdf_voxel, lp)
                    m = radius[p] + gap
                    gl = wp.length(gr)
                    if dist < m and gl > 1.0e-6:
                        w = contact_k * mass[p] * idt2
                        a0[p] = a0[p] + w
                        rhs[p] = rhs[p] + w * (x[p] + wp.quat_rotate(body_rot, gr / gl) * (m - dist))
        # clamped points: identity rows, their couplings moved to the right-hand side
        for i in range(n):
            p = base + i
            if mass[p] == 0.0:
                if i >= 1:
                    rhs[p - 1] = rhs[p - 1] - a1[p - 1] * x[p]
                    a1[p - 1] = 0.0
                if i >= 2:
                    rhs[p - 2] = rhs[p - 2] - a2[p - 2] * x[p]
                    a2[p - 2] = 0.0
                if i + 1 < n:
                    rhs[p + 1] = rhs[p + 1] - a1[p] * x[p]
                    a1[p] = 0.0
                if i + 2 < n:
                    rhs[p + 2] = rhs[p + 2] - a2[p] * x[p]
                    a2[p] = 0.0
                a0[p] = 1.0
                rhs[p] = x[p]
        # banded L D L^T solve (bandwidth 2), root to tip and back
        for i in range(n):
            p = base + i
            piv = a0[p]
            if i >= 1:
                piv = piv - l1[p - 1] * l1[p - 1] * dg[p - 1]
            if i >= 2:
                piv = piv - l2[p - 2] * l2[p - 2] * dg[p - 2]
            dg[p] = piv
            u = a1[p]
            if i >= 1:
                u = u - l2[p - 1] * l1[p - 1] * dg[p - 1]
            l1[p] = u / piv
            l2[p] = a2[p] / piv
        for i in range(n):
            p = base + i
            z = rhs[p]
            if i >= 1:
                z = z - l1[p - 1] * rhs[p - 1]
            if i >= 2:
                z = z - l2[p - 2] * rhs[p - 2]
            rhs[p] = z
        for i in range(n):
            p = base + i
            rhs[p] = rhs[p] / dg[p]
        for k in range(n):
            i = n - 1 - k
            p = base + i
            z = rhs[p]
            if i + 1 < n:
                z = z - l1[p] * x[p + 1]
            if i + 2 < n:
                z = z - l2[p] * x[p + 2]
            if mass[p] > 0.0:
                x[p] = z
    # contact, exactly: nothing ends inside the body
    if has_body != 0:
        for i in range(n):
            p = base + i
            if mass[p] > 0.0:
                lp = wp.quat_rotate(inv_body, x[p] - bpl)
                dist, gr = _sdf_sample(sdf, sdf_origin, sdf_voxel, lp)
                m = radius[p] + gap
                gl = wp.length(gr)
                if dist < m and gl > 1.0e-6:
                    x[p] = x[p] + wp.quat_rotate(body_rot, gr / gl) * (m - dist)
    # exact lengths: follow the leader, root to tip
    for i in range(n - 1):
        p = base + i
        if mass[p + 1] > 0.0:
            d = x[p + 1] - x[p]
            L = wp.length(d)
            if L > 1.0e-12:
                t = x[p] + d / L * rest_len[p]
                corr[p + 1] = t - x[p + 1]
                x[p + 1] = t
    for i in range(n):
        p = base + i
        if mass[p] > 0.0:
            vi = (x[p] - (x_old[p] - o)) / dt
            if i + 1 < n:
                vi = vi - dftl * corr[p + 1] / dt
            vi = vi * wp.max(0.0, 1.0 - damping * dt)
            if has_body != 0 and friction > 0.0:
                lp = wp.quat_rotate(inv_body, x[p] - bpl)
                dist, gr = _sdf_sample(sdf, sdf_origin, sdf_voxel, lp)
                if dist < radius[p] + 2.0 * gap:
                    gl = wp.length(gr)
                    if gl > 1.0e-6:
                        nw = wp.quat_rotate(body_rot, gr / gl)
                        prev = (body_pos_old - o) + wp.quat_rotate(body_rot_old, lp)  # the body point's last place
                        vb = (x[p] - prev) / dt
                        rel = vi - vb
                        vn = wp.dot(rel, nw)
                        vt = rel - vn * nw
                        vi = vb + wp.max(vn, 0.0) * nw + vt * (1.0 - friction)
            v[p] = vi
        else:
            v[p] = (x[p] - (x_old[p] - o)) / dt
        x[p] = x[p] + o
    if sleep_on != 0:  # still for quiet_time (root included): fall asleep (docs/SPARSE_SOLVERS.md)
        fastest = float(0.0)
        for i in range(n):
            fastest = wp.max(fastest, wp.length(v[base + i]))
        if fastest < sleep_speed:
            quiet[s] = quiet[s] + dt
        else:
            quiet[s] = 0.0
        if quiet[s] >= quiet_time:
            asleep[s] = 1
            slept_pos[s] = root_pos[s]
            slept_rot[s] = root_rot[s]
            for i in range(n):
                v[base + i] = wp.vec3(0.0)
                if has_wind_pt != 0:
                    slept_wind[base + i] = wind_pt[base + i]


@wp.kernel
def _wake_pushed(v: wp.array(dtype=wp.vec3), n: int, sleep_speed: float, asleep: wp.array(dtype=wp.int32),
                 quiet: wp.array(dtype=float)):
    """A sleeper that something outside the fibre solve set moving (hair touching hair, cloth over it) wakes."""
    s = wp.tid()
    if asleep[s] == 0:
        return
    for i in range(n):
        if wp.length(v[s * n + i]) > sleep_speed:
            asleep[s] = 0
            quiet[s] = 0.0
            return


@dataclass
class SdfGrid:
    """A body's signed distance on a grid in the body's own frame (it moves rigidly with body_pos/body_rot)."""

    values: np.ndarray  # (nx, ny, nz) float32
    origin: np.ndarray  # (3,)
    voxel: float

    @classmethod
    def from_surface(cls, surface, lo, hi, voxel: float) -> SdfGrid:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        # int64: numpy 1.x on Windows makes `int` 32 bits, where 20001**3 wrapped round under the limit and the
        # grid then asked for 58 TiB (Windows Python 3.12 job, 2026-12-20)
        dims = np.maximum(np.ceil((hi - lo) / voxel).astype(np.int64) + 1, 2)
        if int(dims[0]) * int(dims[1]) * int(dims[2]) > 64_000_000:
            raise ValueError(f"a {dims[0]}x{dims[1]}x{dims[2]} grid is too big; use a coarser voxel")
        axes = [lo[k] + voxel * np.arange(dims[k]) for k in range(3)]
        P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        d = np.concatenate([surface.query(P[s:s + 500_000])[0] for s in range(0, len(P), 500_000)])
        return cls(d.reshape(tuple(dims)).astype(np.float32), lo, float(voxel))

    def sample(self, p: np.ndarray) -> np.ndarray:
        """Trilinear distance at local points (numpy, for tests and gates)."""
        from scipy.ndimage import map_coordinates

        q = ((np.asarray(p, float) - self.origin) / self.voxel).T
        return map_coordinates(self.values.astype(np.float64), q, order=1, mode="nearest")


def _quat_from_frame(t: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Quaternions (x, y, z, w; Warp's order) of frames with columns (t, n, t x n)."""
    from scipy.spatial.transform import Rotation

    b = np.cross(t, n)
    M = np.stack([t, n, b], -1)
    return Rotation.from_matrix(M).as_quat()


@dataclass
class FibreParams:
    gravity: tuple = GRAVITY
    wind: tuple = (0.0, 0.0, 0.0)
    drag: float = 2.0  # 1/s, air drag toward the wind
    damping: float = 1.0  # 1/s
    hold: float = 1.0  # 0..1 how strongly a fibre keeps its groom (0 = pure physics)
    hold_hz: float = 6.0  # the style hold's spring rate at the root (falls toward the tip)
    substeps: int = 8  # per frame
    iterations: int = 4  # banded solves per substep (bending and hold are exact per solve; stretch and contact converge)
    stretch: float = 30.0  # stretch stiffness relative to inertia (the last pass makes lengths exact; stiffer
    # costs float32 accuracy in the banded solve)
    contact: float = 200.0
    friction: float = 0.3
    gap: float = 0.3e-3  # m kept between a fibre and the skin (plus its radius)
    dftl: float = 0.0  # Mueller's follow-the-leader velocity correction; it biases resting fibres (jitter), so off
    youngs_scale: float = 1.0  # multiply every kind's Young's modulus (art direction)
    hair_contact: ContactParams | None = None  # hair touching hair (grid volume and friction); None = off
    air: float = 0.0  # real air drag from each fibre's thickness and density (1 = real air, 0 = off; ``drag``
    # is the older art-directed pull, used by the Fibre Solver node)
    # still fibres sleep (skip their solve) until their root, the body, gravity or wind moves
    # (docs/SPARSE_SOLVERS.md). Off here so older Fibre Solver nodes (version 1) stay exactly as they were.
    sleep: bool = False
    sleep_speed: float = 1.0e-3  # m/s: every point slower than this counts as still
    wind_wake: float = 0.05  # m/s: a sleeper wakes when the gas wind at any of its points changes by more
    quiet_time: float = 0.5  # s still before a fibre sleeps


class FibreSolver:
    """Simulates fibres (a ``Strands`` with the same point count per fibre). Roots follow ``set_roots``;
    the body follows ``set_body``."""

    def __init__(self, strands: Strands, params: FibreParams | None = None, body: SdfGrid | None = None,
                 device: str | None = None):
        self.p = params or FibreParams()
        n = strands.uniform()
        if n is None or n < 3:
            raise ValueError("the fibre solver needs every fibre to have the same number of points (at least 3)")
        self.n, self.S = n, len(strands)
        self.device = device or ("cuda" if wp.get_cuda_device_count() else "cpu")
        P = strands.grid().astype(np.float64)
        seg = np.linalg.norm(P[:, 1:] - P[:, :-1], axis=2)  # (S, n-1)
        rad = strands.width.reshape(self.S, n).astype(np.float64)
        dens = np.array([KINDS[k].density if k in KINDS else 1300.0 for k in strands.kind])
        E = np.array([KINDS[k].youngs if k in KINDS else 3.5e9 for k in strands.kind]) * self.p.youngs_scale
        vor = np.zeros((self.S, n))  # length each point stands for
        vor[:, :-1] += seg / 2
        vor[:, 1:] += seg / 2
        area = np.pi * rad**2
        mass = dens[:, None] * area * vor
        mass[:, :2] = 0.0  # clamped root: the follicle and the first point keep the follicle's angle (0 = clamped)
        EI = E[:, None] * np.pi * rad**4 / 4
        lmean = np.zeros((self.S, n))
        lmean[:, 1:-1] = (seg[:, :-1] + seg[:, 1:]) / 2
        bend = np.where(lmean > 0, EI / np.maximum(lmean, 1e-30) ** 3, 0.0)  # 1 / compliance
        u = np.linspace(0.0, 1.0, n)[None, :]
        hold = self.p.hold * mass * (2 * np.pi * self.p.hold_hz) ** 2 * ((1 - u) ** 2 + 0.05)
        # root frames: tangent of the first segment and the skin normal square to it
        t0 = P[:, 1] - P[:, 0]
        t0 /= np.linalg.norm(t0, axis=1, keepdims=True)
        n0 = strands.normal.reshape(self.S, n, 3)[:, 0].astype(np.float64)
        n0 = n0 - np.einsum("sd,sd->s", n0, t0)[:, None] * t0
        bad = np.linalg.norm(n0, axis=1) < 1e-6
        n0[bad] = np.cross(t0[bad], [0.0, 0.0, 1.0]) + 1e-3
        n0 /= np.linalg.norm(n0, axis=1, keepdims=True)
        q0 = _quat_from_frame(t0, n0)
        rest_b = self._rest_bend(P, n0)
        f = wp.float32
        d = self.device
        self.x = wp.array(P.reshape(-1, 3), dtype=wp.vec3, device=d)
        self.v = wp.zeros(self.S * n, dtype=wp.vec3, device=d)
        self._x_old = wp.zeros_like(self.v)
        self._corr = wp.zeros_like(self.v)
        self._y = wp.zeros_like(self.v)
        self._rhs = wp.zeros_like(self.v)
        self._bands = [wp.zeros(self.S * n, dtype=f, device=d) for _ in range(6)]  # a0 a1 a2 l1 l2 D
        self.x_rest = wp.array(P.reshape(-1, 3), dtype=wp.vec3, device=d)
        rl = np.zeros((self.S, n))
        rl[:, :-1] = seg
        self.rest_len = wp.array(rl.ravel(), dtype=f, device=d)
        self.rest_b = wp.array(rest_b.reshape(-1, 3), dtype=wp.vec3, device=d)
        self.mass = wp.array(mass.ravel(), dtype=f, device=d)
        self.radius = wp.array(rad.ravel(), dtype=f, device=d)
        self.bend_k = wp.array(bend.ravel(), dtype=f, device=d)
        self.hold_k = wp.array(hold.ravel(), dtype=f, device=d)
        self.root_rest_n = wp.array(n0, dtype=wp.vec3, device=d)
        self.root_rest_pos = wp.array(P[:, 0], dtype=wp.vec3, device=d)
        self.root_rest_rot = wp.array(q0, dtype=wp.quat, device=d)
        self.root_pos = wp.array(P[:, 0], dtype=wp.vec3, device=d)
        self.root_rot = wp.array(q0, dtype=wp.quat, device=d)
        self._root_q0 = q0
        self._P0 = P
        self._n0 = n0
        self._rest_P = P
        self._rest_N = strands.normal.reshape(self.S, n, 3).astype(np.float64)
        self.body = body
        if body is not None:
            self._sdf = wp.array(body.values, dtype=wp.float32, device=d)
        else:
            self._sdf = wp.zeros((2, 2, 2), dtype=wp.float32, device=d)
        self.body_pos = np.zeros(3)
        self.body_rot = np.array([0.0, 0.0, 0.0, 1.0])
        self._body_old = (self.body_pos.copy(), self.body_rot.copy())
        self.time = 0.0
        # real air drag: acceleration per unit relative speed and Cd is 2 rho_air / (pi rho_fibre d)
        self._dens = dens
        k0 = 2.0 * AIR_DENSITY / (np.pi * dens[:, None] * np.maximum(2.0 * rad, 1e-7))
        self._air_k0 = wp.array(np.broadcast_to(k0, (self.S, n)).ravel(), dtype=f, device=d)
        self._wind_pt = wp.zeros(self.S * n, dtype=wp.vec3, device=d)
        self._slept_wind = wp.zeros(self.S * n, dtype=wp.vec3, device=d)
        # flat fibres (feather vanes, scales): plate drag per unit face-on speed squared, 1/2 rho Cd W len / mass
        from .usd import ribbon_scale

        W = np.array([KINDS[k].width if k in KINDS and KINDS[k].section != "round" else 0.0
                      for k in strands.kind]) * ribbon_scale(strands)
        vane = np.where(mass > 0, 0.5 * AIR_DENSITY * PLATE_CD * W[:, None] * vor / np.maximum(mass, 1e-30), 0.0)
        self._flat = W > 0
        self._vane = wp.array(vane.ravel(), dtype=f, device=d)
        self._rest_vn = wp.array(self._vane_frame(P, self._rest_N, n0).reshape(-1, 3), dtype=wp.vec3, device=d)
        self.air_field = None  # a gas solver's moving air (gas.coupling.GasField), set by set_air_field
        self.cloth = None  # a cloth mesh the fibres stay clear of (hair/cloth_contact.ClothContact)
        self.heat = None  # fibre temperature and char in hot gas (hair/heat.Heat), made on the first hot field
        self.liquid = None  # water the fibres get wet in (coupling.liquid.LiquidField), set by set_liquid_field
        self.wet = None  # per point wetness (hair/wet.Wet), made when water first comes
        self.dry_time = 1200.0  # s for wet hair to dry in air
        hc = self.p.hair_contact
        self.grid = HairGrid(hc, self.mass, rad.ravel(), seg, d) if hc is not None and hc.on else None
        if self.grid is not None:
            self.grid.measure(self.x)
        self.asleep = wp.zeros(self.S, dtype=wp.int32, device=d)
        self.quiet = wp.zeros(self.S, dtype=f, device=d)
        self._slept_pos = wp.zeros(self.S, dtype=wp.vec3, device=d)
        self._slept_rot = wp.zeros(self.S, dtype=wp.quat, device=d)
        self._world = None  # (gravity, wind) last stepped with

    @staticmethod
    def _rest_bend(P: np.ndarray, n0: np.ndarray) -> np.ndarray:
        """Each joint's groomed second difference in the frame the kernel carries down the fibre."""
        S, n, _ = P.shape
        out = np.zeros((S, n, 3))
        nprev = n0.copy()
        for i in range(1, n - 1):
            c = P[:, i + 1] - P[:, i - 1]
            c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
            nn = nprev - np.einsum("sd,sd->s", nprev, c)[:, None] * c
            ln = np.linalg.norm(nn, axis=1, keepdims=True)
            nn = np.where(ln > 1e-8, nn / np.maximum(ln, 1e-12), np.cross(c, [1.0, 0.0, 0.0]))
            nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
            b = np.cross(c, nn)
            dd = P[:, i - 1] - 2 * P[:, i] + P[:, i + 1]
            out[:, i] = np.stack([np.einsum("sd,sd->s", dd, c), np.einsum("sd,sd->s", dd, nn),
                                  np.einsum("sd,sd->s", dd, b)], 1)
            nprev = nn
        return out

    @staticmethod
    def _vane_frame(P: np.ndarray, N: np.ndarray, n0: np.ndarray) -> np.ndarray:
        """Each point's ribbon normal in the frame the kernel carries down the fibre (tangent, carried normal,
        binormal), so the vane's normal can be rebuilt from the fibre's current shape."""
        S, n, _ = P.shape
        out = np.zeros((S, n, 3))
        nprev = n0.copy()
        for i in range(n):
            c = P[:, min(i + 1, n - 1)] - P[:, max(i - 1, 0)]
            c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
            nn = nprev - np.einsum("sd,sd->s", nprev, c)[:, None] * c
            ln = np.linalg.norm(nn, axis=1, keepdims=True)
            nn = np.where(ln > 1e-8, nn / np.maximum(ln, 1e-12), np.cross(c, [1.0, 0.0, 0.0]))
            nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
            b = np.cross(c, nn)
            out[:, i] = np.stack([np.einsum("sd,sd->s", N[:, i], c), np.einsum("sd,sd->s", N[:, i], nn),
                                  np.einsum("sd,sd->s", N[:, i], b)], 1)
            nprev = nn
        return out

    # -- driving --------------------------------------------------------------------------------------
    def set_rest(self, points: np.ndarray, normals: np.ndarray | None = None) -> None:
        """A new rest ("ghost") shape in groom space, (S, n, 3): bending and hold pull toward it and the two root
        points follow it, so the fibre gets there by physics (raising, curling: hair/actuate.py). Segment
        lengths must stay as groomed. ``normals`` are the rest shape's ribbon normals, for ``strands``."""
        P = np.asarray(points, np.float64).reshape(self.S, self.n, 3)
        self.x_rest.assign(P.reshape(-1, 3).astype(np.float32))
        self.rest_b.assign(self._rest_bend(P, self._n0).reshape(-1, 3).astype(np.float32))
        self._rest_P = P
        if normals is not None:
            self._rest_N = np.asarray(normals, np.float64).reshape(self.S, self.n, 3)
        if self._flat.any():
            self._rest_vn.assign(self._vane_frame(P, self._rest_N, self._n0).reshape(-1, 3).astype(np.float32))

    def set_roots(self, positions: np.ndarray, rotations: np.ndarray | None = None) -> None:
        """Where each follicle is now, and how its frame has turned since the groom (quaternions x, y, z, w
        applied on top of the groomed frame; None keeps the groomed turn)."""
        self.root_pos.assign(np.asarray(positions, np.float32))
        if rotations is not None:
            from scipy.spatial.transform import Rotation

            q = (Rotation.from_quat(np.asarray(rotations)) * Rotation.from_quat(self._root_q0)).as_quat()
            self.root_rot.assign(q.astype(np.float32))

    def move_rigidly(self, pos, rot_xyzw) -> None:
        """Move the whole groom's roots and the body together (a head turning): rest-space points are
        mapped by x -> rot * x + pos."""
        from scipy.spatial.transform import Rotation

        r = Rotation.from_quat(rot_xyzw)
        self.set_roots(r.apply(self._P0[:, 0]) + np.asarray(pos), np.tile(rot_xyzw, (self.S, 1)))
        self.set_body(pos, rot_xyzw)

    def set_body(self, pos, rot_xyzw) -> None:
        self.body_pos = np.asarray(pos, float)
        self.body_rot = np.asarray(rot_xyzw, float)

    def set_air_field(self, field) -> None:
        """Feel a gas solver's moving air (smoke, a blast, wind in a gas domain): a ``gas.coupling.GasField``
        on this solver's device, or None for still air (plus ``params.wind``)."""
        self.air_field = field

    def set_liquid_field(self, liquid) -> None:
        """Get wet in a particle liquid (``coupling.liquid.LiquidField``), or None out of it (wet hair dries)."""
        self.liquid = liquid
        if liquid is not None and self.wet is None:
            from .wet import Wet

            self.wet = Wet(self, self._dens, self._P0[:, 0], self.dry_time)
        if self.wet is not None:
            self.wet.dry_time = float(self.dry_time)

    def step(self, dt: float) -> None:
        """Advance ``dt`` seconds in ``substeps`` substeps."""
        p = self.p
        h = dt / p.substeps
        b = self.body
        world = (tuple(p.gravity), tuple(p.wind), float(p.air))
        wake_world = int(self._world is not None and world != self._world)
        self._world = world
        field = self.air_field
        for _ in range(p.substeps):
            sleep_on = (p.sleep and self.heat is None
                        and self.wet is None)
            body_moved = int(b is not None and (not np.array_equal(self.body_pos, self._body_old[0])
                                                or not np.array_equal(self.body_rot, self._body_old[1])))
            if field is not None:
                from .air import sample_wind

                sample_wind(field, self.x, self._wind_pt)
                if getattr(field, "temperature", None) is not None:  # singeing (hair/heat.py)
                    if self.heat is None:
                        from .heat import Heat

                        self.heat = Heat(self, self._dens)
                    self.heat.step(field, self, h)
            if self.wet is not None:  # wet hair (hair/wet.py): soak, buoyancy and drag under water, drying
                self.wet.soak(self.liquid, self, h)
            wp.launch(_substep, dim=self.S, device=self.device, inputs=[
                self.x, self.v, self._x_old, self._corr, self._y, self._rhs, *self._bands,
                self.x_rest, self.rest_len, self.rest_b, self.mass, self.radius, self.bend_k,
                self.hold_k, self.root_rest_n, self.root_pos, self.root_rot, self.root_rest_pos,
                self.root_rest_rot, self.n, float(h), wp.vec3(*p.gravity), wp.vec3(*p.wind), float(p.drag),
                float(p.damping), int(p.iterations), float(p.dftl), float(p.stretch), float(p.contact), self._sdf,
                wp.vec3(*(b.origin if b is not None else (0.0, 0.0, 0.0))), float(b.voxel if b is not None else 1.0),
                int(b is not None), wp.vec3(*self.body_pos), wp.quat(*self.body_rot),
                wp.vec3(*self._body_old[0]), wp.quat(*self._body_old[1]), float(p.gap), float(p.friction),
                self._wind_pt, int(field is not None), self._air_k0, float(p.air), AIR_VISCOSITY, self._vane,
                self._rest_vn,
                # sleepers wake on a changed gas wind (in the kernel) and when hair or cloth pushes them (below);
                # no sleep while fibres singe (heat changes their rest shape)
                int(sleep_on), self.asleep, self.quiet, self._slept_pos,
                self._slept_rot, float(p.sleep_speed), float(p.quiet_time), int(wake_world or body_moved),
                self._slept_wind, float(p.wind_wake)])
            wake_world = 0
            self._body_old = (self.body_pos.copy(), self.body_rot.copy())
            if self.grid is not None:
                self.grid.apply(self.x, self.v, h)
            if self.cloth is not None:  # cloth over hair (hair/cloth_contact.py), after hair touching hair
                self.cloth.apply(self.x, self._x_old, self.v, self.mass, self.radius, h)
            if self.wet is not None:  # water bridges pull wet neighbours together
                self.wet.clump(self, h)
            if sleep_on and (self.grid is not None or self.cloth is not None):
                wp.launch(_wake_pushed, self.S, [self.v, self.n, float(p.sleep_speed), self.asleep, self.quiet],
                          device=self.device)
        if self.heat is not None:
            self.heat.shrivel(self)
        if self.wet is not None:
            self.wet.carry(self)
        self.time += dt

    def sleeping(self) -> int:
        """How many fibres sleep now."""
        return int(self.asleep.numpy().sum())

    def points(self) -> np.ndarray:
        """Current positions (S, n, 3)."""
        return self.x.numpy().reshape(self.S, self.n, 3).astype(np.float64)

    def velocities(self) -> np.ndarray:
        return self.v.numpy().reshape(self.S, self.n, 3).astype(np.float64)

    def strands(self, like: Strands, transport: bool = False) -> Strands:
        """The fibres now, as a copy of ``like`` with new points. ``transport`` also turns each point's ribbon
        normal with the fibre (the follicle's turn, then the smallest turn from the rest tangent to the current
        one), so a feather vane stays flat on its rachis; otherwise the normals are ``like``'s."""
        normal = self.normals().reshape(-1, 3).astype(np.float32) if transport else like.normal
        return Strands(self.x.numpy().astype(np.float32), like.counts, like.width, normal, like.kind,
                       like.root_tri, like.root_uvw, like.ids, dict(like.prim_extra), dict(like.point_extra))

    def normals(self) -> np.ndarray:
        """Rest normals carried along with the current shape (S, n, 3), unit and square to the tangent."""
        from scipy.spatial.transform import Rotation

        def tangents(X):
            T = np.zeros_like(X)
            T[:, :-1] = X[:, 1:] - X[:, :-1]
            T[:, -1] = T[:, -2]
            return T / np.maximum(np.linalg.norm(T, axis=2, keepdims=True), 1e-12)

        R = Rotation.from_quat(self.root_rot.numpy().astype(np.float64)) * \
            Rotation.from_quat(self.root_rest_rot.numpy().astype(np.float64)).inv()
        M = R.as_matrix()  # (S, 3, 3)
        Tr = np.einsum("sij,snj->sni", M, tangents(self._rest_P))
        Nr = np.einsum("sij,snj->sni", M, self._rest_N)
        Tc = tangents(self.points())
        v = np.cross(Tr, Tc)
        c = np.sum(Tr * Tc, 2, keepdims=True)
        # smallest rotation taking Tr to Tc, applied to Nr (Rodrigues with an unnormalised axis)
        N = Nr + np.cross(v, Nr) + np.cross(v, np.cross(v, Nr)) / np.maximum(1.0 + c, 1e-6)
        N -= np.sum(N * Tc, 2, keepdims=True) * Tc
        return N / np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-12)

    def energy(self) -> float:
        """Kinetic + gravity + bending energy (J), for the no-energy-gain check."""
        m = self.mass.numpy().reshape(self.S, self.n).astype(np.float64)
        X, V = self.points(), self.velocities()
        g = np.asarray(self.p.gravity)
        ke = 0.5 * (m * (V**2).sum(-1)).sum()
        pe = -(m * (X @ g)).sum()
        kb = self.bend_k.numpy().reshape(self.S, self.n).astype(np.float64)
        d2 = X[:, :-2] - 2 * X[:, 1:-1] + X[:, 2:]
        rb = self.rest_b.numpy().reshape(self.S, self.n, 3)[:, 1:-1]
        straight = np.abs(rb).max() < 1e-12  # exact for a straight rest shape
        be = 0.0
        if straight:
            be = 0.5 * (kb[:, 1:-1] * (d2**2).sum(-1)).sum()
        return float(ke + pe + be)
