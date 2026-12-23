# SPDX-License-Identifier: GPL-3.0-or-later
"""The fibre solver on Warp (hair/solver.py has the method): used where there is no Vulkan device for the sims, and by
the tests as the reference for solver_slang.py."""

from __future__ import annotations

import numpy as np
import warp as wp

from .air import sample_wind
from .contact import HairGrid
from .heat import Heat
from ..coupling.forces import kick
from .solver import AIR_VISCOSITY, WHO, FibreSolver

_TYPES = {0: wp.int32, 1: wp.float32, 3: wp.vec3, 4: wp.quat}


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


class WarpFibreSolver(FibreSolver):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self._bands = [self._zeros(self.S * self.n, 1) for _ in range(6)]  # a0 a1 a2 l1 l2 D

    def _arr(self, data, width: int):
        return wp.array(np.asarray(data), dtype=_TYPES[width], device=self.device)

    def _grid3(self, values):
        return wp.array(values, dtype=wp.float32, device=self.device)

    def _make_grid(self, params, radius, seg):
        return HairGrid(params, self.mass, radius.ravel(), seg, self.device)

    def _make_wet(self):
        from .wet import Wet

        return Wet(self, self._dens, self._P0[:, 0], self.dry_time)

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
                        and self.wet is None and not self._pushed())
            body_moved = int(b is not None and (not np.array_equal(self.body_pos, self._body_old[0])
                                                or not np.array_equal(self.body_rot, self._body_old[1])))
            if field is not None:
                sample_wind(field, self.x, self._wind_pt)
                if getattr(field, "temperature", None) is not None:  # singeing (hair/heat.py)
                    if self.heat is None:
                        self.heat = Heat(self, self._dens)
                    self.heat.step(field, self, h)
            if self.air_forces is not None:
                here = self._force_wind(self.x.numpy())
                self._wind_pt.assign(here if field is None else here + self._wind_pt.numpy())
                if self._pushed():
                    x, v = self.x.numpy(), self.v.numpy()
                    self.v.assign(kick(v, self.air_forces.act(x, v, WHO, self.force_row), h).astype(np.float32))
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
                self._wind_pt, int(field is not None or self.air_forces is not None), self._air_k0, float(p.air), AIR_VISCOSITY, self._vane,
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
