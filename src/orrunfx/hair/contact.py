# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair touching hair (hair H7a): volume and friction on a grid, between solver substeps.

Fibres are too many and too thin to collide pair by pair. Hair-on-hair contact is a crowd effect, so it is
done on a grid laid over the groom (the classic volumetric approach of Petrovic et al. 2005 and McAdams et al.
2009, used here as background; nothing is copied):

1. every point spreads its mass, momentum and hair volume onto the eight cells around it (trilinear);
2. **friction**: each point's velocity moves toward the grid's local velocity by ``friction`` (0..1). Fibres
   moving together stay together, so clumps keep together and a mane swings as a mass. Grid friction
   conserves momentum exactly: what one point loses, its neighbours gain;
3. **volume**: each point remembers how packed hair was around it in the groom. Where hair is now packed more
   than that, by more than ``squash`` (0.25 = a quarter denser), points are pushed down the gradient of the
   excess. Hair keeps its body and does not collapse into a sheet on the skin. Packing is measured against the
   groom, not as an absolute fill, because guides stand for many render hairs each.

The pass changes velocities only; the next substep's solve moves the points, so lengths, bending and body
contact stay exact.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp


@dataclass
class ContactParams:
    friction: float = 0.0  # 0..1 per substep, toward the grid velocity (0 = off)
    volume: float = 0.0  # 1/s^2 push per unit of excess fill (0 = off)
    squash: float = 0.25  # how much denser than groomed hair may pack before it pushes back
    cell: float = 0.0  # m; 0 = four times the mean segment length

    @property
    def on(self) -> bool:
        return self.friction > 0.0 or self.volume > 0.0


@wp.func
def _cell_weights(p: wp.vec3, origin: wp.vec3, h: float):
    g = (p - origin) / h
    i = int(wp.floor(g[0]))
    j = int(wp.floor(g[1]))
    k = int(wp.floor(g[2]))
    f = wp.vec3(g[0] - float(i), g[1] - float(j), g[2] - float(k))
    return i, j, k, f


@wp.kernel
def _scatter(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), mass: wp.array(dtype=float),
             vol: wp.array(dtype=float), origin: wp.vec3, h: float,
             gm: wp.array3d(dtype=float), gmv: wp.array3d(dtype=wp.vec3), gvol: wp.array3d(dtype=float)):
    p = wp.tid()
    m = mass[p]
    if m == 0.0:
        return
    i, j, k, f = _cell_weights(x[p], origin, h)
    nx, ny, nz = gm.shape[0], gm.shape[1], gm.shape[2]
    for a in range(2):
        for b in range(2):
            for c in range(2):
                ii, jj, kk = i + a, j + b, k + c
                if ii >= 0 and jj >= 0 and kk >= 0 and ii < nx and jj < ny and kk < nz:
                    wx = wp.where(a == 1, f[0], 1.0 - f[0])
                    wy = wp.where(b == 1, f[1], 1.0 - f[1])
                    wz = wp.where(c == 1, f[2], 1.0 - f[2])
                    w = wx * wy * wz
                    wp.atomic_add(gm, ii, jj, kk, w * m)
                    wp.atomic_add(gmv, ii, jj, kk, w * m * v[p])
                    wp.atomic_add(gvol, ii, jj, kk, w * vol[p])


@wp.kernel
def _point_excess(x: wp.array(dtype=wp.vec3), mass: wp.array(dtype=float), origin: wp.vec3, h: float,
                  gvol: wp.array3d(dtype=float), rho0: wp.array(dtype=float), squash: float,
                  gex: wp.array3d(dtype=float), gw: wp.array3d(dtype=float), ratio: wp.array(dtype=float),
                  rho_ref: float):
    """Packing at each point now against the groom's (the same interpolation both times, so a groom at rest
    has no excess at all), spread back onto the grid."""
    p = wp.tid()
    if mass[p] == 0.0 or rho0[p] <= 0.0:
        return
    i, j, k, f = _cell_weights(x[p], origin, h)
    nx, ny, nz = gvol.shape[0], gvol.shape[1], gvol.shape[2]
    r = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                ii, jj, kk = i + a, j + b, k + c
                if ii >= 0 and jj >= 0 and kk >= 0 and ii < nx and jj < ny and kk < nz:
                    wx = wp.where(a == 1, f[0], 1.0 - f[0])
                    wy = wp.where(b == 1, f[1], 1.0 - f[1])
                    wz = wp.where(c == 1, f[2], 1.0 - f[2])
                    r = r + wx * wy * wz * gvol[ii, jj, kk] / (h * h * h)
    ratio[p] = r / rho0[p]
    # excess in units of the groom's typical packing (not this point's: a lone tip would blow up), capped
    e = wp.min(wp.max(r - rho0[p] * (1.0 + squash), 0.0) / rho_ref, 1.0)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                ii, jj, kk = i + a, j + b, k + c
                if ii >= 0 and jj >= 0 and kk >= 0 and ii < nx and jj < ny and kk < nz:
                    wx = wp.where(a == 1, f[0], 1.0 - f[0])
                    wy = wp.where(b == 1, f[1], 1.0 - f[1])
                    wz = wp.where(c == 1, f[2], 1.0 - f[2])
                    w = wx * wy * wz
                    wp.atomic_add(gex, ii, jj, kk, w * e)
                    wp.atomic_add(gw, ii, jj, kk, w)


@wp.func
def _ex(gex: wp.array3d(dtype=float), gw: wp.array3d(dtype=float), i: int, j: int, k: int):
    nx, ny, nz = gex.shape[0], gex.shape[1], gex.shape[2]
    if i < 0 or j < 0 or k < 0 or i >= nx or j >= ny or k >= nz:
        return 0.0
    w = gw[i, j, k]
    if w <= 0.0:
        return 0.0
    return gex[i, j, k] / w


@wp.kernel
def _rest_density(x: wp.array(dtype=wp.vec3), mass: wp.array(dtype=float), origin: wp.vec3, h: float,
                  gvol: wp.array3d(dtype=float), rho0: wp.array(dtype=float)):
    p = wp.tid()
    if mass[p] == 0.0:
        return
    i, j, k, f = _cell_weights(x[p], origin, h)
    nx, ny, nz = gvol.shape[0], gvol.shape[1], gvol.shape[2]
    r = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                ii, jj, kk = i + a, j + b, k + c
                if ii >= 0 and jj >= 0 and kk >= 0 and ii < nx and jj < ny and kk < nz:
                    wx = wp.where(a == 1, f[0], 1.0 - f[0])
                    wy = wp.where(b == 1, f[1], 1.0 - f[1])
                    wz = wp.where(c == 1, f[2], 1.0 - f[2])
                    r = r + wx * wy * wz * gvol[ii, jj, kk] / (h * h * h)
    rho0[p] = r


@wp.kernel
def _gather(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), mass: wp.array(dtype=float),
            origin: wp.vec3, h: float, gm: wp.array3d(dtype=float), gmv: wp.array3d(dtype=wp.vec3),
            gex: wp.array3d(dtype=float), gw: wp.array3d(dtype=float), friction: float, volume: float, dt: float):
    p = wp.tid()
    if mass[p] == 0.0:
        return
    i, j, k, f = _cell_weights(x[p], origin, h)
    nx, ny, nz = gm.shape[0], gm.shape[1], gm.shape[2]
    vg = wp.vec3(0.0)
    wsum = 0.0
    grad = wp.vec3(0.0)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                ii, jj, kk = i + a, j + b, k + c
                wx = wp.where(a == 1, f[0], 1.0 - f[0])
                wy = wp.where(b == 1, f[1], 1.0 - f[1])
                wz = wp.where(c == 1, f[2], 1.0 - f[2])
                if ii >= 0 and jj >= 0 and kk >= 0 and ii < nx and jj < ny and kk < nz:
                    m = gm[ii, jj, kk]
                    if m > 0.0:
                        w = wx * wy * wz
                        vg = vg + w * gmv[ii, jj, kk] / m
                        wsum = wsum + w
                # gradient of the excess fill (trilinear derivative)
                e = _ex(gex, gw, ii, jj, kk)
                dx = wp.where(a == 1, 1.0, -1.0) * wy * wz
                dy = wp.where(b == 1, 1.0, -1.0) * wx * wz
                dz = wp.where(c == 1, 1.0, -1.0) * wx * wy
                grad = grad + e * wp.vec3(dx, dy, dz) / h
    vi = v[p]
    if wsum > 0.0 and friction > 0.0:
        vi = vi + friction * (vg / wsum - vi)
    if volume > 0.0:
        vi = vi - dt * volume * h * grad
    v[p] = vi


def _on(a, dtype, device) -> wp.array:
    """A Warp array of ``a`` (another engine's array is copied, so only reading it makes sense)."""
    return a if isinstance(a, wp.array) else wp.array(a.numpy(), dtype=dtype, device=device)


class HairGrid:
    """The grid pass for one solver. ``apply`` runs after each substep."""

    MAX_CELLS = 4_000_000

    def __init__(self, params: ContactParams, mass: wp.array, radius: np.ndarray, seg: np.ndarray, device: str):
        self.p = params
        self.device = device
        self.mass = _on(mass, float, device)
        # each point stands for half of each segment it touches: its share of the hair's volume
        S, n = seg.shape[0], seg.shape[1] + 1
        share = np.zeros((S, n))
        share[:, :-1] += seg / 2
        share[:, 1:] += seg / 2
        vol = np.pi * radius.reshape(S, n) ** 2 * share
        self.vol = wp.array(vol.ravel().astype(np.float32), dtype=float, device=device)
        mean_seg = float(seg.mean()) if seg.size else 0.01
        self.h = float(params.cell) or max(4.0 * mean_seg, 1e-4)
        self._shape = None
        self.rho0 = None  # each point's packing in the groom, measured on the first pass
        self.rho_ref = 1.0

    def _grids(self, shape):
        if shape != self._shape:
            d = self.device
            self.gm = wp.zeros(shape, dtype=float, device=d)
            self.gmv = wp.zeros(shape, dtype=wp.vec3, device=d)
            self.gvol = wp.zeros(shape, dtype=float, device=d)
            self.gex = wp.zeros(shape, dtype=float, device=d)
            self.gw = wp.zeros(shape, dtype=float, device=d)
            self._shape = shape
        else:
            for g in (self.gm, self.gmv, self.gvol, self.gex, self.gw):
                g.zero_()

    def apply(self, x: wp.array, v: wp.array, dt: float, measure_only: bool = False) -> None:
        if not (self.p.on or measure_only):
            return
        x, v = _on(x, wp.vec3, self.device), _on(v, wp.vec3, self.device)
        X = x.numpy()
        h = self.h
        lo = np.floor(X.min(0) / h) * h - 2 * h  # cells on a fixed lattice: the same cells every substep
        hi = X.max(0) + 2 * h
        shape = tuple(int(c) for c in np.ceil((hi - lo) / h).astype(int) + 2)
        while np.prod(shape) > self.MAX_CELLS:  # a groom spread far apart: coarser cells rather than run out
            h *= 2.0
            lo = np.floor(X.min(0) / h) * h - 2 * h
            shape = tuple(int(c) for c in np.ceil((hi - lo) / h).astype(int) + 2)
        self._grids(shape)
        o = wp.vec3(*lo.astype(float))
        N = len(X)
        if self.rho0 is None:
            self.rho0 = wp.zeros(N, dtype=float, device=self.device)
            self.ratio = wp.zeros(N, dtype=float, device=self.device)
        wp.launch(_scatter, dim=N, device=self.device,
                  inputs=[x, v, self.mass, self.vol, o, float(h), self.gm, self.gmv, self.gvol])
        if not self._measured:  # the first pass sees the groom: remember how packed it was at each point
            wp.launch(_rest_density, dim=N, device=self.device, inputs=[x, self.mass, o, float(h), self.gvol,
                                                                       self.rho0])
            r0 = self.rho0.numpy()
            self.rho_ref = float(np.mean(r0[r0 > 0])) if np.any(r0 > 0) else 1.0
            self._measured = True
            return
        if self.p.volume > 0.0 or measure_only:
            wp.launch(_point_excess, dim=N, device=self.device,
                      inputs=[x, self.mass, o, float(h), self.gvol, self.rho0, float(self.p.squash), self.gex, self.gw,
                              self.ratio, float(self.rho_ref)])
        if measure_only:
            return
        wp.launch(_gather, dim=N, device=self.device,
                  inputs=[x, v, self.mass, o, float(h), self.gm, self.gmv, self.gex, self.gw,
                          float(self.p.friction), float(self.p.volume), float(dt)])

    _measured = False

    def measure(self, x: wp.array) -> None:
        """Remember the groom's packing now (call before the first step)."""
        self._measured = False
        self.apply(x, wp.zeros(x.shape[0], dtype=wp.vec3, device=self.device), 0.0, measure_only=True)

    def packing(self, x: wp.array) -> np.ndarray:
        """How packed hair is at each point now, against the groom (1 = as groomed; 0 for clamped points)."""
        self.apply(x, wp.zeros(x.shape[0], dtype=wp.vec3, device=self.device), 0.0, measure_only=True)
        out = self.ratio.numpy().astype(np.float64)
        out[self.mass.numpy() == 0.0] = 0.0
        return out
