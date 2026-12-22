# SPDX-License-Identifier: GPL-3.0-or-later
"""Wet hair (docs/HAIR.md, H7d): fibres in a liquid get wet, are carried and buoyed by it, come out heavy and
clumped, and let go again as they dry.

Read only on the liquid side (``coupling.liquid.LiquidField``: the particle solver's positions, velocities and
neighbour grid). Per fibre point and substep:

- *Immersion* phi, the liquid's SPH density there over its rest density (0 dry air .. 1 under water), and the
  liquid's velocity there (the same kernel's weighted mean).
- *Drag and buoyancy* under water: the thin-cylinder drag of hair/solver.py's air with water's density and
  viscosity (White's Cd = 1 + 10 Re^-2/3, implicit), and Archimedes' lift rho_w / rho_f of gravity, both times phi.
- *Wetness* w: soaks to 1 within ``WET_TIME`` under water and dries linearly over ``dry_time`` in air. Wet hair
  carries water: its mass grows by ``HOLD`` times its own at w = 1 (hair holds about its own weight of water
  between its fibres), so it hangs heavier with the same stiffness.
- *Clumping* (in air only: under water there is no meniscus, so hair floats loose): water bridges between wet neighbours pull them together (capillary force per unit length 2 gamma
  w, tens of thousands of g on a hair: far stronger than bending, so the pull is a fast relaxation toward the
  wet neighbours' centre rather than a force). A guide stands for a wisp, so "neighbours" are other guides within
  ``reach`` (1.5 times the typical root spacing). The pull moves positions only; the next substep's velocity
  comes from the solve, so clumping never adds energy.
"""

from __future__ import annotations

import numpy as np
import warp as wp

WATER_DENSITY = 1000.0
WATER_VISCOSITY = 1.0e-6  # m^2/s
WET_TIME = 0.05  # s to soak through under water
HOLD = 1.0  # water carried at w = 1, times the fibre's own mass
CLUMP_TIME = 0.005  # s, how fast wet neighbours close up (capillary pull beats bending and hold)
WET_LIMIT = 0.02  # below this wetness a point neither clumps nor is clumped


@wp.func
def _poly6(r2: float, h: float):
    h2 = h * h
    if r2 >= h2:
        return 0.0
    d = h2 - r2
    return 315.0 / (64.0 * wp.pi * wp.pow(h, 9.0)) * d * d * d


@wp.kernel
def _soak(grid: wp.uint64, wx: wp.array(dtype=wp.vec3), wv: wp.array(dtype=wp.vec3), h: float, wmass: float,
          wrho: float, has_liquid: int, x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
          mass: wp.array(dtype=float), radius: wp.array(dtype=float), rho_f: wp.array(dtype=float), g: wp.vec3,
          dt: float, dry_time: float, wet: wp.array(dtype=float), phi_out: wp.array(dtype=float)):
    p = wp.tid()
    phi = float(0.0)  # noqa: UP018 (Warp: a mutable variable)
    vw = wp.vec3(0.0)
    if has_liquid != 0:
        xp = x[p]
        s = float(0.0)  # noqa: UP018
        q = wp.hash_grid_query(grid, xp, h)
        for j in q:
            d = xp - wx[j]
            w = _poly6(wp.dot(d, d), h)
            s += w
            vw += w * wv[j]
        if s > 0.0:
            vw = vw / s
        phi = wp.min(wmass * s / wrho, 1.0)
    phi_out[p] = phi
    w0 = wet[p]
    if phi > 0.2:
        w0 = 1.0 + (w0 - 1.0) * wp.exp(-dt / WET_TIME)
    elif dry_time > 0.0:
        w0 = wp.max(w0 - dt / dry_time, 0.0)
    wet[p] = w0
    if phi <= 0.0 or mass[p] == 0.0:
        return
    # under water: buoyancy, then drag toward the water's velocity (implicit, as the air drag)
    vp = v[p] - g * (WATER_DENSITY / rho_f[p]) * phi * dt
    d2 = 2.0 * radius[p]
    k0 = 2.0 * WATER_DENSITY / (wp.pi * rho_f[p] * d2)
    vr = vp - vw
    sp = wp.length(vr)
    l0 = sp
    for _pass in range(2):
        re = wp.max(sp * d2 / WATER_VISCOSITY, 0.1)
        ka = phi * k0 * (1.0 + 10.0 * wp.pow(re, -2.0 / 3.0)) * sp
        sp = l0 / (1.0 + dt * ka)
    if l0 > 1.0e-12:
        vr = vr * (sp / l0)
    v[p] = vw + vr


@wp.kernel
def _clump(grid: wp.uint64, x: wp.array(dtype=wp.vec3), wet: wp.array(dtype=float), phi: wp.array(dtype=float),
           mass: wp.array(dtype=float), n: int, reach: float, rate: float, corr: wp.array(dtype=wp.vec3)):
    p = wp.tid()
    corr[p] = wp.vec3(0.0)
    wp_ = wet[p]
    if wp_ < WET_LIMIT or mass[p] == 0.0 or phi[p] > 0.2:  # under water there is no meniscus to pull
        return
    xp = x[p]
    f = p / n
    c = wp.vec3(0.0)
    sw = float(0.0)  # noqa: UP018
    q = wp.hash_grid_query(grid, xp, reach)
    for j in q:
        if j / n == f or wet[j] < WET_LIMIT or phi[j] > 0.2:
            continue
        d = wp.length(x[j] - xp)
        if d >= reach:
            continue
        om = wet[j] * (1.0 - d / reach)
        c += om * x[j]
        sw += om
    if sw <= 0.0:
        return
    c = c / sw
    corr[p] = 0.5 * rate * wp_ * wp.min(sw, 1.0) * (c - xp)


@wp.kernel
def _add(x: wp.array(dtype=wp.vec3), corr: wp.array(dtype=wp.vec3)):
    p = wp.tid()
    x[p] = x[p] + corr[p]


class Wet:
    """Per point wetness of one ``FibreSolver`` and the water it carries."""

    def __init__(self, solver, density: np.ndarray, roots: np.ndarray, dry_time: float = 1200.0):
        S, n = solver.S, solver.n
        self.dry_time = float(dry_time)
        self.wet = solver._zeros(S * n, 1)
        self.phi = solver._zeros(S * n, 1)
        self._rho_f = solver._arr(np.broadcast_to(np.asarray(density, np.float64)[:, None], (S, n)).ravel(), 1)
        self._m0 = solver.mass.numpy().copy()
        self._applied = None
        if S > 1:
            from scipy.spatial import cKDTree

            dd = cKDTree(roots).query(roots, k=2, workers=1)[0][:, 1]
            spacing = float(np.median(dd))
        else:
            spacing = 0.0
        self.reach = max(1.5 * spacing, 4.0 * float(solver.radius.numpy().max(initial=0.0)), 1e-4)
        self._engine(solver)

    def _engine(self, solver) -> None:
        d = solver.device
        self._corr = wp.zeros(solver.S * solver.n, dtype=wp.vec3, device=d)
        self._grid = wp.HashGrid(64, 64, 64, device=d)
        self._dummy = wp.zeros(1, dtype=wp.vec3, device=d)

    def soak(self, liquid, solver, dt: float) -> None:
        p = solver.p
        args = ([liquid.grid, liquid.x, liquid.v, liquid.h, liquid.mass, liquid.density, 1] if liquid is not None
                else [wp.uint64(0), self._dummy, self._dummy, 1.0, 0.0, 1.0, 0])
        wp.launch(_soak, solver.x.shape[0], [*args, solver.x, solver.v, solver.mass, solver.radius, self._rho_f,
                                             wp.vec3(*p.gravity), float(dt), self.dry_time, self.wet, self.phi],
                  device=solver.device)

    def clump(self, solver, dt: float) -> None:
        self._grid.build(solver.x, self.reach)
        rate = 1.0 - float(np.exp(-dt / CLUMP_TIME))
        wp.launch(_clump, solver.x.shape[0], [self._grid.id, solver.x, self.wet, self.phi, solver.mass, solver.n, self.reach,
                                              rate, self._corr], device=solver.device)
        wp.launch(_add, solver.x.shape[0], [solver.x, self._corr], device=solver.device)

    def wetness(self, S: int, n: int) -> np.ndarray:
        return self.wet.numpy().reshape(S, n).astype(np.float64)

    def carry(self, solver) -> None:
        """Wet points carry water: the mass grows by HOLD times the dry mass at full wetness (per frame)."""
        w = self.wet.numpy().copy()  # Warp gives a view on the CPU: kept as it is, it would never differ from itself
        if self._applied is not None and np.abs(w - self._applied).max(initial=0.0) < 0.01:
            return
        self._applied = w
        solver.mass.assign((self._m0 * (1.0 + HOLD * w)).astype(np.float32))

    def dry(self) -> bool:
        return float(self.wet.numpy().max(initial=0.0)) < WET_LIMIT
