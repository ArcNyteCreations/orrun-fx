# SPDX-License-Identifier: GPL-3.0-or-later
"""Burning solids: wood pieces that catch from hot gas, char inwards and feed the fire (docs/FIELD_MODELING.md, F3c-3).

A solid that can burn (``BoxColliders.burn``: char rate, ignition temperature, heat per volume charred,
depth to burn through) watches the gas in the layer of voxels round its surface. Once that gas is as hot as
its ignition temperature it is alight, until its char front has eaten through to its middle:

* its char front moves in at the material's charring rate (wood: EN 1995-1-2, 0.5 to 0.65 mm/min);
* the wood it chars leaves as burnable gas through its surface: fuel enters the surface voxels at the
  rate that, burned, gives the heat ``rho * H_c * char_rate`` per square metre of surface, in the gas
  solver's units (one unit of fuel heats its voxel of air by ``heat`` K);
* the glowing char keeps the surface voxels at ember heat, so its gases light there (a pilot flame).

The combustion reaction then burns that fuel like any other: flame, soot, heat and swelling, and the heat
lights the neighbouring pieces. Pieces are rigid bodies (their solver hands its colliders over), so a
burning plank that breaks keeps burning where its pieces fly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import warp as wp

from .grid import GridView, cell_centre, voxel_of

AIR_HEAT_CAPACITY = 1.2 * 1005.0  # J / (m^3 K): air at ambient, rho * c_p
EMBER = 950.0  # K: glowing char under a flame (about 680 C)


@wp.func
def hull_distance(xf: wp.transform, planes: wp.array(dtype=wp.vec4), pr: wp.vec2i, p: wp.vec3) -> float:
    """Signed distance-like value of a convex solid (its farthest face plane; exact on faces, a bound at
    corners): negative inside."""
    q = wp.transform_point(wp.transform_inverse(xf), p)
    d = float(-1.0e30)
    for k in range(pr[1]):
        pl = planes[pr[0] + k]
        d = wp.max(d, wp.dot(wp.vec3(pl[0], pl[1], pl[2]), q) - pl[3])
    return d


@wp.kernel
def k_burn_surface(g: GridView, temp: wp.array(dtype=float), fuel: wp.array(dtype=float), ambient: float,
                   count: int, xf: wp.array(dtype=wp.transform), planes: wp.array(dtype=wp.vec4),
                   prange: wp.array(dtype=wp.vec2i), burn: wp.array(dtype=wp.vec4), alight: wp.array(dtype=float),
                   seen: wp.array(dtype=float), fuel_per_heat: float, ember: float, dt: float):
    n, i, j, k = voxel_of(g, wp.tid())
    c = cell_centre(g, i, j, k)
    shell = 1.5 * g.dx
    for b in range(count):
        bp = burn[b]
        if bp[0] <= 0.0:
            continue
        d = hull_distance(xf[b], planes, prange[b], c)
        if d <= 0.0 or d > shell:
            continue  # inside is solid; only the air touching the surface takes part
        if alight[b] > 0.0:
            # heat per second this voxel's patch of surface gives (rho H_c * char rate * dx^2), as fuel
            fuel[n] = fuel[n] + bp[2] * bp[0] * fuel_per_heat * dt
            temp[n] = wp.max(temp[n], ember - ambient)
        else:
            wp.atomic_max(seen, b, temp[n] + ambient)


@wp.kernel
def k_burn_update(burn: wp.array(dtype=wp.vec4), alight: wp.array(dtype=float), depth: wp.array(dtype=float),
                  seen: wp.array(dtype=float), dt: float):
    b = wp.tid()
    bp = burn[b]
    if bp[0] <= 0.0:
        return
    if alight[b] <= 0.0 and seen[b] >= bp[1] and depth[b] < bp[3]:
        alight[b] = 1.0
    if alight[b] > 0.0:
        depth[b] = depth[b] + bp[0] * dt
        if depth[b] >= bp[3]:
            alight[b] = 0.0  # burned through: what is left is ash and embers
            depth[b] = bp[3]
    seen[b] = 0.0


@dataclass
class _Burners:
    cols: object
    alight: wp.array
    char: wp.array
    seen: wp.array


@dataclass
class BurningSolids:
    """Gas reaction (run before combustion): solids that burn light, char and give off fuel."""

    heat: float = 1600.0  # K one unit of fuel heats its voxel by (the combustion's ``heat``)
    ambient: float = 293.15
    sets: dict = field(default_factory=dict)  # source solver -> _Burners

    def watch(self, source: str, cols) -> None:
        """Colliders from ``source``; ones without a burn table are ignored. State survives new poses."""
        if cols is None or getattr(cols, "burn", None) is None or cols.planes is None:
            self.sets.pop(source, None)
            return
        old = self.sets.get(source)
        if old is not None and old.alight.shape[0] == cols.count:
            old.cols = cols
            return
        dev = cols.burn.device
        z = lambda: wp.zeros(cols.count, dtype=float, device=dev)  # noqa: E731
        self.sets[source] = _Burners(cols, z(), z(), z())

    def reset(self) -> None:
        for s in self.sets.values():
            s.alight.zero_()
            s.char.zero_()
            s.seen.zero_()

    def __call__(self, solver, dt: float) -> None:
        g = solver.grid
        if not g.n_active:
            return
        # fuel per joule a voxel's patch of surface gives: dx^2 of surface into dx^3 of air
        fuel_per_heat = 1.0 / (AIR_HEAT_CAPACITY * g.dx * self.heat)
        for s in self.sets.values():
            c = s.cols
            wp.launch(k_burn_surface, g.threads, [g.view, g["temperature"], g["fuel"], self.ambient, c.count,
                                                  c.transform, c.planes, c.plane_range, c.burn, s.alight, s.seen,
                                                  fuel_per_heat, EMBER, dt], device=solver.device)
            wp.launch(k_burn_update, c.count, [c.burn, s.alight, s.char, s.seen, dt], device=solver.device)

    def stats(self) -> dict:
        """How many solids are alight, have burned through, and the deepest char [m]."""
        alight = burned = 0
        deepest = 0.0
        for s in self.sets.values():
            a, ch, bp = s.alight.numpy(), s.char.numpy(), s.cols.burn.numpy()
            can = bp[:, 0] > 0
            alight += int((a > 0).sum())
            burned += int(((ch >= bp[:, 3]) & can & (ch > 0)).sum())
            deepest = max(deepest, float(ch.max(initial=0.0)))
        return {"alight": alight, "burned_through": burned, "char_depth": deepest}

    def alight(self, source: str) -> np.ndarray:
        s = self.sets.get(source)
        return np.zeros(0, bool) if s is None else s.alight.numpy() > 0

    def char(self, source: str) -> np.ndarray:
        """Char depth (m) of each solid of ``source``."""
        s = self.sets.get(source)
        return np.zeros(0, np.float32) if s is None else s.char.numpy()
