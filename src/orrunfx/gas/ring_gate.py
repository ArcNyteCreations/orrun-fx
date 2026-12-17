# SPDX-License-Identifier: GPL-3.0-or-later
"""Vortex ring gates for the simkit gas engine's velocity advection (docs/PYRO.md "Vortex ring gates").

- **Ring speed**: a thin Gaussian-core ring moves at Saffman's speed U = Gamma / (4 pi R) (ln(8 R / a) - 0.558)
  (Saffman 1970; core vorticity ~ exp(-d^2 / a^2)). Circulation Gamma, radius R and core a are measured from the
  sim's own vorticity (circulation integral, centroid, second moment), not taken from the start values, and the
  measured speed must match within 10%. Thin-core conditions: a / R <= 0.25, R / dx >= 16, a / dx >= 3.
- **Dissipation**: circulation and kinetic energy kept per ring radius travelled (numerical viscosity; recorded).
- **Leapfrogging**: two coaxial rings of the same sign pass through each other again and again. Flow maps must
  manage at least 3 passes at the stated resolution (Leapfrog Flow Maps' own Fig. 14: about 5); MacCormack's count
  is recorded, not gated (leapfrogging is itself unstable).

Quick forms run in CI on lavapipe (tests/gas/test_ring_gate.py); the full gate runs on the 4090:
``python -m orrunfx.gas.ring_gate --full`` (or ``src/orrunfx/gas/flow_map_gate_gpu.py``, with the plume gate).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

SAFFMAN = 0.558  # Gaussian core (Kelvin's uniform core: 0.25)


def saffman_speed(gamma: float, r: float, a: float) -> float:
    return gamma / (4.0 * math.pi * r) * (math.log(8.0 * r / a) - SAFFMAN)


def ring_vorticity(shape, dx: float, origin, rings) -> np.ndarray:
    """Cell-centre vorticity (3, nx, ny, nz) of Gaussian-core rings on the z axis through the box's middle; each
    ring is (z, R, a, Gamma): omega_theta = Gamma / (pi a^2) exp(-d^2 / a^2), d the distance to the core circle."""
    nx, ny, nz = shape
    x = origin[0] + (np.arange(nx) + 0.5) * dx
    y = origin[1] + (np.arange(ny) + 0.5) * dx
    z = origin[2] + (np.arange(nz) + 0.5) * dx
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    rr = np.sqrt(xx**2 + yy**2)
    om = np.zeros((nx, ny, nz))
    for zc, r, a, gamma in rings:
        d2 = (rr - r) ** 2 + (zz - zc) ** 2
        om += gamma / (math.pi * a * a) * np.exp(-d2 / (a * a))
    rs = np.maximum(rr, 1e-9)
    return np.stack([-om * yy / rs, om * xx / rs, np.zeros_like(om)])


def ring_velocity(shape, dx: float, origin, rings) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Staggered velocity (u on low x faces ...) of the rings: u = curl psi, lap psi = -omega, solved spectrally on
    a box twice the domain (zero padded, so the images are far), then averaged to the faces. The solver projects
    it once more on its own grid."""
    om = ring_vorticity(shape, dx, origin, rings)
    big = tuple(2 * s for s in shape)
    k = [2.0 * np.pi * np.fft.fftfreq(n, dx) for n in big]
    kx, ky, kz = np.meshgrid(*k, indexing="ij", sparse=True)
    k2 = kx**2 + ky**2 + kz**2
    k2[0, 0, 0] = 1.0
    psi = []
    for c in range(3):
        f = np.zeros(big)
        f[: shape[0], : shape[1], : shape[2]] = om[c]
        ph = np.fft.fftn(f) / k2
        ph[0, 0, 0] = 0.0
        psi.append(ph)
    # curl in Fourier space: u = i k x psi
    uh = (1j * (ky * psi[2] - kz * psi[1]), 1j * (kz * psi[0] - kx * psi[2]), 1j * (kx * psi[1] - ky * psi[0]))
    cen = [np.real(np.fft.ifftn(h))[: shape[0], : shape[1], : shape[2]] for h in uh]
    out = []
    for axis, c in enumerate(cen):
        lo = np.roll(c, 1, axis)
        first = tuple(0 if d == axis else slice(None) for d in range(3))
        lo[first] = c[first]
        out.append((0.5 * (c + lo)).astype(np.float32))
    return out[0], out[1], out[2]


@dataclass
class Core:
    gamma: float
    r: float
    z: float
    a: float


def cores(u, v, w, dx: float, origin, count: int = 1, floor: float = 0.05) -> list[Core]:
    """Ring cores in the meridian planes y = 0 and x = 0 (four half planes, averaged): circulation, radius, height
    and Gaussian core size from the azimuthal vorticity's integral, centroid and second moment. With ``count`` 2 the
    half plane's vorticity is split into its two largest blobs (leapfrogging rings), ordered by height."""
    from scipy import ndimage

    nx, ny, nz = u.shape
    jc, ic = ny // 2, nx // 2
    # omega_y on the (x, z) plane through the axis (edge points x = i dx, z = k dx; the two y rows beside it
    # averaged), omega_x on the (y, z) plane likewise
    wy = sum((u[1:, j, 1:] - u[1:, j, :-1]) - (w[1:, j, 1:] - w[:-1, j, 1:]) for j in (jc - 1, jc)) / (2 * dx)
    wx = sum((w[i, 1:, 1:] - w[i, :-1, 1:]) - (v[i, 1:, 1:] - v[i, 1:, :-1]) for i in (ic - 1, ic)) / (2 * dx)
    planes = []
    # omega_theta in the half planes: +x side omega_y, -x side -omega_y, +y side -omega_x, -y side omega_x
    xs = origin[0] + np.arange(1, nx) * dx
    ys = origin[1] + np.arange(1, ny) * dx
    zs = origin[2] + np.arange(1, nz) * dx
    for vals, coord, sgn in ((wy, xs, 1.0), (wx, ys, -1.0)):
        for side in (1.0, -1.0):
            m = coord * side > 0
            om = sgn * side * vals[m]
            planes.append((om, np.abs(coord[m]), zs))
    found: list[list[Core]] = []
    for om, rr, zz in planes:
        if om.max() <= 0.0:
            return []
        pos = np.where(om > floor * om.max(), om, 0.0)
        r2, z2 = np.meshgrid(rr, zz, indexing="ij")
        # the cores: the ``count`` highest local maxima, every vorticity cell going to its nearest one. Merged when
        # a core holds under a third of the largest one's circulation. (Not by peak height: a stretched ring's
        # thin core peaks far above a thick one of the same circulation, which read as a merge mid-pass.)
        peaks = (pos == ndimage.maximum_filter(pos, size=5)) & (pos > 0)
        pi = np.argwhere(peaks)
        pi = pi[np.argsort(pos[peaks])[::-1]][:count]
        if len(pi) < count:
            return []
        d = np.stack([(r2 - r2[tuple(q)]) ** 2 + (z2 - z2[tuple(q)]) ** 2 for q in pi])
        near = np.argmin(d, 0)
        cs = []
        for c in range(count):
            o = np.where(near == c, pos, 0.0)
            g = o.sum()
            rc, zc = (o * r2).sum() / g, (o * z2).sum() / g
            a = math.sqrt((o * ((r2 - rc) ** 2 + (z2 - zc) ** 2)).sum() / g)
            cs.append(Core(float(g * dx * dx), float(rc), float(zc), float(a)))
        if min(c.gamma for c in cs) < max(c.gamma for c in cs) / 3.0:
            return []
        found.append(sorted(cs, key=lambda c: c.z))
    return [Core(*(float(np.mean([getattr(f[i], k) for f in found])) for k in ("gamma", "r", "z", "a")))
            for i in range(count)]


def _solver(advection: str, dx: float, half: float, top: float, steps: int, clamp: bool = True, wind: float = 0.0):
    from orrunfx.gas import vk
    from orrunfx.gas.settings import Channel, GasSettings

    st = GasSettings(lo=(-half, -half, 0.0), hi=(half, half, top), dx=dx, closed=0, buoyancy=0.0, vorticity=0.0,
                     scalar_advection="conservative", velocity_advection=advection, flow_map_steps=steps,
                     flow_map_clamp=clamp, pad=0, wind=(0.0, 0.0, wind))
    s = vk.VkGasSolver(st, [Channel("density", threshold=-1.0)])  # every tile stays awake
    g = s.grid
    t = np.stack(np.meshgrid(*[np.arange(n) for n in g.tiles_shape], indexing="ij"), -1).reshape(-1, 3)
    g.set_tiles(t.astype(np.int32))
    return s


def _start(s, rings) -> None:
    g = s.grid
    u, v, w = ring_velocity(g.shape, g.dx, g.origin, rings)
    for name, f in (("u", u), ("v", v), ("w", w)):
        g.set_dense(name, f)
    om = np.linalg.norm(ring_vorticity(g.shape, g.dx, g.origin, rings), axis=0)
    g.set_dense("density", (om / om.max()).astype(np.float32))  # dye on the cores, for pictures
    pl = s.r.plan()
    s._walls(pl)
    pl.add("gas_fill", g.threads, g.addr, p=(g["expansion"],), s=(0.0,))
    s._project(pl)
    pl.run()


def _kinetic(s) -> float:
    g = s.grid
    return float(sum((g.dense(c).astype(np.float64) ** 2).sum() for c in "uvw") * 0.5 * g.dx**3)


@dataclass
class Ring:
    advection: str
    r_dx: float
    a_r: float
    gamma: float  # mean measured circulation over the window
    radius: float
    core: float
    speed: float  # measured dz/dt
    saffman: float  # Saffman's speed from the measured Gamma, R, a
    ratio: float  # speed / saffman
    gamma_kept: float  # Gamma at the end / start
    energy_kept_per_radius: float  # (KE end / KE start) ^ (R / distance travelled)
    seconds: float
    track: list = field(default_factory=list)  # (t, z, R, a, Gamma)


def run_ring(advection="flow_map", r=0.25, r_dx=16.0, a_r=0.2, speed=1.0, radii=2.0, cfl=1.0, steps=5,
             clamp=True, sample_every=2) -> Ring:
    """One ring travelling ``radii`` ring radii; speed and circulation measured from its own vorticity."""
    dx = r / r_dx
    a = a_r * r
    gamma = 4.0 * math.pi * r * speed / (math.log(8.0 / a_r) - SAFFMAN)
    vmax = speed + 0.64 * gamma / (2.0 * math.pi * a)  # ring speed plus the Gaussian core's peak swirl
    dt = cfl * dx / vmax
    half = math.ceil((r + 6 * a + 0.5 * r) / dx / 8) * 8 * dx
    z0 = 2.0 * a + 0.75 * r
    top = math.ceil((z0 + radii * r + 4 * a + 0.75 * r) / dx / 8) * 8 * dx
    s = _solver(advection, dx, half, top, steps, clamp)
    t0 = time.time()
    track = []
    try:
        _start(s, [(z0, r, a, gamma)])
        ke0 = _kinetic(s)
        n = math.ceil(radii * r / speed / dt)
        n = int(math.ceil(n / steps) * steps)  # end on a reinitialisation
        g = s.grid
        for i in range(n + 1):
            if i % (sample_every * steps) == 0:
                c = cores(g.dense("u"), g.dense("v"), g.dense("w"), dx, g.origin)
                if c:
                    track.append((i * dt, c[0].z, c[0].r, c[0].a, c[0].gamma))
            if i < n:
                s.step(dt)
        ke1 = _kinetic(s)
    finally:
        s.close()
    tr = np.array(track)
    sp = float(np.polyfit(tr[:, 0], tr[:, 1], 1)[0])
    gm, rm, am = (float(tr[:, k].mean()) for k in (4, 2, 3))
    sf = saffman_speed(gm, rm, am)
    travelled = max(tr[-1, 1] - tr[0, 1], 1e-6)
    return Ring(advection, r_dx, a_r, gm, rm, am, sp, sf, sp / sf, float(tr[-1, 4] / tr[0, 4]),
                float((ke1 / ke0) ** (rm / travelled)), round(time.time() - t0, 1), tr.round(5).tolist())


@dataclass
class Leapfrog:
    advection: str
    r_dx: float
    passes: int
    seconds: float
    track: list = field(default_factory=list)  # (t, z_rear, r_rear, z_front, r_front)


def run_leapfrog(advection="flow_map", r=0.25, r_dx=16.0, a_r=0.2, gap=0.75, speed=1.0, radii=24.0, cfl=1.0,
                 steps=5, clamp=True, sample_every=1, max_passes=99) -> Leapfrog:
    """Two equal coaxial rings ``gap`` radii apart: the rear one shrinks, speeds up and slips through the front one,
    which grows and slows; then they swap. Counts passes until the two cores merge, the pair leaves the box or it has
    travelled ``radii`` ring radii. The box moves with the rings (a wind of minus 1.6 single-ring speeds: each ring
    also carries the other, measured at R/dx 8), so it holds only the pair and its wake."""
    dx = r / r_dx
    a = a_r * r
    gamma = 4.0 * math.pi * r * speed / (math.log(8.0 / a_r) - SAFFMAN)
    vmax = 2.0 * speed + 0.64 * gamma / (2.0 * math.pi * a)
    dt = cfl * dx / vmax
    half = math.ceil((1.6 * r + 6 * a) / dx / 8) * 8 * dx
    z0 = 3.0 * r
    top = math.ceil((z0 + gap * r + 5.0 * r) / dx / 8) * 8 * dx
    n_max = math.ceil(radii * r / speed / dt)
    s = _solver(advection, dx, half, top, steps, clamp, wind=-1.6 * speed)
    t0 = time.time()
    track = []
    passes = 0
    try:
        _start(s, [(z0, r, a, gamma), (z0 + gap * r, r, a, gamma)])
        g = s.grid
        # a pass: the rear ring shrinks and slips through the front one, so just after it the front ring is the
        # smaller one (then it grows back past the rear one, which shrinks for the next pass). Counting the front
        # ring turning from larger to smaller needs no ring identities, which blur while one passes the other.
        state = 0  # +1 front ring larger, -1 smaller (hysteresis 8% of R: measurement noise stays under it)
        missed = 0  # samples in a row where the two cores could not be told apart
        i = 0
        while True:
            if i % (sample_every * steps) == 0:
                c = cores(g.dense("u"), g.dense("v"), g.dense("w"), dx, g.origin, count=2)
                if len(c) < 2:
                    missed += 1
                    if missed > 3:
                        break  # merged
                else:
                    missed = 0
                    rear, front = c  # ordered by height
                    d = front.r - rear.r
                    if d > 0.08 * r:
                        state = 1
                    elif d < -0.08 * r:
                        if state == 1:
                            passes += 1
                        state = -1
                    track.append((i * dt, rear.z, rear.r, front.z, front.r))
                    if front.z > top - 1.5 * r or rear.z < 1.5 * r or passes >= max_passes or i >= n_max:
                        break
            s.step(dt)
            i += 1
    finally:
        s.close()
    return Leapfrog(advection, r_dx, passes, round(time.time() - t0, 1), np.array(track).round(5).tolist())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--full", action="store_true", help="the 4090 gate: ring speed at R/dx 24, leapfrogging at 16")
    ap.add_argument("--r-dx", type=float, default=None, help="ring speed resolution (default 24 full, 8 quick)")
    ap.add_argument("--leapfrog-r-dx", default="16", help="comma list; judged at the finest (MacCormack: first only)")
    ap.add_argument("--no-speed", action="store_true", help="leapfrogging only (the speed gate passed already)")
    a = ap.parse_args(argv)
    r_dx = a.r_dx or (24.0 if a.full else 8.0)
    fails = []
    for adv in () if a.no_speed else ("flow_map", "maccormack"):
        ring = run_ring(adv, r_dx=r_dx, radii=4.0 if a.full else 1.0)
        print(json.dumps({k: v for k, v in asdict(ring).items() if k != "track"}), flush=True)
        if adv == "flow_map" and abs(ring.ratio - 1.0) > 0.10:
            fails.append(f"flow-map ring speed {ring.speed:.3f} vs Saffman {ring.saffman:.3f}")
    if a.full:
        res = sorted(float(x) for x in a.leapfrog_r_dx.split(","))
        for adv, rd in [("flow_map", x) for x in res] + [("maccormack", res[0])]:
            lf = run_leapfrog(adv, r_dx=rd, radii=20.0, max_passes=5)
            print(json.dumps(asdict(lf)), flush=True)
            if adv == "flow_map" and rd == res[-1] and lf.passes < 3:
                fails.append(f"flow-map leapfrogging: {lf.passes} passes at R/dx {rd:g} (want >= 3)")
    print("RING GATE", "FAIL: " + "; ".join(fails) if fails else "PASS", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
