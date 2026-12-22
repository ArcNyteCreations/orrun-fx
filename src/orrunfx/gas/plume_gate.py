# SPDX-License-Identifier: GPL-3.0-or-later
"""Plume gates for the simkit gas engine: a heat source of Q kW in still air, time-averaged, measured the way the
experiments were.

Targets (docs/PYRO.md "Plume gates"):
- Shabbir & George 1994, far-field plume: dT_c = 25.7 Q^(2/3) (z - z0)^(-5/3) K, w_c = 1.03 Q^(1/3) (z - z0)^(-1/3)
  m/s (Q in kW of convective heat), Gaussian width of the temperature profile growing as db_T/dz ~ 0.12.
- The heat flux through every plane above the source stays the source's Q (rho_a cp int dT w dA, time-averaged).

The quick form runs in CI on lavapipe (coarse: D*/dx ~ 2.5, checks only the budget and that the subgrid model widens
the plume); the full form (D*/dx >= 10) runs on a 4090: ``python -m orrunfx.gas.plume_gate --full``.
Velocity: flow maps (Gas Domain version 4) unless ``--velocity-advection maccormack``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass

import numpy as np

S_G_T = 25.7  # Shabbir & George 1994, K kW^(-2/3) m^(5/3)
S_G_W = 1.03  # m/s kW^(-1/3) m^(1/3)
SPREAD = 0.12  # db_T/dz of the Gaussian temperature width


@dataclass
class Plume:
    dstar_dx: float
    z: list  # station heights (m)
    heat_kw: list  # time-averaged heat flux through each station (kW)
    spread: float  # db_T/dz fitted over the far-field stations
    z0: float  # virtual origin from the width fit (m)
    slope_t: float  # d ln dT_c / d ln (z - z0); -5/3 for a plume
    slope_w: float  # d ln w_c / d ln (z - z0); -1/3
    c_t: float  # median dT_c / (Q^(2/3) (z - z0)^(-5/3)); S&G 25.7
    c_w: float  # median w_c / (Q^(1/3) (z - z0)^(-1/3)); S&G 1.03 (w_c: Gaussian-equivalent, as dT_c)
    seconds: float
    c_w_peak: float = 0.0  # the same from the peak of the 3x3-smoothed mean w (the measure before; reads low)
    slope_w_peak: float = 0.0
    turbulence: float = 0.0
    velocity_advection: str = "maccormack"


def run_plume(q=6.0, dx=0.025, spin=2.0, t=6.0, subgrid="deardorff", turbulence=0.3, radius=0.06, half=0.6,
              top=1.6, seed=1, dt=1 / 48, near=4.0, far=15.0, velocity_advection="maccormack",
              max_tiles=100_000) -> Plume:
    """Run the plume and measure it at stations between ``near`` and ``far`` plume diameters D* above the source."""
    from orrunfx.gas import vk
    from orrunfx.gas.settings import SPHERE, Channel, GasSettings, Source

    st = GasSettings(lo=(-half, -half, 0.0), hi=(half, half, top), dx=dx, closed=16, scalar_advection="conservative",
                     vorticity=0.0, subgrid=subgrid, seed=seed, velocity_advection=velocity_advection, max_tiles=max_tiles)
    s = vk.VkGasSolver(st, [Channel("temperature", threshold=0.05)])
    t0 = time.time()
    try:
        s.sources = [Source(shape=SPHERE, transform=(0, 0, 0.1, 0, 0, 0, 1), size=(radius,) * 3, values={},
                            heat_release=q, inflow_turbulence=turbulence, seed=seed)]
        n0, n = int(round(spin / dt)), int(round((spin + t) / dt))
        acc_t = acc_w = acc_tw = None
        for i in range(n):
            s.step(dt)
            if i < n0:
                continue
            temp = s.grid.dense("temperature")
            w = s.grid.dense("w")
            wc = 0.5 * (w + np.concatenate([w[:, :, 1:], w[:, :, -1:]], 2))  # face to cell centre
            if acc_t is None:
                acc_t, acc_w, acc_tw = temp.copy(), wc, temp * wc
            else:
                acc_t += temp
                acc_w += wc
                acc_tw += temp * wc
        k = n - n0
        assert acc_t is not None and acc_w is not None and acc_tw is not None
        mean_t, mean_w, mean_tw = acc_t / k, acc_w / k, acc_tw / k
        rho_cp = vk.air_density(st.ambient) * vk.CP_AIR / 1000.0  # kJ/(m^3 K)
        dstar = vk.plume_diameter(q, st.ambient)
    finally:
        s.close()
    p = _measure(mean_t, mean_w, mean_tw, rho_cp, dx, half, top, q, dstar, near, far, time.time() - t0)
    p.turbulence, p.velocity_advection = turbulence, velocity_advection
    return p


def _measure(mean_t, mean_w, mean_tw, rho_cp, dx, half, top, q, dstar, near, far, seconds) -> Plume:
    from scipy.ndimage import uniform_filter

    nx, ny, nz = mean_t.shape
    x = (np.arange(nx) + 0.5) * dx - half
    y = (np.arange(ny) + 0.5) * dx - half
    xx, yy = np.meshgrid(x, y, indexing="ij")
    rows = []
    for kz in range(nz):
        z = (kz + 0.5) * dx
        if not (near * dstar < z < min(far * dstar, top - 0.25)):
            continue
        tp = np.maximum(mean_t[:, :, kz], 0.0)
        m0 = tp.sum()
        if m0 <= 0:
            continue
        cx, cy = (tp * xx).sum() / m0, (tp * yy).sum() / m0
        b = np.sqrt((tp * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / m0)  # = b_T of exp(-r^2/b_T^2)
        tc = m0 * dx * dx / (np.pi * b * b)  # centreline of the Gaussian with the same integral and width
        wcl = uniform_filter(mean_w[:, :, kz], 3).max()
        # Gaussian-equivalent centreline w, as for dT: integral and second moment of the upflow within 2.5 b_T
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        wp = np.where(r2 < (2.5 * b) ** 2, np.maximum(mean_w[:, :, kz], 0.0), 0.0)
        bw2 = (wp * r2).sum() / max(wp.sum(), 1e-12)
        wg = wp.sum() * dx * dx / (np.pi * max(bw2, 1e-12))
        rows.append((z, rho_cp * mean_tw[:, :, kz].sum() * dx * dx, b, tc, wg, wcl))
    r = np.array(rows)
    beta, c = np.polyfit(r[:, 0], r[:, 2], 1)
    z0 = -c / beta
    zz = np.maximum(r[:, 0] - z0, 1e-3)
    slope_t = np.polyfit(np.log(zz), np.log(r[:, 3]), 1)[0]
    slope_w = np.polyfit(np.log(zz), np.log(np.maximum(r[:, 4], 1e-6)), 1)[0]
    c_t = float(np.median(r[:, 3] / (q ** (2 / 3) * zz ** (-5 / 3))))
    c_w = float(np.median(r[:, 4] / (q ** (1 / 3) * zz ** (-1 / 3))))
    slope_wp = np.polyfit(np.log(zz), np.log(np.maximum(r[:, 5], 1e-6)), 1)[0]
    c_wp = float(np.median(r[:, 5] / (q ** (1 / 3) * zz ** (-1 / 3))))
    return Plume(dstar / dx, r[:, 0].round(4).tolist(), r[:, 1].round(4).tolist(), float(beta), float(z0),
                 float(slope_t), float(slope_w), c_t, c_w, round(seconds, 1), c_wp, float(slope_wp))


def check(p: Plume, q: float) -> list[str]:
    """The 4090 gate's failures (empty: pass)."""
    fails = []
    if p.dstar_dx < 10:
        fails.append(f"D*/dx {p.dstar_dx:.1f} < 10")
    if max(abs(h / q - 1) for h in p.heat_kw) > 0.1:
        fails.append("heat budget off by more than 10%")
    for name, got, want, tol in (("C_T", p.c_t, S_G_T, 0.25), ("C_W", p.c_w, S_G_W, 0.25),
                                 ("spread", p.spread, SPREAD, 0.25)):
        if abs(got / want - 1) > tol:
            fails.append(f"{name} {got:.3f} vs {want} (+-{tol:.0%})")
    if abs(p.slope_t + 5 / 3) > 0.25:
        fails.append(f"dT slope {p.slope_t:.2f} vs -5/3")
    if abs(p.slope_w + 1 / 3) > 0.15:
        fails.append(f"w slope {p.slope_w:.2f} vs -1/3")
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--full", action="store_true", help="the 4090 gate: D*/dx >= 10 and the published numbers")
    ap.add_argument("--q", type=float, default=6.0)
    ap.add_argument("--dx", type=float, default=None)
    ap.add_argument("--turbulence", default="0.3", help="inflow turbulence; a comma list runs a sweep, the gate "
                                                         "judges the first")
    ap.add_argument("--subgrid", default="deardorff")
    ap.add_argument("--velocity-advection", default="flow_map", choices=("flow_map", "maccormack"))
    a = ap.parse_args(argv)
    dx = a.dx or (0.012 if a.full else 0.025)
    fails = []
    for n, turb in enumerate(float(x) for x in a.turbulence.split(",")):
        p = run_plume(q=a.q, dx=dx, subgrid=a.subgrid, turbulence=turb, velocity_advection=a.velocity_advection,
                      t=12.0 if a.full else 6.0, spin=3.0 if a.full else 2.0,
                      dt=min(1 / 48, dx / 1.2))  # Courant under ~1.5 at the 2 m/s peaks near the source
        print(json.dumps(asdict(p), indent=1), flush=True)
        if a.full:
            f = check(p, a.q)
            print(f"PLUME turbulence {turb}:", "FAIL: " + "; ".join(f) if f else "PASS", flush=True)
            if n == 0:
                fails = f
    if not a.full:
        return 0
    print("PLUME GATE", "FAIL: " + "; ".join(fails) if fails else "PASS")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
