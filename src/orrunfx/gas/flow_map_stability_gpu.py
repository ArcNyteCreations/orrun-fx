# SPDX-License-Identifier: GPL-3.0-or-later
"""Does flow-map air keep its energy in bounds? (docs/plans/sims-together.md, gate M1.) Swirling air in a closed box
with no forces can only lose energy, so any rise over an earlier low is the solver's own. Then a fine-grid plume
(dx 0.012), which blew up with maps of a fixed length. Each case runs with the stretch limit off and on.

A plain script for slang-render's cmd input: ``python src/orrunfx/gas/flow_map_stability_gpu.py`` (``--quick``: 24
voxels a side, for lavapipe)."""

from __future__ import annotations

import json
import sys
import time

import numpy as np

LIMIT = 0.01  # M1: energy rise over an earlier low, 200 steps


def swirl(n: int, kmax: float = 3.0, seed: int = 1) -> np.ndarray:
    """(3, n, n, n) smooth random velocity, largest component 1: waves up to ``kmax`` per box side, -5/3 spectrum."""
    rng = np.random.default_rng(seed)
    k = np.sqrt(sum(a**2 for a in np.meshgrid(*[np.fft.fftfreq(n) * n] * 3, indexing="ij")))
    amp = np.where((k > 0) & (k <= kmax), np.where(k > 0, k, 1.0) ** (-11 / 6), 0.0)
    u = np.stack([np.fft.ifftn(np.fft.fftn(rng.normal(size=(n,) * 3)) * amp).real for _ in range(3)])
    return (u / np.abs(u).max()).astype(np.float32)


def box(n=64, courant=1.5, flow_map_steps=5, clamp=True, strain=1.0, steps=200, advection="flow_map") -> dict:
    """Energy of the swirl in a closed box of ``n`` voxels a side. The step is ``courant`` at the starting speed."""
    from orrunfx.gas import vk
    from orrunfx.gas.settings import Channel, GasSettings

    st = GasSettings(lo=(0, 0, 0), hi=(1, 1, 1), dx=1.0 / n, closed=63, buoyancy=0.0, vorticity=0.0, pad=0,
                     velocity_advection=advection, flow_map_steps=flow_map_steps, flow_map_clamp=clamp,
                     flow_map_strain=strain)
    s = vk.VkGasSolver(st, [Channel("density", threshold=-1.0)])  # every tile stays awake
    t0 = time.time()
    try:
        g = s.grid
        g.set_tiles(np.stack(np.meshgrid(*[np.arange(a) for a in g.tiles_shape], indexing="ij"), -1)
                    .reshape(-1, 3).astype(np.int32))
        for name, a in zip("uvw", swirl(n), strict=True):
            f = np.zeros(g.dense(name).shape, np.float32)
            f[:n, :n, :n] = a
            g.set_dense(name, f)
        pl = s.r.plan()
        s._walls(pl)
        pl.add("gas_fill", g.threads, g.addr, p=(g["expansion"],), s=(0.0,))
        s._project(pl)
        pl.run()

        def energy() -> float:
            return float(sum((g.values(c).astype(np.float64) ** 2).sum() for c in "uvw"))

        dt = courant * g.dx / s.max_speed()
        e, cycles = [energy()], 0
        for i in range(steps):
            s.step(dt)
            if s._fm_k == 0:  # the newest velocity is a whole one only at the end of a cycle
                cycles += 1
                e.append(energy())
            if not np.isfinite(e[-1]) or e[-1] > 10 * e[0]:
                break
    finally:
        s.close()
    a = np.array(e) / e[0]
    rise = float((a / np.minimum.accumulate(a)).max() - 1.0) if np.isfinite(a).all() else float("inf")
    return {"case": "box", "n": n, "courant": courant, "map": flow_map_steps, "clamp": clamp, "strain": strain,
            "advection": advection, "steps": i + 1, "cycles": cycles, "rise": round(rise, 4),
            "left": round(float(a[-1]), 3), "s": round(time.time() - t0, 1)}


def plume(dx=0.012, half=0.3, top=1.0, seconds=4.0, strain=1.0, flow_map_steps=5, advection="flow_map",
          subgrid="deardorff", budget=420.0) -> dict:
    """Top speed of the plume gate's 6 kW source (plume_gate.py) on a fine grid. It blows up past 5x its usual speed."""
    from orrunfx.gas import vk
    from orrunfx.gas.settings import SPHERE, Channel, GasSettings, Source

    st = GasSettings(lo=(-half, -half, 0.0), hi=(half, half, top), dx=dx, closed=16, scalar_advection="conservative",
                     vorticity=0.0, subgrid=subgrid, seed=1, velocity_advection=advection,
                     flow_map_steps=flow_map_steps, flow_map_strain=strain)
    s = vk.VkGasSolver(st, [Channel("temperature", threshold=0.05)])
    dt, t, t0, peak, blew, i, cycles = min(1 / 48, dx / 1.2), 0.0, time.time(), [], None, 0, 0
    try:
        s.sources = [Source(shape=SPHERE, transform=(0, 0, 0.1, 0, 0, 0, 1), size=(0.06,) * 3, values={},
                            heat_release=6.0, inflow_turbulence=0.3, seed=1)]
        while t < seconds and time.time() - t0 < budget:
            s.step(dt)
            t, i = t + dt, i + 1
            cycles += s._fm_k == 0
            v = s.max_speed()
            peak.append(v)
            if not np.isfinite(v) or v > 25.0:
                blew = round(t, 3)
                break
    finally:
        s.close()
    p = np.array(peak)
    return {"case": "plume", "dx": dx, "strain": strain, "map": flow_map_steps, "advection": advection,
            "subgrid": subgrid, "seconds": round(t, 2), "blew_up_at": blew, "steps": i, "cycles": int(cycles),
            "max": round(float(p.max()), 2), "median": round(float(np.median(p)), 2),
            "speeds": p[:: max(len(p) // 20, 1)].round(2).tolist(), "s": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    quick = "--quick" in (sys.argv[1:] if argv is None else argv)
    fails = []

    def show(r: dict, judged: bool) -> None:
        print(json.dumps(r), flush=True)
        if judged and r["case"] == "box" and not r["rise"] <= LIMIT:
            fails.append(f"box n={r['n']} courant={r['courant']} clamp={r['clamp']}: energy rose {r['rise']:.1%}")
        if judged and r["case"] == "plume" and r["blew_up_at"] is not None:
            fails.append(f"plume dx={r['dx']} blew up at {r['blew_up_at']} s")

    if quick:
        for strain in (0.0, 1.0):
            show(box(24, strain=strain, steps=60), strain == 1.0)
    else:
        show(box(64, advection="maccormack"), False)
        for n in (64, 128):
            for courant, clamp in ((1.0, True), (1.5, True), (1.5, False)):
                for strain in (0.0, 0.5, 1.0, 2.0):
                    show(box(n, courant=courant, clamp=clamp, strain=strain), strain == 1.0 and clamp)
        show(plume(advection="maccormack"), False)
        for strain in (0.0, 0.5, 1.0, 2.0):
            show(plume(strain=strain), strain == 1.0)
        show(plume(strain=0.0, subgrid="none"), False)
        from orrunfx.gas import ring_gate

        r = ring_gate.run_ring("flow_map", r_dx=24.0, radii=2.0)  # a ring must still travel at its speed
        print(json.dumps({"case": "ring", "ratio": r.ratio, "gamma_kept": r.gamma_kept,
                          "energy_kept_per_radius": r.energy_kept_per_radius, "s": r.seconds}), flush=True)
        if abs(r.ratio - 1.0) > 0.10:
            fails.append(f"ring speed {r.ratio:.3f} of Saffman's")
    print("FLOW MAP STABILITY", "FAIL: " + "; ".join(fails) if fails else "PASS", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
