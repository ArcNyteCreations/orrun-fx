# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate G1 for gas without a box (docs/plans/sims-cache-boxless.md): the air kept awake round the smoke must be wide
enough that its edge (open air at rest, pressure 0) does not pull on the plume. A warm puff rises out past the top
of a small nominal box; ``pad`` tiles of still air stay awake round it. Pad 2 must match a pad 8 reference: plume
top within 2 %, mass within 1 %, width at half height within 5 %.

    python -m orrunfx.gas.open_gate            # pads 1, 2 and 8 on the simkit engine (lavapipe or GPU), JSON out
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import numpy as np

from .settings import SPHERE, Channel, GasSettings, Source
from .tiles import LO_Z, TILE

PUFF = Source(shape=SPHERE, transform=(0, 0, 0.15, 0, 0, 0, 1), size=(0.1,) * 3,
              values={"density": 1.0, "temperature": 300.0}, noise=0.0, seed=3)
LIMITS = {"top": 0.02, "mass": 0.01, "width": 0.05}


def measure(grid, name: str = "density") -> dict:
    """Plume top (height under which 99 % of the mass lies), mass, and the x spread (standard deviation) of a
    one-voxel slab at half the top, over every awake tile wherever it is."""
    t = grid.active_tiles().astype(np.float64)
    if not len(t):
        return {"top": 0.0, "mass": 0.0, "width": 0.0, "tiles": 0}
    v = grid.tile_values(name).reshape(len(t), TILE, TILE, TILE).astype(np.float64)
    o = np.arange(TILE) + 0.5
    x = np.broadcast_to((t[:, 0, None, None, None] * TILE + o[None, :, None, None]) * grid.dx + grid.origin[0], v.shape)
    z = np.broadcast_to((t[:, 2, None, None, None] * TILE + o[None, None, None, :]) * grid.dx + grid.origin[2], v.shape)
    order = np.argsort(z.ravel(), kind="stable")
    cum = np.cumsum(v.ravel()[order])
    top = float(np.interp(0.99 * cum[-1], cum, z.ravel()[order]))
    w = v * (np.abs(z - top / 2) < grid.dx)
    cx = (w * x).sum() / w.sum()
    width = float(np.sqrt((w * (x - cx) ** 2).sum() / w.sum()))
    return {"top": top, "mass": float(v.sum() * grid.dx**3), "width": width, "tiles": int(grid.n_active)}


def run_puff(pad: int, steps: int = 36, dt: float = 1 / 24, emit_steps: int = 8, dx: float = 0.04) -> dict:
    """A warm puff (source on for ``emit_steps``) rising past the top of a 0.64 m nominal box with a ground."""
    from . import vk

    st = GasSettings(lo=(-0.32, -0.32, 0.0), hi=(0.32, 0.32, 0.64), dx=dx, closed=LO_Z, pad=pad,
                     scalar_advection="conservative")
    s = vk.VkGasSolver(st, [Channel("density"), Channel("temperature", threshold=0.5)])
    try:
        s.sources = [replace(PUFF)]
        t0 = time.perf_counter()
        for i in range(steps):
            s.sources[0].active = i < emit_steps
            s.step(dt)
        out = measure(s.grid)
        out["lost"] = float(s.lost.get("density", 0.0))
        out["seconds"] = time.perf_counter() - t0
        return out
    finally:
        s.close()


def compare(got: dict, ref: dict) -> list[str]:
    """Gate failures of ``got`` against the reference run (empty when it passes)."""
    bad = []
    for k, lim in LIMITS.items():
        err = abs(got[k] - ref[k]) / max(abs(ref[k]), 1e-12)
        if err > lim:
            bad.append(f"{k}: {got[k]:.5g} vs {ref[k]:.5g} ({err:.1%} > {lim:.0%})")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pads", type=int, nargs="+", default=[1, 2, 8])
    ap.add_argument("--reference", type=int, default=8)
    ap.add_argument("--steps", type=int, default=36)
    a = ap.parse_args(argv)
    runs = {p: run_puff(p, a.steps) for p in sorted(set(a.pads) | {a.reference})}
    ref = runs[a.reference]
    out = {str(p): {**r, "fails": compare(r, ref)} for p, r in runs.items()}
    print(json.dumps(out, indent=1))
    return 1 if out.get("2", {}).get("fails") else 0


if __name__ == "__main__":
    raise SystemExit(main())
