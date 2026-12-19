# SPDX-License-Identifier: GPL-3.0-or-later
"""Field hashes of a set of gas scenes, for checking that a change of the tile index changes no number
(docs/plans/sims-gas-b2a.md). Run it on two commits on the same machine and compare the JSON:

    python -m orrunfx.gas.index_gate out.json            # Warp CPU twin and the simkit engine (lavapipe or GPU)
    python -m orrunfx.gas.index_gate out.json --engine vk

Every scene hashes every field of the grid (active voxels in tile order, so slot numbers do not matter), the
active tiles, each coarse multigrid level's fields and the pressure iterations of every step. The scenes cover
what the index is used for: stencils at tile edges, back-traces that leave the home tile by more than one tile
(fast wind), two plumes far apart (tiles spread over the domain), closed walls, sources, fire, turbulence, rigid boxes rasterized into the gas and dragged by it, and the coarse levels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from typing import Any

import numpy as np

from .settings import BOX, SPHERE, Channel, GasSettings, Source
from .tiles import HI_Z, LO_Z

SMOKE = Source(shape=SPHERE, transform=(0, 0, 0.15, 0, 0, 0, 1), size=(0.12,) * 3,
               values={"density": 1.0, "temperature": 300.0}, noise=0.5, seed=3)


def _h(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _grid_hash(g) -> dict:
    out = {"tiles": _h(g.active_tiles())}
    for name in sorted(g.fields):
        out[name] = _h(g.values(name))
    return out


def _solver_hash(s, iters) -> dict:
    out = {"fine": _grid_hash(s.grid), "iterations": iters}
    levels = s.pressure.levels
    for q, lvl in enumerate(levels):
        out[f"level{q}"] = _grid_hash(lvl.grid)
    return out


def _make(engine: str, st: GasSettings, chans, sources, fire=False, turbulence=False) -> Any:
    from .combustion import Combustion, Turbulence

    if engine == "warp":
        from .solver import GasSolver

        s = GasSolver(st, [Channel(**vars(c)) for c in chans], device="cpu")
    else:
        from . import vk

        s = vk.VkGasSolver(st, [Channel(**vars(c)) for c in chans])
    s.sources = [replace(x) for x in sources]
    reactions: list[Any] = s.reactions
    forces: list[Any] = s.forces
    if fire:
        if engine == "warp":
            reactions.append(Combustion())
        else:
            from . import vk

            reactions.append(vk.VkCombustion())
    if turbulence:
        if engine == "warp":
            forces.append(Turbulence(strength=4.0, size=0.2, seed=5))
        else:
            from . import vk

            forces.append(vk.VkTurbulence(strength=4.0, size=0.2, seed=5))
    return s


def _run(s, steps: int, dt: float) -> dict:
    iters = []
    try:
        for _ in range(steps):
            iters.append(int(s.step(dt)["pressure_iterations"]))
        return _solver_hash(s, iters)
    finally:
        if hasattr(s, "close"):
            s.close()


def scenes() -> dict:
    """name -> (settings, channels, sources, options, steps, dt)."""
    two = [Channel("density"), Channel("temperature", decay=0.6, threshold=0.5)]
    fuel = Source(shape=BOX, transform=(0, 0, 0.1, 0, 0, 0.3826834, 0.9238795), size=(0.1, 0.06, 0.05),
                  values={"fuel": 1.0, "temperature": 700.0}, velocity=(0.0, 0.0, 0.5), seed=9)
    fire_ch = two + [Channel("fuel"), Channel("flame", decay=0.5)]
    streak = Source(shape=BOX, transform=(-3.0, 0.0, 0.3, 0, 0, 0, 1), size=(1.5, 0.12, 0.12),
                    values={"density": 1.0, "temperature": 320.0}, noise=0.5, seed=7)
    far = [replace(SMOKE), replace(SMOKE, transform=(6.0, 0.0, 0.15, 0, 0, 0, 1), seed=4)]
    return {
        "smoke_maccormack": (GasSettings(lo=(-0.5, -0.5, 0), hi=(0.5, 0.5, 1.5), dx=0.04), two, [replace(SMOKE)],
                             {}, 10, 1 / 48),
        "smoke_conservative": (GasSettings(lo=(-0.5, -0.5, 0), hi=(0.5, 0.5, 1.5), dx=0.04,
                                           scalar_advection="conservative"), two, [replace(SMOKE)], {}, 8, 1 / 48),
        "fire_turbulence_box_source": (GasSettings(lo=(-0.4, -0.4, 0), hi=(0.4, 0.4, 1.2), dx=0.04,
                                                   scalar_advection="conservative", vorticity=0.5), fire_ch, [fuel],
                                       {"fire": True, "turbulence": True}, 8, 1 / 48),
        "closed_walls": (GasSettings(lo=(-0.3, -0.3, 0), hi=(0.3, 0.3, 0.6), dx=0.03, closed=63 & ~HI_Z,
                                     scalar_advection="conservative"), two, [replace(SMOKE)], {}, 6, 1 / 48),
        "cross_wind": (GasSettings(lo=(-0.3, -0.3, 0), hi=(0.3, 0.3, 0.6), dx=0.03, closed=LO_Z, wind=(0.4, 0.0, 0.0),
                                   scalar_advection="conservative"), two, [replace(SMOKE)], {}, 6, 1 / 48),
        # back-traces leave the home tile by about 4 tiles a step (wind 30 m/s along -x, 0.32 m tiles, dt 1/24)
        "fast_wind_backtrace": (GasSettings(lo=(-6.0, -0.4, 0), hi=(1.0, 0.4, 0.8), dx=0.04, wind=(-30.0, 0.0, 0.0)),
                                two, [streak], {}, 4, 1 / 24),
        # two plumes 6 m apart: two tile groups far apart in the index
        "two_far_plumes": (GasSettings(lo=(-0.5, -0.5, 0), hi=(6.5, 0.5, 1.0), dx=0.04), two, far, {}, 6, 1 / 48),
    }


def run(engines=("warp", "vk"), only=None, log=print) -> dict:
    out: dict = {}
    for name, (st, chans, srcs, opts, steps, dt) in scenes().items():
        if only and name not in only:
            continue
        for engine in engines:
            t = time.perf_counter()
            s = _make(engine, st, chans, srcs, **opts)
            out[f"{engine}/{name}"] = _run(s, steps, dt)
            log(f"{engine}/{name}: {time.perf_counter() - t:.1f} s")
    if not only or "rigid_crate" in only:
        for engine in engines:
            t = time.perf_counter()
            out[f"{engine}/rigid_crate"] = _crate(engine)
            log(f"{engine}/rigid_crate: {time.perf_counter() - t:.1f} s")
    return out


def _crate(engine: str) -> dict:
    """A crate falling through a smoke column: boxes rasterized into the gas and dragged by it."""
    from ..core.simulation import Simulation
    from ..scene.scene import GasDomain, GasSource, RigidBox, Scene, Settings, Tank

    sc = Scene(settings=Settings(device="cpu"))
    sc.add(GasDomain("air", lo=(-0.4, -0.4, 0.0), hi=(0.4, 0.4, 1.2), voxel_size=0.05,
                     engine="warp" if engine == "warp" else "simkit", subgrid="none"))
    sc.add(GasSource("fire", center=(0.0, 0.0, 0.2), size=(0.12, 0.12, 0.12)))
    sc.tank = Tank((-0.4, -0.4, 0.0), (0.4, 0.4, 0.4))
    sc.add(RigidBox("crate", position=(0.0, 0.0, 0.6), half_extents=(0.05, 0.05, 0.05)))
    sim = Simulation(sc)
    sim.step(2)
    solvers: dict[str, Any] = dict(sim.solvers)
    g = solvers["gas"].gas
    out = _solver_hash(g, [])
    out["crate"] = _h(solvers["rigid"].body_transforms())
    if hasattr(g, "close"):
        g.close()
    return out


def compare(a: dict, b: dict) -> list[str]:
    """Differences between two runs (empty when every hash agrees)."""
    bad = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            bad.append(f"{k}: only in one run")
            continue
        for part in sorted(set(a[k]) | set(b[k])):
            if a[k].get(part) != b[k].get(part):
                bad.append(f"{k}/{part}: {a[k].get(part)} != {b[k].get(part)}")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--engine", choices=("warp", "vk", "both"), default="both")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--against", help="earlier JSON to compare with")
    a = ap.parse_args(argv)
    engines = ("warp", "vk") if a.engine == "both" else (a.engine,)
    res = run(engines, a.only)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)
    if a.against:
        with open(a.against) as f:
            bad = compare(json.load(f), res)
        print("\n".join(bad) if bad else "all hashes agree")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
