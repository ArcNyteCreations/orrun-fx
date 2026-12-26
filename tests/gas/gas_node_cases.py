# SPDX-License-Identifier: GPL-3.0-or-later
"""What the smoke step nodes (core/gas_nodes.py) give, for every node and setting, as arrays.

``tests/data/gas/node_answers.npz`` holds these answers from the Warp solver the nodes ran on until 2026-12-26, so
test_gas_nodes.py can hold the Vulkan engine to them. The solver is gone: don't write the file again from the engine
it checks. A new case gets a test of its own."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orrunfx.core import gas_nodes as GN
from orrunfx.core import nodegraph as G
from orrunfx.core.geometry import Geometry

ANSWERS = Path(__file__).resolve().parents[1] / "data" / "gas" / "node_answers.npz"


def run(kind: str, geo: Geometry, frame: float = 5.0, **params) -> Geometry:
    t = G.NODE_TYPES[kind]
    p = {**t.defaults, **params}
    for k, v in p.items():
        t.params[k].check(k, v)
    return t.cook(G.Ctx("n", frame=frame, fps=24.0), {"geometry": geo}, p)["geometry"]


def volume(**params) -> Geometry:
    return run("gas_volume", Geometry(), **{"center": (0.0, 0.0, 0.6), "size": (1.2, 1.2, 1.2), "voxel": 0.05, **params})


def puff(**params) -> Geometry:
    """Smoke and heat in a ball off the middle, in a swirling flow that is not free of divergence."""
    g = run("gas_emit", volume(**params), center=(0.05, 0.0, 0.35), size=(0.4, 0.4, 0.4), temperature=350.0, velocity=(0.3, 0.0, 0.8))
    m = GN.gas_mask(g)
    x, y, z = np.asarray(g.P, np.float64)[m].T
    vel = np.array(g.read("point", "vel"), np.float64)
    vel[m] += np.stack([np.sin(5 * y) - 0.4 * x, np.cos(4 * x + 1) * 0.5, np.sin(3 * x) * np.cos(4 * z)], 1)
    g.set_attrib("point", "vel", vel)
    return g


def balls() -> Geometry:
    g = volume()
    pts = Geometry.from_points(np.array([[0.0, 0.0, 0.3], [0.21, -0.1, 0.42], [0.55, 0.55, 1.1]]))
    return Geometry.merge([g, pts]) if g.count("point") else GN.Volume.of(g, "t").replace(pts, Geometry())


def fast() -> Geometry:
    g = puff()
    g.set_attrib("point", "vel", np.array(g.read("point", "vel")) * 12.0)
    return g


def chain() -> Geometry:
    g = volume(size=(1.2, 1.2, 1.6), center=(0.0, 0.0, 0.8))
    for f in range(1, 9):
        g = run("gas_emit", g, f, center=(0.0, 0.0, 0.2), size=(0.3, 0.3, 0.3), temperature=400.0, noise=0.5)
        g = run("gas_advect", g, f)
        g = run("gas_buoyancy", g, f, weight=0.05)
        g = run("gas_vorticity", g, f, strength=0.4)
        g = run("gas_diffuse", g, f, rate=0.002)
        g = run("gas_project", g, f)
        g = run("gas_dissipate", g, f, rate=0.4)
    return g


CASES = {
    "emit ball": lambda: run("gas_emit", volume(), noise=0.0, velocity=(0.2, -0.5, 1.0)),
    "emit box": lambda: run("gas_emit", puff(), source="box", center=(0.1, 0.1, 0.5), size=(0.5, 0.2, 0.3), density=1.5, temperature=-50.0),
    "emit add": lambda: run("gas_emit", puff(), mode="add", density=3.0, temperature=900.0, noise=0.7, noise_size=0.13, seed=4),
    "emit noise": lambda: run("gas_emit", volume(), noise=1.0, noise_size=0.2, seed=9),
    "emit particles": lambda: run("gas_emit", balls(), source="particles", size=(0.3, 0.3, 0.3), velocity=(0.0, 1.0, 0.0)),
    "emit particles add": lambda: run("gas_emit", balls(), source="particles", size=(0.3, 0.3, 0.3), mode="add"),
    **{f"advect sharp={a} mass={b}": lambda a=a, b=b: run("gas_advect", puff(), sharp=a, keep_mass=b) for a in (True, False) for b in (True, False)},
    "advect fast": lambda: run("gas_advect", fast()),
    "buoyancy": lambda: run("gas_buoyancy", puff(), lift=1.5, weight=0.3, ambient=280.0, gravity=(1.0, 0.0, -9.0)),
    "buoyancy smoke alone": lambda: run("gas_buoyancy", puff(channels="density"), weight=0.5),
    "buoyancy heat alone": lambda: run("gas_buoyancy", puff(channels="temperature fuel")),
    "vorticity": lambda: run("gas_vorticity", puff(), strength=1.2),
    "vorticity everywhere": lambda: run("gas_vorticity", puff(), strength=0.7, everywhere=True),
    "diffuse": lambda: run("gas_diffuse", puff(), channels="density vel", rate=0.004),
    "diffuse many passes": lambda: run("gas_diffuse", puff(walls="open"), channels="temperature", rate=0.2),
    "project open": lambda: run("gas_project", puff(walls="open")),
    "project floor": lambda: run("gas_project", puff(walls="floor"), tolerance=1e-6, iterations=500),
    "project box": lambda: run("gas_project", puff(walls="box"), tolerance=1e-6, iterations=500),
    "project cut short": lambda: run("gas_project", puff(), iterations=3),
    "dissipate": lambda: run("gas_dissipate", puff(), channels="density temperature", rate=2.0),
    "chain": chain,
}


def fields(g: Geometry) -> dict[str, np.ndarray]:
    m = GN.gas_mask(g)
    names = ["vel", "pressure", *GN.Volume.of(g, "t").channels]
    return {"voxel": np.asarray(g.read("point", "voxel"))[m].astype(np.int16),
            **{n: np.asarray(g.read("point", n))[m].astype(np.float32) for n in names}}


if __name__ == "__main__":
    np.savez_compressed(sys.argv[1], **{f"{c}|{n}": a for c, make in CASES.items() for n, a in fields(make()).items()})
