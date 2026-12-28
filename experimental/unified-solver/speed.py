# SPDX-License-Identifier: GPL-3.0-or-later
"""Milliseconds a frame of the cloth solver on three scenes, for settings of its linear solve: the cloth gate's tunic (sewn
onto the swaying torso, straps and buckles left out), a drape on a sphere, two layers dropped on a box (slang-render cmd=).
Also cloth points inside the body and cloth through cloth at the end. CASES picks scenes, FRAMES how long."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from orrunfx.solid.checks import crossings  # noqa: E402

FRAMES = int(os.environ.get("FRAMES", "48"))
DEVICE = os.environ.get("DEVICE", "cuda:0")
# nodes of the coarse level (0 = none), rounds of the linear solve
WAYS = {"60 rounds": (0, 60), "30 rounds, coarse level": (48, 30), "15 rounds, coarse level": (48, 15), "8 rounds, coarse level": (48, 8)}


def tunic_scene():
    from orrunfx.scene.presets import cloth_gate

    s = cloth_gate(resolution=0.03, device=DEVICE, motion=True)
    s.straps.clear()
    s.hardware.clear()
    s.attachments[:] = [a for a in s.attachments if a.object == "tunic"]
    return s


def sphere_mesh(r=0.25, n=24, c=(0.0, 0.0, 0.6)):
    u, v = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False), indexing="ij")
    p = np.stack([np.sin(u) * np.cos(v), np.sin(u) * np.sin(v), np.cos(u)], -1).reshape(-1, 3) * r + c
    tris = []
    m = 2 * n
    for i in range(n - 1):
        for j in range(m):
            a, b, cc, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j
            tris += [(a, b, cc), (a, cc, d)]
    return p, np.array(tris)


def drape_scene():
    from orrunfx.scene.scene import Garment, MeshCollider, Panel, Scene, Settings

    p, t = sphere_mesh()
    s = Scene(settings=Settings(device=DEVICE))
    s.mesh_colliders.append(MeshCollider("ball", points=p.tolist(), triangles=t.tolist()))
    s.garments.append(Garment("sheet", [Panel("p", [(0, 0), (0.8, 0), (0.8, 0.8), (0, 0.8)], position=(-0.4, -0.4, 0.95))],
                              resolution=0.02, sew_time=0.0))
    return s


def layers_scene():
    from orrunfx.scene.scene import Garment, Panel, Scene, Settings

    s = Scene(settings=Settings(device=DEVICE))
    for k, z in enumerate((0.3, 0.33)):
        s.garments.append(Garment(f"layer{k}", [Panel("p", [(0, 0), (0.6, 0), (0.6, 0.6), (0, 0.6)],
                                                       position=(-0.3 + 0.05 * k, -0.3, z))], resolution=0.025,
                                  sew_time=0.0))
    return s


SCENES = {"tunic": tunic_scene, "drape": drape_scene, "layers": layers_scene}


def penetrations(sim, x: np.ndarray) -> int:
    """Cloth points more than 1 mm inside a box collider (animated boxes at the end) or a mesh collider."""
    n = 0
    sc = sim.scene
    from scipy.spatial.transform import Rotation

    from orrunfx.solvers.animated import sample

    for b in sc.animated_boxes:  # the box where it is now (keys interpolated), not at its first key
        p, q = sample(b, sim.time)
        R = Rotation.from_quat(q).as_matrix()
        loc = (x - p) @ R
        inside = np.all(np.abs(loc) < np.asarray(b.half_extents) - 1e-3, axis=1)
        n += int(inside.sum())
    for mc in sc.mesh_colliders:
        p = np.asarray(mc.points)
        c = p.mean(0)
        r = np.linalg.norm(p - c, axis=1).mean()
        n += int((np.linalg.norm(x - c, axis=1) < r - 1e-3).sum())
    return n


def show(case: str, name: str, coarse: int, rounds: int) -> None:
    from orrunfx.core.simulation import Simulation

    s = SCENES[case]()
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        c.core.coarse, c.core.cg_iterations = coarse, rounds
        times = []
        for _ in range(FRAMES):
            t = time.perf_counter()
            sim.step(1)
            times.append(time.perf_counter() - t)
        names = [g.name for g in s.garments]
        xs = [c.positions(n) for n in names]
        first = np.cumsum([0, *(len(x) for x in xs)])
        tris = np.concatenate([np.asarray(c.triangles(n)) + a for n, a in zip(names, first, strict=False)])
        x = np.concatenate(xs)
        print(f"SPEED {case} | {name}: {1000 * np.median(times[1:]):.1f} ms/frame, {len(x)} points, inside the body {penetrations(sim, x)}, "
              f"crossings {crossings(x, tris)}, nan {int(np.isnan(x).sum())}", flush=True)  # fmt: skip
    finally:
        sim.close()


for case in os.environ.get("CASES", "tunic,drape,layers").split(","):
    for name, way in WAYS.items():
        show(case, name, *way)
