# SPDX-License-Identifier: GPL-3.0-or-later
"""Seconds a frame of metal sheets being hit, torn and hung on bolts (slang-render cmd=)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from orrunfx.core.simulation import Simulation  # noqa: E402
from orrunfx.scene.scene import MetalSheet, RigidBox, Scene  # noqa: E402


def shot(speed: float, tear: float, resolution: float) -> Scene:
    s = Scene()
    s.metal_sheets.append(MetalSheet("plate", position=(0, 0, 1), size=(1.0, 1.0), rotation=(90, 0, 0), resolution=resolution,
                                     thickness=0.0015, tear=tear))
    s.rigid_boxes.append(RigidBox("slug", position=(0, -0.12, 1), half_extents=(0.06,) * 3, density=7800, velocity=(0, speed, 0)))
    return s


for name, args in {"dent, 5 cm": (5.0, 0.0, 0.05), "dent, 1 cm": (5.0, 0.0, 0.01), "tear, 1.25 cm": (40.0, 1.0, 0.05), "tear, 0.5 cm": (40.0, 1.0, 0.02)}.items():
    sim = Simulation(shot(*args))
    took = []
    for _ in range(12):
        t = time.perf_counter()
        sim.step(1)
        took.append(time.perf_counter() - t)
    metal = sim.solvers["metal"]
    print(f"{name}: {len(metal.positions('plate'))} points, s a frame {' '.join(f'{t:.2f}' for t in took)}; {metal.dent('plate')}", flush=True)
    sim.close()
