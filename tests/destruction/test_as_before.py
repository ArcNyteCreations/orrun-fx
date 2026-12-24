# SPDX-License-Identifier: GPL-3.0-or-later
"""Scenes from before the film layer (docs/plans/destruction-film.md O1, T3): the same pieces, bonds and dents.

``tests/data/destruction_before.json`` was written by this file's ``measure`` run on the code before it
(glass: on a processor without AVX-512, whose maths library picks the other signs for a pane's axes)."""

import json
from pathlib import Path

import numpy as np
import pytest

from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Breakable, MetalSheet, RigidBox, Scene

DATA = Path(__file__).parents[1] / "data" / "destruction_before.json"


def _scene(kind: str) -> Scene:
    s = Scene()
    if kind == "plate":
        s.metal_sheets.append(MetalSheet("plate", position=(0, 0, 1.0), size=(0.6, 0.6), resolution=0.06))
        s.rigid_boxes.append(RigidBox("ram", (0, 0, 1.2), (0.08, 0.08, 0.08), density=7800.0, velocity=(0, 0, -5.0)))
        return s
    s.breakables.append(Breakable("w", (0, 0, 0.4), (0.5, 0.08, 0.4), material=kind, pieces=14, seed=5, impact=(0.1, -0.08, 0.5)))
    s.rigid_boxes.append(RigidBox("ram", (0.1, -0.4, 0.5), (0.1, 0.1, 0.1), density=7800.0, velocity=(0, 9.0, 0)))
    return s


def measure(kind: str) -> dict:
    sim = Simulation(_scene(kind))
    if kind == "plate":
        sim.step(4)
        x = np.asarray(sim.solvers["metal"].positions("plate"), float)
        return {"points": len(x), "low": float(x[:, 2].min()), "mean": float(x[:, 2].mean())}
    r = sim.solvers["rigid"]
    fr = r.breakables[0].fracture
    t = r.core.bonds
    out = {"pieces": len(fr.pieces), "volumes": [float(p.volume) for p in fr.pieces],
           "centres": np.array([p.centre for p in fr.pieces]).ravel().tolist(), "bonds": np.stack([t.a, t.b], 1).tolist(),
           "strength": t.strength.sum(0).tolist(), "stiffness": float(np.sum(t.stiffness)), "bodies": r.core.nb}
    sim.step(3)
    out["broken"] = int(r.glue.broken_mask().sum())
    return out


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize("kind", ["concrete", "glass", "oak", "plate"])
def test_what_was_there_builds_and_breaks_as_it_did(kind):
    was, now = json.loads(DATA.read_text(encoding="utf-8"))[kind], measure(kind)
    assert now.keys() == was.keys()
    for k, v in was.items():
        if k == "broken":  # (rounding differs a little from card to card)
            assert abs(now[k] - v) <= max(1, 0.1 * v)
        elif k in ("bonds", "pieces", "points", "bodies"):
            assert now[k] == v, k
        else:
            assert now[k] == pytest.approx(v, rel=1e-4, abs=1e-6), k
