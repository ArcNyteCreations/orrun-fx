# SPDX-License-Identifier: GPL-3.0-or-later
"""Forces from another solver on the cloth surface (hair pushing a hood): VBD takes them, ZOZO refuses."""

import numpy as np
import pytest

from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Garment, Panel, Scene

SQ = [(0.0, 0.0), (0.2, 0.0), (0.2, 0.2), (0.0, 0.2)]


def hung(backend="vbd"):
    s = Scene()
    s.settings.cloth_backend = backend
    s.garments.append(Garment("g", [Panel("p", SQ, position=(0, 0, 1.0), rotation=(90, 0, 0))], [], resolution=0.02))
    s.attachments += [Attachment("g", "p:2", "world")]  # hung by its top edge
    return s


def test_vbd_surface_forces_push_the_cloth_and_clear():
    sim = Simulation(hung())
    try:
        c = sim.solvers["cloth"]
        n = c.objects["g"]["count"]
        f = np.zeros((n, 3), np.float32)
        f[:, 1] = 0.02  # 2 cN per point, sideways: about the cloth's own weight per point
        c.set_surface_forces("hair", f)
        sim.step(12)
        pushed = float(c.positions("g")[:, 1].max())
        assert pushed > 0.02, pushed
        c.set_surface_forces("hair", None)
        sim.step(24)
        assert float(c.positions("g")[:, 1].max()) < pushed  # swings back once the push stops
        with pytest.raises(ValueError, match="surface forces"):
            c.set_surface_forces("hair", np.zeros((n + 1, 3)))
    finally:
        sim.close()


def test_zozo_refuses_surface_forces():
    from orrunfx.solvers.cloth_zozo import ZozoClothSolver

    ZozoClothSolver.set_surface_forces(None, "hair", None)  # clearing is fine
    with pytest.raises(NotImplementedError, match="bake that solver first"):
        ZozoClothSolver.set_surface_forces(None, "hair", np.zeros((3, 3)))
