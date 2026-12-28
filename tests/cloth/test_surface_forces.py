# SPDX-License-Identifier: GPL-3.0-or-later
"""Forces from another solver on the cloth surface (hair pushing a hood)."""

import numpy as np
import pytest

from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Garment, Panel, Scene

SQ = [(0.0, 0.0), (0.2, 0.0), (0.2, 0.2), (0.0, 0.2)]


def hung():
    s = Scene()
    s.garments.append(Garment("g", [Panel("p", SQ, position=(0, 0, 1.0), rotation=(90, 0, 0))], [], resolution=0.02))
    s.attachments += [Attachment("g", "p:2", "world")]  # hung by its top edge
    return s


@pytest.mark.usefixtures("vulkan")
def test_surface_forces_push_the_cloth_and_clear():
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
