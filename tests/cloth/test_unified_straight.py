# SPDX-License-Identifier: GPL-3.0-or-later
"""Woven cloth gives less once its threads are pulled straight, and only after it is sewn (solvers/cloth_unified.py _stiffen)."""

import numpy as np
import pytest

from orrunfx.cloth import materials as mats
from orrunfx.cloth.outfit import Outfit, dress
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Scene

pytestmark = pytest.mark.usefixtures("vulkan")


@pytest.mark.parametrize(("material", "limited"), [("cotton", True), ("spandex", False)])
def test_the_limit_comes_on_after_the_seams_are_shut(material, limited):
    s = Scene()
    dress(s, Outfit.from_dict({"resolution": 0.08, "pieces": [{"kind": "top", "material": material}]}))
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        assert bool(c._straight) == limited
        if not limited:
            return
        sim.step(1)
        assert c._sew_for > 0 and not c.core.m.tri_lock[:, 1].any()
        c.time = c._sew_for + 10.0
        c._stiffen()
        f = mats.sheet(material)
        lock = c.core.m.tri_lock
        assert np.allclose(lock[:, 0], 1.0 + f.straight) and np.allclose(lock[:, 1], (mats.STIFFENS - 1.0) * f.stretch)
        assert np.array_equal(c.core.b["tri_lock"].to_numpy().view(np.float32)[: lock.size], lock.ravel())
    finally:
        sim.close()
