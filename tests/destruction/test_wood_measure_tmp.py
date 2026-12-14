# SPDX-License-Identifier: GPL-3.0-or-later
"""TEMPORARY (issue 345): the oak post's first cracks on this machine's device. Removed before merge."""

import platform
import warnings
from dataclasses import replace

import numpy as np
import pytest

from orrunfx.core.commands import Engine
from test_wood_grain import _post  # noqa: E402


@pytest.mark.parametrize("run", range(6))
def test_measure_oak_first_cracks(run):
    e = Engine()
    name = _post(e)
    e.scene.breakables = [replace(b, strength=0.1) for b in e.scene.breakables]
    e.create_object("rigid_box", "hammer", position=[0, 0, 0.62], half_extents=[0.08, 0.08, 0.08], density=7850.0,
                    velocity=[0, 0, -3.0])
    first, frame = None, None
    for i in range(4):
        e.step(1)
        glue = e.sim.solvers["rigid"].glue
        broken = glue.broken_mask()
        if broken.any():
            first, frame = broken.copy(), i + 1
            break
    c = np.array([float(bd.normal[2]) ** 2 for bd in glue.bonds])
    mine = np.array([bd.group == name for bd in glue.bonds])
    across = int((first & mine & (c > 0.5)).sum()) if first is not None else -1
    along = int((first & mine & (c <= 0.5)).sum()) if first is not None else -1
    warnings.warn(f"WOODMEASURE run={run} host={platform.node()} device={e.sim.device} frame={frame} "
                  f"across={across} along={along}", stacklevel=1)
