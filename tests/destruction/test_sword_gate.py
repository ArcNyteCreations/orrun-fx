# SPDX-License-Identifier: GPL-3.0-or-later
"""The F3 gate (docs/FIELD_MODELING.md): a sword modeled with fields, every part a real material, in one shot.

Its steel blade is struck and bends and rings back, its oak grip and guard catch from a torch and keep
burning once the torch is out, and the tang never lets go of the grip. About four minutes on a CPU."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from orrunfx.core.commands import Engine

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_field_shells import _lifted_sword  # noqa: E402


def sword_shot(e: Engine) -> None:
    """The gate scene: sword held in a vise by its grip, a torch under the guard for half a second, a 1.8 kg
    block swung into the blade's upper half at 4 m/s."""
    _lifted_sword(e)
    e.add_joint("vise", "sword_grip", "world", kind="fixed", point=[0, 0, 0.93])
    e.create_object("gas_domain", "air", lo=[-0.35, -0.35, 0.6], hi=[0.35, 0.35, 1.5], voxel_size=0.04, closed=[])
    e.create_object("gas_source", "torch", center=[0, 0.06, 0.88], size=[0.04, 0.04, 0.04], temperature=900.0,
                    fuel=1.0, density=0.1, end=12)
    e.create_object("rigid_box", "bat", position=[0, 0.1, 1.62], half_extents=[0.05, 0.03, 0.05], density=3000.0,
                    velocity=[0, -4.0, 0])


@pytest.mark.nightly
def test_the_sword_bends_burns_and_holds():
    e = Engine()
    sword_shot(e)
    sh = e.scene.metal_sheets[0]
    P = np.asarray(sh.points) + np.asarray(sh.position)
    tip = int(np.argmax(P[:, 2]))
    dy, flame = [], []
    for _ in range(18):
        e.step(1)
        x = e.sim.solvers["metal"].positions("sword_steel")
        assert np.isfinite(x).all()
        dy.append(float(x[tip, 1] - P[tip, 1]))
        flame.append(e.sim.solvers["gas"].stats()["flame"])
    dy = np.array(dy)
    gas = e.sim.solvers["gas"].stats()
    # bends: the tip is driven well over 10 cm, swings back past straight, and settles near it (spring steel)
    assert dy.min() < -0.10 and dy[3:].max() > 0.0, dy
    assert np.abs(dy[-4:]).max() < 0.12, dy
    # burns: every piece of grip and guard alight, and flame still coming after the torch went out (frame 12)
    assert gas["burning"]["alight"] == 8, gas
    assert min(flame[14:]) > 0.5 * max(flame[:12]) > 0.0, flame
    # holds: the tang's held points never tore out, and the steel took no lasting stretch
    assert e.sim.solvers["metal"].core.welds_broken() == 0
    assert e.sim.solvers["metal"].stats()["sheets"]["sword_steel"]["plastic_stretch"] < 0.01
