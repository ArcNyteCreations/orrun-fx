# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth in FLIP water, both ways (solvers/liquid.py set_surface, solvers/cloth_unified.py set_surface_flow): the
water takes the cloth's drag impulse as a force on its faces and the cloth follows the water through an implicit
drag (docs/plans/unified-solid-solver.md item 6)."""

import numpy as np
import pytest

pytest.importorskip("slangpy")


@pytest.fixture(scope="module")
def vulkan():
    from orrunfx.simkit import device

    try:
        device.make_device()
    except Exception as e:  # no Vulkan driver at all
        pytest.skip(f"no Vulkan device: {e}")


def test_the_water_takes_exactly_the_impulse_the_cloth_hands_it(vulkan):
    """No gravity, no walls: a cloth point's impulse spread over a call's substeps comes out as the particles'
    momentum change (within 10%: the pressure solve's free surface, held at zero pressure, trades a little
    momentum with the air)."""
    from orrunfx.flip.core import FlipCore
    from orrunfx.flip.gates import seed_box

    dx = 0.04
    x = seed_box((0, 0, 0), (0.4, 0.4, 0.4), dx / 2)
    c = FlipCore(dx, x, np.zeros_like(x), gravity=(0, 0, 0), flip=1.0)
    m = c.rho_dx3 / 8.0
    j = np.array([[0.0, 0.0, -0.02], [0.01, 0.0, 0.0]])
    c.set_sheet(np.array([[0.2, 0.2, 0.2], [0.1, 0.3, 0.25]]), j)
    c.run(1 / 48)
    p = m * c.read("v").astype(np.float64).sum(0)
    assert np.linalg.norm(p - j.sum(0)) < 0.1 * np.linalg.norm(j.sum(0)), (p, j.sum(0))
    wet, u = c.sheet_water()
    assert (wet > 0.9).all() and np.isfinite(u).all()  # both points sat in full water every substep
    c.set_sheet(np.zeros((0, 3)), np.zeros((0, 3)))


def _drop(two_way: bool):
    from orrunfx.core.commands import Engine
    from orrunfx.scene.scene import Strap

    e = Engine()
    e.set_tank([0.0, 0.0, 0.0], [0.4, 0.4, 0.4])
    e.create_object("liquid_body", "water", lo=[0.0, 0.0, 0.0], hi=[0.4, 0.4, 0.2], cell=0.02)
    e.scene.straps.append(Strap("sheet", (0.1, 0.2, 0.25), (0.3, 0.2, 0.25), width=0.2, across=(0, 1, 0),
                                resolution=0.02, material="cotton"))  # fmt: skip
    if not two_way:
        e.scene.settings.cloth_unified = False  # a file from before format 20: cloth passes through water
    e.step(12)
    sim = e.sim
    return sim.solvers["cloth"].positions("sheet"), sim.solvers["liquid"].velocities()


def test_a_cotton_sheet_dropped_on_water_lands_on_it_and_leaves_it_calm(vulkan):
    pytest.importorskip("newton")
    p, v = _drop(True)
    assert 0.17 < p[:, 2].mean() < 0.21  # on the surface (0.2 m, within about a cell)
    assert np.abs(v).mean() < 0.02  # a 6 g sheet barely stirs 32 kg of water
    p_old, _ = _drop(False)
    assert p_old[:, 2].mean() < 0.05  # without the rule (older files) it falls through to the floor
