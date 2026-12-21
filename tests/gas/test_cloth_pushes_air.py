# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth pushes the air back (unified cloth in a gas, two way): the drag impulse the cloth takes from the air goes
into the air's faces (gas/coupling.py PointImpulses), on both gas engines."""

import numpy as np
import pytest

from orrunfx.core.simulation import Simulation
from orrunfx.gas.coupling import AIR_DENSITY, PointImpulses
from orrunfx.gas.solver import GasSettings, GasSolver
from orrunfx.scene.scene import Attachment, GasDomain, Scene, Settings, Strap


def _momentum(gs) -> np.ndarray:
    g = gs.grid
    dx3 = float(g.dx) ** 3
    n = g.n_active * 512
    read = g.field_numpy if hasattr(g, "field_numpy") else (lambda c: g[c].numpy())
    return np.array([np.asarray(read(c)[:n], np.float64).sum() for c in ("u", "v", "w")]) * AIR_DENSITY * dx3


def _apply(gs, push, vk: bool, tiles: bool = True) -> None:
    if tiles:
        gs.update_tiles()
    if vk:
        pl = gs.r.plan()
        push(gs, pl, 0.01)
        pl.run()
    else:
        push(gs, 0.01)


@pytest.mark.parametrize("engine", ["warp", "vk"])
def test_point_impulses_put_their_momentum_into_the_air(engine):
    st = GasSettings(lo=(0.0, 0.0, 0.0), hi=(1.0, 1.0, 1.0), dx=0.05)
    if engine == "vk":
        from orrunfx.core import vulkan_backend

        if not vulkan_backend.pick().usable:
            pytest.skip("no Vulkan device (hardware or lavapipe)")
        from orrunfx.gas import vk

        gs = vk.VkGasSolver(st, [])
    else:
        gs = GasSolver(st, [], device="cpu")
    push = PointImpulses()
    gs.forces.append(push)
    rng = np.random.default_rng(1)
    p = rng.uniform(0.3, 0.7, (50, 3))
    j = rng.normal(0.0, 1e-4, (50, 3))
    push.add(p, j)
    assert gs.grid.n_active == 0
    _apply(gs, push, engine == "vk")
    assert gs.grid.n_active > 0  # the tiles round the points came alive
    np.testing.assert_allclose(_momentum(gs), j.sum(0), rtol=1e-4, atol=1e-9)
    before = _momentum(gs)
    _apply(gs, push, engine == "vk", tiles=False)  # handed in once: a second step adds nothing
    np.testing.assert_allclose(_momentum(gs), before, atol=1e-12)


def _falling_strap(two_way: bool):
    sc = Scene(settings=Settings(device="cpu"))
    sc.settings.cloth_unified = two_way
    sc.add(GasDomain("air", lo=(-0.6, -0.6, 0.0), hi=(0.6, 0.6, 1.2), voxel_size=0.1, wind=(0.0, 0.0, 0.0)))
    sc.add(Strap("flag", start=(-0.3, 0.0, 0.9), end=(0.3, 0.0, 0.9), width=0.3, material="cotton", resolution=0.05))
    sc.attachments.append(Attachment("flag", "start", "world"))
    sc.coupling = [{"source": "gas", "target": "cloth", "mode": "field"}]
    return Simulation(sc, cloth_backend="auto")


def test_a_swinging_sheet_pushes_the_air_down():
    from orrunfx.solvers import cloth_unified

    if not cloth_unified.available()[0]:
        pytest.skip(cloth_unified.available()[1])
    sim = _falling_strap(True)
    assert type(sim.solvers["cloth"]).__name__ == "UnifiedClothSolver"
    sim.step(6)
    gs = sim.solvers["gas"].gas
    pw = _momentum(gs)[2]
    assert pw < -1e-5, pw  # the sheet swung down and dragged air with it
    old = _falling_strap(False)  # a file from before format 19: the cloth feels the air, the air not the cloth
    old.step(6)
    assert abs(_momentum(old.solvers["gas"].gas)[2]) < 1e-9
