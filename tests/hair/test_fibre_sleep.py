# SPDX-License-Identifier: GPL-3.0-or-later
"""Still fibres sleep (hair/solver.py, docs/SPARSE_SOLVERS.md)."""

import time

import numpy as np
import pytest
import warp as wp

from orrunfx.hair.solver import FibreParams, FibreSolver
from orrunfx.hair.strands import Strands

pytestmark = pytest.mark.usefixtures("vulkan")

wp.config.quiet = True


def tuft(S: int = 64, n: int = 12, length: float = 0.05) -> Strands:
    """S straight hairs hanging from a row of roots."""
    roots = np.stack([np.linspace(0, 0.2, S), np.zeros(S), np.zeros(S)], 1)
    P = roots[:, None, :] + np.stack([np.zeros(n), np.zeros(n), -np.linspace(0, length, n)], 1)[None]
    P[:, :, 0] += np.linspace(0, 0.01, n)[None]  # a small groomed lean, so the hold works
    k = S * n
    return Strands(P.reshape(-1, 3).astype(np.float32), np.full(S, n, np.int32), np.full(k, 40e-6, np.float32),
                   np.tile([1.0, 0.0, 0.0], (k, 1)).astype(np.float32), np.array(["hair"] * S, object),
                   np.full((S, 3), -1, np.int64), np.zeros((S, 3), np.float32), np.arange(S))


def solver(sleep: bool, **kw) -> FibreSolver:
    return FibreSolver(tuft(**kw), FibreParams(sleep=sleep))


def test_identical_until_a_fibre_sleeps():
    a, b = solver(True), solver(False)
    for _ in range(6):  # quiet_time is 0.5 s: nothing can sleep in the first quarter second
        a.step(1 / 24)
        b.step(1 / 24)
        assert a.sleeping() == 0
        np.testing.assert_array_equal(a.points(), b.points())


def test_a_resting_groom_sleeps_where_it_rests_and_costs_less():
    a, b = solver(True, S=2000), solver(False, S=2000)
    for _ in range(48):
        a.step(1 / 24)
        b.step(1 / 24)
    assert a.sleeping() == 2000
    np.testing.assert_allclose(a.points(), b.points(), atol=5e-5)  # 0.05 mm

    from orrunfx_testing import check_speed

    def t(s):
        t0 = time.perf_counter()
        for _ in range(12):
            s.step(1 / 24)
        wp.synchronize()
        return time.perf_counter() - t0

    asleep, awake = t(a), t(b)
    check_speed(asleep * 3 < awake, f"2,000 still fibres: {asleep:.3f} s asleep vs {awake:.3f} s awake for 12 frames")


def test_moving_a_root_wakes_only_that_fibre():
    a = solver(True, S=8)
    for _ in range(36):
        a.step(1 / 24)
    assert a.sleeping() == 8
    roots = a.points()[:, 0].copy()
    roots[3, 2] += 0.01
    a.set_roots(roots)
    a.step(1 / 24)
    assert a.asleep.numpy()[3] == 0 and a.sleeping() == 7
    assert a.points()[3, -1, 2] > a.points()[2, -1, 2] + 0.002  # it moved with its root


def test_wind_wakes_every_fibre():
    a = solver(True, S=8)
    for _ in range(36):
        a.step(1 / 24)
    tip = a.points()[:, -1].copy()
    a.p.wind = (5.0, 0.0, 0.0)
    a.step(1 / 24)
    assert a.sleeping() == 0
    assert (a.points()[:, -1, 0] > tip[:, 0]).all()


@pytest.mark.parametrize("version", [1, 2, 3])
def test_fibre_solver_node_versions(version):
    import orrunfx.hair.nodes  # noqa: F401
    from orrunfx.core import nodegraph as G

    t = G.NODE_VERSIONS["hair_sim"][version]
    assert ("sleep" in t.defaults) == (version == 3)
    if version == 3:
        assert t.defaults["sleep"] is True and t.upgrade({"start": 0})["sleep"] is True


def _settle(s, frames=36):
    for _ in range(frames):
        s.step(1 / 24)


def test_with_hair_contact_a_moving_neighbour_wakes_sleepers():
    """Fibres sleep with hair-hair contact on too; one shaken fibre pushes its neighbours through the grid,
    and those wake instead of hanging still in the way."""
    from orrunfx.hair.contact import ContactParams

    s = FibreSolver(tuft(), FibreParams(sleep=True, hair_contact=ContactParams(friction=0.5)))
    _settle(s, 48)
    before = s.sleeping()
    assert before > 0
    roots = s.points()[:, 0].copy()
    for f in range(4):  # shake the middle fibres' roots sideways
        r = roots.copy()
        r[28:36, 1] += 0.004 * (f + 1)
        s.set_roots(r, None)
        s.step(1 / 24)
    assert before - s.sleeping() > 8  # more than the eight that were shaken woke


def test_cloth_sweeping_through_wakes_sleeping_hair():
    from orrunfx.hair.cloth_contact import ClothContact

    s = FibreSolver(tuft(), FibreParams(sleep=True))
    s.cloth = ClothContact()
    g = np.linspace(-0.1, 0.3, 9)
    X, Y = np.meshgrid(g, np.linspace(-0.1, 0.1, 5))
    tri = []
    for i in range(4):
        for j in range(8):
            a = i * 9 + j
            tri += [[a, a + 1, a + 10], [a, a + 10, a + 9]]
    tri = np.array(tri)

    def sheet(z, vz):
        pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)
        s.cloth.set_surface(pts, np.tile([0.0, 0.0, vz], (len(pts), 1)), tri, np.full(len(tri), 1e-3))

    sheet(-0.3, 0.0)  # far below: nothing touches the hair
    _settle(s)
    assert s.sleeping() == s.S
    for f in range(4):  # rises at 0.5 m/s into the hanging tips
        sheet(-0.07 + 0.5 * f / 24, 0.5)
        s.step(1 / 24)
    assert s.sleeping() < s.S and s.cloth.hits > 0


def test_a_gust_in_the_gas_wakes_sleeping_hair():
    from types import SimpleNamespace

    from orrunfx.gas.settings import Channel, GasSettings
    from orrunfx.gas.vk import VkGasSolver

    gas = VkGasSolver(GasSettings(lo=(-0.2, -0.2, -0.2), hi=(0.4, 0.2, 0.1), dx=0.05),
                      [Channel("density")])  # (hair in a gas that carries heat never sleeps)
    g = gas.grid
    g.set_tiles(g.tiles_in_box((-0.2, -0.2, -0.2), (0.4, 0.2, 0.1)))
    s = FibreSolver(tuft(), FibreParams(sleep=True, air=1.0))
    s.set_air_field(SimpleNamespace(gas=gas))
    _settle(s)
    assert s.sleeping() == s.S  # still air: every fibre sleeps
    g.set_dense("v", np.full(g.shape, 2.0, np.float32))  # a 2 m/s gust across the fibres
    s.step(1 / 24)
    assert s.sleeping() == 0
