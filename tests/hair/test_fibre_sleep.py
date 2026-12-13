# SPDX-License-Identifier: GPL-3.0-or-later
"""Still fibres sleep (hair/solver.py, docs/SPARSE_SOLVERS.md)."""

import time

import numpy as np
import pytest
import warp as wp

from orrunfx.hair.solver import FibreParams, FibreSolver
from orrunfx.hair.strands import Strands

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
    return FibreSolver(tuft(**kw), FibreParams(sleep=sleep), device="cpu")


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


def test_fibres_with_hair_contact_never_sleep():
    """A neighbour can push a sleeping fibre through the hair-hair grid, so with contact on nothing sleeps."""
    from orrunfx.hair.contact import ContactParams

    s = FibreSolver(tuft(), FibreParams(sleep=True, hair_contact=ContactParams(friction=0.3)), device="cpu")
    for _ in range(36):
        s.step(1 / 24)
    assert s.sleeping() == 0
