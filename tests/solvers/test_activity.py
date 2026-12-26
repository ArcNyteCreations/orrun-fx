# SPDX-License-Identifier: GPL-3.0-or-later
"""Activity regions: busy simulations freeze out of view and carry on once they matter (core/activity.py,
docs/SPARSE_SOLVERS.md "View- and influence-driven activation")."""

import time

import numpy as np
import pytest
import warp as wp
from orrunfx_testing import check_speed

from orrunfx.core.activity import DORMANT, IN_VIEW, INFLUENCING, relevance
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import GasDomain, GasSource, RigidBox, Scene, Settings

wp.config.quiet = True


def view(eye, target, fov=50.0, near=0.1, far=200.0) -> np.ndarray:
    """An OpenGL view-projection matrix looking from ``eye`` at ``target`` (z up)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, (0.0, 0.0, 1.0))
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    v = np.eye(4)
    v[0, :3], v[1, :3], v[2, :3] = s, u, -f
    v[:3, 3] = -v[:3, :3] @ eye
    t = 1.0 / np.tan(np.radians(fov) / 2)
    p = np.zeros((4, 4))
    p[0, 0], p[1, 1] = t, t
    p[2, 2], p[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
    p[3, 2] = -1.0
    return p @ v


AT_A = view((0.0, -8.0, 3.0), (0.0, 0.0, 1.0))  # village A round the origin; village B is 100 m away in +x
AT_B = view((100.0, -8.0, 3.0), (100.0, 0.0, 1.0))


def test_relevance_in_view_influencing_and_dormant():
    lo = np.array([[-0.5, -0.5, 0], [3.0, -0.5, 0], [100, 0, 0], [-0.5, 30, 0]], float)
    hi = lo + 1.0
    speed = np.array([0.0, 0.0, 0.0, 12.0])  # the last is behind the camera's side but fast
    rel = relevance(lo, hi, speed, [AT_A], lookahead=1.0, margin=0.5)
    assert rel[0] == IN_VIEW and rel[2] == DORMANT
    near = relevance(lo[:2] + [[0, 0, 0], [-30, -30, 0]], hi[:2] + [[0, 0, 0], [-30, -30, 0]], [20.0, 0.0],
                     [AT_A], lookahead=1.0)
    assert near[0] == IN_VIEW and near[1] in (INFLUENCING, DORMANT)
    assert relevance(lo, hi, speed, []).tolist() == [DORMANT] * 4  # no views: the caller runs everything


def villages(**settings) -> Scene:
    s = Scene(settings=Settings(device="cpu", **settings))
    for v, x0 in (("a", 0.0), ("b", 100.0)):
        for i in range(3):
            s.rigid_boxes.append(RigidBox(f"{v}{i}", (x0 + 0.5 * i, 0.0, 2.0 + 0.3 * i), (0.1, 0.1, 0.1)))
    return s


def xs(sim, village):
    """Positions of one village's boxes (the first three bodies are village A's)."""
    q = sim.solvers["rigid"].body_transforms()
    return q[:3, :3].copy() if village == "a" else q[3:, :3].copy()


@pytest.mark.usefixtures("vulkan")
def test_off_screen_island_freezes_and_carries_on_when_seen():
    sim, ref = Simulation(villages()), Simulation(villages())
    assert sim.set_views([AT_A])
    sim.step(1)  # relevance is decided between frames
    ref.step(1)
    b0 = xs(sim, "b")
    for _ in range(6):
        sim.step(1)
        ref.step(1)
    np.testing.assert_array_equal(xs(sim, "b"), b0)  # village B froze in mid-air
    np.testing.assert_allclose(xs(sim, "a"), xs(ref, "a"), atol=1e-6)  # what is seen runs as without views
    assert sim.stats()["rigid"]["frozen"]["bodies"] == 3
    sim.set_views([AT_B])
    sim.step(1)  # thawed between frames: B falls on from where it stopped, at the speed it had
    sim.step(2)
    assert (xs(sim, "b")[:, 2] < b0[:, 2] - 0.02).all()
    assert sim.stats()["rigid"]["frozen"]["bodies"] == 3  # now A waits


@pytest.mark.usefixtures("vulkan")
def test_no_views_and_repeatable_runs_change_nothing():
    a, b = Simulation(villages()), Simulation(villages(repeatable=True))
    assert b.set_views([AT_A]) is False
    c = Simulation(villages())
    c.set_views([AT_A])
    c.set_views([])  # closing the views runs everything again
    for _ in range(5):
        for s in (a, b, c):
            s.step(1)
    np.testing.assert_array_equal(a.solvers["rigid"].body_transforms(), c.solvers["rigid"].body_transforms())
    np.testing.assert_allclose(a.solvers["rigid"].body_transforms(), b.solvers["rigid"].body_transforms(), atol=1e-5)
    assert b.stats()["activity"]["on"] is False


def fire_far_away() -> Scene:
    s = villages()
    s.add(GasDomain("air", lo=(99.0, -1.0, 0.0), hi=(101.0, 1.0, 3.0), voxel_size=0.08))
    s.add(GasSource("fire", center=(100.0, 0.0, 0.3), size=(0.3, 0.3, 0.2), fuel=1.0, temperature=600.0,
                    density=0.0))
    return s


@pytest.mark.usefixtures("vulkan")
def test_a_fire_out_of_view_freezes_and_saves_its_time():
    sim, ref = Simulation(fire_far_away()), Simulation(fire_far_away())
    for s in (sim, ref):
        s.step(4)  # the fire starts
    sim.set_views([AT_A])
    sim.step(1)
    smoke = sim.solvers["gas"].gas.total("density")
    t0 = time.perf_counter()
    sim.step(4)
    seen_a = (time.perf_counter() - t0) / 4
    t0 = time.perf_counter()
    ref.step(4)
    all_on = (time.perf_counter() - t0) / 4
    g = sim.stats()["gas"]
    assert g["frozen"] and g["frozen_steps"] > 0
    assert sim.solvers["gas"].gas.total("density") == smoke  # held as it was
    check_speed(seen_a * 2 < all_on, f"fire out of view: {seen_a * 1e3:.0f} ms a frame vs {all_on * 1e3:.0f} ms")
    sim.set_views([AT_B])
    sim.step(2)
    assert not sim.stats()["gas"]["frozen"]
