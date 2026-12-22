# SPDX-License-Identifier: GPL-3.0-or-later
"""Sleeping rigid islands (solvers/rigid_sleep.py, docs/SPARSE_SOLVERS.md)."""

import numpy as np
import pytest
import warp as wp

from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Breakable, RigidBox, Scene, Settings, Tank


def pile(sleep: bool, n: int = 3, drop: RigidBox | None = None) -> Scene:
    s = Scene(settings=Settings(device="cpu", sleep=sleep), tank=Tank((-1, -1, 0), (1, 1, 6)))
    k = 0
    for i in range(n):
        for j in range(n):
            at = (-0.8 + 1.6 * i / max(n - 1, 1), -0.8 + 1.6 * j / max(n - 1, 1), 0.1 + 0.02 * k)
            s.rigid_boxes.append(RigidBox(f"b{k}", at, (0.08, 0.08, 0.08),
                                          density=600.0))
            k += 1
    if drop is not None:
        s.rigid_boxes.append(drop)
    return s


def heights(sim) -> np.ndarray:
    return sim.solvers["rigid"].body_transforms()[:, 2].copy()


def test_identical_while_nothing_sleeps():
    """Sleeping on or off, every frame is bit-identical until the first island falls asleep."""
    a, b = Simulation(pile(True)), Simulation(pile(False))
    for _ in range(6):  # boxes still falling: nothing can be quiet for 0.5 s yet
        a.step(1)
        b.step(1)
        assert a.stats()["rigid"]["sleep"]["asleep"] == 0
        np.testing.assert_array_equal(a.solvers["rigid"].body_transforms(), b.solvers["rigid"].body_transforms())


def test_settled_pile_sleeps_and_stays_put():
    a, b = Simulation(pile(True)), Simulation(pile(False))
    a.step(48)
    b.step(48)
    st = a.stats()["rigid"]["sleep"]
    assert st["asleep"] == 9 and st["awake"] == 0
    np.testing.assert_allclose(heights(a), heights(b), atol=2e-3)


def test_dropped_box_wakes_the_box_it_lands_on():
    """A box dropped on a sleeping one wakes it (and its island) and both end where they would awake."""
    drop = RigidBox("late", (0.0, 0.0, 5.0), (0.08, 0.08, 0.08), density=600.0)  # lands at about frame 24
    a, b = Simulation(pile(True, drop=drop)), Simulation(pile(False, drop=drop))
    a.step(21)
    b.step(21)
    sl = a.solvers["rigid"].sleep
    asleep = sl.asleep.numpy().astype(bool)
    assert asleep[:9].all() and not asleep[9], "the pile sleeps while the late box is still falling"
    a.step(36)
    b.step(36)
    assert sl.wakes > 0, "the late box woke the pile"
    np.testing.assert_allclose(a.solvers["rigid"].body_transforms()[:, :3], b.solvers["rigid"].body_transforms()[:, :3],
                               atol=5e-3)
    assert heights(a)[9] == pytest.approx(0.24, abs=0.01)  # stacked on the centre box, not inside it


def test_force_from_a_coupled_solver_wakes_a_sleeper():
    from orrunfx.coupling.interfaces import ForceBatch

    a = Simulation(pile(True, n=1))
    a.step(30)
    r = a.solvers["rigid"]
    assert r.sleep.stats()["asleep"] == 1
    m = float(r.model.body_mass.numpy()[0])
    up = wp.array([[0.0, 0.0, 3.0 * m * 9.81]], dtype=wp.vec3, device="cpu")
    r.apply_forces(ForceBatch(up, wp.zeros(1, dtype=wp.vec3, device="cpu")))
    z0 = heights(a)[0]
    a.step(1)
    assert r.sleep.stats()["asleep"] == 0
    assert heights(a)[0] > z0 + 0.01


def test_glued_wall_sleeps_whole_and_breaks_when_hit():
    """A breakable sleeps as one island with its glue; a slug falling on it wakes it and still breaks it."""
    s = Scene(settings=Settings(device="cpu"), tank=Tank((-1, -1, 0), (1, 1, 6)))
    s.breakables.append(Breakable("wall", (0.0, 0.0, 0.3), (0.3, 0.03, 0.3), material="concrete", pieces=8, seed=1,
                                  strength=0.05))
    s.rigid_boxes.append(RigidBox("slug", (0.0, 0.0, 5.5), (0.04, 0.04, 0.04), density=7800.0))
    sim = Simulation(s)
    sl = sim.solvers["rigid"].sleep
    sim.step(20)
    asleep = sl.asleep.numpy().astype(bool)
    assert asleep[1:].all() and not asleep[0], "the wall sleeps whole while the slug falls"
    assert sim.stats()["rigid"]["breakables"]["wall"]["broken"] == 0
    sim.step(16)
    assert sim.stats()["rigid"]["breakables"]["wall"]["broken"] > 0


def test_frame_graph_replay_matches_direct_steps():
    """Sleeping decisions sit between frames, so recorded frames replay them exactly (Newton's solver: a Warp graph)."""
    scene = pile(True)
    scene.settings.rigid_engine = "newton"
    a = Simulation(scene)
    b = Simulation(scene)
    b.scheduler.graphs = False
    a.step(30)
    b.step(30)
    assert a.scheduler.graph_frames > 0
    np.testing.assert_array_equal(a.solvers["rigid"].body_transforms(), b.solvers["rigid"].body_transforms())
    np.testing.assert_array_equal(a.solvers["rigid"].sleep.asleep.numpy(), b.solvers["rigid"].sleep.asleep.numpy())


def test_reset_wakes_everything():
    a = Simulation(pile(True, n=2))
    a.step(30)
    assert a.stats()["rigid"]["sleep"]["asleep"] == 4
    a.reset()
    assert a.stats()["rigid"]["sleep"]["asleep"] == 0
    assert not (a.solvers["rigid"].model.body_flags.numpy() & 2).any()


def test_old_scene_files_load_with_sleep_off():
    from orrunfx.scene import fileformat as F

    old = {"format": {"name": "orrun-scene", "version": 1}, "settings": {"fps": 24.0}}
    new, done = F.migrate(old)
    assert new["settings"]["sleep"] is False and done
    assert Settings().sleep is True


@pytest.mark.serial
def test_a_settled_pile_costs_far_less_asleep():
    """Speed gate (docs/SPARSE_SOLVERS.md): 72 boxes settled on the floor, 12 frames, sleeping vs awake."""
    import time

    from orrunfx_testing import check_speed

    def settled(sleep: bool) -> float:
        sim = Simulation(pile(sleep, n=6))
        sim.step(40)  # settle (and fall asleep)
        t = time.perf_counter()
        sim.step(12)
        return (time.perf_counter() - t) / 12

    awake, asleep = settled(False), settled(True)
    check_speed(asleep * 3 < awake, f"settled pile: {asleep * 1e3:.1f} ms a frame asleep vs {awake * 1e3:.1f} ms awake")


def test_a_sleeping_pile_takes_no_steps_until_something_pushes_it():
    from orrunfx.coupling.interfaces import ForceBatch

    s = pile(True, n=2)
    assert s.settings.rigid_engine == "slang"
    pytest.importorskip("slangpy")
    a = Simulation(s)
    a.step(40)
    r = a.solvers["rigid"]
    steps, x = int(r.core.read("counters", np.int32)[1]), r.body_transforms()
    a.step(5)
    assert int(r.core.read("counters", np.int32)[1]) == steps
    np.testing.assert_array_equal(r.body_transforms(), x)
    n = r.core.nb
    f = np.zeros((n, 3), np.float32)
    f[0, 0] = 5.0 * float(r.core.mass[0]) * 9.81

    def push(f):
        r.apply_forces(ForceBatch(wp.array(f, dtype=wp.vec3, device="cpu"), wp.zeros(n, dtype=wp.vec3, device="cpu")))

    push(0.001 * f)  # a breath: stays asleep
    a.step(1)
    assert int(r.core.read("counters", np.int32)[1]) == steps
    push(f)
    a.step(2)
    assert int(r.core.read("counters", np.int32)[1]) > steps
    assert np.abs(r.body_transforms()[0, 0] - x[0, 0]) > 1e-3
