# SPDX-License-Identifier: GPL-3.0-or-later
"""Still garments and straps sleep in the cloth solver (docs/SPARSE_SOLVERS.md)."""

import time

import numpy as np
import pytest

from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import (
    Attachment,
    Garment,
    Panel,
    RigidBox,
    Scene,
    Settings,
    Tank,
)


def curtains(sleep: bool, n: int = 2, box: bool = False, z: float = 0.6) -> Scene:
    s = Scene(settings=Settings(device="cpu", sleep=sleep), tank=Tank((-2, -2, 0), (2, 2, 4)))
    for i in range(n):
        outline = [(0.0, 0.0), (0.3, 0.0), (0.3, 0.3), (0.0, 0.3)]
        s.garments.append(Garment(f"c{i}", [Panel("p", outline, position=(-1.5 + 0.6 * i, 0.0, z),
                                                  rotation=(90.0, 0.0, 0.0), material="cotton")],
                                  resolution=0.05, sew_time=0.0))
        s.attachments.append(Attachment(f"c{i}", "p:2"))
    if box:  # a box on the floor beside the first curtain, and one far away
        s.rigid_boxes.append(RigidBox("near", (-1.35, 0.25, 0.05), (0.05, 0.05, 0.05), density=300.0))
        s.rigid_boxes.append(RigidBox("far", (1.5, 1.5, 0.05), (0.05, 0.05, 0.05), density=300.0))
        s.coupling.append({"source": "rigid", "target": "cloth", "mode": "lagged"})
    return s


def pts(sim):
    return sim.solvers["cloth"].state_0.particle_q.numpy().copy()


@pytest.mark.usefixtures("vulkan")
def test_identical_until_a_piece_sleeps():
    a, b = Simulation(curtains(True)), Simulation(curtains(False))
    for _ in range(4):
        a.step(1)
        b.step(1)
        assert not any(a.solvers["cloth"].asleep.values())
        np.testing.assert_array_equal(pts(a), pts(b))


@pytest.mark.usefixtures("vulkan")
def test_hanging_curtains_sleep_where_they_hang_and_cost_less():
    a, b = Simulation(curtains(True, n=4)), Simulation(curtains(False, n=4))
    a.step(16)
    b.step(16)
    assert all(a.solvers["cloth"].asleep.values())
    np.testing.assert_allclose(pts(a), pts(b), atol=3e-3)

    from orrunfx_testing import check_speed

    def t(sim):
        t0 = time.perf_counter()
        sim.step(6)
        return time.perf_counter() - t0

    asleep, awake = t(a), t(b)
    check_speed(asleep * 1.5 < awake, f"4 still curtains: {asleep:.2f} s asleep vs {awake:.2f} s awake for 6 frames")


@pytest.mark.usefixtures("vulkan")
def test_a_collider_moving_nearby_wakes_sleeping_cloth():
    """Boxes at rest let the curtain sleep; one moving far away leaves it asleep; one moving beside it wakes it
    at the next handover."""
    a = Simulation(curtains(True, n=1, box=True, z=0.15))
    a.step(30)
    c = a.solvers["cloth"]
    r = a.solvers["rigid"]
    assert c.asleep["c0"]

    def push(body):
        qd = r.state_0.body_qd.numpy()
        qd[body, :3] = (0.0, -1.0, 0.0)
        r.state_0.body_qd.assign(qd)
        r.sleep.reset()
        a.step(1)

    push(1)
    assert c.asleep["c0"], "a box moving 3 m away does not wake it"
    push(0)
    assert not c.asleep["c0"]


@pytest.mark.usefixtures("vulkan")
def test_a_garment_frozen_off_screen_waits_and_swings_on_when_seen_again():
    s = curtains(False)
    s.settings.gravity = (0.0, 3.0, -9.81)  # sets them swinging
    a = Simulation(s)
    c = a.solvers["cloth"]
    a.step(3)
    assert len(c.regions()) == 2
    c.set_relevance([1, 0], "freeze")  # the second is out of sight
    first, second = (slice(o["start"], o["start"] + o["count"]) for o in c.objects.values())
    before = pts(a)
    going = c.frozen["c1"].copy()
    a.step(2)
    np.testing.assert_array_equal(pts(a)[second], before[second])
    assert np.abs(pts(a)[first] - before[first]).max() > 5e-3
    c.set_relevance(None)
    np.testing.assert_array_equal(c.state_0.particle_qd.numpy()[second], going)
    a.step(1)
    assert np.abs(pts(a)[second] - before[second]).max() > 2e-3


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize("what", ["lets go", "drag"])
def test_sleeping_cloth_wakes_when_a_pin_lets_go_or_a_drag_starts(what):
    s = curtains(True, n=1)
    if what == "drag":
        s.attachments.append(Attachment("c0", "p@0.15,0.05", "world", path=[(0.9, -1.35, 0.0, 0.65), (1.1, -1.35, 0.2, 0.65)]))
    else:
        s.attachments[0].release = 0.9
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        sim.step(20)  # 0.83 s
        assert c.asleep["c0"]
        before = pts(sim)
        sim.step(8)  # 1.17 s
        moved = pts(sim) - before
    finally:
        sim.close()
    assert moved[:, 2].max() < -0.2 if what == "lets go" else moved[:, 1].max() > 0.15
