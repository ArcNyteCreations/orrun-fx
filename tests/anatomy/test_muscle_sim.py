# SPDX-License-Identifier: GPL-3.0-or-later
"""A2: the muscle rod solver (simulated muscles under the fat and skin)."""

import numpy as np
import pytest
from orrunfx_muscle_gate import arm_gate

from orrunfx.character.core.flesh.gate import pose_at
from orrunfx.character.core.flesh.muscle_sim import MuscleSim
from orrunfx.character.core.flesh.solver import FleshSettings, FleshSolver
from orrunfx.character.core.muscles import MuscleField
from orrunfx.character.core.stub import stub_arm


@pytest.fixture(scope="module")
def arm():
    ch = stub_arm(splats=False)
    return ch, MuscleField(ch)


def test_arm_gate_passes():
    r = arm_gate()
    assert r["passed"], r["checks"]
    assert r["relaxed"]["overshoot_mm"] >= 2.0
    assert r["active_ratio"] <= 0.4


def test_contact_is_what_keeps_muscle_out_of_bone():
    off = arm_gate({"bone_contact": False})
    on = arm_gate()
    assert off["contact"]["bone_mm"] > 5.0  # the kinematic biceps passes through the humerus
    assert on["contact"]["bone_mm"] <= 0.5


def test_rest_pose_holds_still(arm):
    ch, field = arm
    sim = MuscleSim(field, device="cpu")
    for _ in range(24):
        sim.set_pose(field.rest_world)
        sim.step_frame()
    assert np.abs(sim.knots() - field.at_pose().knots).max() < 1e-5


def test_simulated_knots_keep_drawn_volume(arm):
    ch, field = arm
    rest = field.at_pose()
    k = rest.knots.copy()
    k[:, 3:8] += np.array([0.0, 0.01, 0.004])  # a belly pushed sideways: longer chain
    pf = field.at_pose(None, None, k)
    vd = field.drawn_volume(pf.knots, pf.knot_radii)
    assert np.allclose(vd, field.drawn_volume(rest.knots, rest.knot_radii), rtol=1e-9)
    # a longer chain is a thinner muscle
    assert pf.knot_radii[:, 5].max() < rest.knot_radii[:, 5].max()


def test_activation_firms_the_muscle(arm):
    ch, field = arm
    dev = {}
    for a in (0.0, 1.0):
        sim = MuscleSim(field, device="cpu")
        m = sim.names.index("biceps_brachii.L")
        peak = 0.0
        for f in range(16):
            sim.set_pose(pose_at(ch, f / 24, 0.0, 35.0, 0.35), {"biceps_brachii.L": a})
            sim.step_frame()
            peak = max(peak, float(np.linalg.norm(sim.knots()[m] - sim.kinematic()[m], axis=1).max()))
        dev[a] = peak
    assert dev[1.0] < 0.5 * dev[0.0]


def test_skin_rides_simulated_muscles(arm):
    ch, _ = arm
    pts = {}
    for mode in ("kinematic", "sim"):
        sol = FleshSolver(FleshSettings(muscles=mode))
        sol.build(ch, "cpu")
        for f in range(10):
            sol.set_pose(pose_at(ch, f / 24, 0.0, 35.0, 0.35))
            sol.step_frame()
        pts[mode] = sol.points()
        if mode == "sim":
            assert sol.muscle_sim is not None and sol.muscle_sim.frame == 10
    assert np.abs(pts["sim"] - pts["kinematic"]).max() > 1e-4  # jiggle reaches the skin
    assert np.isfinite(pts["sim"]).all()


def test_bad_muscle_mode(arm):
    ch, _ = arm
    with pytest.raises(ValueError):
        FleshSolver(FleshSettings(muscles="wobbly")).build(ch, "cpu")


def test_full_body_muscles_stay_apart():
    from orrunfx.character.core.flesh.pose import world_from_spec
    from orrunfx.character.core.full_body import zanatomy_body

    ch = zanatomy_body()
    field = MuscleField(ch)
    sim = MuscleSim(field, device="cpu")
    arm_j = [j for j in ch.skeleton.joints if "uparm" in j or "clavicle" in j]
    for f in range(8):
        sim.set_pose(world_from_spec(ch, {j: [0.0, 2.0 * f, 0.0] for j in arm_j}))
        sim.step_frame()
    free = ~sim.pinned
    assert np.percentile(sim.muscle_penetration()[free], 99) < 0.001
    assert sim.bone_penetration().max() < 0.0005
    assert sim.memory_bytes() < 64 * 2**20


def test_full_body_gate_on_cuda():
    """By-hand gate numbers on the GPU pod (skipped without CUDA). Speed is reported, and only
    warned about here: the pod's timing is checked by reading this test's output."""
    import warnings

    import warp as wp
    from orrunfx_muscle_gate import full_body_gate

    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("needs CUDA")
    r = full_body_gate(device="cuda:0")
    print("A2 full body:", {k: v for k, v in r.items() if k != "thresholds"})
    assert r["volume_error"] < 0.02
    assert r["device_mb"] < 64
    if r["frame_ms"] > 4.0:
        msg = f"A2 full-body muscles {r['frame_ms']:.2f} ms per frame on {r['device']} (target 4)"
        warnings.warn(msg, stacklevel=1)


def test_a_held_pose_sleeps_and_any_change_wakes_it(arm):
    """orrun-fx docs/SPARSE_SOLVERS.md: once pose and activation hold and the knots are still, frames cost
    nothing; a new pose or activation wakes the muscles. Until then a run is the same as without sleep."""
    ch, field = arm
    a = MuscleSim(field, device="cpu")
    b = MuscleSim(field, {"sleep": False}, device="cpu")
    bent = pose_at(ch, 1.0, 0.0, 35.0, 0.35)  # the swing, held
    for f in range(40):
        w = pose_at(ch, f / 24, 0.0, 35.0, 0.35)
        for s in (a, b):
            s.set_pose(w)
            s.step_frame()
        if not a.asleep:
            np.testing.assert_array_equal(a.knots(), b.knots())
    assert a.asleep and a.frames_asleep > 0
    assert np.abs(a.knots() - b.knots()).max() < 1e-4
    a.set_pose(bent, {ch.muscles[0].name: 1.0})  # activation alone wakes it
    assert not a.asleep
    a.step_frame()
    assert not a.asleep
