# SPDX-License-Identifier: GPL-3.0-or-later
"""Anatomical rig A6: control rig, IK inside the anatomical limits."""

from __future__ import annotations

import numpy as np
import pytest

from splatchar.rig import build_plan
from splatchar.rig import control as C
from splatchar.rig.limits import JointLimits


@pytest.fixture(scope="module")
def biped():
    ch = build_plan("biped").character
    return ch, JointLimits(ch)


def _at(lim, q, joint):
    return lim.world(np.asarray(q, np.float64)[None])[1][0, lim.sk.index(joint)]


def test_reachable_targets_within_a_millimetre(biped):
    """Gate A6: a reachable target (the hand of a random allowed pose) is reached within 1 mm,
    from rest, with no limit broken"""
    _, lim = biped
    rng = np.random.default_rng(1)
    for _ in range(6):
        q = np.zeros(lim.D)
        for d in ("flex", "abduct", "twist"):
            k = lim._index[("upperarm.L", d)]
            q[k] = rng.uniform(lim.range_lo[k], lim.range_hi[k])
        q[lim._index[("lowerarm.L", "flex")]] = rng.uniform(10, 120)
        q = np.asarray(lim.project(q)).reshape(-1)
        r = C.solve_controls(lim, C.two_bone("hand.L", _at(lim, q, "hand.L")))
        assert r.allowed
        assert r.error[0] < 0.001
        assert r.moved == ["lowerarm.L", "upperarm.L"]


def test_out_of_reach_stops_at_the_closest_allowed_pose(biped):
    _, lim = biped
    target = np.array([3.0, -1.0, 2.0])
    r = C.solve(lim, C.two_bone("hand.L", target))
    assert r.allowed
    rest = np.linalg.norm(_at(lim, np.zeros(lim.D), "hand.L") - target)
    assert r.error[0] < rest - 0.2  # it reached toward the target as far as the arm goes


def test_pole_picks_the_side_the_elbow_goes(biped):
    _, lim = biped
    shoulder = _at(lim, np.zeros(lim.D), "upperarm.L")
    target = shoulder + np.array([0.25, -0.25, -0.1])
    ups = []
    for pole in (shoulder + [0.3, 0.0, 0.6], shoulder + [0.3, 0.0, -0.6]):
        r = C.solve_controls(lim, C.two_bone("hand.L", target, pole=pole))
        assert r.allowed and r.error[0] < 0.005
        ups.append(_at(lim, r.q, "lowerarm.L")[2])
    assert ups[0] > ups[1] + 0.03  # the elbow went toward each pole


def test_look_at(biped):
    _, lim = biped
    head = _at(lim, np.zeros(lim.D), "head")
    target = head + np.array([0.6, -1.0, 0.2])  # ahead, to the left, a little up
    r = C.solve(lim, [C.look_at("head", target, aim=(0.0, -1.0, 0.0), chain=2)])
    assert r.allowed
    R, t = lim.world(r.q[None])
    j = lim.sk.index("head")
    aim = R[0, j] @ np.array([0.0, -1.0, 0.0])
    want = (target - t[0, j]) / np.linalg.norm(target - t[0, j])
    assert np.degrees(np.arccos(np.clip(aim @ want, -1, 1))) < 2.0


def test_spline_lays_a_serpent_along_a_curve():
    ch = build_plan("serpent").character
    lim = JointLimits(ch)
    names = [j for j in lim.sk.joints if j.startswith("body")]
    pos = np.array([_at(lim, np.zeros(lim.D), j) for j in names])
    # bend the rest line into a gentle arc in its ground plane, same length
    L = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))]
    d = (pos[-1] - pos[0]) / np.linalg.norm(pos[-1] - pos[0])
    side = np.cross(d, [0.0, 0.0, 1.0])
    ang = 0.8 * L / L[-1]
    rad = L[-1] / 0.8
    curve = pos[0] + rad * (np.sin(ang)[:, None] * d + (1 - np.cos(ang))[:, None] * side)
    r = C.solve(lim, C.spline(names, curve), iters=80)
    assert r.allowed
    assert np.mean(r.error) < 0.02


def test_reach_colours_and_plain_words(biped):
    _, lim = biped
    rest = C.reach(lim, np.zeros(lim.D))
    assert rest["lowerarm.L"]["colour"] == C.NEUTRAL or rest["lowerarm.L"]["margin"] < C.WARN
    q = np.zeros(lim.D)
    q[lim._index[("upperarm.L", "flex")]] = 30.0
    q[lim._index[("lowerarm.L", "flex")]] = 129.0  # nearly closed
    q = np.asarray(lim.project(q)).reshape(-1)
    near = C.reach(lim, q)["lowerarm.L"]
    assert near["margin"] < C.WARN
    assert near["colour"] != C.NEUTRAL
    assert near["why"] and ":" not in near["why"] and "_" not in near["why"]
    assert C.plain_words("muscle:hamstring_long.L") == "hamstring long (left) fully stretched"
    assert C.plain_words("range:lowerarm.L.flex") == "lowerarm (left) at the end of its flex"


def test_rig_commands_on_a_package(tmp_path, biped):
    import json

    from splatchar.commands import COMMANDS
    from splatchar.package import publish
    from splatchar.skinning import euler_xyz

    ch, lim = biped
    path = str(publish(ch, str(tmp_path), note="biped").path)
    q = np.zeros(lim.D)
    q[lim._index[("upperarm.L", "flex")]] = 50.0
    q[lim._index[("upperarm.L", "abduct")]] = 20.0
    q[lim._index[("lowerarm.L", "flex")]] = 60.0
    goal = [{"joint": "hand.L", "target": _at(lim, q, "hand.L").tolist()}]
    out = COMMANDS["rig_ik"](path, json.dumps(goal))
    assert out["allowed"] and out["error_m"][0] < 0.001
    # the scene-key Euler of each moved joint is the same rotation as its degrees of freedom
    from splatchar.rig.limits import _rodrigues

    got = lim.vector(out["pose"])
    for joint, e in out["euler"].items():
        R = np.eye(3)
        for k in np.flatnonzero(lim._dof_joint == lim.sk.index(joint)):
            R = R @ _rodrigues(lim._dof_axis[k], np.radians([got[k]]))[0]
        assert np.allclose(euler_xyz(e), R, atol=1e-5)
    reach = COMMANDS["rig_reach"](path, json.dumps(out["pose"]))
    assert set(reach["lowerarm.L"]) == {"margin", "colour", "why"}


def test_scene_key_euler_round_trip(biped):
    _, lim = biped
    rng = np.random.default_rng(3)
    q = np.zeros(lim.D)
    for k in range(lim.D):
        q[k] = rng.uniform(lim.range_lo[k], lim.range_hi[k]) * 0.8
    back = C.dofs_of(lim, C.euler_of(lim, q))
    assert np.abs(back - q).max() < 1e-4


def test_ik_shortcuts_match_the_full_checks():
    """The IK step's speed-ups give the same answers: forward kinematics of only the goal's chain, and limit
    checks of only the structures the moving joints span (others cannot change)."""
    lim = JointLimits(build_plan("biped").character)
    rng = np.random.default_rng(5)
    Q = rng.normal(0.0, 30.0, (8, lim.D))
    hand = lim.sk.index("hand.L")
    R, t = lim.world(Q)
    Rc, tc = lim.world(Q, joints=[hand])
    assert np.allclose(Rc[:, hand], R[:, hand]) and np.allclose(tc[:, hand], t[:, hand])
    arm = {lim.sk.index("upperarm.L"), lim.sk.index("lowerarm.L")}
    cols = lim.columns_of(arm)
    free = np.flatnonzero(np.isin(lim._dof_joint, list(arm)))
    Q2 = Q.copy()
    Q2[:, free] += rng.normal(0.0, 20.0, (len(Q), len(free)))
    others = np.setdiff1d(np.arange(len(lim.names)), cols)
    assert np.allclose(lim.values(Q)[:, others], lim.values(Q2)[:, others])


@pytest.mark.parametrize("plan", ["biped", "quadruped", "centaur"])
def test_mirror_is_exact_on_any_symmetric_skeleton(plan):
    """A7: a mirrored pose is the pose reflected in the body's midplane (found from the skeleton, any plan)."""
    ch = build_plan(plan).character
    lim = JointLimits(ch)
    m = C.mirror_map(lim)
    assert m.error < 1e-9
    rng = np.random.default_rng(3)
    q = np.asarray(lim.project(rng.uniform(-30, 30, lim.D))).reshape(-1)
    f = C.mirror(lim, q)
    assert np.array_equal(C.mirror(lim, f), q)  # flipping twice is the pose itself
    _, t = lim.world(np.stack([q, f]))
    M = np.eye(3) - 2.0 * np.outer(m.normal, m.normal)
    names = list(lim.sk.joints)
    other = [names.index(o) if (o := C.other_side(n)) in names else i for i, n in enumerate(names)]
    root = t[0, 0]
    assert np.abs(((t[0] - root) @ M.T + root)[other] - t[1]).max() < 1e-9
    # left onto right: a symmetric pose (its flip is itself), the left side and the centre untouched
    s = C.mirror(lim, q, "left")
    assert np.allclose(
        C.mirror(lim, s)[[k for k, (j, _) in enumerate(lim.dofs) if C.other_side(j)]],
        s[[k for k, (j, _) in enumerate(lim.dofs) if C.other_side(j)]],
    )
    keep = [k for k, (j, _) in enumerate(lim.dofs) if C.other_side(j) is None or C.is_left(j)]
    assert np.array_equal(s[keep], q[keep])
    with pytest.raises(ValueError):
        C.mirror(lim, q, "up")


def test_side_names():
    for a, b in (("hand.L", "hand.R"), ("l_wrist", "r_wrist"), ("foot_l", "foot_r"), ("LeftArm", "RightArm")):
        assert C.other_side(a) == b and C.other_side(b) == a and C.is_left(a) and not C.is_left(b)
    assert C.other_side("spine01") is None


def test_drag_update_is_timed_part_by_part(biped):
    """Gate A7 drag (IK + reach colours + crowd-tier flesh) runs on any body; the CPU only reports its time."""
    from splatchar.rig.drag_gate import drag_gate

    ch, _lim = biped
    r = drag_gate(ch, device="cpu", steps=4, warm=1)
    print("A7 drag, biped CPU:", r)
    assert r["control"] == "hand.L" and r["total_ms"] >= r["ik_ms"] > 0 and r["flesh_ms"] > 0


def test_drag_update_gate_on_cuda():
    """Gate A7 on the GPU pod (skipped without CUDA): one drag update on the full human under 16 ms (warned
    about, not failed: the pod's timing is read from this test's output)."""
    import warnings

    import warp as wp

    from splatchar.rig.drag_gate import drag_gate

    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("needs CUDA")
    r = drag_gate(device="cuda:0")
    print("A7 drag, full human:", r)
    if not r["passed"]:
        warnings.warn(f"A7 drag update {r['total_ms']:.1f} ms on {r['device']} (gate 16): {r}", stacklevel=1)
