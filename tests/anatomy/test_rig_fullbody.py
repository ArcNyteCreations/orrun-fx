# SPDX-License-Identifier: GPL-3.0-or-later
"""Whole-body posing (docs/plans/animation-tools.md A1-A3): the drag reaches, pins hold, limits hold."""

import numpy as np
import pytest

from orrunfx.character.core.rig import fullbody as F
from orrunfx.character.core.rig.limits import JointLimits
from orrunfx.character.core.rig.plans import build_plan

DRAG = {"biped": "hand.R", "quadruped": "head"}
N = 200  # seeded targets per body


@pytest.fixture(scope="module", params=["biped", "quadruped"])
def body(request):
    lim = JointLimits(build_plan(request.param).character)
    q0 = np.zeros(lim.D)
    return request.param, lim, q0, [F.pin_here(lim, q0, j) for j in F.planted(lim, q0)]


def _where(lim, r, joint):
    return lim.world(r.q[None])[1][0, lim.sk.index(joint)] + r.shift


def _pins_off(lim, r, pins):
    return max(float(np.linalg.norm(_where(lim, r, p.joint) - p.point)) for p in pins)


def _above_the_legs(lim, joint):
    """Degrees of freedom that move ``joint`` and leave the planted feet alone."""
    j = lim.sk.index(joint)
    feet = [b.effector for b in F.limbs(lim) if b.kind == "leg"]
    return [k for k in range(lim.D) if (lim._dof_joint[k] == j or lim._dof_joint[k] in lim._anc[j])
            and not any(lim._dof_joint[k] in lim._anc[f] for f in feet)]  # fmt: skip


def test_planted_feet_are_found(body):
    name, lim, q0, pins = body
    assert len(pins) == {"biped": 2, "quadruped": 4}[name]


def test_jacobian_and_centre_of_mass(body):
    name, lim, _q0, pins = body
    rng = np.random.default_rng(1)
    q = lim.range_lo + rng.uniform(0.3, 0.7, lim.D) * (lim.range_hi - lim.range_lo)
    pr = F._Problem(lim, DRAG[name], (0.0, 0.0, 0.03), pins, True)
    R, t, P, com, ax = pr.at(q, np.zeros(3))
    J, Jc = pr.jacobian(R, t, P, ax)
    h = 1e-4
    for i, k in enumerate(pr.free):
        d = np.zeros(lim.D)
        d[k] = np.degrees(h)
        a, b = pr.at(q + d, 0.0), pr.at(q - d, 0.0)
        assert np.abs((a[2] - b[2]).reshape(-1) / (2 * h) - J[:, i]).max() < 1e-5
        assert np.abs((a[3] - b[3]) / (2 * h) - Jc[:, i]).max() < 1e-5
    Rw, tw = lim.world(q[None])  # the batch kinematics is the reference for the quick one
    assert np.allclose(Rw[0], R, atol=1e-12) and np.allclose(tw[0], t, atol=1e-12)
    m = F.body_mass(lim)
    direct = sum(w * (Rw[0, j] @ c + tw[0, j]) for j, w, c in zip(m.joints, m.mass, m.local, strict=True)) / m.total
    assert np.allclose(com, direct, atol=1e-12)


def test_reachable_targets(body):
    name, lim, q0, pins = body
    rng = np.random.default_rng(0)
    up = _above_the_legs(lim, DRAG[name])
    j = lim.sk.index(DRAG[name])
    errors = []
    for _ in range(N):
        q = q0.copy()
        q[up] = lim.range_lo[up] + rng.uniform(0.1, 0.9, len(up)) * (lim.range_hi - lim.range_lo)[up]
        q = np.asarray(lim.project(q)).reshape(-1)  # a pose the body can make with its feet where they are
        target = lim.world(q[None])[1][0, j]
        r = F.pull(lim, q0, DRAG[name], target, pins)
        assert lim.allowed(r.q)
        assert _pins_off(lim, r, r.pins) < 2e-3
        errors.append(float(np.linalg.norm(_where(lim, r, DRAG[name]) - target)))
    assert np.mean(np.array(errors) < 5e-3) >= 0.95


def test_out_of_reach_keeps_the_feet(body):
    name, lim, q0, pins = body
    rng = np.random.default_rng(3)
    start = lim.world(q0[None])[1][0, lim.sk.index(DRAG[name])]
    for _ in range(6):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        r = F.pull(lim, q0, DRAG[name], start + 4.0 * d, pins)
        assert lim.allowed(r.q)
        assert _pins_off(lim, r, r.pins) < 2e-3
        assert (_where(lim, r, DRAG[name]) - start) @ d > 0.1  # it leans as far as it can, it does not freeze
        r = F.pull(lim, q0, DRAG[name], start + 4.0 * d, pins, firm=[p.joint for p in pins])  # flat, whatever is asked
        assert lim.allowed(r.q) and _pins_off(lim, r, pins) < 2e-3


def test_reaching_the_floor_bends_the_knees():
    lim = JointLimits(build_plan("biped").character)
    q0 = np.zeros(lim.D)
    pins = [F.pin_here(lim, q0, j) for j in F.planted(lim, q0)]
    target = lim.world(q0[None])[1][0, lim.sk.index("hand.R")] + [0.0, -0.3, -0.7]
    r = F.pull(lim, q0, "hand.R", target, pins)
    assert r.error < 0.02 and r.shift[2] < -0.1
    assert abs(r.q[lim._index[("shin.R", "flex")]]) > 20.0


def test_a_nudged_target_ends_as_near():
    """Joints pressing on shared limits: the plain solve stopped 11 mm (25 with another numpy) from a hand's target, or
    at 1 mm when the target was a tenth of a millimetre elsewhere."""
    lim = JointLimits(build_plan("biped").character)
    q0 = np.zeros(lim.D)
    pins = [F.pin_here(lim, q0, j) for j in F.planted(lim, q0)]
    target = lim.world(q0[None])[1][0, lim.sk.index("hand.R")] + [0.0, -0.35, -0.45]
    rng = np.random.default_rng(0)
    for nudge in (np.zeros(3), *rng.normal(size=(5, 3)) * 1e-4):
        r = F.pull(lim, q0, "hand.R", target + nudge, pins)
        assert r.error < 2e-3 and lim.allowed(r.q) and _pins_off(lim, r, r.pins) < 2e-3


def test_centre_of_mass_goal(body):
    _name, lim, q0, pins = body
    R, t = lim.world(q0[None])
    want = F.body_mass(lim).centre(R, t)[0] + [0.02, -0.03, -0.03]
    r = F.drag(lim, q0, None, pins=pins, com=want)
    R, t = lim.world(r.q[None])
    assert np.linalg.norm(F.body_mass(lim).centre(R, t)[0] + r.shift - want) < 5e-3
    assert _pins_off(lim, r, pins) < 2e-3 and lim.allowed(r.q)


def test_without_pins_the_body_does_not_slide(body):
    name, lim, q0, _pins = body
    start = lim.world(q0[None])[1][0, lim.sk.index(DRAG[name])]
    r = F.drag(lim, q0, DRAG[name], start + [0.0, -0.1, 0.0], [])
    assert not r.shift.any() and r.error < 0.1


def test_same_drag_same_pose_and_limits_still_pickle(body):
    name, lim, q0, pins = body
    target = lim.world(q0[None])[1][0, lim.sk.index(DRAG[name])] + [0.05, -0.1, 0.05]
    a, b = (F.drag(lim, q0, DRAG[name], target, pins) for _ in range(2))
    assert np.array_equal(a.q, b.q) and np.array_equal(a.shift, b.shift)
    assert "_forward_one" not in lim.__getstate__()


def test_support_hull():
    sq = F.hull(np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]], float))
    assert len(sq) == 4
    assert np.allclose(F.nearest_support(sq, np.array([0.3, 0.4])), [0.3, 0.4])
    assert np.allclose(F.nearest_support(sq, np.array([2.0, 0.5])), [1.0, 0.5])
    assert np.allclose(F.nearest_support(np.array([[1.0, 2.0]]), np.zeros(2)), [1.0, 2.0])
