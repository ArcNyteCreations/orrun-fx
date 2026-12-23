# SPDX-License-Identifier: GPL-3.0-or-later
"""What artists set on solids and joints (docs/DESTRUCTION.md, "Next to Blender"), against hand numbers."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.destruction.bonds import KIND_HINGE, KIND_PISTON, KIND_SLIDER, KIND_SPRING, Bond  # noqa: E402
from orrunfx.rigid.bonds import BondTable  # noqa: E402
from orrunfx.rigid.core import Part, Plane, RigidCore  # noqa: E402
from orrunfx.rigid.hull import box  # noqa: E402

H, G = 1.0 / 576.0, 9.81
pytestmark = pytest.mark.usefixtures("vulkan")


def part(p, half=(0.1, 0.1, 0.1), **kw):
    return Part(box(half), np.array(p, float), **kw)


def joined(parts, bond, k=0.0, **kw):
    t = BondTable([bond], np.array([p.position for p in parts]), np.array([p.rotation for p in parts]), np.array([k]))
    return RigidCore(parts, [], t, **kw)


def state(core):
    return core.read("x")[: 3 * core.nb].reshape(-1, 3), core.read("v")[: 6 * core.nb].reshape(-1, 6)


def angle(core, axis=2):
    q = core.read("q")[:4]
    return 2.0 * np.arctan2(q[axis], q[3])


@pytest.mark.parametrize("bounce", [0.0, 0.5, 0.9])
def test_a_box_bounces_back_at_its_share_of_the_speed(bounce):
    core = RigidCore([part((0, 0, 1.1), bounce=bounce)], [Plane()])
    down, up = 0.0, 0.0
    for _ in range(round(0.6 / H)):
        core.step(H)
        v = float(state(core)[1][0, 2])
        down, up = min(down, v), max(up, v)
    assert down == pytest.approx(-np.sqrt(2 * G), rel=0.01)
    assert up == pytest.approx(-bounce * down, abs=0.06)


def test_a_bouncing_box_comes_to_rest_on_the_floor():
    core = RigidCore([part((0, 0, 0.5), bounce=0.5)], [Plane()])
    core.step(H, round(3.0 / H))
    x, v = state(core)
    assert x[0, 2] == pytest.approx(0.1, abs=1e-3) and np.abs(v).max() < 0.02


def test_damping_takes_its_share_of_the_speed_each_second():
    core = RigidCore([part((0, 0, 0), velocity=(2.0, 0, 0), spin=(0, 0, 3.0), damping=(0.5, 0.75))], [], gravity=(0, 0, 0))
    core.step(H, round(1.0 / H))
    v = state(core)[1][0]
    assert v[0] == pytest.approx(1.0, rel=0.01) and v[5] == pytest.approx(0.75, rel=0.01)


def test_asleep_until_touched_and_then_all_of_it():
    # two solids hang in the air, each of two parts asleep together; a ball hits a part of the first
    parts = [part((0, 0, 1), asleep=0), part((0, 0, 1.25), asleep=0), part((3, 0, 1), asleep=1), part((3, 0, 1.25), asleep=1),
             part((-0.6, 0, 1), velocity=(4.0, 0, 0))]
    core = RigidCore(parts, [Plane()])
    core.step(H, round(0.05 / H))
    assert np.allclose(state(core)[0][:4, 2], [1, 1.25, 1, 1.25])
    core.step(H, round(0.3 / H))
    x = state(core)[0]
    assert x[0, 2] < 0.9 and x[1, 2] < 1.2 and np.allclose(x[2:4, 2], [1, 1.25])
    core.reset()
    core.step(H, 12)
    assert np.allclose(state(core)[0][:4, 2], [1, 1.25, 1, 1.25])


def test_a_hinge_stops_at_its_limits():
    # a door on the world that spins both ways: 90 degrees one way, 30 the other
    for spin, stop in ((3.0, 90.0), (-3.0, -30.0)):
        hinge = Bond(0, -1, np.zeros(3), np.array([1.0, 0, 0]), kind=KIND_HINGE, limits=tuple(np.radians([-30.0, 90.0])))
        core = joined([part((0.5, 0, 0), (0.5, 0.02, 1.0), velocity=(0, 0.5 * spin, 0), spin=(0, 0, spin))], hinge, gravity=(0, 0, 0))
        most = 0.0
        for _ in range(round(1.0 / H)):
            core.step(H)
            most = max(most, np.sign(spin) * np.degrees(angle(core)))
        assert most == pytest.approx(abs(stop), abs=1.0)


def test_a_hinge_motor_turns_at_its_speed_and_no_harder_than_it_may():
    wheel = lambda: part((0, 0, 0), (0.3, 0.3, 0.05))  # noqa: E731
    motor = lambda most: Bond(0, -1, np.zeros(3), np.array([1.0, 0, 0]), kind=KIND_HINGE, motor=(4.0, most))  # noqa: E731
    core = joined([wheel()], motor(1.0e6), gravity=(0, 0, 0))
    core.step(H, round(0.5 / H))
    assert state(core)[1][0, 5] == pytest.approx(4.0, rel=0.01)
    core = joined([wheel()], motor(1.0), gravity=(0, 0, 0))
    core.step(H, round(0.5 / H))
    assert state(core)[1][0, 5] == pytest.approx(0.5 / core.inertia[0, 2, 2], rel=0.02)  # w = T t / I


@pytest.mark.parametrize("kind", [KIND_SLIDER, KIND_PISTON])
def test_a_slider_stops_at_its_end_and_a_motor_lifts_it(kind):
    up = np.array([0.0, 0, 1.0])
    core = joined([part((0, 0, 1))], Bond(0, -1, np.array([0, 0, 1.0]), up, kind=kind, axis=up, limits=(-0.2, 0.3)))
    core.step(H, round(1.0 / H))
    x, v = state(core)
    assert x[0, 2] == pytest.approx(0.8, abs=2e-3) and np.abs(v).max() < 0.01
    core = joined([part((0, 0, 1))], Bond(0, -1, np.array([0, 0, 1.0]), up, kind=kind, axis=up, motor=(0.25, 1.0e5)))
    core.step(H, round(1.0 / H))
    assert state(core)[0][0, 2] == pytest.approx(1.25, abs=5e-3)


def test_a_piston_may_turn_about_its_axis_and_a_slider_may_not():
    up = np.array([0.0, 0, 1.0])
    for kind, w in ((KIND_PISTON, 2.0), (KIND_SLIDER, 0.0)):
        core = joined([part((0, 0, 0), spin=(0, 0, 2.0))], Bond(0, -1, np.zeros(3), up, kind=kind, axis=up), gravity=(0, 0, 0))
        core.step(H, round(0.5 / H))
        assert state(core)[1][0, 5] == pytest.approx(w, abs=0.02)


def test_a_damped_spring_settles_as_the_formula_has_it():
    # m x'' = -k x - c x', let go 0.1 m out with the damping of a quarter of critical
    p = part((0, 0, 0))
    m = p.density * p.hull.volume
    k = m * 20.0**2
    core = joined([p], Bond(0, -1, np.zeros(3), np.array([1.0, 0, 0]), kind=KIND_SPRING, stiffness=k, damping=0.5 * m * 20.0), k, gravity=(0, 0, 0))
    x = np.zeros((1, 3))
    x[0, 0] = 0.1
    core.write("x", x)
    h, seen, t = H / 4, [], 0.0
    for _ in range(round(0.4 / h)):
        core.step(h)
        t += h
        w, g = 20.0 * np.sqrt(1 - 0.25**2), 5.0
        seen.append((state(core)[0][0, 0], 0.1 * np.exp(-g * t) * (np.cos(w * t) + g / w * np.sin(w * t))))
    got, want = np.array(seen).T
    assert np.abs(got - want).max() < 0.004
