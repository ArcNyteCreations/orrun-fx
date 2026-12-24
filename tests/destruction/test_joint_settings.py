# SPDX-License-Identifier: GPL-3.0-or-later
"""The settings of solids and joints from the commands down to how they move (the solver's own: tests/rigid/test_solid_settings.py)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.core.commands import CommandError, Engine  # noqa: E402

pytestmark = pytest.mark.usefixtures("vulkan")


def place(e, name):
    s = e.sim.solvers["rigid"]
    bb = next((b for b in s.breakables if b.name == name), None)
    q = s.body_transforms()
    return q[s.names.index(name) if bb is None else bb.first_body]


def test_solids_take_their_settings_and_keep_them_in_a_file(tmp_path):
    e = Engine()
    how = {"bounce": 0.8, "friction": 0.1, "spin": [0, 0, 90], "move_damping": 0.2, "turn_damping": 0.1}
    e.create_object("rigid_box", "ball", position=[0, 0, 1], half_extents=[0.1] * 3, **how)
    e.create_object("breakable", "rock", position=[1, 0, 1], half_extents=[0.1] * 3, pieces=4, asleep="on", **how)
    e.save_scene(str(tmp_path / "a.orrun"))
    f = Engine()
    f.load_scene(str(tmp_path / "a.orrun"))
    for name in ("ball", "rock"):
        got = f.get_object(name)
        assert {k: got[k] for k in how} == how
    assert f.get_object("rock")["asleep"] is True and f.get_object("ball")["asleep"] is False
    f.step(6)
    s = f.sim.solvers["rigid"]
    parts = s.core.bodies
    assert parts[0].friction == 0.1 and parts[0].bounce == 0.8 and parts[1].bounce == 0.8
    assert place(f, "ball")[5] == pytest.approx(np.sin(np.radians(90 * 6 / 24) / 2), rel=0.05)  # a quarter second of 90 deg/s
    assert place(f, "ball")[2] < 0.75 and np.allclose(s.core.read("x").reshape(-1, 3)[1:5], s.core.x0[1:5])
    with pytest.raises(CommandError):
        f.set_param("ball", "bounce", 1.5)


def test_a_spinning_breakable_turns_as_one():
    e = Engine()
    e.set_settings(gravity=[0, 0, 0])
    e.create_object("breakable", "slab", position=[0, 0, 2], half_extents=[0.4, 0.4, 0.1], pieces=8, spin=[0, 0, 180], glue="off")
    e.step(1)
    s = e.sim.solvers["rigid"]
    v, x = s.core.read("v").reshape(-1, 6)[:8], s.core.x0[:8] - [0, 0, 2]
    assert np.allclose(v[:, :3], np.cross([0, 0, np.pi], x), atol=0.15)


def door(e, **kw):
    e.set_settings(gravity=[0, 0, 0])
    e.create_object("breakable", "post", position=[0, 0, 0.5], half_extents=[0.05, 0.05, 0.5], pieces=1)
    e.create_object("rigid_box", "door", position=[0.4, 0, 0.5], half_extents=[0.4, 0.02, 0.4])
    e.add_joint("footing", "post", "world", "fixed", point=[0, 0, 0])
    e.add_joint("hinge", "door", "post", "hinge", point=[0, 0, 0.5], axis=[0, 0, 1], pass_through=True, **kw)


def test_a_motor_opens_a_door_to_its_limit_through_its_post():
    e = Engine()
    door(e, limited=True, lower=0, upper=60, motor_speed=120, motor_force=100)
    e.step(24)
    q = place(e, "door")
    assert np.degrees(2 * np.arctan2(q[5], q[6])) == pytest.approx(60, abs=1.5)
    e.set_joint("hinge", {"motor_speed": -120, "lower": -30})
    e.step(24)
    q = place(e, "door")
    assert np.degrees(2 * np.arctan2(q[5], q[6])) == pytest.approx(-30, abs=1.5)


def test_a_joint_that_is_off_holds_nothing_and_bad_settings_are_refused():
    e = Engine()
    e.create_object("rigid_box", "lamp", position=[0, 0, 2], half_extents=[0.1] * 3)
    e.add_joint("wire", "lamp", "world", "fixed", point=[0, 0, 2.1], enabled=False)
    e.step(6)
    assert place(e, "lamp")[2] < 1.75
    e.set_joint("wire", {"enabled": True})
    e.step(6)
    assert place(e, "lamp")[2] == pytest.approx(2.0, abs=1e-3)
    assert e.set_joint("wire", {"kind": "spring"})["stiffness"] > 0
    for bad in ({"kind": "hinge", "limited": True, "upper": 200}, {"limited": True, "lower": 2, "upper": 1}, {"b": "nobody"},
                {"motor_force": -1}, {"size": 3}, {}):
        with pytest.raises(CommandError):
            e.set_joint("wire", bad)


def test_join_nearest_takes_what_it_touches_else_the_nearest_else_the_ground():
    e = Engine()
    e.create_object("rigid_box", "a", position=[0, 0, 0.6], half_extents=[0.1] * 3)
    e.create_object("rigid_box", "b", position=[0.2, 0, 0.6], half_extents=[0.1] * 3)
    e.create_object("breakable", "c", position=[0, 0.5, 0.6], half_extents=[0.1] * 3, pieces=1)
    j = e.join_nearest("a")
    assert (j["name"], j["b"], j["point"]) == ("a-b", "b", None)
    assert e.join_nearest("a")["name"] == "a-b-2"
    j = e.join_nearest("c", "hinge")
    assert j["b"] == "a" and j["point"][1] == pytest.approx(0.25, abs=0.02)
    e.set_param("b", "position", [3, 0, 0.1])
    assert e.join_nearest("b")["b"] == "world"
    e.undo(), e.undo()  # the join, then the move
    assert len(e.scene.joints) == 3
    e.step(2)


def test_steps_and_rounds_can_be_asked_for():
    e = Engine()
    e.create_object("rigid_box", "a", position=[0, 0, 0.6], half_extents=[0.1] * 3)
    e.step(1)
    s = e.sim.solvers["rigid"]
    few = int(s.core.read("counters", np.int32)[1])
    e.set_settings(rigid_substeps=100, rigid_iterations=20)
    e.step(1)
    s = e.sim.solvers["rigid"]
    assert few < 100 <= int(s.core.read("counters", np.int32)[1]) and s.core.iterations == 20
    with pytest.raises(CommandError):
        e.set_settings(rigid_substeps=-1)


def test_a_pane_has_the_same_axes_on_every_processor():
    """The maths library may return any sign, and any pair of axes for a square pane: the pane may not break differently."""
    from orrunfx.destruction.fracture import _plate_frame, box_mesh

    for half, want in (((0.5, 0.08, 0.4), "xzy"), ((0.5, 0.01, 0.5), "xzy"), ((0.01, 0.5, 0.8), "zyx"), ((0.5, 0.5, 0.5), "xyz")):
        v, _ = box_mesh(half)
        for points in (v, v[::-1], v[[3, 0, 6, 5, 1, 7, 2, 4]]):
            axes = np.array(_plate_frame(points)[1:])
            assert np.allclose(axes, np.eye(3)[["xyz".index(c) for c in want]])
