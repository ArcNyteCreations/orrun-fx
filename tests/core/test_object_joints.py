# SPDX-License-Identifier: GPL-3.0-or-later
"""Joints between separate objects (docs/CONSTRAINTS.md, "Joints"): a door on a car, a drawer, a piston, a ball."""

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine


CAR, DOOR = "box_mesh1", "box_mesh2"


@pytest.fixture
def e():
    e = Engine()
    e.new_scene()
    e.add_shape("box_mesh", name="Car")
    e.add_shape("box_mesh", name="Door")
    e.transform_object(DOOR, move=[0.0, 1.0, 0.0])
    return e


def at(e, key=DOOR, f=0.0):
    return np.array(e.object_attachment(key, f)["matrix"])


def test_a_door_opens_and_goes_along_with_the_car(e):
    rest = at(e)
    got = e.joint_objects(DOOR, CAR, point=[0.5, 0.5, 0.0], axis=[0, 0, 2], limits=[0, 70])
    assert np.allclose(at(e), rest)
    e.set_constraint(DOOR, got["id"], {"value": 0.0}, frame=0)
    e.set_constraint(DOOR, got["id"], {"value": 60.0}, frame=10)
    M = at(e, f=10)
    c, s = np.cos(np.radians(60)), np.sin(np.radians(60))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    p = np.array([0.5, 0.5, 0.0])
    assert np.allclose(M[:3, :3], R @ rest[:3, :3]) and np.allclose(M[:3, 3], R @ (rest[:3, 3] - p) + p)
    e.set_constraint(DOOR, got["id"], {"value": 120.0}, frame=20)
    assert np.allclose(at(e, f=20)[:3, :3][:2, 0], [np.cos(np.radians(70)), np.sin(np.radians(70))])  # it stops at its limit
    f0 = e._places(10.0).carried(DOOR)
    pivot = f0 @ [0.5, 0.5, 0.3, 1.0]
    assert np.allclose(pivot[:3], [0.5, 0.5, 0.3])  # the hinge line stays
    e.transform_object(CAR, move=[0, 0, 2.0])
    assert np.allclose((e._places(10.0).carried(DOOR) @ [0.5, 0.5, 0.3, 1.0])[:3], [0.5, 0.5, 2.3])
    assert np.allclose(at(e, f=10)[:3, :3], M[:3, :3])


def test_drawer_piston_and_ball():
    from orrunfx.core.constraints import joined

    turn, way = joined({"type": "joint", "moves": "slider", "axis": [0, 2, 0], "limited": True, "lower": 0, "upper": 0.3}, (0.5, 9, 9))
    assert np.allclose(turn, np.eye(3)) and np.allclose(way, [0, 0.3, 0])
    turn, way = joined({"type": "joint", "moves": "piston"}, (0.2, 90, 0))
    assert np.allclose(way, [0, 0, 0.2]) and np.allclose(turn @ [1, 0, 0], [0, 1, 0])
    c = {"type": "joint", "moves": "ball", "limited": True, "lower": -180, "upper": 180, "upper_2": 30}
    turn, way = joined(c, (45, 40, 40))
    assert np.degrees(np.arccos((turn @ [0, 0, 1])[2])) == pytest.approx(30) and not way.any()


def test_where_they_meet_replacing_and_undo(e):
    n = len(e._undo)
    got = e.joint_objects(DOOR, CAR)
    assert len(e._undo) == n + 1 and e.object_attachment(DOOR)["to"] == CAR
    again = e.joint_objects(DOOR, CAR, moves="slider")
    rows = e.object_constraints(DOOR)["constraints"]
    assert [r["values"]["moves"] for r in rows] == ["slider"] and again["to"] == got["to"]
    e.undo()
    assert e.object_constraints(DOOR)["constraints"][0]["values"]["moves"] == "hinge"
    e.undo()
    assert e.object_attachment(DOOR)["to"] is None and not e.object_constraints(DOOR)["constraints"]
    for bad in ({"moves": "zip"}, {"axis": [0, 0, 0]}, {"point": [1, 2]}, {"limits": [5, 1]}):
        with pytest.raises(CommandError):
            e.joint_objects(DOOR, CAR, **bad)
    with pytest.raises(CommandError):
        e.joint_objects(DOOR, DOOR)
    assert e.object_attachment(DOOR)["to"] is None
