# SPDX-License-Identifier: GPL-3.0-or-later
"""Modifiers of a field shape: where they go in its chain, what they do, and taking one out again."""

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.modifier_commands import DEFORM, GENERATE, MODIFIERS


def box(e: Engine, key: str) -> np.ndarray:
    lo, hi = e.object_box(key, 0)
    return np.round(np.asarray(hi) - np.asarray(lo), 1)


@pytest.fixture
def cube():
    e = Engine()
    return e, e.add_shape("field_box")["id"]


def test_it_works_in_the_shapes_own_space_and_leaves_its_place(cube):
    e, key = cube
    e.place_object(key, location=[2, 0, 1], rotation=[0, 0, 90])
    e.add_modifier(key, "array")
    at = e.object_place(key)
    assert np.allclose(at["location"], [2, 0, 1]) and np.allclose(at["rotation"], [0, 0, 90])
    assert np.allclose(box(e, key), [1.0, 2.3, 1.0], atol=0.11)  # the row runs along its own X, which now points along Y
    assert [o["id"] for o in e.list_objects()["objects"]] == [key]


def test_a_shape_that_never_moved_keeps_being_one_object_and_can_move_after(cube):
    e, key = cube
    e.add_modifier(key, "array")
    e.place_object(key, location=[0, 0, 3])
    assert [o["id"] for o in e.list_objects()["objects"]] == [key]
    assert np.allclose(e.object_place(key)["location"], [0, 0, 3])
    assert np.allclose(box(e, key), [2.3, 1.0, 1.0], atol=0.11)


@pytest.mark.parametrize("moved", [False, True])
def test_removing_one_joins_the_steps_round_it(cube, moved):
    e, key = cube
    if moved:
        e.place_object(key, location=[2, 0, 0])
    first, second = (e.add_modifier(key, t)["node"] for t in ("array", "twist"))
    assert [m["node"] for m in e.object_modifiers(key)["modifiers"]] == [first, second]
    e.remove_modifier(key, first)
    assert [m["label"] for m in e.object_modifiers(key)["modifiers"]] == ["Twist"]
    e.remove_modifier(key, second)
    assert e.object_modifiers(key)["modifiers"] == [] and np.allclose(box(e, key), 1.0, atol=0.05)
    assert [o["id"] for o in e.list_objects()["objects"]] == [key]
    e.undo()
    assert len(e.object_modifiers(key)["modifiers"]) == 1


def test_every_modifier_can_be_added_and_changes_the_shape(cube):
    assert sorted(GENERATE + DEFORM) == sorted(MODIFIERS)
    pts = np.random.default_rng(1).uniform(-0.75, 0.75, (4000, 3))
    for t in MODIFIERS:
        e = Engine()
        key = e.add_shape("field_box")["id"]
        was = np.asarray(e.field(key).distance(pts))
        made = e.add_modifier(key, t, {"center": [0.3, 0, 0]} if t == "mirror" else None)
        assert e.object_modifiers(key)["modifiers"][0]["label"] == made["label"]
        now = np.asarray(e.field(made["node"]).distance(pts))
        assert np.abs(now - was).max() > 1e-3, t


def test_what_it_refuses(cube):
    e, key = cube
    with pytest.raises(CommandError, match="no modifier 'nope'"):
        e.add_modifier(key, "nope")
    with pytest.raises(CommandError, match="no modifier"):
        e.remove_modifier(key, "field_array9")


def names(e: Engine, key: str) -> list[str]:
    return [m["label"] for m in e.object_modifiers(key)["modifiers"]]


def test_a_shape_that_is_not_the_one_on_show_gets_its_modifier(cube):
    e, key = cube
    e.add_shape("field_sphere")
    e.add_modifier(key, "array")
    assert names(e, key) == ["Array"] and np.allclose(box(e, key), [2.3, 1.0, 1.0], atol=0.11)


def test_order_counts_and_a_copy_comes_right_after(cube):
    e, key = cube
    a, b = (e.add_modifier(key, t)["node"] for t in ("array", "twist"))
    apart = np.asarray(e.field(b).distance(np.array([[1.25, 0.6, 0.45]])))
    e.move_modifier(key, b, -1)
    assert names(e, key) == ["Twist", "Array"]
    assert abs(np.asarray(e.field(a).distance(np.array([[1.25, 0.6, 0.45]]))) - apart) > 1e-3  # twisted, then copied
    with pytest.raises(CommandError, match="can't go earlier"):
        e.move_modifier(key, b, -1)
    e.duplicate_modifier(key, b)
    assert names(e, key) == ["Twist", "Twist", "Array"]
    e.turn_modifier(key, a, False)
    assert [m["on"] for m in e.object_modifiers(key)["modifiers"]] == [True, True, False]
    for _ in range(3):
        e.undo()
    assert names(e, key) == ["Array", "Twist"]


def test_a_boolean_is_a_modifier_and_gives_its_object_back(cube):
    e, key = cube
    ball = e.add_shape("field_sphere")["id"]
    e.combine_objects(key, ball, "cut")
    one = e.object_modifiers(key)["modifiers"][0]
    assert one["label"] == "Boolean" and one["objects"] == ["Sphere"]
    e.remove_modifier(key, one["node"])
    assert {o["id"]: o["inside"] for o in e.list_objects()["objects"]} == {key: None, ball: None}
