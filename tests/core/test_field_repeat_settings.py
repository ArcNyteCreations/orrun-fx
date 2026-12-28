# SPDX-License-Identifier: GPL-3.0-or-later
"""Mirror by a plane, an object or the other side, arrays that fit a length, part of a ring (docs/plans/parts-tab.md)."""

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine


def ball(kind: str, at, **params) -> Engine:
    e = Engine()
    e.new_scene()
    e.create_node("field_sphere", "ball", {"radius": 0.1, "center": list(at)})
    e.create_node(kind, "op", params)
    e.connect("ball", "field", "op", "field")
    return e


def inside(e, *pts) -> list[bool]:
    return (e.field("op").distance(np.array(pts, float)) < 0).tolist()


def test_mirror_across_a_plane_that_is_moved_turned_and_flipped():
    assert inside(ball("field_mirror", (1.5, 0, 0), center=[1.0, 0, 0]), [1.5, 0, 0], [0.5, 0, 0], [-1.5, 0, 0]) == [True, True, False]
    e = ball("field_mirror", (0, 1, 0), rotation=[0, 0, -45])  # the plane x = y: +x swaps with +y
    assert inside(e, [1, 0, 0], [0, 1, 0]) == [False, False], "the ball was on the side that is written over"
    e.set_node_param("op", "flip", True)
    assert inside(e, [1, 0, 0], [0, 1, 0]) == [True, True]


def test_mirror_across_another_object():
    e = ball("field_mirror", (3, 0, 0))
    e.create_node("field_box", "post", {"center": [2.0, 5.0, 0.0]})
    e.connect("post", "field", "op", "across")
    assert inside(e, [3, 0, 0], [1, 0, 0], [2, 5, 0]) == [True, True, False]


def test_an_array_fits_a_length():
    e = ball("field_array", (0, 0, 0), fit="length", length=1.0, step=[0.3, 0, 0])
    assert inside(e, [0.9, 0, 0], [1.2, 0, 0]) == [True, False]
    e.set_node_param("op", "step", [0, 0, 0])
    with pytest.raises(CommandError, match="step of 0"):
        e.geometry("op")


def test_part_of_a_ring_and_a_set_spacing():
    def at(deg, r=1.0):
        return [r * np.cos(np.radians(deg)), r * np.sin(np.radians(deg)), 0]

    e = ball("field_radial", (1, 0, 0), count=4, angle=90.0)
    assert inside(e, at(0), at(30), at(90), at(120), at(270)) == [True, True, True, False, False]
    e = ball("field_radial", (1, 0, 0), angle=360.0, spacing=90.0)
    assert inside(e, at(0), at(90), at(270), at(45)) == [True, True, True, False]
    e = ball("field_radial", (1, 0, 0), angle=100.0, spacing=40.0)
    assert inside(e, at(80), at(100)) == [True, False]
    e = ball("field_radial", (3, 0, 0), count=2, center=[2, 0, 0])
    assert inside(e, [1, 0, 0], [3, 0, 0], [-3, 0, 0]) == [True, True, False]
