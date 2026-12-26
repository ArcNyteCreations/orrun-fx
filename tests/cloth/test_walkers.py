# SPDX-License-Identifier: GPL-3.0-or-later
"""Bodies that change shape through a shot, and the points that ride on them (cloth/walkers.py)."""

import numpy as np
import pytest

from orrunfx.cloth.walkers import Riders, Walker, nearest_on_triangles

TRI = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def turned(x: np.ndarray, deg: float) -> np.ndarray:
    a = np.radians(deg)
    return x @ np.array([[np.cos(a), 0.0, -np.sin(a)], [0.0, 1.0, 0.0], [np.sin(a), 0.0, np.cos(a)]])


def test_a_walker_moves_straight_between_its_frames_and_rests_outside_them():
    w = Walker([1.0, 2.0], [TRI, TRI + (0.0, 0.0, 0.4)], [[0, 1, 2]], 0.3)
    x, v = w.at(1.25)
    assert np.allclose(x, TRI + (0, 0, 0.1)) and np.allclose(v, (0, 0, 0.4))
    for t, z in ((0.0, 0.0), (3.0, 0.4)):
        x, v = w.at(t)
        assert np.allclose(x, TRI + (0, 0, z)) and not v.any()
    assert w.moves(0.95, 0.1) and w.moves(1.5, 0.1) and not w.moves(0.5, 0.1) and not w.moves(2.0, 0.1)


@pytest.mark.parametrize("p, weights", [
    ((0.25, 0.25, 0.5), (0.5, 0.25, 0.25)),  # over the face
    ((0.5, -1.0, 0.0), (0.5, 0.5, 0.0)),  # off an edge
    ((1.0, 1.0, 0.0), (0.0, 0.5, 0.5)),  # off the long edge
    ((-1.0, -1.0, 0.3), (1.0, 0.0, 0.0)),  # off a corner
])  # fmt: skip
def test_the_nearest_point_of_a_triangle(p, weights):
    far = TRI + (0.0, 0.0, 9.0)
    k, w = nearest_on_triangles(np.array(p), np.stack([far, TRI]))
    assert k == 1 and np.allclose(w, weights)


def test_a_point_off_the_skin_turns_with_it():
    w = Walker([0.0, 1.0], [TRI, turned(TRI, 90.0)], [[0, 1, 2]], 0.3)
    p = np.array([[0.25, 0.25, 0.1], [0.5, 0.25, 0.0]])
    riders = Riders(w, p)
    assert np.allclose(riders.at(0.0), p)
    assert np.allclose(riders.at(1.0), turned(p, 90.0))
