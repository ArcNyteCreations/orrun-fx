# SPDX-License-Identifier: GPL-3.0-or-later
"""Curves read by distance (anim/curve_path.py): what Follow Path and vehicles go along."""

import numpy as np
import pytest

from orrunfx.anim.curve_path import Path, frames


def _circle(n=400, r=5.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(a), r * np.sin(a), 0 * a], 1)


def test_place_direction_and_ends_of_a_line():
    p = Path.of([[0, 0, 0], [1, 0, 0], [1, 0, 0], [4, 0, 0]])
    assert p.length == pytest.approx(4.0) and len(p.points) == 3  # the double is gone
    s = p.at([-1.0, 0.5, 4.0, 6.0])
    assert np.allclose(s.place[:, 0], [-1.0, 0.5, 4.0, 6.0]) and np.allclose(s.direction, [1, 0, 0])
    assert p.at(2.0).place.shape == (3,) and np.allclose(p.at(2.0).place, [2, 0, 0])


def test_a_closed_curve_wraps_and_turns_evenly():
    p = Path.of(_circle(), closed=True)
    assert p.length == pytest.approx(2 * np.pi * 5, rel=1e-4)
    assert np.allclose(p.at(3.0).place, p.at(3.0 + 2 * p.length).place)
    assert np.allclose(p.at(-1.0).place, p.at(p.length - 1.0).place)
    assert np.allclose(p.curvature(np.linspace(0, 60, 50)), 0.2, rtol=1e-2)
    again = Path.of(np.vstack([_circle(), _circle()[:1]]), closed=True)  # closed by repeating its first point
    assert again.length == pytest.approx(p.length)


def test_direction_has_no_jumps_on_a_line_of_many_sides():
    p = Path.of(_circle(12), closed=True)
    d = p.at(np.linspace(0, 2 * p.length, 5000)).direction
    assert np.abs(np.diff(d, axis=0)).max() < 0.01
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)


def test_values_per_point_and_lean():
    p = Path.of([[0, 0, 0], [2, 0, 0], [4, 0, 0]], tilt=[0.0, 30.0, 30.0], radius=[1.0, 3.0, 1.0])
    assert p.value("radius", 1.0) == pytest.approx(2.0) and p.value("width", 1.0) == pytest.approx(1.0)
    assert p.at(1.0).lean == pytest.approx(15.0)
    R = frames(p.at([0.0, 3.0]))
    assert np.allclose(np.linalg.det(R), 1.0) and np.allclose(R[0], np.eye(3))
    assert R[1][2, 1] == pytest.approx(0.5)  # its left side is up by sin 30


def test_nearest_stays_on_its_branch():
    t = np.linspace(0, 2 * np.pi, 400)
    eight = np.stack([4 * np.sin(t), 4 * np.sin(t) * np.cos(t), 0 * t], 1)  # crosses itself at the middle
    p = Path.of(eight, closed=True)
    half = 0.5 * p.length
    assert p.nearest([0.01, 0.0, 0.0], around=half, reach=1.0) == pytest.approx(half, abs=0.05)
    assert p.nearest([0.01, 0.0, 0.0], around=p.length + 0.1, reach=1.0) == pytest.approx(p.length, abs=0.05)


def test_bad_curves_are_refused_in_words():
    with pytest.raises(ValueError, match="two points"):
        Path.of([[0, 0, 0]])
    with pytest.raises(ValueError, match="one place"):
        Path.of([[1, 0, 0], [1, 0, 0]])
    with pytest.raises(ValueError, match="values of tilt"):
        Path.of([[0, 0, 0], [1, 0, 0]], tilt=[1.0])


def test_straight_up_has_a_frame():
    R = frames(Path.of([[0, 0, 0], [0, 0, 1]]).at(0.5))
    assert np.allclose(R.T @ R, np.eye(3))
