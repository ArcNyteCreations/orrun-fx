# SPDX-License-Identifier: GPL-3.0-or-later
"""Framing never leaves the camera at distance 0 (the UI monkey test found NaN views after framing one point)."""

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")
from orrunfx.app.viewport import OrbitCamera  # noqa: E402


def test_framing_a_single_point_keeps_room_to_pan_and_zoom():
    cam = OrbitCamera()
    cam.frame([0.6, 0.3, 0.2], [0.6, 0.3, 0.2])
    assert cam.distance > 0 and math.isfinite(cam.distance)
    assert np.allclose(cam.target, [0.6, 0.3, 0.2])
    for ray in (cam.ray(10, 20, 640, 480), cam.ray(320, 240, 640, 480)):  # rays from it stay finite
        assert all(np.all(np.isfinite(v)) for v in ray)


def test_framing_non_finite_bounds_keeps_the_view():
    cam = OrbitCamera()
    t, d = np.array(cam.target, float).copy(), cam.distance
    cam.frame([np.nan, 0, 0], [1, 1, 1])
    assert np.allclose(cam.target, t) and cam.distance == d


def test_framing_real_bounds_is_unchanged():
    cam = OrbitCamera()
    cam.frame([-1, -1, 0], [1, 1, 2])
    r = np.linalg.norm([2, 2, 2]) / 2
    assert cam.distance == pytest.approx(r / math.sin(0.5 * cam.fov) * 1.05)
