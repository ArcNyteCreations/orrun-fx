# SPDX-License-Identifier: GPL-3.0-or-later
"""Looking through a scene's camera draws the picture the renderer makes (docs/CAMERAS.md "The view")."""

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")
from orrunfx.app.shot_view import ShotCamera, paint_frame, sensor_box  # noqa: E402
from orrunfx.core import view_options as VO  # noqa: E402

POSE = {"eye": [4.0, -3.0, 2.0], "target": [0.2, 0.1, 0.6], "up": [0.1, 0.0, 1.0], "fov": 30.0}
P = np.array([[0.0, 0.0, 0.5], [0.5, 0.3, 1.0], [-0.4, 0.6, 0.2], [1.0, -1.0, 0.0]])
SIZE = (640, 360)


def render_side(pose, side="middle"):
    """Where the renderer puts the points, in shares of the frame."""
    lens = pytest.importorskip("orrunrender.lens")  # not in the main suite; simkit-tests has it
    from orrunfx.render.orrun import ShotCamera as Shot, render_camera

    cam = render_camera(Shot(tuple(pose["eye"]), tuple(pose["target"]), tuple(pose["up"]), math.radians(pose["fov"]), pose.get("lens") or {}), *SIZE)
    if side != "middle":
        from orrunfx.render.orrun import eye_cameras

        cam = eye_cameras(cam, pose["lens"])[side]
    px, _ = lens.project(cam, P)
    out = np.asarray(px) / np.array(SIZE)
    return np.stack([out[:, 0], 1.0 - out[:, 1]], 1)  # its rows count from the bottom


@pytest.mark.parametrize("lens", [{}, {"shift_x": 0.12, "shift_y": -0.08}])
@pytest.mark.parametrize("centred", [False, True])
def test_the_view_through_a_camera_is_the_rendered_picture(lens, centred):
    pose = {**POSE, "lens": lens}
    cam = ShotCamera("c", "A", pose, SIZE, {**VO.DEFAULTS, "offset_x": 0.1, "fill": 0.7})
    cam.centred = centred
    cam.inset = (30.0, 0.0, 0.0, 10.0)
    x, y, w, h = cam.layout(900, 700)
    assert w / h == pytest.approx(16 / 9)
    got, _ = cam.project(P, 900, 700)
    assert np.allclose((got - [x, y]) / [w, h], render_side(pose), atol=2e-4)
    eye, d = cam.ray(*got[1], 900, 700)
    to = P[1] - eye
    assert np.allclose(d, to / np.linalg.norm(to), atol=1e-6)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("stereo", ["off_axis", "parallel", "toe_in"])
@pytest.mark.parametrize("pivot", ["middle", "left"])
def test_each_eye_of_a_3d_pair(side, stereo, pivot):
    pose = {**POSE, "lens": {"stereo": stereo, "eye_distance": 65.0, "converge": 3.0, "pivot": pivot, "shift_x": 0.05}}
    cam = ShotCamera("c", "A", pose, SIZE, eye_side=side)
    x, y, w, h = cam.layout(900, 700)
    assert np.allclose((cam.project(P, 900, 700)[0] - [x, y]) / [w, h], render_side(pose, side), atol=2e-4)


def test_frame_sits_in_the_middle_and_the_whole_view_is_wider():
    cam = ShotCamera("c", "A", POSE, SIZE)
    x, y, w, h = cam.layout(800, 800)
    assert (x + w / 2, y + h / 2) == pytest.approx((400, 400)) and w == pytest.approx(800 * 0.88)
    cam.fit(800, 800)
    assert cam.fov > math.radians(30.0) and cam.off_centre(800, 800) == pytest.approx((0.0, 0.0))


def test_leaving_keeps_the_place():
    cam = ShotCamera("c", "A", {**POSE, "up": [0, 0, 1]}, SIZE)
    assert np.allclose(cam.orbit().eye(), POSE["eye"], atol=1e-6)


def test_frame_paints_surround_and_guides():
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])  # noqa: F841
    img = QImage(400, 300, QImage.Format.Format_RGBA8888)
    img.fill(0xFF808080)
    p = QPainter(img)
    cam = ShotCamera("c", "A", POSE, SIZE, {**VO.DEFAULTS, "surround": 1.0, "say": False, "thirds": True, "crop": "2.39", "safe": True})
    paint_frame(p, cam, 400, 300)
    p.end()
    assert img.pixelColor(2, 2).lightness() == 0
    x, y, w, h = cam.layout(400, 300)
    assert img.pixelColor(int(x + w / 2), int(y + h / 2) + 5).lightness() == 128
    assert img.pixelColor(round(x + w / 3), int(y + h / 2) + 5).lightness() > 150  # the thirds line
    a = sensor_box(cam)
    assert a[0] == pytest.approx(0.0) and a[1] < 0.0  # a 3:2 sensor is taller than 16:9
