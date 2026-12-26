# SPDX-License-Identifier: GPL-3.0-or-later
"""Orthographic views: parallel lines stay parallel, and clicking, drawing, sculpting and rendering agree on where a point is."""

import math
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from orrunfx.app import final_render as FR
from orrunfx.app.main_window import MainWindow
from orrunfx.app.viewport import OrbitCamera
from orrunfx_testing import wait_until

W, H = 1200, 800
P = np.array([[0.0, 0.0, 0.0], [0.4, -0.3, 0.6], [-0.5, 2.2, 0.1], [0.3, -9.0, 0.4]])


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def win(app):
    w = MainWindow(layout="stage")
    w.resize(1500, 900)
    w.show()
    for y in (0.0, 4.0):
        w.add_shape("field_box")
        go(app, w)
        w.engine.transform_object(w.ops.current()[0], move=[0.0, y, 0.0])
    go(app, w)
    w.viewport.nav["auto_perspective"] = True
    yield w
    w.close()


def go(app, w):
    wait_until(lambda: not w.busy and w.pending == 0, 60, pump=app.processEvents, step=0.01)
    for _ in range(3):
        app.processEvents()


def flat(yaw=0.7, pitch=0.4):
    c = OrbitCamera()
    c.ortho, c.yaw, c.pitch, c.target = True, yaw, pitch, np.array([0.1, 0.2, 0.3])
    return c


@pytest.mark.parametrize("pitch", [0.0, 0.4, -math.pi / 2, math.pi / 2])
def test_a_ray_through_a_point_meets_it_and_all_rays_are_parallel(pitch):
    c = flat(pitch=pitch)
    xy, _z = c.project(P, W, H)
    dirs = []
    for (x, y), p in zip(xy, P, strict=True):
        o, d = c.ray(x, y, W, H)
        dirs.append(d)
        assert np.linalg.norm(np.cross(p - o, d)) < 1e-9 and (p - o) @ d > 0
    assert np.allclose(dirs, dirs[0], atol=1e-12)
    f, r, u = c.basis()
    assert np.allclose(np.stack([r, u, f]) @ np.stack([r, u, f]).T, np.eye(3), atol=1e-12)


def test_it_shows_at_the_target_what_the_lens_did_and_far_things_as_big():
    c = flat()
    _f, r, _u = c.basis()
    near = [c.target, c.target + 0.1 * r]
    a = c.project(near, W, H)[0]
    b = c.project(np.add(near, 7.0 * c.basis()[0]), W, H)[0]
    assert np.allclose(a, b, atol=1e-6)
    assert np.allclose(a, c.lens_view().project(near, W, H)[0], atol=1e-6)


def test_turning_sliding_to_depth_keeps_the_picture():
    c = flat()
    p = np.array([0.5, 0.1, 0.9])
    was, all_ = c.project(p, W, H)[0], c.project(P, W, H)[0]
    d = c.distance
    c.aim_at(p)
    assert np.allclose(c.project(P, W, H)[0], all_, atol=1e-6) and c.distance == d
    c.turn_about(p, 1.9, -0.2)
    assert np.allclose(c.project(p, W, H)[0], was, atol=1e-6)


def test_side_views_are_orthographic_until_the_view_is_turned(app, win):
    w, v = win, win.viewport
    w.set_view("persp")
    assert not v.camera.ortho
    QTest.keyClick(w, Qt.Key.Key_1, Qt.KeyboardModifier.KeypadModifier)
    assert v.camera.ortho and v.camera.facing_axis() == 1
    w._stage_sync()
    assert w.area_layouts.word() == "Front"
    w._look_along("z", 1)
    assert v.camera.ortho and v.camera.facing_axis() == 2 and v.camera.basis()[0][2] == pytest.approx(-1.0)
    v.nav_drag("orbit", 30, -10)
    assert not v.camera.ortho
    QTest.keyClick(w, Qt.Key.Key_5, Qt.KeyboardModifier.KeypadModifier)
    assert v.camera.ortho and w._view_word() == "Orthographic"
    w.set_view("side")
    v.nav_drag("orbit", 30, -10)
    assert v.camera.ortho, "it was orthographic before"
    v.toggle_ortho()
    v.nav["auto_perspective"] = False
    try:
        w.set_view("front")
        assert not v.camera.ortho
    finally:
        v.nav["auto_perspective"] = True


def test_a_click_and_a_zoom_in_front_view(app, win):
    w, v = win, win.viewport
    w.set_view("front")
    v.settle()
    a, b = v.project([[0.4, 0.0, 0.5], [0.4, 4.0, 0.5]])[0]
    assert np.allclose(a, b)
    at = v.surface_at(QPointF(*a))
    assert at is not None and np.allclose(at, [0.4, -0.5, 0.5], atol=5e-3)  # the near box's front
    edge = v.project([[0.5, 0.0, 0.5]])[0][0]
    d = v.camera.distance
    v.nav_drag("zoom", 0, -40)
    assert v.camera.distance != d
    k = np.linalg.norm(np.diff(v.project([[0, 0, 0], [1, 0, 0]])[0], axis=0))
    assert k == pytest.approx(v.camera.wide(v.view_height())) and np.all(np.isfinite(edge))


def test_a_saved_view_and_a_layout_keep_it(app, win):
    w, v = win, win.viewport
    w.set_view("front")
    w.saved_views.save("Flat front")
    go(app, w)
    w.set_view("persp")
    assert w.saved_views.go(next(i for i, q in enumerate(w.engine.scene.views) if q["name"] == "Flat front"))
    assert v.camera.ortho
    look = v.look_of(v.view_now)
    again = v._born(9, None, look)
    assert again.camera.ortho and again.camera.facing_axis() == 1


def ndc(M, p):
    q = np.asarray(M, float).reshape(4, 4) @ [*p, 1.0]
    return q[:3] / q[3]


def test_sculpting_and_drawing_see_the_same_picture(app, win):
    w, v = win, win.viewport
    for turn in (lambda: w.set_view("front"), lambda: w.set_view("top"), lambda: (v.nav_drag("orbit", 40, 20), setattr(v.camera, "ortho", True))):
        turn()
        v.settle()
        _x, _y, vw, vh = v.view_rect()
        xy = v.camera.project(P, vw, vh)[0]
        want = np.stack([2 * xy[:, 0] / vw - 1, 1 - 2 * xy[:, 1] / vh], 1)
        M = w.sculpt_mode.view_matrix()
        assert np.allclose([ndc(M, p)[:2] for p in P], want, atol=1e-5)


def test_the_drawn_picture_matches(app):
    from orrunfx.app.vk.viewport import VulkanViewport, vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    v = VulkanViewport()
    for pitch in (0.0, 0.4, math.pi / 2):
        v.camera = flat(pitch=pitch)
        xy = v.camera.project(P, W, H)[0]
        _e, view, proj, _near, _far = v._camera(W, H)
        got = np.array([ndc(proj @ view, p) for p in P])
        assert np.allclose(got[:, :2], np.stack([2 * xy[:, 0] / W - 1, 1 - 2 * xy[:, 1] / H], 1), atol=1e-6)
        assert np.all(np.abs(got[:, 2]) < 1)


def test_renders_of_it_are_orthographic_too(app, win):
    pytest.importorskip("orrunrender")
    from orrunrender import lens
    from orrunfx.app.vk.rendered import scene_camera
    from orrunfx.render.orrun import render_camera

    w, v = win, win.viewport
    w.set_view("top")
    v.settle()
    xy = v.camera.project(P, W, H)[0]
    plain = scene_camera(v.camera, W, H)
    seen, ok = lens.project(plain.shot, P)
    assert ok.all() and np.allclose(seen, np.stack([xy[:, 0], H - xy[:, 1]], 1), atol=1e-3)
    near = lens.project(plain, P[:2])[0]  # the moving frames, from very far off
    assert np.allclose(near, np.stack([xy[:2, 0], H - xy[:2, 1]], 1), atol=2.0)
    size = (1920, 1080)
    x, y, pw, ph = v.view_picture(size[0] / size[1])
    seen, _ok = lens.project(render_camera(FR.view_camera(v, size), *size), P)
    at = v.camera.project(P, *v.view_rect()[2:])[0]
    want = np.stack([(at[:, 0] - x) / pw * size[0], size[1] - (at[:, 1] - y) / ph * size[1]], 1)
    assert np.allclose(seen, want, atol=0.5)
    aim = v.view_aim(16 / 9)  # a camera made from it stands where the lens would
    assert np.linalg.norm(np.subtract(aim["eye"], aim["target"])) < 2.0 * v.camera.distance


def test_quad_views_sides_are_orthographic(app, win):
    w, v = win, win.viewport
    w.set_view("persp")
    w.area_layouts.toggle_quad()
    go(app, w)
    assert sorted((q.camera.facing_axis() for q in v.each_view() if q.camera.ortho)) == [0, 1, 2]
    w.area_layouts.toggle_quad()
    assert not v.camera.ortho
