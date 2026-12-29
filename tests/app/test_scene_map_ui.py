# SPDX-License-Identifier: GPL-3.0-or-later
"""The Map drawer and the minimap in the real window (docs/plans/scene-map.md, owner priority 4)."""

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app import theme as T  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.scene import scene_map as SM  # noqa: E402
from orrunfx.scene.scene import RigidBox  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def pump(app, seconds=0.2):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()


@pytest.fixture
def win(app):
    w = MainWindow(layout="stage")
    w.resize(1366, 768)
    w.show()
    if hasattr(w, "autocook_btn"):
        w.autocook_btn.setChecked(False)
    sc = w.engine.scene
    for i in range(6):
        for j in range(6):
            h = 2.0 + (i * 6 + j) % 7
            sc.add(RigidBox(name=f"house_{i}_{j}", position=(i * 10.0, j * 10.0, h / 2), half_extents=(3.0, 3.0, h / 2)))
    sc.add(RigidBox(name="Ship", position=(25.0, 25.0, 300.0), half_extents=(10.0, 4.0, 3.0)))
    sc.add(RigidBox(name="Pod", position=(55.0, -12.0, 1.0), half_extents=(1.0, 1.0, 1.0)))
    w.engine.changes += 1
    w.viewport.set_scene(sc)
    w._refresh_scene()
    pump(app, 0.3)
    yield w
    w.close()
    T.use_theme("classic")


def _centre_px(canvas, name):
    p = next(q for q in canvas.shown if q.name == name)
    xy, _ = canvas.cam.project([(p.lo + p.hi) / 2 + [0, 0, (p.hi[2] - p.lo[2]) / 2]], canvas.width(), canvas.height())
    return QPointF(*xy[0]).toPoint()


def test_map_drawer_opens_from_its_key_and_the_bottom_arm(app, win):
    win.act_scene_map.trigger()
    pump(app)
    assert "Map" in win.stage_open and win.map_panel.isVisible() and win.stage.map_btn.isChecked()
    assert win.map_panel.count_label.text() == "38 objects"
    assert len(win.map_panel.canvas.items) == 38
    win.stage.map_btn.click()
    pump(app)
    assert "Map" not in win.stage_open and not win.stage.map_btn.isChecked()


def test_views_slice_and_find(app, win):
    win.toggle_scene_map(True)
    pump(app)
    mp = win.map_panel
    for key in ("side", "3d", "plan"):
        mp.map_view_buttons[key].click()
        assert mp.canvas.cam.view == key and mp.map_view_buttons[key].isChecked()
    mp.set_slice(0, 120)
    pump(app)
    assert "Ship" not in {p.name for p in mp.canvas.shown} and len(mp.canvas.shown) == 37
    assert mp.slice_label.text() == "0 – 120 m"
    mp.set_slice(None, None)
    mp.find_edit.setText("type:rigid near:Pod,10")
    pump(app)
    assert mp.canvas.matched == {"house_5_0"} or "Pod" not in mp.canvas.matched
    # the Find page shares the filter: its box shows the text and its list hides the rest
    assert win.find_edit.text() == "type:rigid near:Pod,10"
    win.find_edit.setText("Ship")
    pump(app, 0.4)
    assert mp.find_edit.text() == "Ship" and mp.canvas.matched == {"Ship"}
    hidden = [win.outliner.topLevelItem(i).child(k).data(0, Qt.UserRole)
              for i in range(win.outliner.topLevelItemCount()) for k in range(win.outliner.topLevelItem(i).childCount())
              if win.outliner.topLevelItem(i).child(k).isHidden()]
    assert "Ship" not in hidden and "Pod" in hidden


def _in_the_middle(win, point):
    """The point sits in the middle of the shot between the sidebar and the drawers."""
    st, vp = win.stage, win.viewport
    xy, _ = vp.camera.project(np.asarray(point, float)[None], vp.width(), vp.height())
    dx, dy = st.view_shift_px()
    np.testing.assert_allclose(xy[0], [vp.width() / 2 + dx, vp.height() / 2 + dy], atol=1.5)
    if not st.lift_px():
        assert abs(xy[0, 0] - st.shot_rect().center().x()) < 2


def test_click_selects_and_f_flies_the_main_view(app, win):
    win.toggle_scene_map(True)
    pump(app)
    c = win.map_panel.canvas
    c.fit()
    shot_before = dict(win.engine.scene.render.camera or {})
    QTest.mouseClick(c, Qt.LeftButton, pos=_centre_px(c, "Pod"))
    pump(app)
    assert win.selected == "Pod"
    cam = win.viewport.camera
    before = (cam.target.copy(), cam.distance)
    QTest.keyClick(c, Qt.Key_F)
    pump(app)
    p = next(q for q in c.items if q.name == "Pod")
    _in_the_middle(win, (p.lo + p.hi) / 2)
    assert cam.distance < 10.0 and not np.allclose(cam.target, before[0])  # framed on the 2 m pod
    assert dict(win.engine.scene.render.camera or {}) == shot_before, "F moved the render settings' shot camera"
    QTest.mouseClick(c, Qt.LeftButton, pos=QPointF(2, c.height() - 2).toPoint())  # empty ground clears
    pump(app)
    assert win.selected is None


def test_dragging_the_map_never_moves_the_shot_camera(app, win):
    win.toggle_scene_map(True)
    win.map_panel.set_view("3d")
    pump(app, 0.8)  # the shot moves up while the panel slides out of the bottom arm
    wait_until(lambda: win.viewport._glide_anim is None, 30, pump=app.processEvents)
    c = win.map_panel.canvas
    cam = win.viewport.camera
    before = (cam.target.copy(), cam.yaw, cam.pitch, cam.distance)
    yaw0 = c.cam.yaw
    a = QPointF(c.width() / 2, c.height() / 2).toPoint()
    QTest.mousePress(c, Qt.LeftButton, pos=a)
    for dx in (20, 60, 120):
        QTest.mouseMove(c, a + QPointF(dx, dx / 3).toPoint())
    QTest.mouseRelease(c, Qt.LeftButton, pos=a + QPointF(120, 40).toPoint())
    pump(app)
    assert c.cam.yaw != yaw0, "the drag did not orbit the map"
    after = (cam.target, cam.yaw, cam.pitch, cam.distance)
    np.testing.assert_allclose(after[0], before[0])
    assert after[1:] == before[1:]


def test_peek_and_minimap(app, win):
    win.toggle_scene_map(True)
    pump(app)
    mp = win.map_panel
    QTest.keyClick(mp.canvas, Qt.Key_P)
    assert mp.canvas.peek and mp.peek_btn.isChecked()
    mp.canvas.repaint()
    win.act_minimap.trigger()
    pump(app, 0.4)
    mm = win.minimap
    assert mm is not None and mm.isVisible() and len(mm.canvas.items) == 38
    host = mm.parentWidget()
    assert host.rect().contains(mm.geometry()), "the minimap is off the shot"
    assert win.stage.region().contains(mm.geometry()), "the minimap is under the sidebar"
    win.select("Pod")
    pump(app, 0.4)
    assert mm.canvas.source.selected() == "Pod"
    mm.minimap_hide_btn.click()
    assert not mm.isVisible()
    win.act_minimap.trigger()
    mm.minimap_open_btn.click()
    pump(app)
    assert not mm.isVisible() and "Map" in win.stage_open


def test_a_script_selects_and_flies_through_the_engine(app, win):
    """Code mode in the app: map_select / map_fly_to on the engine reach the window (queued)."""
    r = win.engine.map_fly_to("Ship")
    assert r["source"] == "app"
    pump(app, 0.3)
    assert win.selected == "Ship"
    _in_the_middle(win, [25.0, 25.0, 300.0])


def test_map_redraws_only_when_something_changed(app, win):
    win.toggle_scene_map(True)
    pump(app)
    mp = win.map_panel
    calls = []
    real = mp.canvas.set_items
    mp.canvas.set_items = lambda items: (calls.append(len(items)), real(items))
    pump(app, 0.7)  # several polls with nothing new
    assert calls == []
    win.engine.scene.add(RigidBox(name="late", position=(0.0, 0.0, 9.0), half_extents=(1.0, 1.0, 1.0)))
    win.engine.changes += 1
    wait_until(lambda: calls, 20, pump=app.processEvents, step=0.01)
    assert calls[-1] == 39
    assert SM.bounds(mp.canvas.items) is not None


def test_minimap_shares_the_slice_and_moves_with_the_sidebar(app, win):
    win.toggle_minimap(True)
    pump(app, 0.3)
    mm = win.minimap
    win.toggle_scene_map(True)  # the slice is set in the Map drawer
    pump(app, 0.3)
    win.map_panel.set_slice(0, 120)
    win.toggle_scene_map(False)
    wait_until(lambda: "Ship" not in {p.name for p in mm.canvas.shown}, 20, pump=app.processEvents, step=0.01)
    win.select("Pod")
    win.toggle_drawer("Side", False)
    pump(app, 0.5)
    right = mm.geometry().right()
    win.toggle_drawer("Side", True)
    pump(app, 0.8)
    assert win.stage.region().contains(mm.geometry()) and mm.geometry().right() < right


def test_the_minimap_keeps_clear_of_the_view_controls(app, win):
    """The axis ball and the round buttons under it stay whole with the minimap up."""
    win.toggle_scene_map(False)
    win.toggle_minimap(True)
    pump(app, 0.5)
    mm, st = win.minimap, win.stage
    assert mm.isVisible()
    for part in (st.axis_ball, *st.nav_buttons.values(), st.hud_right):
        assert not part.geometry().intersects(mm.geometry()), (part.objectName(), part.geometry(), mm.geometry())
    assert st.region().contains(mm.geometry()), "in the shot, not under the sidebar"


def test_a_map_with_only_the_camera_shows_the_area_round_it(app):
    """Before the land is ready there is one point to show: the map zoomed in to 250,000 pixels a metre, and a lasso drawn on it
    was thinner than a hair (issue 750)."""
    from orrunfx.app.scene_map import MapCanvas, MapSource

    eye = np.array([5.0, -8.0, 3.0])
    c = MapCanvas(MapSource(lambda: [], tuple, shot=lambda: {"eye": eye, "target": eye * 0, "fov": 0.8}), compact=True)
    c.resize(400, 300)
    c.fit()
    assert 0.1 < c.cam.scale < 10.0 and np.allclose(c.cam.target, eye)
