# SPDX-License-Identifier: GPL-3.0-or-later
"""The window's cameras: looking through one, the Cameras panel, the views beside it, moving a camera with the view (docs/CAMERAS.md)."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402


@pytest.fixture(scope="module")
def win():
    app = QApplication.instance() or QApplication([])
    from orrunfx.app.main_window import MainWindow

    w = MainWindow()
    w.resize(1200, 800)
    w.show()
    w.load_preset("destruction_gate")
    settle(app, w)
    yield w
    w.close()


def settle(app, w, least=5):
    for _ in range(least):
        app.processEvents()
    wait_until(lambda: not w.pending, 60, pump=app.processEvents, step=0.005)
    for _ in range(least):
        app.processEvents()


def go(w):
    settle(QApplication.instance(), w)


@pytest.fixture()
def shot(win):
    """A fresh portrait camera on the scene, looked through."""
    w = win
    w.load_preset("destruction_gate")
    go(w)
    p = w.cameras_panel
    p.shot.setCurrentIndex(p.shot.findData("portrait"))
    p.new_camera()
    go(w)
    assert w.camera_view.look("")
    return w


def test_new_camera_from_the_panel(shot):
    w, p = shot, shot.cameras_panel
    assert p.list.count() == 1 and "active" in p.list.item(0).text()
    assert w.viewport.looking_through() and w.viewport.camera.name == "Portrait"
    assert {k for k, b in p.parts.items() if b.isChecked()} == {"focus", "shake"}, "the body and the lens are on every camera"
    p.part("operator")
    go(w)
    assert p.parts["operator"].isChecked()
    assert w.engine.get_history()["undo"][-1].startswith("settings of")


def test_a_camera_edit_keeps_the_cooked_frames(shot):
    w = shot
    w.frames[0] = w.viewport.snapshot
    w.frames[1] = w.viewport.snapshot
    before = dict(w.frames)
    body = next(k for k, n in w.engine.scene.graph["nodes"].items() if n["type"] == "camera_body")
    was = w.viewport.camera.eye()
    w._graph_edit("set_node_param", name=body, param="position", value=[3.0, -6.0, 2.0])
    go(w)
    assert w.frames == before and not np.allclose(w.viewport.camera.eye(), was)
    w.undo()
    go(w)
    assert np.allclose(w.viewport.camera.eye(), was)


def test_orbit_leaves_the_camera_and_the_lock_moves_it(shot):
    w, v = shot, shot.viewport
    at = v.camera.eye()
    v._drag = ("orbit", QPointF(300, 300))
    from PySide6.QtGui import QMouseEvent

    def move(x, y):
        v.mouseMoveEvent(QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(x, y), v.mapToGlobal(QPointF(x, y)), Qt.NoButton, Qt.LeftButton, Qt.NoModifier))

    move(302, 300)
    assert not v.looking_through() and np.linalg.norm(v.camera.eye() - at) < 0.1  # from the same place, without a jump
    v._drag = None
    w.camera_view.look("")
    w.set_camera_lock(True)
    v._drag = ("orbit", QPointF(300, 300))
    move(360, 300)
    assert v.looking_through() and not np.allclose(v.camera.eye(), at)
    moved = v.camera.eye()
    v.mouseReleaseEvent(QMouseEvent(QMouseEvent.Type.MouseButtonRelease, QPointF(360, 300), v.mapToGlobal(QPointF(360, 300)), Qt.LeftButton, Qt.NoButton, Qt.NoModifier))
    go(w)
    w.set_camera_lock(False)
    body = next(n for n in w.engine.scene.graph["nodes"].values() if n["type"] == "camera_body")
    assert np.allclose(body["params"]["position"], moved, atol=1e-3)


def test_view_to_camera_and_focus_pick(shot):
    w, v = shot, shot.viewport
    w.camera_view.look(None)
    v.camera.yaw += 0.7
    w.act_camera_to_view.trigger()
    go(w)
    assert v.looking_through()
    body = next(n for n in w.engine.scene.graph["nodes"].values() if n["type"] == "camera_body")
    way = np.subtract(body["params"]["target"], body["params"]["position"])
    assert np.allclose(way / np.linalg.norm(way), v.free_camera.basis()[0], atol=1e-3), "it looks the way the view does"
    v.on_focus_pick(np.array([0.5, 0.25, 0.75]), v.camera)
    go(w)
    focus = next(n for n in w.engine.scene.graph["nodes"].values() if n["type"] == "camera_focus")
    assert focus["params"]["point"] == [0.5, 0.25, 0.75] and focus["params"]["on"] == "point"


def test_two_views_through_two_cameras_and_zooming_the_frame(shot):
    w, v = shot, shot.viewport
    made = w.engine.create_camera(name="Wide", shot="plain", use=False)
    go(w)
    h = v.height()
    v.set_views([(1, (0, 0, 300, h), {}), (2, (306, 0, 300, h), {"through": made["camera"]})])
    w.camera_view.sync()
    assert v.camera.name == "Portrait"
    with v.as_pane(v.view(2)):
        assert v.camera.name == "Wide" and v.view_rect() == (306, 0, 300, h)
    v.follow(QPointF(400, 100))
    assert v.view_now.id == 2 and v.camera.name == "Wide", "the view under the mouse is the live one"
    v.follow(QPointF(100, 100))
    undo = len(w.engine.get_history()["undo"])
    v.on_view_zoom(1.5)
    assert w.engine.scene.render.viewing["fill"] == pytest.approx(1.32) and len(w.engine.get_history()["undo"]) == undo
    v.set_views([(1, None, {})])
    assert v.whole() and v.camera.name == "Portrait"


def test_cuts_follow_the_playhead(shot):
    w, v = shot, shot.viewport
    w.send("create_camera", name="Wide", shot="plain", use=False)
    w.send("cut_to_camera", camera="Wide", frame=10)
    go(w)
    w._time_changed(12)
    w.slider.blockSignals(True)
    w.slider.setValue(12)
    w.slider.blockSignals(False)
    w.camera_view.sync()
    assert v.camera.name == "Wide"
    w.slider.setValue(0)
    w.camera_view.sync()
    assert v.camera.name == "Portrait" and "10" in w.cameras_panel.note.text()


def test_what_the_view_draws_of_cameras_is_in_overlays(shot):
    w = shot
    a = next(a for a in w._overlay_menu().actions() if a.text() == "Lights")
    assert a.isChecked()
    a.trigger()
    go(w)
    assert w.engine.scene.render.viewing == {"lamps": False} and not w.viewport.camera.view["lamps"]
    w.undo()
    go(w)
    assert not w.engine.scene.render.viewing


def test_guides_and_safe_areas_are_on_the_picked_camera(shot):
    from orrunfx.app.lens_trays import PropRow

    w = shot
    w.loose.pick(next(iter(w.camera_view.cameras())))
    go(w)
    rows = {r.p.key: r for r in w.params.findChildren(PropRow)}
    assert {"limits", "sensor", "names", "surround", "picture", "safe", "eye"} <= set(rows)
    rows["thirds"].editor.click()
    go(w)
    assert w.engine.scene.render.viewing == {"thirds": True}


def test_the_picture_behind_the_shot(shot, tmp_path):
    from PySide6.QtGui import QColor, QImage

    w = shot
    for i, c in ((0, "red"), (1, "blue")):
        im = QImage(8, 4, QImage.Format.Format_RGBA8888)
        im.fill(QColor(c))
        im.save(str(tmp_path / f"ref_{i:04d}.png"))
    w.camera_view._set(picture=str(tmp_path / "ref_####.png"))
    go(w)
    got = w.viewport.camera_picture()
    assert got.shape == (4, 8, 4) and got[0, 0].tolist() == [255, 0, 0, 255]
    w.camera_view.look(None)
    assert w.viewport.camera_picture() is None


def test_takes_render_one_camera_after_the_other(shot, monkeypatch):
    w = shot
    w.send("create_camera", name="Wide", shot="plain", use=False)
    go(w)
    w.frames[0] = w.viewport.snapshot
    asked = []

    class Fake:
        def start(self, frames, camera="", take=""):
            asked.append((tuple(frames), camera, take))
            return True

    fake = Fake()
    monkeypatch.setattr(w, "_final", lambda: fake)
    assert w.render_takes()
    w._render_finished({"results": [{}], "stopped": False, "jobs": [1]})
    go(w)
    assert [a[2] for a in asked] == ["Portrait", "Wide"] and asked[0][0] == asked[1][0]
