# SPDX-License-Identifier: GPL-3.0-or-later
"""What a render takes of the view: the outline, the render's own camera, a new camera and the flipbook all agree."""

import math

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import final_render as FR  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402


def go(w):
    app = QApplication.instance()
    for _ in range(3):
        app.processEvents()
    wait_until(lambda: not w.pending and w.geo_jobs.idle, 60, pump=app.processEvents, step=0.005)
    for _ in range(3):
        app.processEvents()


@pytest.fixture(scope="module")
def win():
    from orrunfx.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    w.send("new_scene")
    go(w)
    w.add_shape("field_box")
    go(w)
    assert app is QApplication.instance()
    yield w
    w.close()


def place(cam: "FR.O.ShotCamera", point, size) -> np.ndarray:
    """Where a render's camera puts a point, as shares of the picture from its top left."""
    f = np.subtract(cam.target, cam.eye)
    f = f / np.linalg.norm(f)
    r = np.cross(f, cam.up)
    r = r / np.linalg.norm(r)
    u, rel = np.cross(r, f), np.subtract(point, cam.eye)
    half, ratio = math.tan(0.5 * cam.fov), size[0] / size[1]
    x, y = rel @ r / (rel @ f) / half / ratio, rel @ u / (rel @ f) / half
    return np.array([0.5 + 0.5 * x - cam.lens.get("shift_x", 0.0), 0.5 - 0.5 * y + cam.lens.get("shift_y", 0.0) * ratio])


POINTS = ([0.0, 0.0, 0.0], [0.4, -0.3, 0.6], [-0.5, 0.2, 0.1])


def test_a_render_takes_the_part_the_panels_leave(win):
    v, size = win.viewport, FR.render_shape(win.engine.scene)
    win._side_page("Render")
    go(win)
    x, y, w, h = v.view_picture(size[0] / size[1])
    r = win.stage.picture_rect()
    assert r.left() - 1 <= x and x + w <= r.right() + 2 and r.top() - 1 <= y and y + h <= r.bottom() + 2
    assert win.stage.sidebar.mapTo(win, win.stage.sidebar.rect().topLeft()).x() > x + w  # clear of the sidebar
    assert v.picture_ratio() == pytest.approx(size[0] / size[1])
    cam = FR.view_camera(v, size)
    for p in POINTS:
        at = v.camera.project(np.array([p]), v.width(), v.height())[0][0]
        assert np.allclose(place(cam, p, size), [(at[0] - x) / w, (at[1] - y) / h], atol=1e-3)
    win._side_page("Lens")
    assert v.picture_ratio() is None  # the outline is there with the render settings only


def test_a_new_camera_sees_what_the_outline_showed(win):
    v, size = win.viewport, FR.render_shape(win.engine.scene)
    cam = FR.view_camera(v, size)
    before = [place(cam, p, size) for p in POINTS]
    win.act_add_camera.trigger()
    go(win)
    assert v.looking_through() and v.camera.inset != (0.0, 0.0, 0.0, 0.0)
    x, y, w, h = v.camera.layout(v.width(), v.height())
    for p, was in zip(POINTS, before, strict=True):
        at = v.camera.project(np.array([p]), v.width(), v.height())[0][0]
        off = np.abs(np.subtract([(at[0] - x) / w, (at[1] - y) / h], was))  # turned, not slid: the edges lean a little
        assert (off < 0.02 + 0.15 * np.abs(was - 0.5).max()).all()
    r = win.stage.picture_rect()
    assert x >= r.left() - 1 and x + w <= r.right() + 2
    win.send("undo")
    go(win)


def test_a_flipbook_of_a_scene_without_a_simulation(win, tmp_path):
    key = win.ops.current()[0] if win.ops.current() else win.engine.list_objects()["objects"][0]["id"]
    win.ops.select(key)
    win.slider.setValue(0)
    win.ops.key()
    go(win)
    win.send("transform_object", object=key, move=[0.6, 0.0, 0.0])
    go(win)
    win.slider.setValue(2)
    win.ops.key()
    go(win)
    win.slider.range_in, win.slider.range_out = 0, 2
    assert not win.engine.scene.object_names()
    said = []
    was, win.render_panel.box.step = win.render_panel.box.step, lambda text, share: said.append((text, share))
    out = win.render_flipbook(str(tmp_path))
    win.render_panel.box.step = was
    assert len(out) == 3 and [s for _t, s in said] == sorted(s for _t, s in said) and "3 of 3" in said[-1][0]
    assert "3 frames" in win.render_panel.box.state.text() and not win._flipping
    size = FR.render_shape(win.engine.scene)
    pics = [QImage(p) for p in out]
    assert all(abs(p.width() / p.height() - size[0] / size[1]) < 0.02 for p in pics)


def test_time_left_reads_as_a_person_says_it():
    assert [FR.took(s) for s in (0.2, 40, 600, 7500)] == ["1 second", "40 seconds", "10 minutes", "2 h 5 min"]


def test_the_floor_can_be_switched_off_for_the_view_and_the_render(win):
    pytest.importorskip("orrunrender")
    from orrunfx.render import orrun as O

    def floors():
        shot = FR.shot_from_view(win.viewport, win.engine)
        shot.look.floor = shot.look.floor or shot.look.material("concrete")
        shot.look.backdrop = None
        return [m for m in O.build_scene(shot, 64, 36)[0].materials if m.name == "floor"]

    assert not win.viewport.shows_floor() and not floors()  # a new scene starts without it
    win.send("set_render_settings", floor=True)
    go(win)
    assert win.viewport.shows_floor() and floors()
    menu = win._overlay_menu()
    next(a for a in menu.actions() if a.text() == "Floor").trigger()
    go(win)
    assert not win.viewport.shows_floor() and not floors()
    win.send("undo")
    go(win)
    assert win.viewport.shows_floor()


def test_a_new_scene_has_no_floor_and_a_ready_made_one_does(tmp_path):
    from orrunfx.core import render_options as RO
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_scene()
    assert RO.of(e.scene.render)["floor"] is False
    e.save_scene(str(tmp_path / "new.orrun"))
    e.load_scene(str(tmp_path / "new.orrun"))
    assert RO.of(e.scene.render)["floor"] is False  # saved with the scene
    e.load_preset("dam_break") if hasattr(e, "load_preset") else e.new_scene(preset="dam_break")
    assert RO.of(e.scene.render)["floor"] is True
    assert "floor" not in e.scene.render.options  # nothing said, floor on


def test_a_render_with_the_page_open_uses_what_is_typed_there(win):
    p = win.render_panel
    win._side_page("Render")
    go(win)
    p.reload()
    before = win.engine.scene.render
    assert p.commit() and win.engine.scene.render == before  # nothing typed: nothing changes, and it renders
    box = p.form.rows["spp"].editor
    win.activateWindow()
    box.setFocus()
    go(win)
    if not box.hasFocus():
        pytest.skip("no focus without an active window on this platform")
    box.setValue(33)  # the box still has the keyboard
    assert p.commit()
    go(win)
    assert win.engine.scene.render.spp == 33
