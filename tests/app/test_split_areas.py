# SPDX-License-Identifier: GPL-3.0-or-later
"""Split areas in the window (docs/UI_DESIGN.md "Split areas"): several views and editors between the two Ls, each workspace's
own, and every tool working in the view under the mouse. The layout itself is tests/app/test_areas.py."""

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QSettings, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from orrunfx.app import theme as T
from orrunfx.app.areas import VIEW, Areas
from orrunfx.app.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def shared(app):
    w = MainWindow(layout="stage")
    w.show()
    app.processEvents()
    w.resize(1920, 1080)
    w.stage.animate = False
    w.set_shading("solid")  # quick to draw
    _go(app)
    yield w
    w.close()
    T.use_theme("classic")


@pytest.fixture
def win(shared, app):
    """The Layout workspace, one view, nothing pinned."""
    w = shared
    w._stage_verb("Layout")
    w.area_layouts.reset()
    for n in [n for n in w.stage_open if n not in ("Lens",)]:
        w._set_drawer(n, False)
    _go(app)
    return w


def _go(app, n=4):
    for _ in range(n):
        app.processEvents()


def _split(w, app, way="x"):
    """The view cut in two; (left or upper, right or lower) ids."""
    c = w.stage.split
    first = c.areas.views()[0].id
    new = c.split(first, way)
    _go(app)
    return first, new


def _mouse(v, kind, pos, button=Qt.MouseButton.NoButton, held=Qt.MouseButton.NoButton):
    e = QMouseEvent(kind, QPointF(pos), QPointF(v.mapToGlobal(QPoint(int(pos.x()), int(pos.y())))), button, held, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(v, e)


def _shape(w, app, kind="field_box"):
    w.add_shape(kind)
    for _ in range(200):
        _go(app, 2)
        if not w.busy and w.ops.current() is not None and w.viewport.object_corners(w.ops.current()[0]) is not None:
            break
        app.thread().msleep(20)
    w.viewport.settle()
    return w.ops.current()[0]


def _on(w, view, point):
    """Where a world point is on the viewport, in one of its views."""
    v = w.viewport
    with v.as_pane(v.view(view)):
        xy, _z = v.project(np.asarray(point, float))
    return QPointF(float(xy[0, 0]), float(xy[0, 1]))


def test_one_view_is_as_before_and_a_split_makes_two_of_it(win, app):
    w, v, c = win, win.viewport, win.stage.split
    assert c.whole() and v.whole() and not c.grips
    a, b = _split(w, app)
    ra, rb = v.view(a).rect, v.view(b).rect
    room = QRect(*c.room())
    assert room.contains(QRect(*ra)) and room.contains(QRect(*rb)) and ra[0] + ra[2] < rb[0]
    assert np.allclose(v.view(a).camera.eye() if v.view_now.id != a else v.camera.eye(), v.view(b).camera.eye()), "the new one starts as a copy"
    assert list(c.grips) == [""] and c.heads[b].left.isVisible()
    left, right = w.stage.hud_left, w.stage.hud_right
    assert ra[0] <= left.x() and right.geometry().right() <= ra[0] + ra[2], "the full header lies along the first view"
    assert room.right() < w.stage.region().right() and room.bottom() < w.stage.strip_y(), "the Ls stay clear"
    assert c.close(b)
    _go(app)
    assert v.whole() and v.view_now.id == a and not c.heads and not c.grips


def test_the_view_under_the_mouse_is_the_one_you_work_in(win, app):
    w, v = win, win.viewport
    a, b = _split(w, app)
    mid = lambda i: QRect(*v.view(i).rect).center().toPointF()  # noqa: E731
    _mouse(v, QEvent.Type.MouseMove, mid(b))
    assert v.view_now.id == b
    before = v.view(a).camera.yaw
    w.set_view("top")
    w.set_shading("wire")
    v.settle()
    assert w.area_layouts.word() == "Top" and v.view(a).camera.yaw == before
    _mouse(v, QEvent.Type.MouseMove, mid(a))
    assert v.view_now.id == a and v.shading != "wire" and v.camera.yaw == before
    w.area_layouts.sync()
    assert w.stage.split.heads[b].shades["wire"].isChecked() and w.stage.split.heads[b].name.text() == "Top"
    v.pane_locked = lambda: True  # a tool holds the mouse
    try:
        _mouse(v, QEvent.Type.MouseMove, mid(b))
        assert v.view_now.id == a
    finally:
        v.pane_locked = w.area_layouts.locked


def test_every_tool_reaches_the_shape_in_either_view(win, app):
    w, v = win, win.viewport
    k = _shape(w, app)
    a, b = _split(w, app)
    v.activate(b)
    w.set_view("front")
    v.settle()
    pts = v.object_corners(k)
    mid = 0.5 * (pts.min(0) + pts.max(0))
    for i in (a, b):
        at = _on(w, i, mid)
        w.deselect()
        v.follow(at)
        assert v.view_now.id == i and v.pickable_at(at) is not None, i
        v.pick_at(at)
        assert w.ops.current()[0] == k
        p = v.surface_at(at)
        assert p is not None and np.all(np.asarray(p) > pts.min(0) - 0.05) and np.all(np.asarray(p) < pts.max(0) + 0.05)
    for mode, tool in (("sculpt", w.sculpt_mode), ("paint", w.paint_mode)):
        w.edit_mode.set_mode(mode)
        _go(app)
        for i in (a, b):
            at = _on(w, i, mid)
            v.follow(at)
            hit = tool._hit(at) if mode == "sculpt" else tool.surface(at, tool.node)
            assert hit is not None and abs(hit - mid).max() < 1.05 * np.ptp(pts, 0).max(), (mode, i)
    w.edit_mode.set_mode("edit")
    _go(app)
    for i in (a, b):
        at = _on(w, i, mid)
        v.follow(at)
        assert v.view_now.id == i
        v.render_to_image(1920, 1080) if hasattr(v, "render_to_image") else None
    w.edit_mode.set_mode("object")
    w.stage.split.close(b)


def test_a_corner_dragged_in_splits_and_dragged_over_a_neighbour_joins(win, app):
    c = win.stage.split
    i = c.areas.views()[0].id
    x, y, w, h = c.room()
    end = QPointF(x + w - 5, y + h - 5)
    assert c.corner_plan(i, end, end + QPointF(-4, 0), True) is None, "a twitch does nothing"
    plan = c.corner_plan(i, end, QPointF(x + 0.6 * w, y + h - 8), True)
    assert plan[:3] == ("split", i, "x") and plan[3] == pytest.approx(0.6, abs=0.02) and not plan[4]
    c.show_plan(plan)
    assert c.lines.isVisible()
    c.show_plan(None)
    c.do_plan(plan)
    _go(app)
    new = next(n.id for n in c.areas.views() if n.id != i)
    assert c.shown()[i][2] == pytest.approx(0.6 * w, abs=8)
    inside = QRectF_center(c.shown()[new])
    assert c.corner_plan(i, QPointF(x + 0.6 * w - 9, y + h - 5), inside, True) == ("join", i, new, "right")
    c.do_plan(("join", i, new, "right"))
    _go(app)
    assert c.whole() and c.areas.views()[0].id == i
    assert c.corner_plan(i, end, end + QPointF(0, -0.4 * h), True)[2] == "y"


def QRectF_center(r):
    return QPointF(r[0] + r[2] / 2, r[1] + r[3] / 2)


def test_the_border_drags_and_its_menu_splits_joins_and_swaps(win, app):
    w, c = win, win.stage.split
    a, b = _split(w, app)
    g = c.grips[""]
    before = c.shown()[a][2]
    at = QPointF(5, 200)
    for kind, x, held in ((QEvent.Type.MouseButtonPress, 0, Qt.MouseButton.LeftButton), (QEvent.Type.MouseMove, 120, Qt.MouseButton.LeftButton)):
        _mouse(g, kind, at + QPointF(x, 0), Qt.MouseButton.LeftButton, held)
    assert c.shown()[a][2] == pytest.approx(before + 120, abs=8)
    _mouse(g, QEvent.Type.MouseButtonRelease, at, Qt.MouseButton.LeftButton)
    c.even("")
    assert c.shown()[a][2] == pytest.approx(before, abs=2)
    m = c.border_menu("", QPointF(g.geometry().center()))
    words = [x.text() for x in m.actions() if x.text()]
    assert len(words) == 7 and words[-1] == "Swap Areas"
    m.actions()[-1].trigger()
    _go(app)
    assert [n.id for n in c.areas.leaves()] == [b, a] and w.viewport.view_list[0].id == b
    m = c.border_menu("", QPointF(g.geometry().center()))
    next(x for x in m.actions() if x.text().startswith("Join: Keep Right")).trigger()
    _go(app)
    assert c.whole() and c.areas.views()[0].id == a


def test_an_area_shows_an_editor_and_closing_the_editor_closes_it(win, app):
    w, c, st = win, win.stage.split, win.stage
    a, b = _split(w, app)
    m = c.kind_menu(b)
    next(x for x in m.actions() if x.text() == "Node Editor").trigger()
    _go(app)
    d = st.drawers["Graph"]
    assert d.is_open and d.geometry() == QRect(*c.shown()[b]) and "Graph" in w.stage_open and st.low_rise() == 0
    assert [v.id for v in w.viewport.view_list] == [a] and not w.viewport.whole()
    assert st.view_shift_px() == (0, 0), "nothing covers the view, so it is not lifted"
    w._set_drawer("Timeline", True)  # the bottom panel is still there, under the areas
    _go(app)
    assert st.drawers["Timeline"].is_open and c.room()[1] + c.room()[3] < st.low_rect().top() + 1
    assert d.geometry().bottom() < st.drawers["Timeline"].y()
    w._set_drawer("Timeline", False)
    d.close_btn.click()
    _go(app)
    assert c.whole() and "Graph" not in w.stage_open and not d.is_open
    a2 = c.kind_menu(a)  # the only view: an editor picked for it opens beside it
    next(x for x in a2.actions() if x.text() == "Node Editor").trigger()
    _go(app)
    assert c.areas.editors() == ["Graph"] and len(c.areas.views()) == 1


def test_one_area_fills_the_room_and_comes_back(win, app):
    w, c, v = win, win.stage.split, win.viewport
    a, b = _split(w, app)
    v.activate(b)
    w.set_view("top")
    v.settle()
    c.fill(b)
    _go(app)
    assert c.shown() == {b: c.room()} and [x.id for x in v.view_list] == [b] and not c.grips
    c.fill(None)
    _go(app)
    assert [x.id for x in v.view_list] == [a, b]
    with v.as_pane(v.view(b)):
        assert w.area_layouts.word() == "Top"
    assert w.area_layouts.fill() and c.full is not None  # Ctrl+Space
    assert w.area_layouts.fill() and c.full is None
    c.split(b, "y", kind="Graph")
    c.fill(c.areas.showing("Graph").id)
    _go(app)
    assert w.stage.drawers["Graph"].geometry() == QRect(*c.room())


def test_a_filled_room_survives_what_is_done_in_it(win, app):
    w, lay, c, v = win, win.area_layouts, win.stage.split, win.viewport
    a, b = _split(w, app)
    v.activate(a)
    turned = v.camera.yaw, v.camera.pitch
    v.activate(b)
    w.set_view("top")
    v.settle()
    lay.own.clear()
    c.fill(b)
    assert not lay.own, "nothing in the layout changed"
    assert c.split(b, "x", 0.5) is not None and c.full is None
    room = c.room
    c.fill(b)
    c.room = lambda: (0, 0, 200, 200)  # too small to split
    try:
        assert c.split(b, "x") is None and c.full == b
    finally:
        c.room = room
    w._stage_verb("Model")
    _go(app)
    assert c.whole() and (v.camera.yaw, v.camera.pitch) == turned, "the main view came along, not the one that filled the room"
    w._stage_verb("Layout")
    _go(app)
    c.show(b, "Graph")
    c.fill(a)
    c.show(a, "Graph")  # it is open in the other area: the two change places
    _go(app)
    assert c.shown() == {c.areas.showing("Graph").id: c.room()} and w.stage.drawers["Graph"].is_open


def test_a_small_headers_ball_turns_its_own_view(win, app):
    w, c, v = win, win.stage.split, win.viewport
    a, b = _split(w, app)
    v.activate(a)
    yaw = v.camera.yaw
    c.heads[b].ball.on_axis("Z", 1)
    v.settle()
    assert v.view_now.id == b and w.area_layouts.word() == "Top" and v.view(a).camera.yaw == yaw
    at = v.camera.yaw
    c.heads[b].ball.on_orbit(40, 0)
    assert v.camera.yaw != at


def test_quad_view_shows_three_sides_and_goes_back(win, app):
    w, c, v = win, win.stage.split, win.viewport
    a, b = _split(w, app)
    v.activate(b)
    eye = v.camera.eye().copy()
    w.area_layouts.toggle_quad()
    _go(app)
    assert len(v.view_list) == 4
    words = []
    for x in v.view_list:
        with v.as_pane(x):
            words.append(w.area_layouts.word())
    assert words[0] == "Top" and words[2:] == ["Front", "Right"]
    assert np.allclose(v.view(b).camera.eye() if v.view_now.id != b else v.camera.eye(), eye), "your own view goes along"
    w.area_layouts.toggle_quad()
    _go(app)
    assert [n.id for n in c.areas.leaves()] == [a, b]


def test_each_workspace_has_its_areas_and_keeps_yours(win, app):
    w, c = win, win.stage.split
    eye = w.viewport.camera.eye().copy()
    for verb, n in (("Animate", 3), ("Paint", 3), ("Rig", 2), ("Layout", 1)):
        w._stage_verb(verb)
        _go(app)
        assert len(c.areas.views()) == n, verb
        assert np.allclose(w.viewport.camera.eye(), eye, atol=0.6), "the main view goes along"
    _split(w, app, "y")
    w._stage_verb("Model")
    _go(app)
    assert c.whole()
    w._stage_verb("Layout")
    _go(app)
    assert len(c.areas.views()) == 2
    w.area_layouts.reset()
    assert c.whole()


def test_a_layout_is_kept_between_sessions_without_its_places(win, app, tmp_path):
    w, lay, c = win, win.area_layouts, win.stage.split
    was, w.settings = w.settings, QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    try:
        _a, b = _split(w, app)
        w.viewport.activate(b)
        c.fill_view(m := c._menu("t"), b)
        next(x for x in m.actions() if x.text() == "Front").trigger()
        c.heads[b].shades["wire"].click()
        saved = Areas.from_json(str(w.settings.value("stage/areas/Layout")))
        assert [n.look.get("start") for n in saved.views()] == ["persp", "front"] and "target" not in saved.views()[1].look
        assert saved.views()[1].look["shading"] == "wire"
        lay.kept.clear()
        lay.own.clear()
        again = lay._for("Layout")
        assert [n.kind for n in again.leaves()] == [VIEW, VIEW] and "Layout" in lay.own
    finally:
        w.settings = was


def test_a_bottom_panels_picker_puts_another_in_its_place(win, app):
    w, st = win, win.stage
    w._set_drawer("Graph", True)
    _go(app)
    next(x for x in st.editor_menu("Graph").actions() if x.text() == "Timeline").trigger()
    _go(app)
    assert "Timeline" in w.stage_open and "Graph" not in w.stage_open and st.drawers["Timeline"].is_open
    w._set_drawer("Timeline", False)
