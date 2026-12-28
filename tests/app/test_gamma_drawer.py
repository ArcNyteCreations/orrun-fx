# SPDX-License-Identifier: GPL-3.0-or-later
"""Gamma phase 4: the timeline drawer and the floating panels (design bible "Timeline drawer and panels").

The drawer grows upward from the bottom arm, is at most a quarter of the window high, and at 1366 x 768 stays out
of the centre third (re-judge, Ingrid). While it is open its button on the bottom arm is latched and the shot is
lifted above it; it returns when the drawer closes, and the camera moves at no other time (owner, from Vael).
Pattern floats at the left and stops short of the centre third. The sidebar holds the object list and the settings,
which follow the selection (owner, 2026-12-23)."""

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from orrunfx.app import theme as T
from orrunfx.app.main_window import MainWindow
from orrunfx.app.stage.selection import centre_third
from orrunfx.app.stage.window import DRAWER_MAX, DRAWERS, MARGIN
from orrunfx_testing import wait_until


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _window(app, w, h):
    win = MainWindow(layout="stage")
    win.show()
    app.processEvents()
    win.resize(w, h)  # after show: showing restores the saved window size
    for _ in range(5):
        app.processEvents()
    return win


@pytest.fixture
def small(app):
    w = _window(app, 1366, 768)
    yield w
    w.close()
    T.use_theme("classic")


@pytest.fixture
def wide(app):
    w = _window(app, 1920, 1080)
    yield w
    w.close()
    T.use_theme("classic")


def _toggle(win, app, name, on):
    win.stage.animate = False  # geometry now, not after the slide
    win.toggle_drawer(name, on)
    for _ in range(3):
        app.processEvents()


def _mid(win):
    """The middle third of what the shot keeps (the window less the sidebar)."""
    r = win.stage.shot_rect()
    return centre_third(r.width(), r.height())


def _screen_y(win, p) -> float:
    vp = win.viewport
    xy, _z = vp.camera.project(np.asarray(p, float), max(1, vp.width()), max(1, vp.height()))
    return float(xy[0, 1])


def test_timeline_drawer_rises_from_the_bottom_arm(wide, app):
    st = wide.stage
    _toggle(wide, app, "Timeline", True)
    d = st.drawers["Timeline"]
    r = d.geometry()
    H = wide.viewport.height()
    assert d.is_open and d.body is wide.timeline
    assert r.left() == st.view_l.x(), "the drawer starts where the bottom arm starts"
    assert r.bottom() + 1 == st.floor_y() + MARGIN, "it comes straight out of the bottom arm"
    assert r.right() <= st.region().right(), "it ends at the sidebar"
    assert r.height() <= H * DRAWER_MAX + 1, "at most a quarter of the window"
    assert st.drawer_buttons["Timeline"].isChecked(), "its button shows it latched"
    assert st.ruler.isVisible(), "the playhead never leaves the bottom arm"
    _toggle(wide, app, "Timeline", False)
    assert not d.is_open and not st.drawer_buttons["Timeline"].isChecked()
    st.drawer_buttons["Timeline"].click()
    app.processEvents()
    assert "Timeline" in wide.stage_open and st.drawer_buttons["Timeline"].isChecked()


def test_open_drawers_and_panels_stay_out_of_the_centre_third_at_1366(small, app):
    st = small.stage
    for names in (("Timeline",), ("Graph",), ("Pattern",), ("Pattern", "Timeline")):
        for n in [n for n in small.stage_open if n != "Lens"]:
            _toggle(small, app, n, False)
        for n in names:
            _toggle(small, app, n, True)
        for n in names:
            r = st.drawers[n].geometry()
            assert st.drawers[n].is_open, n
            assert not r.intersects(_mid(small)), (names, n, r)
        bottom = [st.drawers[n].geometry() for n in names if DRAWERS[n][0] == "bottom"]
        for n in names:  # a side panel stops above the drawer where they would meet; nothing overlaps
            if DRAWERS[n][0] != "bottom":
                for b in bottom:
                    assert not st.drawers[n].geometry().adjusted(0, 0, 0, MARGIN - 1).intersects(b), (names, n)
        small.notice("Moved box_2")  # a passing hint sits in the drawer's title row, below the centre too
        app.processEvents()
        assert not st.hint.geometry().intersects(_mid(small)), names


def test_view_lifts_while_the_drawer_is_open_and_returns_on_close(small, app):
    vp, st = small.viewport, small.stage
    for n in list(small.stage_open):
        _toggle(small, app, n, False)
    target0 = np.array(vp.camera.target, float)
    y0 = _screen_y(small, target0)
    _toggle(small, app, "Timeline", True)
    lift = st.lift_px()
    assert lift > 0
    drawer_top = st.drawers["Timeline"].geometry().top()
    assert abs(lift - (vp.height() - drawer_top) // 2) <= 1, "the subject is centered in the view left above it"
    assert _screen_y(small, target0) == pytest.approx(y0 - lift, abs=1.0), "the shot moved up by the lift"
    moved = np.array(vp.camera.target, float)
    small.resize(1400, 800)  # a resize while open does not move the camera
    for _ in range(3):
        app.processEvents()
    assert np.allclose(vp.camera.target, moved)
    vp.camera.yaw += 0.4  # the user orbits while it is open: closing still gives the target back
    _toggle(small, app, "Timeline", False)
    assert np.allclose(vp.camera.target, target0, atol=1e-9)


def test_framing_while_open_keeps_the_subject_above_the_drawer(small, app):
    vp, st = small.viewport, small.stage
    _toggle(small, app, "Timeline", True)
    vp.frame_all()
    centre = np.array(vp.camera.target, float) + vp.camera.basis()[2] * (
        st.lift_px() * vp.camera.distance / (0.5 * vp.height() / np.tan(0.5 * vp.camera.fov)))
    assert _screen_y(small, centre) == pytest.approx(vp.height() / 2 - st.lift_px(), abs=1.0)
    _toggle(small, app, "Timeline", False)
    assert _screen_y(small, centre) == pytest.approx(vp.height() / 2, abs=1.0), "closing centers it again"


def test_swapping_bottom_drawers_moves_once_and_leaving_stage_returns(wide, app):
    vp, st = wide.viewport, wide.stage
    for n in list(wide.stage_open):
        _toggle(wide, app, n, False)
    target0 = np.array(vp.camera.target, float)
    _toggle(wide, app, "Timeline", True)
    _toggle(wide, app, "Graph", True)  # one drawer per side: the Graph takes the Timeline's place
    assert wide.stage_open[-1] == "Graph" and not st.drawers["Timeline"].is_open
    assert st.drawers["Graph"].geometry().left() == st.view_l.x()
    st.show(False)
    assert np.allclose(vp.camera.target, target0, atol=1e-9)


def test_a_bad_frame_or_a_resize_does_not_pile_up_the_lift(small, app):
    """Review: framing with no finite bounds keeps the view (no second lift); after a resize, framing lifts by what
    the drawer covers now; closing still gives the shot back."""
    vp, st = small.viewport, small.stage
    for n in list(small.stage_open):
        _toggle(small, app, n, False)
    target0 = np.array(vp.camera.target, float)
    _toggle(small, app, "Timeline", True)
    lifted = np.array(vp.camera.target, float)
    assert not vp.camera.frame(np.full(3, np.nan), np.ones(3))
    assert np.allclose(vp.camera.target, lifted)
    _toggle(small, app, "Timeline", False)
    assert np.allclose(vp.camera.target, target0, atol=1e-9)
    _toggle(small, app, "Timeline", True)
    small.resize(1920, 1080)
    for _ in range(3):
        app.processEvents()
    vp.frame_all()
    centre = np.array(vp.camera.target, float) + vp.camera.basis()[2] * (
        st.lift_px() * vp.camera.distance / (0.5 * vp.height() / np.tan(0.5 * vp.camera.fov)))
    assert _screen_y(small, centre) == pytest.approx(vp.height() / 2 - st.lift_px(), abs=1.0)




def test_the_sidebar_follows_the_selection_and_keeps_the_focus(wide, app):
    """Owner, 2026-12-23: what you click is described in the sidebar; it never takes the keyboard from the shot."""
    st, w = wide.stage, wide
    w.load_preset("heavy_splash")
    wait_until(lambda: not w.busy, 120, pump=app.processEvents)
    w.viewport.setFocus()
    for name in ("block", "water"):
        w.select(name)
        w._stage_sync()
        app.processEvents()
        assert st.sidebar.page == "Lens" and st.selection_text == name
        assert not st.view_l.isAncestorOf(QApplication.focusWidget()), "the focus stays where it was"
        assert [i.data(0, Qt.UserRole) for i in w.outliner.selectedItems()] == [name], "the list lights the same object"
    w._stage_verb("Simulate")
    assert st.side_on() and "water" == st.selection_text
    w.deselect()
    assert st.side_on(), "always there, empty or not"


def test_list_and_settings_share_the_sidebar_and_the_grip_moves_the_line(wide, app):
    side = wide.stage.sidebar
    top, low = side.split.sizes()
    assert top >= 96 and low >= 160 and wide.outliner.isVisible() and wide.params.isVisible()
    side.split.moveSplitter(top + 120, 1)
    app.processEvents()
    assert side.split.sizes()[0] > top + 60
    side.split.usual()
    assert abs(side.split.sizes()[0] - top) <= 2


@pytest.mark.parametrize("name", [n for n in DRAWERS if DRAWERS[n][0] == "bottom"])
def test_panels_come_out_of_the_bottom_arm_and_the_sidebar_stays_beside_them(wide, app, name):
    """Owner, 2026-12-23: the graph and the like open from the bottom of the L, so settings can be edited meanwhile."""
    st = wide.stage
    for n in [n for n in wide.stage_open if DRAWERS[n][0] == "bottom"]:
        _toggle(wide, app, n, False)
    _toggle(wide, app, name, True)
    d = st.drawers[name]
    arm = st.view_l.arm_rect().toRect().translated(st.view_l.pos())
    assert d.is_open and st.side_on() and st.sidebar.isVisible()
    assert d.geometry().bottom() + 1 == st.strip_y(), "it ends at the strip of buttons, which never moves"
    assert d.geometry().top() == arm.top() and arm.contains(d.geometry()), "the arm's own edge is up: one piece"
    assert arm.left() == MARGIN == d.geometry().left(), "almost in the corner"
    side = st.sidebar.geometry().translated(st.view_l.pos())
    assert not d.geometry().intersects(side), "the settings are never covered"
    usual = d.target.height()
    st.resize_drawer(name, usual + 150)  # its top edge drags it taller, whatever it shows
    assert d.target.height() == usual + 150
    st.resize_drawer(name, 10_000)
    assert d.target.top() >= st.top_y() + 100, "some of the view always stays"
    assert not d.target.intersects(side)
    st.resize_drawer(name, None)
    assert d.target.height() == usual
    assert d.on_grip(200, 2) and not d.on_grip(200, 60)


def test_the_library_and_the_graph_share_the_bottom_side_by_side(wide, app):
    st = wide.stage
    for n in ("Library", "Graph"):
        _toggle(wide, app, n, True)
    a, b = st.drawers["Library"].target, st.drawers["Graph"].target
    assert not a.intersects(b) and a.top() == b.top() and a.right() < b.left()
    _toggle(wide, app, "Timeline", True)  # another editor takes the Graph's place, the Library stays
    assert not st.drawers["Graph"].is_open and st.drawers["Library"].is_open and st.drawers["Timeline"].is_open
    for n in ("Library", "Timeline"):
        _toggle(wide, app, n, False)


SIZES = [(1366, 768), (1920, 1080), (2560, 1440), (3840, 2160)]


@pytest.mark.parametrize("size", SIZES)
def test_the_arm_rises_as_one_piece_and_two_panels_share_it(wide, app, size):
    """Owner, 2026-12-25: a panel raises the bottom L's own edge, the L reaches almost into the corner, and it splits in two."""
    w, st = wide, wide.stage
    w.resize(*size)
    app.processEvents()
    for n in [n for n in w.stage_open if DRAWERS[n][0] == "bottom"]:
        _toggle(w, app, n, False)

    def arm():
        return st.view_l.arm_rect().toRect().translated(st.view_l.pos())

    def tools():
        return st.main_l.geometry().bottom() if st.leg_on else 0

    assert st.low_rise() == 0 and arm().top() == st.strip_y() and arm().left() == MARGIN
    strip = st.view_l.arm.mapTo(st.host, st.view_l.arm.rect().topLeft())
    _toggle(w, app, "Graph", True)
    g = st.drawers["Graph"]
    assert arm().top() == g.geometry().top() < st.strip_y() and arm().left() == MARGIN
    assert st.view_l.arm.mapTo(st.host, st.view_l.arm.rect().topLeft()) == strip, "the buttons stay where they are"
    assert tools() < arm().top(), "the tool column ends above the edge"
    assert st.split_btns["Graph"].isVisible() and not any(g.isVisible() for g in st.low_grips)

    next(a for a in st.split_menu("Graph").actions() if a.text() == "Timeline").trigger()
    app.processEvents()
    t = st.drawers["Timeline"]
    room = st.low_rect()
    assert g.is_open and t.is_open and g.geometry().right() + 1 == t.geometry().left(), "the newest is on the right"
    assert room.contains(g.geometry()) and room.contains(t.geometry()) and g.width() + t.width() == room.width()
    assert [g.isVisible() for g in st.low_grips] == [True, False, False]
    for share in (0.0, 1.0, 0.6):  # the line between them: each keeps room to work in
        st.low_splits = (share,)
        st.place()
        assert min(g.width(), t.width()) >= min(280, int(0.4 * room.width()) - 1)
    st.low_splits = ()
    if st.low_most() > 2:  # room for a third
        w.split_drawer("Spreadsheet")
        app.processEvents()
        s = st.drawers["Spreadsheet"]
        assert s.is_open and g.width() + t.width() + s.width() == room.width() and min(g.width(), s.width()) >= 200
        _toggle(w, app, "Spreadsheet", False)
    _toggle(w, app, "Library", True)
    assert [n for n in w.stage_open if DRAWERS[n][0] == "bottom"] == ["Graph", "Library"], "a third takes the newest one's half"
    for n in ("Library", "Graph"):
        _toggle(w, app, n, False)
    assert st.low_rise() == 0 and arm().top() == st.strip_y()


def test_shift_and_a_panels_button_open_it_beside_the_open_one(wide, app, monkeypatch):
    from orrunfx.app.stage import window as SW

    w, st = wide, wide.stage
    _toggle(w, app, "Graph", True)
    monkeypatch.setattr(SW.QGuiApplication, "keyboardModifiers", staticmethod(lambda: Qt.ShiftModifier))
    st.drawer_buttons["Timeline"].click()
    # said, not left to Qt: a Shift+key that another test sent stays "held" in Qt until the next event
    monkeypatch.setattr(SW.QGuiApplication, "keyboardModifiers", staticmethod(lambda: Qt.NoModifier))
    assert {"Graph", "Timeline"} <= set(w.stage_open)
    st.drawer_buttons["Timeline"].click()
    assert "Timeline" not in w.stage_open and "Graph" in w.stage_open
    _toggle(w, app, "Graph", False)


def test_the_arm_runs_up_with_the_panel_in_it(wide, app):
    """While it moves, the panel stands at the arm's edge and is cut off at the strip: never a card over the L."""
    from PySide6.QtTest import QTest

    w, st = wide, wide.stage
    st.animate = True
    w._set_drawer("Graph", True)
    seen = set()
    for _ in range(400):
        QTest.qWait(5)
        d = st.drawers["Graph"]
        arm = st.view_l.arm_rect().toRect().translated(st.view_l.pos())
        assert d.y() == arm.top()
        seen.add(d.y())
        if st._rise == st.low_rise():
            break
    assert st._rise == st.low_rise() > 0 and d.mask().isEmpty()
    st.animate = False
    _toggle(w, app, "Graph", False)


def test_the_nodes_open_readable_and_whole_with_their_buttons(wide, app):
    """Coordinator, 2026-12-25: the graph opens at the nearest zoom that fits, with the details, and no node cut in two that need not be."""
    w, v = wide, wide.node_view
    for _ in range(2):
        w.send("add_shape", type="field_box")
    _toggle(w, app, "Graph", True)
    QApplication.processEvents()
    v.frame_all()
    seen = v.mapToScene(v.viewport().rect()).boundingRect()
    assert v.transform().m11() >= v.DRAWER_FRAME - 1e-6
    assert all(seen.contains(i.sceneBoundingRect()) for i in v.items_by_id.values()), "a small graph fits whole"
    for _ in range(6):
        w.send("add_shape", type="field_box")
    v.frame_all()
    seen = v.mapToScene(v.viewport().rect()).boundingRect()
    whole = [i for i in v.items_by_id.values() if seen.contains(i.sceneBoundingRect())]
    assert whole, "a big one: some nodes whole, never all of them too small to read"

    for b in (w.graph_add_btn, w.graph_group_btn, w.graph_frame_btn, w.graph_full_btn):
        assert b.isVisible() and st_inside(w.stage.drawers["Graph"], b)
    asked = []
    v.collapseRequested.connect(asked.append)
    v.items_by_id[next(iter(v.items_by_id))].setSelected(True)
    w.graph_group_btn.click()
    assert asked, "Group is what Ctrl+G does"


def st_inside(outer, inner):
    return outer.rect().contains(inner.geometry())


def test_play_and_the_range_are_shown_once(wide, app):
    """The bottom arm has them, always; the Timeline over it doesn't repeat them, however its header folds."""
    w = wide
    _toggle(w, app, "Timeline", True)
    for width in (1920, 1200, 1920):
        w.resize(width, 1080)
        app.processEvents()
        w._fit_headers()
        assert not any(p.isVisible() for p in (w.play_btn, w.in_spin, w.out_spin, w.frame_label, *w.range_labels))
        assert w.stage.play_btn.isVisible()


def test_a_workspace_switch_leaves_no_empty_panel_and_each_keeps_its_panels(wide, app):
    """Judge, 2026-12-25: Texturing kept a raised, empty arm for seconds, and the split was gone on the way back."""
    w, st = wide, wide.stage
    w._stage_verb("Model")
    for n in [n for n in w.stage_open if DRAWERS[n][0] == "bottom"]:
        _toggle(w, app, n, False)
    _toggle(w, app, "Graph", True)
    w.split_drawer("Timeline")
    st.animate = True
    try:
        w._stage_verb("Sculpt")
        assert not st._low_open() and st._rise == 0, "the edge comes down with the panels, not after them"
        w._stage_verb("Model")
        assert {"Graph", "Timeline"} <= set(w.stage_open)
    finally:
        st.animate = False


def test_a_long_hint_never_covers_the_panels_buttons(wide, app):
    w, st = wide, wide.stage
    for n in [n for n in w.stage_open if DRAWERS[n][0] == "bottom"]:
        _toggle(w, app, n, False)
    _toggle(w, app, "Graph", True)
    d = st.drawers["Graph"]
    for text in ("Moved Cube", "Edit mode · " + "G R S move rotate scale · " * 6):
        st.set_hint(text)
        app.processEvents()
        for b in (w.graph_add_btn, w.graph_group_btn, w.graph_full_btn, st.split_btns["Graph"], d.close_btn):
            assert not st.hint.geometry().intersects(b.rect().translated(b.mapTo(st.host, b.rect().topLeft()))), (text, b.text())
