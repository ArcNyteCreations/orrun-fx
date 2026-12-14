# SPDX-License-Identifier: GPL-3.0-or-later
"""Gamma phase 4: the timeline drawer and the floating panels (design bible "Timeline drawer and panels").

The drawer grows upward from the bottom arm, is at most a quarter of the window high, and at 1366 x 768 stays out
of the centre third (re-judge, Ingrid). While it is open the bottom arm's frame button is latched and the shot is
lifted above it; it returns when the drawer closes, and the camera moves at no other time (owner, from Vael).
Lens (with Find as its first page) and Pattern float at the sides and stop short of the centre third. The Lens
follows the selection; the verb's tools fly out beside the verb leg (panels round, owner 2026-12-13)."""

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from orrunfx.app import theme as T
from orrunfx.app.main_window import MainWindow
from orrunfx.app.stage.selection import centre_third
from orrunfx.app.stage.window import DRAWER_MAX, DRAWERS, MARGIN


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
    return centre_third(win.viewport.width(), win.viewport.height())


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
    assert r.bottom() + 1 == st.floor_y(), "it sits right on top of the bottom arm"
    assert r.right() < st.view_l.x() + st.view_l.width() - st.leg_width(), "it ends at the view-mode leg"
    assert r.height() <= H * DRAWER_MAX + 1, "at most a quarter of the window"
    assert st.frame_btn.isChecked() and st.drawer_buttons["Timeline"].isChecked(), "the toggles show it latched"
    assert st.ruler.isVisible() and st.frame_btn.isVisible(), "playhead and frame never leave the bottom arm"
    _toggle(wide, app, "Timeline", False)
    assert not d.is_open and not st.frame_btn.isChecked()
    st.frame_btn.click()  # the frame number opens it too
    app.processEvents()
    assert "Timeline" in wide.stage_open and st.frame_btn.isChecked()


def test_open_drawers_and_panels_stay_out_of_the_centre_third_at_1366(small, app):
    st = small.stage
    for names in (("Timeline",), ("Graph",), ("Lens", "Timeline"), ("Pattern", "Lens")):
        for n in list(small.stage_open):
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
        st.set_hint("Moved box_2")  # a passing hint sits in the drawer's title row, below the centre too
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
    assert abs(lift - (vp.height() - drawer_top) // 2) <= 1, "the subject is centred in the view left above it"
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
    assert _screen_y(small, centre) == pytest.approx(vp.height() / 2, abs=1.0), "closing centres it again"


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


def test_find_page_and_lens_card_are_as_tall_as_what_they_hold(small, app):
    """Owner (phase 4 shots): an empty Lens was a tall empty slab. The card shrinks to its content (Find's rows or
    the settings) and grows when it grows, up to the room the side has; Pattern still takes the whole side."""
    st = small.stage
    small.load_preset("heavy_splash")
    for _ in range(3):
        app.processEvents()
    for n in list(small.stage_open):
        _toggle(small, app, n, False)
    _toggle(small, app, "Find", True)
    side = st.floor_y() - st.top_y()
    lens = st.drawers["Lens"]
    assert lens.is_open and small.prop_tab == "find" and small.outliner.isVisible()
    assert lens.height() < side, "a few objects: Find ends under its last row"
    rows = lens.height()
    small.outliner.collapseAll()
    st.place()
    assert lens.height() < rows, "collapsed groups: a shorter card"
    small.select("block")  # a row picked: the settings page, taller
    for _ in range(3):
        app.processEvents()
    st.place()
    assert small.prop_tab == "object" and lens.height() > side * 0.4
    _toggle(small, app, "Pattern", True)
    assert st.drawers["Pattern"].height() >= side - 1, "Pattern needs the room"


def test_lens_follows_the_selection_and_stays_when_pinned(wide, app):
    """Panels round: the Lens shows while something is selected and goes when nothing is, unless the user opened
    it (pinned); closing it while selected holds until the next selection. It never takes the focus."""
    st, w = wide.stage, wide
    w.load_preset("heavy_splash")
    for _ in range(3):
        app.processEvents()
    for n in list(w.stage_open):
        _toggle(w, app, n, False)
    w.deselect()
    assert "Lens" not in w.stage_open
    w.viewport.setFocus()
    w.select("block")
    app.processEvents()
    assert "Lens" in w.stage_open and st.drawers["Lens"].is_open and w.sel_layer.box.isVisible()
    assert not st.drawers["Lens"].isAncestorOf(QApplication.focusWidget()), "the focus stays where it was"
    w._stage_verb("Simulate")  # a verb does not close it: the selection owns it
    assert "Lens" in w.stage_open
    w.deselect()
    assert "Lens" not in w.stage_open
    _toggle(w, app, "Lens", True)  # opened by the user: pinned
    w.select("block")
    w.deselect()
    assert "Lens" in w.stage_open
    w.select("water")
    _toggle(w, app, "Lens", False)  # closed while selected: stays closed for this selection
    w._fill_props()
    assert "Lens" not in w.stage_open
    w.select("block")
    assert "Lens" in w.stage_open


def test_at_1366_lens_and_edit_box_never_show_together(small, app):
    st, w = small.stage, small
    w.load_preset("heavy_splash")
    for _ in range(3):
        app.processEvents()
    for n in list(w.stage_open):
        _toggle(w, app, n, False)
    w.select("block")
    for _ in range(3):
        app.processEvents()
    assert "Lens" not in w.stage_open and w.sel_layer.box.isVisible(), "the edit box first; Lens when asked"
    st.chip.click()  # the chip (or the box's Lens) opens it, and the box gives way
    for _ in range(3):
        app.processEvents()
    assert "Lens" in w.stage_open and not w.sel_layer.box.isVisible()
    assert not st.drawers["Lens"].geometry().intersects(_mid(w))


def test_bottom_arm_walks_the_scene(wide, app):
    st, w = wide.stage, wide
    w.load_preset("heavy_splash")
    for _ in range(3):
        app.processEvents()
    names = w.engine.scene.object_names()
    w.deselect()
    w._stage_sync()
    assert st.next_btn.isEnabled() and st.chip.text() == "Nothing selected"
    st.next_btn.click()
    w._stage_sync()
    assert w.selected == names[0] and st.chip.text() == f"{names[0]} · 1 of {len(names)}"
    st.prev_btn.click()
    assert w.selected == names[-1]
    for b in (st.prev_btn, st.next_btn):
        assert min(b.width(), b.height()) >= 32 and b.accessibleName()
