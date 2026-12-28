# SPDX-License-Identifier: GPL-3.0-or-later
"""Start screen, the top bar and area headers that fit narrow windows, and the status bar's mouse hints (U2)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QSettings, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

from orrunfx_testing import wait_until
from orrunfx.app import start_screen as SS
from orrunfx.app.main_window import MainWindow

CHECKS = [SS.Check("ok", "GPU: test"), SS.Check("warn", "1 required tool not downloaded yet", "Set up…", None)]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def make(app, settings=None, width=1400, height=900):
    w = MainWindow(end_frame=24, settings=settings)
    w.resize(width, height)
    w.show()
    app.processEvents()
    return w


def need_width(app, w, width, height=760):
    """Resize, and skip when the test screen can't hold that width (Windows CI clamps windows to its desktop)."""
    w.resize(width, height)
    app.processEvents()
    if w.width() != width:
        w.close()
        pytest.skip(f"screen too small for a {width} px window (got {w.width()})")


def ini(tmp_path):
    return QSettings(str(tmp_path / "orrunfx.ini"), QSettings.IniFormat)


# -- start screen ------------------------------------------------------------------------------------
def test_start_screen_covers_the_window_and_lists_templates(app, tmp_path):
    w = make(app, ini(tmp_path))
    try:
        scr = w.show_start_screen(checks=CHECKS)
        app.processEvents()
        assert scr.isVisible() and scr.geometry() == w.rect()
        assert scr.card.geometry().center().x() == pytest.approx(w.width() / 2, abs=2)
        keys = set(scr.new_buttons)
        assert {"empty", "open", "character", "fluid_tank_gate", "dam_break"} <= keys
        assert len(scr.check_rows) == 2 and scr.show_at_start.isChecked()
        assert set(scr.focus_buttons) == {k for k, *_ in SS.FOCUS} and scr.focus_buttons["fx"].isChecked()
    finally:
        w.close()


def test_picking_a_template_loads_it_and_closes(app, tmp_path):
    w = make(app, ini(tmp_path))
    try:
        scr = w.show_start_screen(checks=CHECKS)
        scr.new_buttons["dam_break"].click()
        app.processEvents()
        assert not scr.isVisible() and w.preset == "dam_break"
    finally:
        w.close()


def test_places_are_picture_tiles_that_open(app, tmp_path):
    """The finished places stand in the card with their pictures, whole and beside the recent scenes; a click opens one."""
    from orrunfx.core.places import PLACES

    w = make(app, ini(tmp_path))
    try:
        scr = w.show_start_screen(checks=CHECKS)
        app.processEvents()
        for key in PLACES:
            t = scr.new_buttons[key]
            assert t.isVisible() and not t.icon().isNull() and PLACES[key].label in t.toolTip()
            assert scr.card.rect().contains(t.mapTo(scr.card, t.rect().bottomRight()))
            wide = t.fontMetrics().horizontalAdvance
            assert max(map(wide, t.text().split("\n"))) <= t.width(), key  # nothing runs over the edge
            if max(map(wide, t.lines)) <= t.width() - 6:  # Windows test machines draw in a font too wide for this
                assert " ".join(t.text().split()) == PLACES[key].label  # the whole name shows
        scr.new_buttons["cottage_interior"].click()
        wait_until(lambda: not w.busy, 120, pump=app.processEvents)
        assert not scr.isVisible() and w.preset == "cottage_interior" and "hearth" in w.engine.scene.graph["nodes"]
    finally:
        w.close()


def test_escape_and_click_outside_close_it(app, tmp_path):
    w = make(app, ini(tmp_path))
    try:
        scr = w.show_start_screen(checks=CHECKS)
        QTest.keyClick(scr, Qt.Key_Escape)
        app.processEvents()
        assert not scr.isVisible()
        scr = w.show_start_screen(checks=CHECKS)
        QTest.mouseClick(scr, Qt.LeftButton, pos=scr.card.geometry().topLeft() / 2)  # outside the card
        assert not scr.isVisible()
    finally:
        w.close()


def test_focus_picks_the_workspace_and_is_kept(app, tmp_path):
    s = ini(tmp_path)
    w = make(app, s)
    try:
        scr = w.show_start_screen(checks=CHECKS)
        scr.focus_buttons["poly"].click()
        assert w.workspace == "Poly" and s.value("start/focus") == "poly"
        scr2 = w.show_start_screen(checks=CHECKS)
        assert scr2.focus_buttons["poly"].isChecked()
    finally:
        w.close()


def test_show_at_startup_can_be_turned_off(app, tmp_path):
    s = ini(tmp_path)
    w = make(app, s)
    try:
        assert w.maybe_show_start_screen() is not None
        w.start_screen.show_at_start.setChecked(False)
        w.start_screen.close_screen()
        assert w.prefs.get("interface.start_screen") is False  # Preferences > Interface > Show Start Screen
        assert w.maybe_show_start_screen() is None
        assert w.act_start_screen.text() == "Start Screen"  # Help menu still opens it
    finally:
        w.close()


def test_recent_scenes_keep_order_limit_and_thumbnails(app, tmp_path):
    s = ini(tmp_path)
    pm = QPixmap(64, 40)
    pm.fill(Qt.red)
    for i in range(SS.MAX_RECENT + 2):
        p = tmp_path / f"s{i}.orrun"
        p.write_text("{}")
        SS.add_recent(s, str(p), pm)
    SS.add_recent(s, str(tmp_path / "s3.orrun"))  # opened again: moves to the front, keeps its picture
    rec = SS.recent_scenes(s)
    assert len(rec) == SS.MAX_RECENT and rec[0]["name"] == "s3" and rec[0]["thumb"] is not None
    assert all(r["exists"] for r in rec)
    (tmp_path / "s3.orrun").unlink()
    assert not SS.recent_scenes(s)[0]["exists"]


def test_recent_tiles_open_their_scene(app, tmp_path):
    s = ini(tmp_path)
    w = make(app, s)
    opened = []
    w.open_path = opened.append
    try:
        p = tmp_path / "shot.orrun"
        p.write_text("{}")
        SS.add_recent(s, str(p), w.view_thumbnail())
        scr = w.show_start_screen(checks=CHECKS)
        assert len(scr.recent_tiles) == 1
        scr.recent_tiles[0].click()
        assert opened == [str(p)]
    finally:
        w.close()


# -- fitting narrow windows ----------------------------------------------------------------------------
def _overlaps(parent: QWidget) -> list[tuple[str, str]]:
    kids = [c for c in parent.children() if isinstance(c, QWidget) and c.isVisible()]
    out = []
    for i, a in enumerate(kids):
        for b in kids[i + 1:]:
            if a.geometry().intersects(b.geometry()) and a.parent() is b.parent():
                out.append((a.objectName() or type(a).__name__, b.objectName() or type(b).__name__))
    return out


def test_status_bar_says_what_the_mouse_does_in_each_area(app):
    w = make(app)
    try:
        assert "orbit" in w.hint_label.text()
        QApplication.sendEvent(w.node_view.viewport(), QEvent(QEvent.Enter))
        assert w.hint_area == "nodes" and "add node" in w.hint_label.text()
        QApplication.sendEvent(w.slider, QEvent(QEvent.Enter))
        assert w.hint_area == "timeline" and "scrub" in w.hint_label.text()
    finally:
        w.close()


