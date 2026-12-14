# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage's tool shelf: with a big panel open (Pattern) the verb's tools sit in a labelled row at its foot; with no
panel they fly out beside the active verb (panels rounds 1-2, owner 2026-12-13). Every tool stays whole (handoff
ui-stage-export: Pinch was cut off)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication

from orrunfx.app.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _dress(app, width, height):
    w = MainWindow(layout="stage")
    w.show()
    app.processEvents()
    w.resize(width, height)  # after show: showing restores the saved size
    app.processEvents()
    w._stage_verb("Dress")
    for _ in range(20):
        app.processEvents()
    return w


@pytest.mark.parametrize("size", [(1366, 768), (1440, 900), (1920, 1080)])
def test_cloth_tools_sit_at_the_pattern_panels_foot(app, size):
    """Panels round 2 (owner chose Vael's layout): with the Pattern window open, Dress's tools sit in a labelled row
    at the panel's foot, as if they grew out of it; nothing flies out beside the verb leg."""
    from orrunfx.app.stage.selection import centre_third

    w = _dress(app, *size)
    sh, st = w.shelf, w.stage
    assert sh.isVisible() and sh.current_tab() == "Cloth" and sh.flyout
    assert sh.tabs.isHidden() and sh.grip.isHidden(), "the verb picks the tab: no title row"
    pattern = st.slots()["Pattern"]
    assert pattern.left() == st.leg_x() and st.tooth == 0
    assert sh.x() == pattern.left() and sh.width() == pattern.width()
    assert 0 < sh.y() - pattern.bottom() <= 12 and sh.geometry().bottom() <= st.free_floor()
    assert not sh.compact, "labelled tiles"
    box = QRect(0, 0, sh.width(), sh.height())
    for key, b in sh.buttons.items():
        if b.tool.tab == "Cloth":
            assert box.contains(b.geometry().translated(sh.pages["Cloth"].pos())), key  # every tool whole
    combo = w.pattern_garment  # empty: "No garment yet" whole, not cut to "No garme" at 1366
    assert combo.width() >= combo.fontMetrics().horizontalAdvance(combo.placeholderText()) + 16
    if size == (1366, 768):
        mid = centre_third(w.viewport.width(), w.viewport.height())
        assert not sh.geometry().intersects(mid) and not pattern.intersects(mid)
    w._stage_sync()
    assert st.tool_btn.isVisible() and st.tool_btn.isChecked()
    st.tool_btn.click()  # the foot hides the tools; the Pattern window takes the room back
    app.processEvents()
    assert sh.isHidden() and not st.tool_btn.isChecked() and st.slots()["Pattern"].bottom() > pattern.bottom()
    w.close()


def test_tools_fly_out_beside_the_verb_with_no_panel(app):
    w = _dress(app, 1920, 1080)
    w._stage_verb("Animate")
    for _ in range(5):
        app.processEvents()
    sh, st = w.shelf, w.stage
    assert sh.isVisible() and sh.current_tab() == "Rig" and sh.x() == st.leg_x()
    assert st.tooth == sh.width() + 8 and st.left_x() > sh.geometry().right()
    w.close()


def test_flyout_keeps_order_and_drag_reorder(app):
    w = _dress(app, 1440, 900)
    sh = w.shelf
    before = sh.order("Cloth")
    sh.move_tool(before[-1], 0)  # the last tool to the front
    assert sh.order("Cloth") == [before[-1], *before[:-1]]
    sh.reset_order("Cloth")
    assert sh.order("Cloth") == before
    w.set_shelf_floating(True)  # torn off: one row, with its tabs
    app.processEvents()
    assert len({b.y() for b in sh.buttons.values() if b.tool.tab == "Cloth"}) == 1 and not sh.tabs.isHidden()
    w.set_shelf_floating(False)  # back beside the verb: a column again
    app.processEvents()
    assert sh.flyout and sh.width() == w.stage.slots()["Pattern"].width(), "back at the Pattern panel's foot"
    w.set_shelf_floating(True)
    w.set_shelf_floating(False)
    w.close()


def test_wide_system_fonts_put_the_tabs_on_their_own_row(app, monkeypatch):
    """Windows fonts run wider: the tabs did not fit beside the grip and buttons even compact (CI on PR 299). The
    tabs show on a torn-off shelf (the Stage fly-out has none)."""
    from orrunfx.app import shelf as SH

    wide = SH.STYLE.replace("font-size: 12px", "font-size: 20px")
    monkeypatch.setattr(SH, "STYLE", wide)
    w = _dress(app, 1366, 768)
    sh, tabs = w.shelf, w.shelf.tabs
    sh.set_flyout(False)
    sh.set_max_width(320)  # a narrow shelf
    assert sh._tab_row.indexOf(tabs) >= 0  # under the grip row
    assert all(tabs.tabRect(i).right() <= tabs.width() for i in range(tabs.count()) if tabs.isTabVisible(i)), \
        ([tabs.tabRect(i).right() for i in range(tabs.count())], tabs.width(), sh.width())
    sh.set_max_width(None)  # torn off: back on one row
    assert sh._tab_row.indexOf(tabs) < 0
    w.close()
