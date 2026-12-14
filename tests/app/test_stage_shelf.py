# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage's tool shelf flies out beside the active verb as a tooth of the verb leg (panels round, owner 2026-12-13),
every tool whole (handoff ui-stage-export: Pinch was cut off); below 1400 px it folds to icon tiles like the legs."""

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
def test_cloth_tools_fly_out_beside_the_verb(app, size):
    """Panels round (owner): the verb's tools fly out beside the active verb, a tooth of the verb leg, with the
    Pattern window moved right of them; the leg's foot shows the tools are out."""
    from orrunfx.app.stage.selection import centre_third

    w = _dress(app, *size)
    sh, st = w.shelf, w.stage
    assert sh.isVisible() and sh.current_tab() == "Cloth" and sh.flyout
    assert sh.tabs.isHidden() and sh.grip.isHidden(), "the verb picks the tab: no title row"
    assert sh.x() == st.leg_x() and sh.y() >= st.top_y()
    pattern = st.slots()["Pattern"]
    assert pattern.left() > sh.geometry().right(), (pattern, sh.geometry())
    box = QRect(0, 0, sh.width(), sh.height())
    for key, b in sh.buttons.items():
        if b.tool.tab == "Cloth":
            assert box.contains(b.geometry().translated(sh.pages["Cloth"].pos())), key  # every tool whole
    assert sh.geometry().bottom() <= st.free_floor()
    if size == (1366, 768):
        mid = centre_third(w.viewport.width(), w.viewport.height())
        assert not sh.geometry().intersects(mid) and not pattern.intersects(mid)
    assert sh.compact == (size[0] < 1400)
    w._stage_sync()
    assert st.tool_btn.isVisible() and st.tool_btn.isChecked()
    st.tool_btn.click()  # the foot hides the tools; the Pattern window takes the room back
    app.processEvents()
    assert sh.isHidden() and not st.tool_btn.isChecked() and st.slots()["Pattern"].left() == st.leg_x()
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
    assert sh.flyout and len({b.x() for b in sh.buttons.values() if b.tool.tab == "Cloth"}) <= 2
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
