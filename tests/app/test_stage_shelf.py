# SPDX-License-Identifier: GPL-3.0-or-later
"""The shelf's tools in Stage: icons in the tool column on the left L (owner 2026-12-23), one press each, and the whole
labelled shelf as a window of its own when someone asks for it."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from orrunfx.app.main_window import MainWindow
from orrunfx_testing import wait_until


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _window(app, width, height, verb):
    w = MainWindow(layout="stage")
    w.show()
    app.processEvents()
    w.resize(width, height)  # after show: showing restores the saved size
    app.processEvents()
    w._stage_verb(verb)
    for _ in range(20):
        app.processEvents()
    return w


@pytest.mark.parametrize("size", [(1366, 768), (1440, 900), (1920, 1080)])
def test_every_cloth_tool_is_an_icon_in_the_column(app, size):
    w = _window(app, *size, "Dress")
    st = w.stage
    assert not w.shelf_visible(), "no labelled shelf beside the column"
    for key in w.shelf.order("Cloth"):
        b = st.tool_buttons[key]
        assert b.toolTip() and b.accessibleName(), key  # an icon says its name
        assert b.isVisible() and not b.icon().isNull(), key
        assert st.host.rect().contains(b.rect().translated(b.mapTo(st.host, b.rect().topLeft()))), key
    w.close()


def test_a_verb_shows_its_tools_at_once(app):
    """Not at the frame's next tick, up to 200 ms later (issues 704, 705: a fast machine asked before it came)."""
    w = _window(app, 1440, 900, "Animate")
    w._stage_timer.stop()
    w._stage_verb("Dress")
    assert set(w.shelf.order("Cloth")) <= set(w.stage.tool_buttons)
    w.close()


def test_an_icon_does_what_the_shelf_button_does(app):
    w = _window(app, 1440, 900, "Dress")
    hit = []
    key = w.shelf.order("Cloth")[-1]
    w.shelf.buttons[key].clicked.connect(lambda *_: hit.append(key))
    w.stage.tool_buttons[key].click()
    assert hit == [key]
    w.close()


def test_the_column_follows_the_workspace(app):
    w = _window(app, 1440, 900, "Dress")
    cloth = set(w.stage.tool_buttons)
    w._stage_verb("Animate")
    wait_until(lambda: set(w.shelf.order("Rig")) <= set(w.stage.tool_buttons), 60, pump=app.processEvents, what="the Rig tools")
    assert set(w.stage.tool_buttons) != cloth
    w.close()


def test_the_shelf_tears_off_whole_and_keeps_its_order(app):
    w = _window(app, 1440, 900, "Dress")
    sh = w.shelf
    before = sh.order("Cloth")
    sh.move_tool(before[-1], 0)  # the last tool to the front
    assert sh.order("Cloth") == [before[-1], *before[:-1]]
    w._stage_sync()
    column = [t.key for t in w.stage.tools if t.section]
    assert column == sh.order("Cloth"), "the column keeps the shelf's order"
    sh.reset_order("Cloth")
    assert sh.order("Cloth") == before
    w.set_shelf_floating(True)
    app.processEvents()
    assert sh.isWindow() and w.shelf_visible()
    assert len({b.y() for b in sh.buttons.values() if b.tool.tab == "Cloth"}) == 1 and not sh.tabs.isHidden()
    w.set_shelf_floating(False)
    assert not w.shelf_visible(), "put back: the column has its tools"
    w.close()


def test_wide_system_fonts_put_the_tabs_on_their_own_row(app, monkeypatch):
    """Windows fonts run wider: the tabs did not fit beside the grip and buttons even compact (CI on PR 299)."""
    from orrunfx.app import shelf as SH

    wide = SH.STYLE.replace("font-size: 12px", "font-size: 20px")
    monkeypatch.setattr(SH, "STYLE", wide)
    w = _window(app, 1366, 768, "Dress")
    sh, tabs = w.shelf, w.shelf.tabs
    w.set_shelf_floating(True)
    sh.set_max_width(320)  # a narrow shelf
    assert sh._tab_row.indexOf(tabs) >= 0  # under the grip row
    assert all(tabs.tabRect(i).right() <= tabs.width() for i in range(tabs.count()) if tabs.isTabVisible(i)), \
        ([tabs.tabRect(i).right() for i in range(tabs.count())], tabs.width(), sh.width())
    sh.set_max_width(None)
    assert sh._tab_row.indexOf(tabs) < 0
    w.close()
