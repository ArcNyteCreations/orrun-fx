# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage's tool shelf fits the gap between its drawers: in a narrow gap the Cloth tools wrap onto a second row
instead of running under the Lens (handoff ui-stage-export: Pinch was cut off). Below 1400 px the shelf folds to
icon tiles like the legs (Gamma phase 2), so at 1366 they fit one row again; 1440 px still wraps."""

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
def test_cloth_shelf_fits_between_the_drawers(app, size):
    w = _dress(app, *size)
    sh = w.shelf
    assert sh.isVisible() and sh.current_tab() == "Cloth"
    lens = w.stage.slots().get("Lens")
    if lens is not None:
        tabs = sh.tabs
        assert sh.geometry().right() < lens.left(), (sh.geometry(), lens, sh.maximumWidth(), sh.minimumSizeHint(),
                                                     tabs.sizeHint(), tabs.minimumSizeHint(),
                                                     sh._tab_row.indexOf(tabs) >= 0, tabs.elideMode())
    box = QRect(0, 0, sh.width(), sh.height())
    for key, b in sh.buttons.items():
        if b.tool.tab == "Cloth":
            assert box.contains(b.geometry().translated(sh.pages["Cloth"].pos())), key  # every tool whole
    tabs = sh.tabs
    assert all(tabs.tabRect(i).right() <= tabs.width() for i in range(tabs.count()) if tabs.isTabVisible(i)), \
        ([tabs.tabRect(i).right() for i in range(tabs.count())], tabs.width(), sh.width())
    rows = {b.y() for b in sh.buttons.values() if b.tool.tab == "Cloth"}
    assert len(rows) == (2 if size[0] == 1440 else 1)
    assert sh.compact == (size[0] < 1400)
    w.close()


def test_wrapped_shelf_keeps_order_and_drag_reorder(app):
    w = _dress(app, 1440, 900)
    sh = w.shelf
    before = sh.order("Cloth")
    sh.move_tool(before[-1], 0)  # the last tool (second row) to the front
    assert sh.order("Cloth") == [before[-1], *before[:-1]]
    sh.reset_order("Cloth")
    assert sh.order("Cloth") == before
    w.set_shelf_floating(True)  # torn off: one row again
    app.processEvents()
    assert len({b.y() for b in sh.buttons.values() if b.tool.tab == "Cloth"}) == 1
    w.set_shelf_floating(False)  # docked back between the drawers: wrapped again
    app.processEvents()
    assert len({b.y() for b in sh.buttons.values() if b.tool.tab == "Cloth"}) == 2
    w.set_shelf_floating(True)
    w.set_shelf_floating(False)
    w.close()


def test_wide_system_fonts_put_the_tabs_on_their_own_row(app, monkeypatch):
    """Windows fonts run wider: the tabs did not fit beside the grip and buttons even compact (CI on PR 299)."""
    from orrunfx.app import shelf as SH

    wide = SH.STYLE.replace("font-size: 12px", "font-size: 20px")
    assert wide != SH.STYLE
    monkeypatch.setattr(SH, "STYLE", wide)
    w = _dress(app, 1366, 768)
    sh, tabs = w.shelf, w.shelf.tabs
    assert sh._tab_row.indexOf(tabs) >= 0  # under the grip row
    assert all(tabs.tabRect(i).right() <= tabs.width() for i in range(tabs.count()) if tabs.isTabVisible(i)), \
        ([tabs.tabRect(i).right() for i in range(tabs.count())], tabs.width(), sh.width())
    # (no Lens check here: at 20 px even shortened names can need more than the gap; real fonts are checked above)
    sh.set_max_width(None)  # torn off: back on one row
    assert sh._tab_row.indexOf(tabs) < 0
    w.close()
