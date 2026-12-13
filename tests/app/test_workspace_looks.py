# SPDX-License-Identifier: GPL-3.0-or-later
"""U4: workspaces that really differ (FX is Houdini's split, Review is for watching) and a shelf you can reorder."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from orrunfx.app import shelf as SH
from orrunfx.app.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def make(app, settings=None):
    w = MainWindow(end_frame=12, settings=settings)
    w.resize(1600, 900)
    w.show()
    app.processEvents()
    return w


def ini(tmp_path):
    return QSettings(str(tmp_path / "o.ini"), QSettings.IniFormat)


def test_review_is_for_watching(app, tmp_path):
    w = make(app, ini(tmp_path))
    try:
        w.set_shading("solid")
        w.loop_btn.setChecked(False)
        w.set_workspace("FX")
        assert w.shelf_visible()  # Simulate's tools float over the shot
        w.set_workspace("Review")
        app.processEvents()
        assert not w.shelf_visible() and w.viewport.shading in ("lit", "solid")
        assert w.loop_btn.isChecked() and w.realtime_btn.isChecked()
        assert not any(d.isVisible() for d in w.docks())
        w.set_shelf_visible(True)  # remembered for Review only
        w.set_workspace("FX")
        assert w.shelf_visible()
        w.set_shelf_visible(False)
        w.set_workspace("Review")
        assert w.shelf_visible()
        w.set_workspace("FX")
        assert not w.shelf_visible()
        w.set_workspace("Layout")  # Model: the Add button is its tools, quiet at rest
        assert not w.shelf_visible()
    finally:
        w.close()


def test_shelf_tools_reorder_and_the_order_is_kept(app, tmp_path):
    s = ini(tmp_path)
    w = make(app, s)
    try:
        assert w.shelf.order("Create") == ["box", "fluid", "character", "marker"]
        w.shelf.move_tool("marker", 0)
        assert w.shelf.order("Create") == ["marker", "box", "fluid", "character"]
    finally:
        w.close()
    w2 = make(app, s)
    try:
        assert w2.shelf.order("Create") == ["marker", "box", "fluid", "character"]
        w2.shelf.reset_order("Create")
        assert w2.shelf.order("Create") == [t.key for t in SH.TOOLS if t.tab == "Create"]
    finally:
        w2.close()
    w3 = make(app, s)
    try:
        assert w3.shelf.order("Create") == ["box", "fluid", "character", "marker"]
    finally:
        w3.close()


def test_set_order_ignores_unknown_and_keeps_missing_tools():
    app = QApplication.instance() or QApplication([])
    sh = SH.Shelf()
    sh.set_order("View", ["frame", "nope", "lit"])
    assert sh.order("View") == ["frame", "lit", "solid", "debug"]
    sh.deleteLater()
    app.processEvents()
