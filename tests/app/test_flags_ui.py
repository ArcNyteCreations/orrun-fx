# SPDX-License-Identifier: GPL-3.0-or-later
"""Flag strips and status badges in the node editor, and the displayed node in the viewport."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow
from orrunfx.app.node_editor import FLAG_W, NODE_W
from orrunfx.core.commands import Engine


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=60):
    wait_until(cond, timeout, pump=app.processEvents)


@pytest.fixture
def window(app):
    e = Engine()
    e.create_node("grid", "g", {"size": [2, 2, 0], "rows": 4, "columns": 4})
    e.create_node("transform_geometry", "t", {"translate": [0, 0, 0.5]})
    e.connect("g", "geometry", "t", "geometry")
    e.create_node("attribute_promote", "bad", {"name": "missing"})
    e.connect("t", "geometry", "bad", "geometry")
    w = MainWindow(engine=e, end_frame=24)
    w.resize(1400, 900)
    w.show()
    w._refresh_scene()
    app.processEvents()
    yield w
    w.close()


def item(w, k):
    return w.node_view.items_by_id[k]


def test_flag_strip_hit_areas(app):
    from orrunfx.app.node_editor import NodeItem

    it = NodeItem({"id": "n", "title": "N", "pos": [0, 0], "inputs": [], "outputs": ["geometry"], "flags": {}})
    # B T D slabs in the header (node look N1): each slab and its gap, the header's full height
    y = it.lay.head.center().y()
    for f in ("bypass", "template", "display"):
        assert it.flag_at(QPointF(it.lay.flags[f].center().x(), y)) == f
        assert it.flag_at(QPointF(it.lay.flags[f].center().x(), 1)) == f  # the whole header height
    assert it.lay.flags["bypass"].right() < it.lay.flags["template"].left() < it.lay.flags["display"].left()
    assert it.lay.flags["display"].right() <= NODE_W and it.lay.flags["display"].width() >= FLAG_W
    assert it.flag_at(QPointF(NODE_W / 3, y)) is None  # the name
    assert it.flag_at(QPointF(it.lay.flags["display"].center().x(), it.h - 5)) is None  # below the header


def test_clicking_strips_and_hotkeys_toggle_flags(app, window):
    w = window
    w.toggle_flag("t", "display")
    wait(app, lambda: not w.busy)
    assert w.engine.scene.graph.get("display") == "t"
    assert w.viewport.overlay_display is not None and len(w.viewport.overlay_display.tris)
    w.node_view.select_node("g")
    w._on_graph_node("g")  # what a click on the node does
    w.node_view.setFocus()
    QTest.keyClick(w.node_view, Qt.Key_W)
    wait(app, lambda: not w.busy)
    assert w.engine.scene.graph["nodes"]["g"].get("flags", {}).get("template")
    assert len(w.viewport.overlay_templates) == 1
    QTest.keyClick(w.node_view, Qt.Key_W)
    wait(app, lambda: not w.busy)
    assert not w.engine.scene.graph["nodes"]["g"].get("flags")
    w.node_view.select_node("t")
    w._on_graph_node("t")
    QTest.keyClick(w.node_view, Qt.Key_Q)
    wait(app, lambda: not w.busy)
    assert w.engine.scene.graph["nodes"]["t"]["flags"]["bypass"]
    disp = w.viewport.overlay_display
    assert disp is not None and abs(float(disp.points[:, 2].max())) < 1e-6  # bypassed: grid stays at z=0
    w.undo()
    wait(app, lambda: not w.busy)
    assert not w.engine.scene.graph["nodes"]["t"].get("flags")


def test_badges_show_errors_and_waiting_nodes(app, window):
    w = window
    w._refresh_flags()
    assert item(w, "bad").status.get("error")
    assert "missing" in item(w, "bad").toolTip()
    assert not item(w, "t").status.get("error")
    w.engine.create_node("blast", "after", {})
    w.engine.connect("bad", "geometry", "after", "geometry")
    w._refresh_scene()
    w._refresh_flags()
    assert item(w, "after").status.get("upstream_error") == "bad"


def test_display_refused_on_a_bad_node_reports_and_keeps_going(app, window):
    w = window
    w.toggle_flag("bad", "display")
    wait(app, lambda: not w.busy)
    assert w.viewport.overlay_display is None  # broken node: nothing to draw, no crash
    w.grab()


def test_an_added_effect_is_drawn_and_follows_the_frame(app):
    """Add > Energy effects: one undo step, drawn though it is not the displayed node, and redrawn when the frame changes."""
    w = MainWindow(engine=Engine(), end_frame=24)
    w.resize(1200, 800)
    w.show()
    try:
        w.send("new_scene")
        w.add_effect("spell")
        wait(app, lambda: w.viewport.overlay_effects and not w.pending)
        assert w.viewport.overlay_display is None or w.viewport.overlay_display.label != w.viewport.overlay_effects[0].label
        first = len(w.viewport.overlay_effects[0].lines)
        w.slider.setValue(20)
        wait(app, lambda: len(w.viewport.overlay_effects[0].lines) > first)  # sparks have come
        w.undo()
        wait(app, lambda: not w.viewport.overlay_effects)
    finally:
        w.close()
