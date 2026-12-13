# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H8b: the Groom verb in Stage: its workspace, the shelf's Groom tab, Shift smooths, Esc puts the brush down."""

import time

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from orrunfx.app import shelf as SH
from orrunfx.app import theme as T
from orrunfx.app.main_window import MainWindow
from orrunfx.app.names import GROOM
from orrunfx.app.stage.window import VERBS
from orrunfx.hair.nodes import BRUSHES


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def stage(app):
    w = MainWindow(layout="stage")
    w.resize(1366, 768)
    w.show()
    app.processEvents()
    yield w
    w.close()
    T.use_theme("classic")


def wait(app, cond, timeout=120):
    end = time.monotonic() + timeout
    while not cond():
        app.processEvents()
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def _groom_scene(app, w):
    for cmd, args in [("create_node", {"type": "sphere_mesh", "name": "head", "params": {"radius": 0.1}}),
                      ("create_node", {"type": "hair_roots", "name": "roots", "params": {"count": 300}}),
                      ("create_node", {"type": "groom_fibres", "name": "groom"}),
                      ("connect", {"source": "head", "output": "geometry", "target": "roots", "input": "skin"}),
                      ("connect", {"source": "roots", "output": "roots", "target": "groom", "input": "roots"}),
                      ("connect", {"source": "head", "output": "geometry", "target": "groom", "input": "skin"})]:
        w.send(cmd, **args)
    wait(app, lambda: not w.busy and w.pending == 0 and "groom" in w.engine.scene.graph["nodes"])


def test_groom_tab_lists_every_brush():
    tools = [t for t in SH.TOOLS if t.tab == GROOM["tab"]]
    assert [t.key for t in tools] == [f"groom_{b}" for b in BRUSHES]
    assert "smooth" in BRUSHES and all(t.label and t.tip for t in tools)


def test_groom_verb_opens_its_workspace_and_tool(app, stage):
    w = stage
    verb = next(v for v in VERBS if v.name == "Groom")
    assert verb.workspace == "Groom" and "not ready" not in verb.tip
    w._stage_verb("Groom")
    app.processEvents()
    assert w.workspace == "Groom" and w.stage_open == ["Find", "Lens"]
    assert w.viewport.tool == "groom", "the brush is in hand on entering Groom"
    assert w.shelf.isVisible() and w.shelf.current_tab() == "Groom"
    w.viewport.groom_stroke = [[0, 0, 0.1]]
    w.escape()  # Esc while drawing cancels the stroke and keeps the brush
    assert w.viewport.groom_stroke is None and w.viewport.tool == "groom"
    w.viewport.start_groom_adjust("radius")
    w.escape()  # Esc during F cancels the adjust and keeps the brush
    assert w.viewport._groom_adjust is None and w.viewport.tool == "groom"
    w.escape()  # Esc with nothing in progress puts the brush down
    assert w.viewport.tool == "select"
    w.set_tool("groom")
    w._stage_verb("Model")  # leaving Groom never leaves the brush stuck on
    assert w.viewport.tool == "select"


def test_shelf_brush_and_shift_smooth(app, stage):
    w = stage
    w.set_groom_brush("comb")  # no groom yet: a notice, nothing made
    assert w.groom_target(create=False) is None and w.viewport.tool != "groom"
    _groom_scene(app, w)
    w._stage_verb("Groom")
    w.set_groom_brush("smooth")
    wait(app, lambda: not w.busy and w.pending == 0)
    node = w.groom_target(create=False)
    assert w.engine.scene.graph["nodes"][node]["params"]["brush"] == "smooth"
    w.set_groom_brush("part")
    stroke = [[0.0, -0.05, 0.09], [0.0, 0.05, 0.09]]
    w._on_groom(stroke)
    w._on_groom(stroke, invert=True, smooth=True)  # Shift: smooth whatever the node's brush (Ctrl ignored)
    wait(app, lambda: not w.busy and w.pending == 0)
    prims = w.engine.geometry(node).attribs["prim"]
    assert list(prims["stroke"]) == ["part", "smooth"] and prims["strength"][1] > 0
    # the viewport passes Shift through: a stroke begun with Shift held arrives as a smooth stroke
    got = []
    vp = w.viewport
    vp.on_groom = lambda pts, invert, **kw: got.append(kw)
    vp.groom_stroke, vp.groom_smooth, vp.groom_invert = [[0, 0, 0.1], [0, 0.01, 0.1]], True, False
    QTest.mouseRelease(vp, Qt.LeftButton)
    assert got == [{"smooth": True}]
