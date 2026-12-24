# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H8b: the Groom verb in Stage: its workspace, the shelf's Groom tab, Shift smooths, Esc puts the brush down."""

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
from orrunfx_testing import wait_until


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
    wait_until(cond, timeout, pump=app.processEvents)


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
    assert w.workspace == "Groom" and w.stage_open == ["Lens"], "the sidebar only"
    assert w.viewport.tool == "groom", "the brush is in hand on entering Groom"
    w._stage_sync()
    assert {f"groom_{b}" for b in BRUSHES} <= set(w.stage.tool_buttons), "every brush is an icon on the left leg"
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


def test_the_groom_tool_draws_on_a_picked_curve_brush(app, stage):
    """Grass and vines take the same brushes: the picked Curve Brush gets the strokes, begun on a curve itself."""
    w = stage
    for cmd, args in [("create_node", {"type": "curve_shape", "name": "stem", "params": {"shape": "helix", "points": 20}}), ("create_node", {"type": "curves_brush", "name": "hand"}),
                      ("connect", {"source": "stem", "output": "geometry", "target": "hand", "input": "geometry"}),
                      ("set_node_flag", {"node": "hand", "flag": "display"})]:  # fmt: skip
        w._graph_edit(cmd, **args)
    wait(app, lambda: not w.busy and w.pending == 0 and "hand" in w.engine.scene.graph["nodes"])
    w.pick_node("hand")
    assert w.groom_target(create=False) == "hand" and w.viewport.groom_curves()
    w.set_groom_brush("length")
    wait(app, lambda: not w.busy and w.pending == 0 and w.viewport.overlay_display is not None and len(w.viewport.overlay_display.edges))
    assert w.engine.scene.graph["nodes"]["hand"]["params"]["brush"] == "grow"
    import numpy as np

    vp, at = w.viewport, np.asarray(w.viewport.overlay_display.edges[0], float)
    eye = vp.camera.eye()
    vp.set_tool("groom") if hasattr(vp, "set_tool") else None
    assert np.allclose(vp.groom_hit(eye, at - eye), at, atol=1e-6)
    vp.groom_stroke = [at]
    through = vp.groom_hit(eye, at + [0.0, 0.0, 0.2] - eye)  # through the air, facing the view
    assert through is not None and abs(np.dot(through - at, at - eye)) < 1e-6
    vp.groom_stroke = None
    before = np.asarray(w.engine.geometry("hand").P)
    w._on_groom([at.tolist(), (at + 0.01).tolist()])
    w._on_groom([at.tolist(), (at + 0.01).tolist()], invert=True)
    wait(app, lambda: not w.busy and w.pending == 0)
    import json

    strokes = json.loads(w.engine.scene.graph["nodes"]["hand"]["params"]["strokes"])
    assert [s["brush"] for s in strokes] == ["grow", "shrink"]
    assert np.asarray(w.engine.geometry("hand").P).shape == before.shape
