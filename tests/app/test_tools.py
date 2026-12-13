# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport tools: picking, select, move, add, delete."""

import math
import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.app.picking import pick, ray_aabb, ray_obb, ray_plane_z  # noqa: E402
from orrunfx.app.viewport import OrbitCamera, Viewport  # noqa: E402
from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.scene.presets import fluid_tank_gate  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


# -- pure geometry ----------------------------------------------------------------------
def test_ray_box_hits_and_misses():
    assert ray_aabb([0, 0, -5], [0, 0, 1], [-1, -1, -1], [1, 1, 1]) == pytest.approx(4.0)
    assert ray_aabb([3, 0, -5], [0, 0, 1], [-1, -1, -1], [1, 1, 1]) is None
    assert ray_aabb([0, 0, 5], [0, 0, 1], [-1, -1, -1], [1, 1, 1]) is None  # box behind
    assert ray_aabb([0, 0, 0], [1, 0, 0], [-1, -1, -1], [1, 1, 1]) == pytest.approx(1.0)  # from inside


def test_rotated_box():
    c, s = math.cos(math.pi / 4), math.sin(math.pi / 4)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    # a 45° box is wider along x than its half size: a ray at x=1.2 still hits
    assert ray_obb([1.2, 0, 5], [0, 0, -1], np.zeros(3), R, [1, 1, 1]) is not None
    assert ray_obb([1.2, 0, 5], [0, 0, -1], np.zeros(3), np.eye(3), [1, 1, 1]) is None


def test_plane():
    assert ray_plane_z([0, 0, 2], [0, 0.6, -0.8], 0.0) == pytest.approx([0, 1.5, 0])
    assert ray_plane_z([0, 0, 2], [1, 0, 0], 0.0) is None


def test_camera_ray_inverts_projection():
    cam = OrbitCamera()
    cam.target[:] = (0.4, 0.2, 0.3)
    p = np.array([0.7, 0.1, 0.5])
    xy, _ = cam.project(p, 800, 600)
    o, d = cam.ray(*xy[0], 800, 600)
    # the point lies on the ray
    v = p - o
    assert np.linalg.norm(v - (v @ d) * d) < 1e-9


def test_pick_prefers_bodies_inside_fluid():
    scene = fluid_tank_gate(spacing=0.1)
    o = np.array([0.95, 0.3, 3.0])  # straight above "heavy"
    assert pick(scene, None, o, np.array([0, 0, -1.0])) == "heavy"
    assert pick(scene, None, o, np.array([0, 0, -1.0]), hidden={"heavy"}) == "water"
    assert pick(scene, None, np.array([5.0, 5, 5]), np.array([0, 0, 1.0])) is None


# -- engine --------------------------------------------------------------------------------
def test_translate_object_is_one_undo_step():
    e = Engine()
    e.new_scene(preset="fluid_tank_gate", spacing=0.1)
    e.translate_object("heavy", [0.1, 0, 0])
    assert e.get_param("heavy", "position") == pytest.approx([1.05, 0.3, 0.6])
    e.translate_object("water", [0, 0, 0.05])
    assert e.get_param("water", "lo")[2] == pytest.approx(0.05) and e.get_param("water", "hi")[2] == pytest.approx(0.45)
    assert e.undo()["undone"] == "move water"
    assert e.get_param("water", "lo")[2] == 0.0
    with pytest.raises(CommandError):
        e.translate_object("heavy", [1, 2])


# -- viewport mouse ------------------------------------------------------------------------
@pytest.fixture
def vp(app):
    v = Viewport()
    v.resize(800, 600)
    v.set_scene(fluid_tank_gate(spacing=0.1))
    v.show()
    return v


def screen_of(v, p):
    xy, _ = v.camera.project(np.array(p, float), v.width(), v.height())
    return QPoint(round(xy[0][0]), round(xy[0][1]))


def test_click_selects_and_empty_click_deselects(vp):
    got = []
    vp.on_pick = got.append
    QTest.mouseClick(vp, Qt.LeftButton, pos=screen_of(vp, (0.25, 0.3, 0.68)))  # top of "light"
    QTest.mouseClick(vp, Qt.LeftButton, pos=QPoint(5, 5))
    assert got == ["light", None]


def test_move_tool_drags_on_a_horizontal_plane(vp):
    moved = []
    vp.on_move = lambda n, off: moved.append((n, off))
    vp.on_pick = lambda n: None
    vp.tool = "move"
    a = screen_of(vp, (0.95, 0.3, 0.6))
    b = screen_of(vp, (0.95, 0.5, 0.6))
    QTest.mousePress(vp, Qt.LeftButton, pos=a)
    QTest.mouseMove(vp, b)
    assert vp.ghost is not None and vp.ghost[0] == "heavy"
    QTest.mouseRelease(vp, Qt.LeftButton, pos=b)
    name, off = moved[0]
    assert name == "heavy" and off[1] == pytest.approx(0.2, abs=0.02) and off[2] == 0.0
    assert vp.ghost is None


def test_add_tool_drops_a_box_above_the_click(vp):
    added = []
    vp.on_add = added.append
    vp.tool = "add"
    QTest.mouseClick(vp, Qt.LeftButton, pos=screen_of(vp, (0.6, 0.3, 0.0)))
    x, y, z = added[0]
    assert (x, y) == pytest.approx((0.6, 0.3), abs=0.01) and z == pytest.approx(0.85)


def test_middle_mouse_orbits_without_selecting(vp):
    got = []
    vp.on_pick = got.append
    yaw = vp.camera.yaw
    QTest.mousePress(vp, Qt.MiddleButton, pos=QPoint(400, 300))
    QTest.mouseMove(vp, QPoint(450, 300))
    QTest.mouseRelease(vp, Qt.MiddleButton, pos=QPoint(450, 300))
    assert vp.camera.yaw != yaw and got == []


# -- window -----------------------------------------------------------------------------------
def wait(app, cond, timeout=300):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "timed out"
        app.processEvents()
        time.sleep(0.01)


@pytest.fixture
def window(app):
    w = MainWindow(end_frame=48)
    w.resize(1400, 900)
    w.show()
    w.load_preset("fluid_tank_gate", spacing=0.06, device="cpu")
    wait(app, lambda: w.engine.sim is not None and not w.busy and 0 in w.frames)
    yield w
    w.close()


def test_tool_shelf_switches_tools(window):
    window.tool_buttons["move"].click()
    assert window.viewport.tool == "move"
    window.set_tool("add")
    assert window.tool_buttons["add"].isChecked()


def test_add_move_delete_from_the_window(app, window):
    window._on_add([0.6, 0.3, 0.85])
    wait(app, lambda: not window.busy)
    assert "box1" in window.engine.scene.object_names() and window.selected == "box1"
    window._on_move("box1", [0.0, 0.1, 0.0])
    wait(app, lambda: not window.busy)
    assert window.engine.get_param("box1", "position")[1] == pytest.approx(0.4)
    window.delete_selected()
    wait(app, lambda: not window.busy)
    assert "box1" not in window.engine.scene.object_names() and window.selected is None
    window.undo()
    wait(app, lambda: not window.busy)
    assert "box1" in window.engine.scene.object_names()


def test_deselect_clears_properties(app, window):
    window.select("heavy")
    window._on_pick(None)
    app.processEvents()
    assert window.selected is None and window.viewport.selected is None


def test_groom_tool_draws_a_stroke_on_the_skin(vp):
    from orrunfx.app.geo_overlay import OverlayMesh

    pts = np.array([[0.0, 0.0, 0.5], [1.0, 0.0, 0.5], [1.0, 1.0, 0.5], [0.0, 1.0, 0.5]], np.float32)
    vp.overlay_display = OverlayMesh(tris=np.array([[0, 1, 2], [0, 2, 3]], np.uint32), points=pts)
    got = []
    vp.on_groom = lambda pts, invert: got.append(pts)
    vp.tool = "groom"
    a, b, c = screen_of(vp, (0.3, 0.5, 0.5)), screen_of(vp, (0.5, 0.5, 0.5)), screen_of(vp, (0.7, 0.5, 0.5))
    QTest.mousePress(vp, Qt.LeftButton, pos=a)
    QTest.mouseMove(vp, b)
    assert len(vp.groom_preview()) == 2  # the stroke so far, drawn as it grows
    QTest.mouseMove(vp, c)
    QTest.mouseRelease(vp, Qt.LeftButton, pos=c)
    assert vp.groom_stroke is None and len(got) == 1
    stroke = np.array(got[0])
    assert len(stroke) == 3 and np.allclose(stroke[:, 2], 0.5, atol=1e-4)
    assert stroke[0, 0] == pytest.approx(0.3, abs=0.01) and stroke[-1, 0] == pytest.approx(0.7, abs=0.01)
    QTest.mouseClick(vp, Qt.LeftButton, pos=QPoint(5, 5))  # off the skin: no stroke
    assert len(got) == 1
    # the brush circle follows the mouse; Ctrl inverts; Esc and a right-click cancel a stroke
    QTest.mouseMove(vp, b)
    assert vp.groom_hover is not None and len(vp.groom_cursor()) >= 48 * 2
    inverted = []
    vp.on_groom = lambda pts, invert: inverted.append(invert)
    QTest.mousePress(vp, Qt.LeftButton, Qt.ControlModifier, a)
    QTest.mouseMove(vp, c)
    QTest.mouseRelease(vp, Qt.LeftButton, Qt.ControlModifier, c)
    assert inverted == [True]
    QTest.mousePress(vp, Qt.LeftButton, pos=a)
    QTest.mouseMove(vp, c)
    QTest.keyClick(vp, Qt.Key_Escape)
    QTest.mouseRelease(vp, Qt.LeftButton, pos=c)
    QTest.mousePress(vp, Qt.LeftButton, pos=a)
    QTest.mouseMove(vp, c)
    QTest.mousePress(vp, Qt.RightButton, pos=c)
    QTest.mouseRelease(vp, Qt.LeftButton, pos=c)
    assert inverted == [True] and vp.groom_stroke is None
    vp.overlay_display, vp.tool = None, "select"


def test_groom_brush_radius_and_strength_keys(vp):
    from orrunfx.app.geo_overlay import OverlayMesh

    pts = np.array([[0.0, 0.0, 0.5], [1.0, 0.0, 0.5], [1.0, 1.0, 0.5], [0.0, 1.0, 0.5]], np.float32)
    vp.overlay_display = OverlayMesh(tris=np.array([[0, 1, 2], [0, 2, 3]], np.uint32), points=pts)
    vp.tool = "groom"
    brush = {"r": 0.03, "s": 1.0}
    vp.groom_brush = lambda: (brush["r"], brush["s"])
    set_to = []
    vp.on_groom_brush = lambda r, s: set_to.append((r, s))
    mid = screen_of(vp, (0.5, 0.5, 0.5))
    QTest.mouseMove(vp, mid)
    vp.start_groom_adjust("radius")  # F
    vp._groom_adjust = ("radius", mid.x(), 0.03, 0.03)
    QTest.mouseMove(vp, mid + QPoint(70, 0))  # drag right: bigger
    QTest.mouseClick(vp, Qt.LeftButton, pos=mid + QPoint(70, 0))
    assert set_to and set_to[0][0] == pytest.approx(0.03 * 1.01**70, rel=1e-3) and set_to[0][1] == 1.0
    vp.start_groom_adjust("strength")  # Shift+F, then cancelled
    QTest.keyClick(vp, Qt.Key_Escape)
    assert len(set_to) == 1 and vp._groom_adjust is None
    QTest.keyClick(vp, Qt.Key_F)
    assert vp._groom_adjust is not None and vp._groom_adjust[0] == "radius"
    QTest.mouseClick(vp, Qt.RightButton, pos=mid)
    assert vp._groom_adjust is None and len(set_to) == 1
    vp.overlay_display, vp.tool = None, "select"


def test_groom_tool_makes_a_strokes_node_and_grooms(app, window):
    window._on_groom([[0, 0, 1], [0.1, 0, 1]])  # nothing to groom yet: only a notice
    assert window.groom_brush() == (0.03, 1.0)
    assert window.groom_target() is None
    for cmd, args in [("create_node", {"type": "sphere_mesh", "name": "head", "params": {"radius": 0.1}}),
                      ("create_node", {"type": "hair_roots", "name": "roots", "params": {"count": 300}}),
                      ("create_node", {"type": "groom_fibres", "name": "groom"}),
                      ("connect", {"source": "head", "output": "geometry", "target": "roots", "input": "skin"}),
                      ("connect", {"source": "roots", "output": "roots", "target": "groom", "input": "roots"}),
                      ("connect", {"source": "head", "output": "geometry", "target": "groom", "input": "skin"})]:
        window.send(cmd, **args)
    wait(app, lambda: not window.busy and "groom" in window.engine.scene.graph["nodes"])
    stroke = [[0.0, -0.05, 0.09], [0.0, 0.05, 0.09]]
    window._on_groom(stroke)
    window._on_groom(stroke)  # a second stroke before the first lands reuses the new node
    wait(app, lambda: not window.busy and window.pending == 0)
    g = window.engine.scene.graph
    made = [k for k, n in g["nodes"].items() if n["type"] == "groom_strokes"]
    assert len(made) == 1
    assert {"from": made[0], "out": "strokes", "to": "groom", "in": "strokes"} in g["links"]
    assert window.engine.geometry(made[0]).count("prim") == 2
    window._on_groom_brush(0.05, 0.5)
    window._on_groom(stroke, invert=True)  # Ctrl: the brush the other way
    wait(app, lambda: not window.busy and window.pending == 0)
    assert window.groom_brush() == (0.05, 0.5)
    strengths = window.engine.geometry(made[0]).attribs["prim"]["strength"]
    assert list(strengths) == pytest.approx([1.0, 1.0, -0.5])


def test_a_huge_displayed_cloud_streams_in_after_its_lod_builds(vp, app, monkeypatch):
    """The viewport draws nothing of a huge cloud until its streamed LOD is ready, then repaints by itself
    with this camera's points (the poll timer stops)."""
    from orrunfx.app import geo_overlay as O
    from orrunfx.core import stream
    from orrunfx.core.geometry import Geometry

    stream.forget()
    monkeypatch.setattr(O, "MAX_DRAW_POINTS", 10_000)
    P = np.random.default_rng(2).random((40_000, 3))
    vp.overlay_display = O.build(Geometry.from_points(P), "scatter")
    vp.grab()
    wait(app, lambda: vp.overlay_display.stream.done and vp._stream_poll is None, timeout=60)
    m = vp.overlay_display
    assert m.stream.error is None and 0 < len(m.crosses) <= O.MAX_CROSSES and m.stream_key is not None
    stream.forget()


def test_a_huge_displayed_mesh_streams_in_the_software_view(vp, app, monkeypatch):
    """The software viewport draws a sample of a streamed mesh's wires once its LOD is ready."""
    from orrunfx.app import geo_overlay as O
    from orrunfx.core import stream
    from orrunfx.core.geometry import Geometry

    stream.forget()
    monkeypatch.setattr(O, "MAX_DRAW_TRIS", 2_000)
    r = c = 50
    u, v = np.meshgrid(np.linspace(0, 1, c), np.linspace(0, 1, r))
    i = np.arange(r - 1)[:, None] * c + np.arange(c - 1)[None, :]
    mesh = Geometry.from_polys(np.stack([u.ravel(), v.ravel(), 0 * u.ravel()], 1),
                               np.stack([i, i + 1, i + c + 1, i + c], -1).reshape(-1, 4))
    vp.overlay_display = O.build(mesh, "plane")
    vp.grab()
    wait(app, lambda: vp.overlay_display.stream.done and vp._stream_poll is None, timeout=60)
    m = vp.overlay_display
    assert m.stream.error is None and m.stream_kind == "mesh" and len(m.tris) and m.stream_key is not None
    assert not vp.grab().isNull()
    stream.forget()
