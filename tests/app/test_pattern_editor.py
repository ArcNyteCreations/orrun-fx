# SPDX-License-Identifier: GPL-3.0-or-later
"""The 2D pattern window in the Cloth workspace: what the user does there becomes pattern commands."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ORRUNFX_VIEWPORT", "software")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.app.pattern_editor import TOOLS, PatternEditor  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def settle(app, w, timeout=60):
    wait_until(lambda: not w.pending, timeout, pump=app.processEvents, step=0.005, what="the window never went idle")
    app.processEvents()


@pytest.fixture
def window(app):
    e = Engine()
    e.new_scene("cloth_gate")
    w = MainWindow(engine=e, end_frame=24)
    w.resize(1920, 1080)
    w.show()
    w._refresh_scene()
    w.set_workspace("Cloth")
    app.processEvents()
    w.pattern.frame_all()
    yield w
    w.close()


def screen(w, u, v) -> QPoint:
    return w.pattern.to_screen(u, v).toPoint()


def panel_point(w, name, u, v) -> QPoint:
    off = w.pattern._layouts[name]
    return screen(w, u + off[0], v + off[1])


def garment(w):
    return w.engine.scene.garments[0]


def test_cloth_workspace_shows_the_pattern(window):
    assert window.workspace_buttons["Cloth"].isEnabled()
    assert window.stage.drawers["Pattern"].isVisible() and window.pattern.isVisible()
    assert window.pattern.garment == "tunic"
    assert window.pattern_garment.currentText() == "tunic"
    assert set(window.pattern_tools) == {t[0] for t in TOOLS}
    assert window.pattern.width() > 300
    img = window.pattern.grab()
    assert img.width() > 300


def test_drag_a_panel_moves_it_in_the_window_only(app, window):
    w = window
    w.pattern.set_tool("select")
    start = w.pattern._layouts["back"]
    a = panel_point(w, "back", 0.3, 0.2)
    QTest.mousePress(w.pattern, Qt.LeftButton, Qt.NoModifier, a)
    QTest.mouseMove(w.pattern, a + QPoint(40, 0))
    QTest.mouseRelease(w.pattern, Qt.LeftButton, Qt.NoModifier, a + QPoint(40, 0))
    settle(app, w)
    back = garment(w).panels[1]
    assert back.layout[0] == pytest.approx(start[0] + 40 / w.pattern.scale, abs=2e-3)
    assert back.outline[1] == (0.6, 0.0)  # the cloth itself is unchanged
    assert w.pattern.selected_panel == "back" and w.pattern_fabric.isEnabled()


def test_fabric_picker_sets_the_selected_panels_fabric(app, window):
    w = window
    QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", 0.3, 0.2))
    assert w.pattern.selected_panel == "front"
    w.pattern_fabric.setCurrentText("denim")
    w._set_pattern_fabric()
    settle(app, w)
    assert garment(w).panels[0].material == "denim"


def test_draw_a_rectangle_adds_a_panel(app, window):
    w = window
    w.pattern.set_tool("rectangle")
    a, b = screen(w, 0.2, -0.5), screen(w, 0.4, -0.3)
    QTest.mousePress(w.pattern, Qt.LeftButton, Qt.NoModifier, a)
    QTest.mouseMove(w.pattern, b)
    QTest.mouseRelease(w.pattern, Qt.LeftButton, Qt.NoModifier, b)
    settle(app, w)
    p = garment(w).panels[-1]
    assert p.name == "panel1"
    span = np.ptp(np.asarray(p.outline), axis=0)
    assert span == pytest.approx([0.2, 0.2], abs=3 / w.pattern.scale)
    assert p.layout == pytest.approx((0.3, -0.4), abs=3 / w.pattern.scale)


def test_polygon_tool_and_seam_tool(app, window):
    w = window
    w.pattern.set_tool("polygon")
    for u, v in ((0.0, -0.6), (0.3, -0.6), (0.15, -0.35)):
        QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, screen(w, u, v))
    QTest.keyClick(w.pattern, Qt.Key_Return)
    settle(app, w)
    tri = garment(w).panels[-1]
    assert len(tri.outline) == 3
    n_seams = len(garment(w).seams)
    w.pattern.set_tool("seam")
    QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", 0.3, 0.0))  # hem, edge 0
    QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, screen(w, 0.15, -0.6))  # the triangle's edge 0
    settle(app, w)
    s = garment(w).seams[-1]
    assert len(garment(w).seams) == n_seams + 1 and (s.a, s.a_edge, s.b, s.b_edge) == ("front", 0, tri.name, 0)


def test_edit_points_drag_insert_and_delete(app, window):
    w = window
    w.pattern_snap.setChecked(False)  # a free drag (snapping has its own test)
    w.pattern.set_tool("points")
    a = panel_point(w, "front", 0.0, 0.0)
    QTest.mousePress(w.pattern, Qt.LeftButton, Qt.NoModifier, a)
    QTest.mouseMove(w.pattern, a + QPoint(0, 30))
    QTest.mouseRelease(w.pattern, Qt.LeftButton, Qt.NoModifier, a + QPoint(0, 30))
    settle(app, w)
    assert garment(w).panels[0].outline[0][1] == pytest.approx(-30 / w.pattern.scale, abs=2e-3)
    m = panel_point(w, "front", 0.3, garment(w).panels[0].outline[0][1] / 2)  # middle of the hem, now sloped
    QTest.mouseDClick(w.pattern, Qt.LeftButton, Qt.NoModifier, m)
    settle(app, w)
    assert len(garment(w).panels[0].outline) == 8
    p1 = garment(w).panels[0].outline[1]
    QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", *p1))
    assert w.pattern.selected_points == [1]
    QTest.keyClick(w.pattern, Qt.Key_Delete)
    settle(app, w)
    assert len(garment(w).panels[0].outline) == 7


def test_curve_tool_bows_an_edge(app, window):
    w = window
    w.pattern.set_tool("curve")
    a = panel_point(w, "front", 0.3, 0.0)
    QTest.mousePress(w.pattern, Qt.LeftButton, Qt.NoModifier, a)
    QTest.mouseMove(w.pattern, a + QPoint(0, 25))  # down: away from the panel
    QTest.mouseRelease(w.pattern, Qt.LeftButton, Qt.NoModifier, a + QPoint(0, 25))
    settle(app, w)
    curves = garment(w).panels[0].curves
    assert curves and int(curves[0][0]) == 0 and curves[0][2] < -0.02


def test_dart_hole_and_notch_tools(app, window):
    w = window
    for tool, at in (("dart", (0.3, 0.0)), ("hole", (0.3, 0.3)), ("notch", (0.6, 0.27))):
        w.pattern.set_tool(tool)
        QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", *at))
        settle(app, w)
    p = garment(w).panels[0]
    assert p.darts and int(p.darts[0][0]) == 0 and p.holes and p.notches and int(p.notches[0][0]) == 1


def test_seam_select_flip_and_delete(app, window):
    w = window
    w.pattern.set_tool("select")
    QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", 0.6, 0.27))  # side seam
    assert w.pattern.selected_seam == 2
    QTest.keyClick(w.pattern, Qt.Key_F)  # F frames, as in every editor
    settle(app, w)
    assert garment(w).seams[2].reverse is True and w.pattern.auto_frame
    QTest.keyClick(w.pattern, Qt.Key_F, Qt.ShiftModifier)
    settle(app, w)
    assert garment(w).seams[2].reverse is False
    QTest.keyClick(w.pattern, Qt.Key_Delete)
    settle(app, w)
    assert len(garment(w).seams) == 3


def test_tool_keys_mirror_and_undo(app, window):
    w = window
    w.pattern.setFocus()
    QTest.keyClick(w.pattern, Qt.Key_W)
    assert w.pattern.tool == "points" and w.pattern_tools["points"].isChecked()
    QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", 0.3, 0.3))
    w._mirror_pattern_panel()
    settle(app, w)
    assert garment(w).panels[-1].name == "front_l" and garment(w).panels[-1].mirror == "front"
    w.undo()
    settle(app, w)
    assert [p.name for p in garment(w).panels] == ["front", "back"]


def test_new_garment_from_an_empty_scene(app):
    w = MainWindow(end_frame=24)
    w.resize(1600, 900)
    w.show()
    w.set_workspace("Cloth")
    app.processEvents()
    ed = w.pattern
    assert ed.current() is None
    ed.set_tool("ellipse")
    a, b = ed.to_screen(-0.1, -0.1).toPoint(), ed.to_screen(0.1, 0.1).toPoint()
    QTest.mousePress(ed, Qt.LeftButton, Qt.NoModifier, a)
    QTest.mouseMove(ed, b)
    QTest.mouseRelease(ed, Qt.LeftButton, Qt.NoModifier, b)
    settle(app, w)
    assert [g.name for g in w.engine.scene.garments] == ["garment1"]
    assert len(w.engine.scene.garments[0].panels[0].curves) == 4
    assert w.pattern_garment.currentText() == "garment1"
    w.close()


def test_editor_stands_alone_and_ignores_stray_input(app):
    ed = PatternEditor()
    ed.resize(400, 300)
    ed.show()
    for tool in [t[0] for t in TOOLS]:
        ed.set_tool(tool)
        QTest.mouseClick(ed, Qt.LeftButton, Qt.NoModifier, QPoint(200, 150))
        QTest.mouseDClick(ed, Qt.LeftButton, Qt.NoModifier, QPoint(200, 150))
        QTest.keyClick(ed, Qt.Key_Delete)
    ed.wheelEvent  # zoom and pan with no garment
    ed.set_tool("bogus")
    assert ed.tool == TOOLS[-1][0]
    ed.grab()
    assert ed.pick(QPointF(10, 10)) is None


def test_3d_view_shows_the_edited_pattern_before_simulating(app, window):
    """Every pattern edit reaches the 3D view at once, panel by panel, and the picked panel lights up there."""
    w = window
    w.send("add_dart", garment="tunic", panel="front", edge=0, at=0.5, width=0.03, depth=0.1)
    settle(app, w)
    wait_until(lambda: w.viewport.snapshot is not None and w.viewport.snapshot.cloth, 10, pump=app.processEvents,
               step=0, what="the cloth never reached the 3D view")
    c = w.viewport.snapshot.cloth["tunic"]
    assert [p[0] for p in c["panels"]] == ["front", "back"] and not c["simulated"]
    assert sum(len(p[2]) for p in c["panels"]) == len(c["triangles"])
    QTest.mouseClick(w.pattern, Qt.LeftButton, Qt.NoModifier, panel_point(w, "back", 0.3, 0.3))
    assert w.viewport.cloth_highlight == ("tunic", "back")
    w.viewport.grab()  # draws the cloth (software viewport in tests)


def test_cloth_view_falls_back_and_never_raises():
    from orrunfx.app import cloth_view as CLV

    e = Engine()
    e.new_scene("cloth_gate")
    out = CLV.gather(e)
    assert set(out) == {"tunic"} and out["tunic"]["points"].shape[1] == 3
    lo, hi = CLV.bounds(out)
    assert (hi - lo).min() > 0.1
    assert CLV.fabric_rgb("denim") == CLV.fabric_rgb("denim") != CLV.fabric_rgb("silk")
    assert CLV.bounds({}) is None


def test_place_on_body_from_the_menu_and_by_clicking_a_point_in_3d(app, window):
    w = window
    w.pattern._set_panel("front")
    w.pattern_place.setChecked(True)  # show the arrangement points in the 3D view
    names = {p["name"] for p in w.viewport.arrange_points}
    assert {"torso_front_chest", "torso_back_waist", "neck_front"} <= names
    w._fill_place_menu()
    regions = [a.text() for a in w.pattern_place_menu.actions()]
    assert regions[:2] == ["Torso", "Neck"]
    torso = w.pattern_place_menu.actions()[0].menu()
    chest = next(a for a in torso.actions() if a.text() == "Torso front, chest")
    assert chest.isEnabled()
    chest.trigger()
    settle(app, w)
    assert garment(w).panels[0].wrap_radius > 0.15
    # a click on a point in the 3D view puts the selected panel there
    w.pattern._set_panel("back")
    vp = w.viewport
    vp.set_view("persp")
    pt = next(p for p in vp.arrange_points if p["name"] == "torso_back_waist")
    vp.camera.yaw += np.pi  # look at the back
    app.processEvents()
    xy, z = vp.camera.project(np.asarray(pt["position"], float)[None], max(1, vp.width()), max(1, vp.height()))
    assert z[0] > 0
    QTest.mouseClick(vp, Qt.LeftButton, Qt.NoModifier, QPointF(*xy[0]).toPoint())
    settle(app, w)
    back = garment(w).panels[1]
    assert back.wrap_radius > 0.15 and back.position[1] > 0.15  # on the back (+y), facing out
    w.pattern_place.setChecked(False)
    assert w.viewport.arrange_points == []


def test_seams_show_in_3d_until_simulated(app, window):
    from orrunfx.app import cloth_view as CLV

    w = window
    cloth = CLV.gather(w.engine)
    seams = cloth["tunic"]["seams"]
    assert len(seams) == len(garment(w).seams) and all(s["rungs"].shape == (CLV.SEAM_RUNGS, 2, 3) for s in seams)
    assert not any(s["twisted"] for s in seams)
    w.send("flip_seam", garment="tunic", index=0)
    settle(app, w)
    assert CLV.gather(w.engine)["tunic"]["seams"][0]["twisted"]
    w.grab()  # both viewports draw them without error


def test_panel_layer_from_the_bar_and_garment_thickness_in_properties(app, window):
    w = window
    w.pattern._set_panel("front")
    assert w.pattern_layer.isEnabled() and w.pattern_layer.value() == -1  # the garment's layer
    w.pattern_layer.setValue(2)
    settle(app, w)
    assert garment(w).panels[0].layer == 2
    w.pattern_layer.setValue(-1)
    settle(app, w)
    assert garment(w).panels[0].layer is None
    w.grab()
    w.send("set_param", name="tunic", param="contact_offset", value=0.0008)
    settle(app, w)
    assert garment(w).contact_offset == pytest.approx(0.0008)


def test_number_fields_set_a_point_and_an_edge_length_exactly(app, window):
    from orrunfx.cloth.edit import edge_lengths

    w = window
    ed = w.pattern
    ed.set_tool("select")
    QTest.mouseClick(ed, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", 0.3, 0.0))  # the hem, edge 0
    assert ed.selected_edge == ("front", 0)
    box = w.pattern_numbers["length"]
    assert box.isVisible() and box.value() == pytest.approx(60.0)
    box.setValue(52.0)
    settle(app, w)
    assert edge_lengths(garment(w).panels[0])[0] == pytest.approx(0.52)
    ed.set_tool("points")
    QTest.mouseClick(ed, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", 0.0, 0.0))
    assert ed.selected_points == [0]
    assert w.pattern_numbers["u"].isVisible() and not box.isVisible()
    w.pattern_numbers["v"].setValue(-3.0)
    settle(app, w)
    assert garment(w).panels[0].outline[0] == pytest.approx((0.0, -0.03))
    QTest.mouseClick(ed, Qt.LeftButton, Qt.NoModifier, ed.to_screen(5.0, 5.0).toPoint())  # empty space
    assert not any(b.isVisible() for b in w.pattern_numbers.values())


def test_dragged_points_snap_to_corners_and_the_grid(app, window):
    w = window
    ed = w.pattern
    ed.set_tool("points")
    g = garment(w)
    back_corner = np.asarray(g.panels[1].outline[0]) + ed._layouts["back"]
    a = panel_point(w, "front", 0.6, 0.0)  # the front's lower right corner (point 1)
    target = ed.to_screen(*(back_corner + [0.004, 0.003])).toPoint()  # a few pixels off the back's corner
    QTest.mousePress(ed, Qt.LeftButton, Qt.NoModifier, a)
    QTest.mouseMove(ed, target)
    assert ed.snap_mark is not None and ed.snap_mark[0] == "point"
    QTest.mouseRelease(ed, Qt.LeftButton, Qt.NoModifier, target)
    settle(app, w)
    moved = np.asarray(garment(w).panels[0].outline[1]) + ed._layouts["front"]
    assert np.allclose(moved, back_corner, atol=1e-6)  # exactly on the corner
    # away from corners it lands on the grid
    p0 = panel_point(w, "front", 0.0, 0.0)
    QTest.mousePress(ed, Qt.LeftButton, Qt.NoModifier, p0)
    QTest.mouseMove(ed, p0 + QPoint(17, 23))
    QTest.mouseRelease(ed, Qt.LeftButton, Qt.NoModifier, p0 + QPoint(17, 23))
    settle(app, w)
    u, v = garment(w).panels[0].outline[0]
    step = next(st for st in (0.005, 0.01, 0.05, 0.1) if st * ed.scale >= 8)
    off = ed._layouts["front"]
    assert (u + off[0]) / step == pytest.approx(round((u + off[0]) / step), abs=1e-6)
    assert (v + off[1]) / step == pytest.approx(round((v + off[1]) / step), abs=1e-6)


def test_stitch_picker_styles_the_picked_seam(app, window):
    w = window
    ed = w.pattern
    ed.set_tool("select")
    assert not w.pattern_stitch.isVisible()
    QTest.mouseClick(ed, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", 0.6, 0.27))  # edge 1, seam 2
    assert ed.selected_seam == 2 and w.pattern_stitch.isVisible()
    assert w.pattern_stitch.currentData() == ""  # plain
    w.pattern_stitch.setCurrentIndex(w.pattern_stitch.findData("leather_cord"))
    w._set_pattern_stitch()
    settle(app, w)
    assert garment(w).seams[2].stitch == {"style": "leather_cord"}
    w.grab()  # the stitches draw in 2D and 3D
    from orrunfx.app import cloth_view as CLV

    stitches = CLV.gather(w.engine)["tunic"]["stitches"]
    assert stitches and all(len(line) > 2 for line, _rgb, _d in stitches)
    w.pattern_stitch.setCurrentIndex(0)
    w._set_pattern_stitch()
    settle(app, w)
    assert garment(w).seams[2].stitch is None


def test_fastener_tool_places_moves_restyles_and_deletes(app, window):
    w = window
    ed = w.pattern
    ed.set_tool("fastener")
    assert w.pattern_fastener.isVisible()  # the style for new fasteners
    w.pattern_fastener.setCurrentIndex(w.pattern_fastener.findData("pyramid_stud"))
    w._set_pattern_fastener()
    assert ed.fastener_style == "pyramid_stud"
    QTest.mouseClick(ed, Qt.LeftButton, Qt.NoModifier, panel_point(w, "front", 0.3, 0.3))
    settle(app, w)
    (f,) = garment(w).fasteners
    assert (f.kind, f.style, f.panel) == ("stud", "pyramid_stud", "front")
    assert (f.u, f.v) == pytest.approx((0.3, 0.3), abs=0.006)
    # pick it, drag it, then restyle and nudge it by numbers
    ed.set_tool("select")
    a = panel_point(w, "front", f.u, f.v)
    QTest.mousePress(ed, Qt.LeftButton, Qt.NoModifier, a)
    assert ed.selected_fastener == f.name
    b = panel_point(w, "front", 0.4, 0.2)
    QTest.mouseMove(ed, b)
    QTest.mouseRelease(ed, Qt.LeftButton, Qt.NoModifier, b)
    settle(app, w)
    f = garment(w).fasteners[0]
    assert (f.u, f.v) == pytest.approx((0.4, 0.2), abs=0.006)
    assert w.pattern_numbers["u"].isVisible() and w.pattern_fastener.isVisible()
    w.pattern_numbers["u"].setValue(42.0)
    settle(app, w)
    assert garment(w).fasteners[0].u == pytest.approx(0.42)
    w.pattern_fastener.setCurrentIndex(w.pattern_fastener.findData("brass_grommet"))
    w._set_pattern_fastener()
    settle(app, w)
    f = garment(w).fasteners[0]
    assert (f.kind, f.style) == ("grommet", "brass_grommet")
    from orrunfx.app import cloth_view as CLV

    (mesh,) = CLV.gather(w.engine)["tunic"]["fasteners"]
    assert len(mesh[0]) and len(mesh[1])
    w.grab()
    QTest.keyClick(ed, Qt.Key_Delete)
    settle(app, w)
    assert not garment(w).fasteners and ed.selected_fastener is None
