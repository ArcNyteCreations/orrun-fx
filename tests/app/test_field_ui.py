# SPDX-License-Identifier: GPL-3.0-or-later
"""Field modeling nodes in the app: the Add menu's Fields section, orange field wires, and field nodes shown
in the viewport through the display and template flags (docs/FIELD_MODELING.md)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow
from orrunfx.app.node_editor import SOCKET_COLOUR
from orrunfx.core.commands import Engine


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=60):
    wait_until(cond, timeout, pump=app.processEvents)


@pytest.fixture
def window(app):
    e = Engine()
    e.create_node("field_box", "hull", {"size": [1.2, 0.6, 0.4], "corner_radius": 0.02, "center": [0, 0, 0.5]})
    e.create_node("field_cylinder", "port", {"radius": 0.12, "height": 1.0, "rotation": [90, 0, 0],
                                             "center": [0, 0, 0.5]})
    e.create_node("field_boolean", "cut", {"mode": "subtract", "seam": "round", "radius": 0.02})
    e.connect("hull", "field", "cut", "a")
    e.connect("port", "field", "cut", "b")
    e.create_node("field_to_mesh", "hull_mesh", {"resolution": 64})
    e.connect("cut", "field", "hull_mesh", "field")
    w = MainWindow(engine=e, end_frame=24)
    w.resize(1400, 900)
    w.show()
    w._refresh_scene()
    app.processEvents()
    yield w
    w.close()


def test_add_menu_has_a_fields_section(app, window):
    m = window.node_view.add_menu()
    menu = next(a.menu() for a in m.actions() if a.text() == "Field Modeling")
    labels = {b.text() for a in menu.actions() for b in (a.menu().actions() if a.menu() is not None else [a])}
    assert {window.node_view.node_types[k]["label"] for k in ("field_box", "field_boolean", "field_to_mesh")} <= labels
    assert "field" in SOCKET_COLOUR
    assert window.node_view.items_by_id["cut"].node["socket_types"]["a"] == "field"


def test_field_nodes_show_in_the_viewport(app, window):
    w = window
    w.toggle_flag("cut", "display")  # a field node: its brick store, traced; never a mesh
    wait(app, lambda: not w.busy)
    assert w.engine.scene.graph.get("display") == "cut"
    wait(app, lambda: w.viewport.overlay_field is not None)
    assert w.viewport.overlay_display is None and len(w.viewport.overlay_field.store.levels[0]) > 20
    w.viewport.grab()  # the software view draws the bricks' surface cells
    w.toggle_flag("hull_mesh", "display")  # Field to Mesh: an export mesh, shown as one
    wait(app, lambda: not w.busy)
    assert w.engine.scene.graph.get("display") == "hull_mesh"
    wait(app, lambda: w.viewport.overlay_display is not None and w.viewport.overlay_field is None)
    w.toggle_flag("port", "template")
    wait(app, lambda: not w.busy)
    wait(app, lambda: len(w.viewport.overlay_template_fields) == 1 and not w.viewport.overlay_templates)


def test_clicking_a_field_surface_picks_the_node_that_made_it(app, window):
    """F4 click-to-select: a ray onto the displayed field mesh names the field node that made that face."""
    import numpy as np

    from orrunfx.app import geo_overlay
    from orrunfx.app.picking import pick_shape

    geo = window.engine.geometry("hull_mesh")
    mesh = geo_overlay.build(geo, "hull_mesh")
    assert len(mesh.tri_shape) == len(mesh.tris)
    down = np.array([0.0, 0.0, -1.0])
    # straight down onto the top of the box, away from the port: the box made it
    assert pick_shape(mesh, np.array([0.45, 0.0, 3.0]), down) == "hull"
    # from inside the port's bore (it runs along y), down onto its floor: the cylinder carved that face
    assert pick_shape(mesh, np.array([0.0, 0.0, 0.55]), down) == "port"
    assert pick_shape(mesh, np.array([5.0, 5.0, 3.0]), down) is None  # misses
    assert pick_shape(mesh, np.array([0.45, 0.0, 3.0]), down, scene_hit=0.5) is None  # an object is nearer
    window.pick_node("hull")
    app.processEvents()
    assert window.selected_node == "hull"
    assert window.node_view.selected_nodes() == ["hull"]
    window.pick_node("no_such_node")  # ignored
    assert window.selected_node == "hull"


def test_the_pull_tool_drags_a_face_out_in_the_viewport(app, window):
    """F4 gestures: with the Pull tool, a drag up from a face of the displayed field pulls that face out (one
    command on release); the Slot tool cuts along a stroke."""
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtTest import QTest

    window.toggle_flag("cut", "display")
    wait(app, lambda: window.viewport.overlay_field is not None)
    v = window.viewport
    v.camera.target = [0.0, 0.0, 0.5]
    v.camera.yaw, v.camera.pitch, v.camera.distance = 0.6, 1.2, 3.0  # looking down onto the top
    window.set_field_tool("pull")
    assert v.tool == "field" and v.field_kind == "pull"
    before = list(window.engine.get_node("hull")["params"]["size"])
    c = QPoint(v.width() // 2 + 40, v.height() // 2)
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, c)
    assert v.field_drag is not None and v.field_drag["shape"] == "hull"
    QTest.mouseMove(v, c + QPoint(0, -60))
    assert v.field_label is not None and "mm" in v.field_label[0]  # live dimensions beside the cursor
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, c + QPoint(0, -60))
    assert v.field_label is None
    wait(app, lambda: window.engine.get_node("hull")["params"]["size"] != before)
    after = window.engine.get_node("hull")["params"]["size"]
    assert sum(after) > sum(before)  # one side grew outward
    n = len(window.engine.scene.graph["nodes"])
    window.set_field_tool("slot")
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, c)
    QTest.mouseMove(v, c + QPoint(-80, 0))
    assert v.field_label is not None and v.field_label[0].startswith("Slot\nL ")
    assert len(v.field_preview) == 26  # the slot's rim, drawn on the part before the button is let go
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, c + QPoint(-80, 0))
    assert v.field_preview is None
    wait(app, lambda: len(window.engine.scene.graph["nodes"]) == n + 1)  # the capsule cutter, added to "cut"
    window.set_field_tool("plug")
    at = QPointF(c + QPoint(-10, 30))  # a plug lands on a click, so it shows under the mouse first

    def hover():
        v.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, at, v.mapToGlobal(at), Qt.NoButton, Qt.NoButton, Qt.NoModifier))
        assert len(v.field_preview) == 6  # the vent's panel and its five slots

    hover()
    v.leaveEvent(QEvent(QEvent.Type.Leave))
    assert v.field_preview is None
    hover()
    window.set_cloth_tool("cloth_drag")
    assert v.field_preview is None
    window.set_field_tool("plug")
    hover()
    window.edit_mode.set_mode("edit")
    assert v.field_preview is None
    window.edit_mode.set_mode("object")
    window.set_field_tool("plug")
    hover()
    window.set_tool("select")
    assert v.tool == "select" and v.field_preview is None


def test_the_knife_shows_its_points_its_line_and_the_cut_before_cutting(app, window):
    """Every click leaves a point, the line runs to the cursor, and the region about to be cut out is filled: what
    Return cuts for an open line, the loop with the cursor back on the first point. What it shows is what it cuts."""
    import numpy as np
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QImage, QKeyEvent, QPainter

    from orrunfx.fields import edit as ED

    window.toggle_flag("hull", "display")
    window.engine.scene.graph["nodes"]["hull"]["params"]["corner_radius"] = 0.0
    window._refresh_scene()
    wait(app, lambda: window.viewport.overlay_field is not None and not window.busy)
    v, em = window.viewport, window.edit_mode
    v.camera.target = [0.0, 0.0, 0.5]
    v.camera.yaw, v.camera.pitch, v.camera.distance = 0.6, 1.2, 3.0
    em.set_mode("edit")
    app.processEvents()

    def at(x, y):
        xy, _ = em._project(np.array([[x, y, 0.7]]))
        return QPointF(*map(float, xy[0]))

    def ink():  # how much of what Edit mode draws is in the select colour
        img = QImage(v.width(), v.height(), QImage.Format.Format_RGB32)
        img.fill(0)
        p = QPainter(img)
        em.paint(p, v.width(), v.height())
        p.end()
        px = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), -1, 4).astype(int)
        return int(((px[..., 2] - px[..., 0]) > 60).sum())

    em.start_knife()
    m, before = em.modal, ink()
    em.knife_point(at(-0.3, -0.1))
    em.modal_move(at(-0.1, -0.1), Qt.KeyboardModifier.NoModifier)
    assert len(m.path) == 1 and np.allclose(m.at, [-0.1, -0.1, 0.7], atol=1e-6)
    one = ink()
    assert one > before + 2000  # the point, the line to the cursor and the side it would cut off
    assert em.modal_key(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_2, Qt.KeyboardModifier.NoModifier, "2"))
    em.modal_move(at(0.1, -0.1), Qt.KeyboardModifier.NoModifier)
    assert np.allclose(m.at, [0.1, -0.1, 0.7], atol=1e-6)  # a number key does not hold the line still
    em.knife_point(at(0.3, -0.1))
    em.modal_move(at(0.3, 0.1), Qt.KeyboardModifier.NoModifier)
    assert np.allclose(m.region[:, 2], 0.7) and np.allclose(np.ptp(m.region, 0)[:2], [1.2, 0.2], atol=1e-6)
    em.knife_point(at(0.3, 0.1))
    em.modal_move(at(0.0, 0.0), Qt.KeyboardModifier.NoModifier)
    assert not m.closes
    em.modal_move(at(-0.3, -0.1), Qt.KeyboardModifier.NoModifier)
    assert m.closes and len(m.region) == 3 and "close the loop" in em.label[0]
    want = m.region.copy()
    em.knife_point(at(-0.3, -0.1))
    assert em.modal is None
    wait(app, lambda: em.edit_node() is not None and not window.busy)
    op = ED.parse(window.engine.scene.graph["nodes"][em.edit_node()]["params"]["ops"])[-1]
    cut = window.engine.field(em.edit_node()).recipe().nodes[op["id"]]
    assert np.allclose(np.sort(np.ptp(cut["points"], axis=0)), np.sort(np.ptp(want, 0)[:2]), atol=1e-6)


def test_the_knife_says_why_it_cannot_cut(app, window):
    from orrunfx.fields import edit as ED

    window.engine.create_node("field_box", "crate", {"size": [1.0, 1.0, 1.0]})
    r = window.engine.field("crate").recipe()
    loop = [[-0.2, -0.2, 0.5], [0.2, 0.2, 0.5], [0.2, -0.2, 0.5], [-0.2, 0.4, 0.5]]
    with pytest.raises(ED.OpError, match="crosses itself"):
        ED.knife_outline(r, "crate.+z", [*loop, loop[0]])
    assert len(ED.knife_outline(r, "crate.+z", loop[:2])) == 3


def test_hiding_and_soloing_shapes_changes_only_the_view(app, window):
    window.toggle_flag("cut", "display")
    wait(app, lambda: window.viewport.overlay_field is not None)
    window.set_shape_view("cut", hidden={"port"})
    assert window.viewport.overlay_field.field.shapes() == ["hull"]
    window.set_shape_view("cut", solo="port")
    assert window.viewport.overlay_field.field.shapes() == ["port"]
    window.set_shape_view("cut", hidden=set(), solo=None)
    assert sorted(window.viewport.overlay_field.field.shapes()) == ["hull", "port"]
    assert window.engine.field("cut").shapes() == ["hull", "port"]  # the scene never changed


def test_the_tool_column_holds_the_field_tools(app, window):
    """Model: every field tool of the shelf's Fields tab is an icon in the tool column, and pressing it picks it."""
    from orrunfx.app import shelf as SH

    assert "Fields" in SH.TABS
    window.set_workspace("Layout")
    window.toggle_flag("cut", "display")
    wait(app, lambda: window.viewport.overlay_field is not None)
    assert not window.shelf_visible() and set(window.shelf.order("Fields")) <= set(window.stage.tool_buttons)
    window.stage.tool_buttons["field_draw"].click()
    assert window.viewport.tool == "field" and window.viewport.field_kind == "draw"
    window.toggle_flag("cut", "display")  # nothing displayed now
    wait(app, lambda: window.viewport.overlay_field is None)


def test_the_lens_lists_a_field_nodes_shapes_with_hide_solo_and_reorder(app, window):
    """The Lens's Shapes section: rows named by node, Hide/Solo toggles that change only the view, and a drag
    that reorders the cutters wired into a Field Boolean's B input (one undo step)."""
    from PySide6.QtWidgets import QToolButton

    window.engine.create_node("field_sphere", "dimple", {"radius": 0.1, "center": [0.4, 0, 0.7]})
    window.engine.connect("dimple", "field", "cut", "b")
    window.toggle_flag("cut", "display")
    wait(app, lambda: window.viewport.overlay_field is not None)
    window.pick_node("cut")
    wait(app, lambda: getattr(window, "shape_list", None) is not None and window.shape_list.node == "cut")
    sl = window.shape_list
    assert sl.order() == ["hull", "port", "dimple"]
    assert [sl.rows[n]["adds"] for n in sl.order()] == [True, False, False]
    hide = sl.itemWidget(sl.item(1)).findChild(QToolButton, "shapeHide")
    hide.setChecked(True)
    wait(app, lambda: "port" not in window.viewport.overlay_field.field.shapes())
    assert "port" in window.engine.field("cut").shapes()  # view only
    window.set_shape_view("cut", hidden=set())
    window.reorder_shapes("cut", ["dimple", "port"])
    wait(app, lambda: [x["name"] for x in window.engine.field_shapes("cut")["shapes"]] == ["hull", "dimple", "port"])


def test_the_draw_cut_tool_drags_a_box_out_and_cuts_it(app, window):
    """F4b: Draw Cut, box mode cut: drag corner to corner on the top face; the outline and its size show while
    dragging, the cut is live after release, and a click confirms it (one command)."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    window.toggle_flag("cut", "display")
    wait(app, lambda: window.viewport.overlay_field is not None)
    v = window.viewport
    v.camera.target = [0.0, 0.0, 0.5]
    v.camera.yaw, v.camera.pitch, v.camera.distance = 0.6, 1.2, 3.0
    window.set_draw_cut(shape="box", mode="cut", depth=0.03, grid=0.01)
    assert v.tool == "field" and v.field_kind == "draw"
    n = len(window.engine.scene.graph["nodes"])
    c = QPoint(v.width() // 2 + 60, v.height() // 2)
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, c)
    QTest.mouseMove(v, c + QPoint(40, 30))
    assert v.field_preview is not None and len(v.field_preview) == 4
    assert "Cut box" in window.status_left.text() and "30.0 mm deep" in window.status_left.text()
    assert v.field_label[0].startswith("Cut box\n")
    v.grab()  # the tag paints without error
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, c + QPoint(40, 30))
    assert window.cut_mode.cut is not None and len(window.engine.scene.graph["nodes"]) == n
    QTest.mouseClick(v, Qt.LeftButton, Qt.NoModifier, c + QPoint(40, 30))
    assert v.field_preview is None and v.field_label is None and window.cut_mode.cut is None
    wait(app, lambda: len(window.engine.scene.graph["nodes"]) == n + 1)  # the outline, cut by "cut" itself
    new = (set(window.engine.scene.graph["nodes"]) - {"hull", "port", "cut", "hull_mesh"}).pop()
    assert window.engine.get_node(new)["type"] == "field_outline"


def test_the_plug_tool_drops_a_handle_where_you_click(app, window):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    window.toggle_flag("cut", "display")
    wait(app, lambda: window.viewport.overlay_field is not None)
    v = window.viewport
    v.camera.target = [0.0, 0.0, 0.5]
    v.camera.yaw, v.camera.pitch, v.camera.distance = 0.6, 1.2, 3.0
    window.set_plug_tool("handle", size=0.08)
    n = len(window.engine.scene.graph["nodes"])
    c = QPoint(v.width() // 2 + 60, v.height() // 2)
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, c)
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, c)
    wait(app, lambda: len(window.engine.scene.graph["nodes"]) == n + 4)  # a bar, two posts, their union
    # the node editor shows the new nodes (the UI monkey found it stale after a plug, seed 35717)
    wait(app, lambda: set(window.node_view.items_by_id) == set(window.engine.scene.graph["nodes"]))
    window.repeat_displayed_field("mirror")
    wait(app, lambda: any(x["type"] == "field_mirror" for x in window.engine.scene.graph["nodes"].values()))
    wait(app, lambda: set(window.node_view.items_by_id) == set(window.engine.scene.graph["nodes"]))


def test_the_panel_line_tool_cuts_along_a_drag(app, window):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    window.toggle_flag("cut", "display")
    wait(app, lambda: window.viewport.overlay_field is not None)
    v = window.viewport
    v.camera.target = [0.0, 0.0, 0.5]
    v.camera.yaw, v.camera.pitch, v.camera.distance = 0.6, 1.2, 3.0
    window.set_field_tool("panel")
    c = QPoint(v.width() // 2 + 60, v.height() // 2)
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, c)
    for k in range(1, 5):
        QTest.mouseMove(v, c + QPoint(5 * k, -15 * k))  # up the screen: back across the top face
    assert v.field_label[0].startswith("Panel line\nL ") and not v.field_label[0].startswith("Panel line\nL 0.0")
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, c + QPoint(20, -60))
    wait(app, lambda: any(x["type"] == "field_groove" for x in window.engine.scene.graph["nodes"].values()))


def test_the_bevel_tools_switch_between_round_and_chamfer(app, window):
    """The Bevel profile (palette "Bevel profile: …", C while a bevel tool is on) reaches the command: a
    chamfer drag on a lone box's edge chamfers just that edge, where a round one rounds all the box's corners."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    window.toggle_flag("hull", "display")  # the box alone, so the edge under the cursor is the box's own
    wait(app, lambda: window.viewport.overlay_field is not None)
    v = window.viewport
    assert window.field_tool_settings["bevel_mode"] == "round"
    window.set_field_tool("bevel")
    QTest.keyClick(v, Qt.Key_C)
    assert window.field_tool_settings["bevel_mode"] == "chamfer" and v.field_kind == "bevel"
    assert any(en.title == "Bevel profile: chamfer" for en in window.palette_entries())
    sent = []
    window.send_args = lambda cmd, args: sent.append((cmd, args))
    fd = {"node": "hull", "origin": [0.5, -3.0, 0.69], "direction": [0.0, 1.0, 0.0], "amount": 0.02}
    window._field_gesture_preview("bevel", fd)  # a lone box's edge: shows it will chamfer just that edge
    assert v.field_label is not None and "chamfer" in v.field_label[0]
    window._field_gesture("bevel", fd)
    assert sent[-1][0] == "field_bevel" and sent[-1][1]["mode"] == "chamfer"
    window.set_field_tool("edgebevel")
    window._field_gesture("edgebevel", fd)
    assert sent[-1][0] == "field_bevel_edge" and sent[-1][1]["mode"] == "chamfer"
    QTest.keyClick(v, Qt.Key_C)
    assert window.field_tool_settings["bevel_mode"] == "round" and v.field_kind == "edgebevel"
    window.set_bevel_mode("smooth")  # smooth blends seams only, so Bevel Edge hands over to Bevel
    assert v.field_kind == "bevel"
    with pytest.raises(ValueError):
        window.set_bevel_mode("wavy")


def test_a_click_takes_the_nearest_mesh_whichever_object_is_displayed(app):
    """The displayed object's mesh used to win over a mesh in front of it (code review of PR 707, 2026-12-24)."""
    from types import SimpleNamespace

    import numpy as np

    from orrunfx.app.viewport import ViewportControls

    def sheet(z, label, shapes=None):
        pts = np.array([[-1.0, -1.0, z], [3.0, -1.0, z], [-1.0, 3.0, z]])
        return SimpleNamespace(points=pts, tris=np.array([[0, 1, 2]]), label=label, tri_shape=shapes, copies=None)

    o, down = np.array([0.0, 0.0, 5.0]), np.array([0.0, 0.0, -1.0])

    def at(displayed, other, near=None, locked=()):
        v = SimpleNamespace(overlay_display=displayed, overlay_effects=(other,), overlay_field=None,
                            _node_locks=lambda skip: lambda node: node in skip)
        return ViewportControls._mesh_at(v, o, down, near, locked)

    low, high = sheet(0.0, "hull_mesh", ["hull"]), sheet(2.0, "cube")
    assert at(low, high) == ("cube", 3.0)  # in front of the displayed one
    assert at(sheet(3.0, "hull_mesh", ["hull"]), high) == ("hull", 2.0)  # the displayed one in front: the shape in it
    assert at(low, high, locked=("cube",)) == ("hull", 5.0)  # a locked one lets the click through
    assert at(low, high, near=1.0) == (None, 1.0)  # a scene object is nearer than both
    assert at(sheet(3.0, "hull_mesh", ["bounds"]), high) == ("hull_mesh", 2.0)  # no shape is named: the whole object
