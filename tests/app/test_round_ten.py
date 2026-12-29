"""What the testers of round ten stumbled on in the node editor (2026-12-29)."""

from test_object_ops import add, app, settle, w  # noqa: F401
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLineEdit

from orrunfx.app.curve_editor import channel_order
from orrunfx.app.main_window import SHAPE_ROW


def _row(w, key):  # noqa: F811
    from PySide6.QtWidgets import QTreeWidgetItemIterator

    it = QTreeWidgetItemIterator(w.outliner)
    while it.value() is not None:
        if it.value().data(0, SHAPE_ROW) == key:
            return it.value()
        it += 1
    raise AssertionError(key)


def test_a_mesh_node_gets_mesh_nodes_first(app, w):  # noqa: F811
    w._graph_edit("create_node", type="box_mesh", name="g1")
    settle(app, w)
    w.node_view.select_node("g1")
    m = w.node_view.add_menu()
    e = m.findChild(QLineEdit)
    for typed, first in (("cube", "Mesh Cube"), ("copy to points", "Instance on Points"), ("displace", "Point Noise"), ("noise", "Point Noise")):
        e.setText(typed)
        assert next(a.text() for a in m.actions() if a.isVisible() and a.text()).startswith(first + " "), typed


def test_a_lit_row_goes_back_to_the_object(app, w):  # noqa: F811
    key = add(app, w, "field_box")
    w._graph_edit("create_node", type="point_noise", name="other")
    settle(app, w)
    row = _row(w, key)
    w.ops.select(key)
    end = w.selected_node
    w.node_view.select_node("other")
    w._on_graph_node("other")
    row = _row(w, key)
    w.outliner.blockSignals(True)  # the row is lit, and the node is what is picked
    w.outliner.setCurrentItem(row)
    w.outliner.blockSignals(False)
    assert w.selected_node == "other"
    at = w.outliner.visualItemRect(row).center()
    QTest.mouseClick(w.outliner.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(at))
    assert w.selected_node == end


def test_a_still_noise_has_no_clock(app, w):  # noqa: F811
    from orrunfx.core import nodegraph as G

    w._graph_edit("create_node", type="point_noise", name="n")
    settle(app, w)
    assert not G.Graph(w.engine.scene.graph).time_dependent("n")
    w._graph_edit("set_node_param", name="n", param="speed", value=1.0)
    settle(app, w)
    assert G.Graph(w.engine.scene.graph).time_dependent("n")


def test_location_comes_first():
    assert sorted(["scale.x", "rotate.x", "size", "translate.y", "translate.x"], key=channel_order) == ["translate.x", "translate.y", "rotate.x", "scale.x", "size"]


def test_the_pieces_typed_for_a_shape_made_rigid_stay(app, w):  # noqa: F811
    from PySide6.QtWidgets import QWidget

    add(app, w, "field_box")
    w.act_field_physical.trigger()
    settle(app, w)
    settle(app, w)
    name = w.engine.scene.breakables[0].name
    assert name == w.selected
    w._edit(name, "pieces", None, 8.0)  # a number field gives a float
    settle(app, w)
    assert w.engine.scene.breakables[0].pieces == 8
    assert not any(x.accessibleName() == "pieces" and x.value() == 1 for x in w.findChildren(QWidget) if hasattr(x, "value"))


def test_a_keyed_force_shows_its_value_at_this_frame_on_its_node(app, w):  # noqa: F811
    w.send("create_force", preset="wind")
    settle(app, w)
    node = next(k for k, n in w.engine.scene.graph["nodes"].items() if n["type"] == "force")
    for frame, value in ((0, 30.0), (20, 10.0)):
        w.send("set_keyframe", node=node, param="speed", frame=float(frame), value=value)
    settle(app, w)
    item = w.node_view.items_by_id[node]
    word = item.node.get("menu")
    w.slider.setValue(10)
    settle(app, w)
    assert abs(item.param_now("speed") - 20.0) < 0.01
    w.send("set_keyframe", node=node, param="speed", frame=30.0, value=5.0)
    settle(app, w)
    assert w.node_view.items_by_id[node].node.get("menu") == word  # the word under the name stays
