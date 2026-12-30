# SPDX-License-Identifier: GPL-3.0-or-later
"""Node editor: graph projection, commands, and the editor widget."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QLabel, QMenu  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.app.node_editor import NodeView, to_graph  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene(preset="fluid_tank_gate", spacing=0.1)
    return e


def test_graph_description(engine):
    engine.set_coupling("rigid", "liquid", "lagged")
    g = engine.describe_graph()
    ids = [n["id"] for n in g["nodes"]]
    assert ids == ["light", "neutral", "heavy", "water", "tank", "rigid_solver", "liquid_solver", "output"]
    coupling = [e for e in g["edges"] if "mode" in e]
    assert coupling == [{"from": "rigid_solver", "out": "coupled out", "to": "liquid_solver", "in": "coupled in",
                         "mode": "lagged", "fixed": False}]
    # the tank feeds both solvers; every object feeds its own solver
    assert {e["to"] for e in g["edges"] if e["from"] == "tank"} == {"rigid_solver", "liquid_solver"}
    pos = {n["id"]: n["pos"] for n in g["nodes"]}
    assert pos["light"][0] < pos["rigid_solver"][0] < pos["output"][0]
    heavy = next(n for n in g["nodes"] if n["id"] == "heavy")
    assert heavy["object"] == "heavy" and heavy["socket_types"] == {"objects": "objects"}


def test_water_only_graph():
    e = Engine()
    e.new_scene(preset="dam_break", spacing=0.1)
    ids = [n["id"] for n in e.describe_graph()["nodes"]]
    assert "rigid_solver" not in ids and "liquid_solver" in ids


# -- widget --------------------------------------------------------------------------------
@pytest.fixture
def view(app, engine):
    v = NodeView()
    v.resize(900, 400)
    v.set_graph(engine.describe_graph())
    v.show()
    app.processEvents()
    return v


def at(v, item, scene_pt):
    return v.mapFromScene(scene_pt)


def test_selecting_a_node_selects_its_object(view):
    got = []
    view.objectSelected.connect(got.append)
    item = view.items_by_id["heavy"]
    QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(item.pos() + item.boundingRect().center()))
    assert got[-1] == "heavy"
    view.select_object("light")  # syncing from the outliner does not echo back
    assert got[-1] == "heavy" and view.items_by_id["light"].isSelected()


def test_draw_a_coupling_wire(view, engine):
    view.set_graph(engine.describe_graph())
    added = []
    view.linkAdded.connect(lambda *a: added.append(a))
    src = view.items_by_id["liquid_solver"].socket_pos("coupled out", False)
    dst = view.items_by_id["rigid_solver"].socket_pos("coupled in", True)
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(src))
    QTest.mouseMove(view.viewport(), view.mapFromScene(dst))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(dst))
    assert added == [("liquid_solver", "coupled out", "rigid_solver", "coupled in")]


def drag(view, a, b):
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(a))
    QTest.mouseMove(view.viewport(), view.mapFromScene(b))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(b))


def test_wires_only_join_matching_sockets(view):
    msgs, added = [], []
    view.message.connect(msgs.append)
    view.linkAdded.connect(lambda *a: added.append(a))
    heavy, solver = view.items_by_id["heavy"], view.items_by_id["liquid_solver"]
    drag(view, heavy.socket_pos("objects", False), solver.socket_pos("coupled in", True))
    assert not added and "carries objects" in msgs[-1]
    drag(view, heavy.socket_pos("objects", False), solver.socket_pos("objects", True))
    assert added == [("heavy", "objects", "liquid_solver", "objects")]
    drag(view, solver.socket_pos("objects", True), heavy.socket_pos("objects", False))
    assert added[1:] == [("heavy", "objects", "liquid_solver", "objects")]  # the same wire, drawn from its other end


def test_a_wire_pulled_out_of_an_input_asks_for_a_node_that_feeds_it(view, monkeypatch):
    asked, msgs = [], []
    monkeypatch.setattr(view, "add_menu", lambda at, **k: asked.append(k) or QMenu())
    monkeypatch.setattr(QMenu, "popup", lambda *a: None)
    view.message.connect(msgs.append)
    solver = view.items_by_id["liquid_solver"]
    at = solver.socket_pos("objects", True)
    drag(view, at, at)
    assert not asked and "Drag from here to an output" in msgs[-1]
    drag(view, at, at + QPointF(-60, 260))
    assert [k["gives"] for k in asked] == ["objects"]


def test_selecting_any_node_reports_it(view):
    got = []
    view.nodeSelected.connect(got.append)
    item = view.items_by_id["rigid_solver"]
    QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=view.mapFromScene(item.pos() + QPointF(60, 10)))
    assert got[-1] == "rigid_solver" and view.selected_nodes() == ["rigid_solver"]


def test_dragging_a_node_reports_its_new_position(view):
    moved = []
    view.nodesMoved.connect(moved.append)
    item = view.items_by_id["output"]
    start = view.mapFromScene(item.pos() + item.boundingRect().center())
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), start + QPoint(40, 10))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=start + QPoint(40, 10))
    assert moved and "output" in moved[-1]


def test_any_wire_can_be_selected(view):
    edge = next(e for e in view.edges if e.edge["from"] == "heavy")
    edge.setSelected(True)
    assert view.selected_link()["to"] == "rigid_solver"


def browse(menu):
    """The Tab menu's labels as browsed: each category submenu (its count dropped), then its nodes."""
    out = []
    for a in menu.actions():
        if a.menu() is not None:
            out += [a.text(), *browse(a.menu())]
        elif a.isVisible() and a.text():
            out.append(a.text())
    return out


def test_add_menu_lists_every_node_type(view, engine):
    titles = browse(view.add_menu())
    assert "Rigid Box" in titles
    view.node_types = engine.describe_node_types()
    asked = []
    view.addRequested.connect(lambda t, pos: asked.append((t, pos)))
    menu = view.add_menu(QPointF(120, 40))
    titles = browse(menu)
    assert {t["label"] for k, t in view.node_types.items() if k in ("array", "rigid_solver", "output")} <= set(titles)

    def find(m):
        return next((hit for a in m.actions() if a.menu() is not None for hit in [next((b for b in a.menu().actions() if b.text() == "Array Objects"), None)
                     or find(a.menu())] if hit is not None), None)

    find(menu).trigger()
    spot = view.free_spot(QPointF(120, 40))
    assert asked == [("array", [round(v) for v in to_graph(spot)])]  # graph units (the editor spreads them)


def test_a_new_node_never_lands_on_another(view):
    """Judges, round 9 (Theo): a Tab-added node sat on top of an old one."""
    for it in view.items_by_id.values():
        it.setSelected(False)
    item = next(iter(view.items_by_id.values()))
    r = item.sceneBoundingRect()
    spot = view.free_spot(r.center())
    assert not any(i.sceneBoundingRect().contains(spot) for i in view.items_by_id.values())


def test_tab_menu_finds_a_node_by_typing(view, engine):
    """Judges, rounds 7-8 (Theo): Tab showed one huge list; Houdini filters as you type."""
    view.node_types = engine.describe_node_types()
    asked = []
    view.addRequested.connect(lambda t, pos: asked.append(t))
    menu = view.add_menu(QPointF(0, 0))
    menu.search.setText("rigid sol")
    shown = [a.text() for a in menu.actions() if a.isVisible() and a.text()]
    assert shown and all("Rigid Solver" in t for t in shown), shown
    assert shown[0].endswith("↵"), "the row Return picks is marked"
    assert not any(a.isVisible() for a in menu.actions() if a.menu() is not None), "categories fold away"
    menu.search.returnPressed.emit()
    assert asked == ["rigid_solver"]
    menu = view.add_menu(QPointF(0, 0))
    menu.search.setText("zzqx")
    shown = [a.text() for a in menu.actions() if a.isVisible() and a.text()]
    assert shown == ["No node matches “zzqx”"], shown


# -- window integration ----------------------------------------------------------------------
def wait(app, cond, timeout=300):
    wait_until(cond, timeout, pump=app.processEvents)


@pytest.fixture
def window(app, undrawn_water):
    w = MainWindow(end_frame=48)
    w.resize(1400, 900)
    w.show()
    w.load_preset("fluid_tank_gate", spacing=0.06)
    wait(app, lambda: w.engine.sim is not None and not w.busy and 0 in w.frames)
    yield w
    w.close()


def test_window_node_editor_edits_the_scene(app, window):
    assert len(window.node_view.items_by_id) == 8
    window.select("neutral")
    assert window.node_view.items_by_id["neutral"].isSelected()
    window.add_coupling("rigid", "liquid")
    wait(app, lambda: not window.busy)
    edge = next(e for e in window.node_view.edges if "mode" in e.edge)
    window.node_view.select_object(None)
    edge.setSelected(True)
    window.delete_selected()  # X on a selected coupling wire removes the coupling
    wait(app, lambda: not window.busy)
    assert window.engine.scene.coupling == []
    window.add_coupling("rigid", "liquid")
    wait(app, lambda: not window.busy)
    assert len(window.engine.scene.coupling) == 1
    window.add_node("liquid_body")
    wait(app, lambda: not window.busy)
    assert "water1" in window.engine.scene.object_names() and "water1" in window.node_view.items_by_id


def shown(window, cls):
    QApplication.processEvents()
    return [w for w in window.params.findChildren(cls) if w.isVisibleTo(window.params)]


def test_many_nodes_made_at_once_are_picked_once(app, window, monkeypatch):
    """Each answer built the settings of its node again: 30 nodes at once stopped the window for 1 to 2 s (ui-freezes, 2026-12-29)."""
    import time

    wait(app, lambda: not window.busy)
    picked, pick = [], window._on_graph_node
    monkeypatch.setattr(window, "_on_graph_node", lambda k: (picked.append(k), pick(k)))
    names = [f"ball{i}" for i in range(8)]
    for k in names:
        window._graph_edit("create_node", type="field_sphere", name=k)
    end = time.monotonic() + 60
    while names[-1] not in window.engine.scene.graph["nodes"] and time.monotonic() < end:
        time.sleep(0.01)  # the window is busy with something else meanwhile, so the answers wait for it
    time.sleep(0.2)
    wait(app, lambda: not window.busy)
    assert window.selected_node == names[-1] and window.node_view.selected_nodes() == [names[-1]]
    assert len(picked) <= 2 and picked[-1] == names[-1]


def test_window_builds_a_row_of_boxes_with_nodes(app, window):
    window.add_node("array", [130, 200])
    wait(app, lambda: not window.busy and "array1" in window.node_view.items_by_id)
    window.add_link("heavy", "objects", "array1", "objects")
    window.add_link("array1", "objects", "rigid_solver", "objects")
    wait(app, lambda: not window.busy and "heavy.002" in window.engine.scene.object_names())
    # selecting the Array shows its parameters; editing one recooks the row
    window.node_view.items_by_id["array1"].setSelected(True)
    assert window.selected_node == "array1" and window.selected is None
    spins = shown(window, QDoubleSpinBox)
    assert len(spins) == 4 and spins[0].decimals() == 0  # count, offset x y z
    window._edit("__node__:array1", "count", None, 2.0)
    wait(app, lambda: not window.busy and "heavy.002" not in window.engine.scene.object_names())
    assert window.engine.get_node("array1")["params"]["count"] == 2
    # a copy points back at the node that made it, and its fields are locked
    window.select("heavy.001")
    assert any("Made by node" in lab.text() for lab in shown(window, QLabel))
    spins = [s for s in shown(window, QDoubleSpinBox) if s.accessibleName() not in ("Roughness", "Metallic")]
    assert spins and not any(s.isEnabled() for s in spins), "only its look is its own"
    # X deletes the selected node; the row goes with it
    window.node_view.select_node("array1")
    window._on_graph_node("array1")
    window.delete_selected()
    wait(app, lambda: not window.busy and "array1" not in window.engine.scene.graph["nodes"])
    assert "heavy.001" not in window.engine.scene.object_names() and "heavy" in window.engine.scene.object_names()


def test_f_centres_the_selected_node(view, app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    view.resetTransform()
    view.scale(1.5, 1.5)
    item = view.items_by_id["output"]
    item.setSelected(True)
    view.centerOn(view.items_by_id["light"])
    QTest.keyClick(view, Qt.Key_F)
    app.processEvents()
    shown = view.mapToScene(view.viewport().rect()).boundingRect()
    assert shown.contains(item.sceneBoundingRect().center())
    assert abs(shown.center().x() - item.sceneBoundingRect().center().x()) < 60


def test_adding_a_node_in_view_does_not_move_the_view(view, engine, app):
    before = view.transform().m11()
    g = engine.describe_graph()
    view.set_graph(g)
    app.processEvents()
    assert view.transform().m11() == before


def test_framing_keeps_node_words_readable(app):
    """Framing a big graph stops at MIN_FRAME (at 75 % node words were 7-9 px) and centres the selected node."""
    e = Engine()
    for i in range(12):
        e.create_node("grid", f"g{i}", {"size": [2, 2, 0], "rows": 4, "columns": 4})
    e.set_node_layout({f"g{i}": [i * 400.0, 0.0] for i in range(12)})
    v = NodeView()
    v.resize(400, 300)
    v.set_graph(e.describe_graph())
    v.show()
    app.processEvents()
    v.select_node("g11")
    v.frame_all()
    assert abs(v.transform().m11() - v.MIN_FRAME) < 1e-6
    centre = v.mapToScene(v.viewport().rect().center())
    assert v.items_by_id["g11"].sceneBoundingRect().adjusted(-60, -60, 60, 60).contains(centre)


def test_a_wire_to_a_port_that_went_is_hidden_not_an_error(view):
    """A subnet that loses a port is laid out again before its old wires are dropped: that wire must not raise
    (the UI monkey found this: KeyError in socket_pos, then the node view drifted from the engine)."""
    wire = next(e for e in view.edges if e.edge["to"] == "liquid_solver")
    wire.edge = {**wire.edge, "in": "a port that is gone"}
    wire.update_path()
    assert not wire.isVisible()
