# SPDX-License-Identifier: GPL-3.0-or-later
"""Editing a network quickly in the node editor (node networks N2): copy, paste, duplicate, insert on a wire, a
wire dropped on empty space, reroute dots, network boxes, sticky notes, swap, align and red broken nodes."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app import node_decor as D  # noqa: E402
from orrunfx.app.node_editor import NodeView, to_view  # noqa: E402
from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.render import node_look as L  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setenv("ORRUNFX_NODE_CACHE", "0")
    e = Engine()
    e.keep_broken_edits = True  # as the app runs it
    e.new_scene(preset="fluid_tank_gate", spacing=0.1)
    e.create_node("grid", "g", {}, pos=[0.0, 400.0])
    e.create_node("transform_geometry", "t", {}, pos=[300.0, 400.0])
    e.connect("g", "geometry", "t", "geometry")
    return e


@pytest.fixture
def view(app, engine):
    v = NodeView()
    v.node_types = engine.describe_node_types()
    v.clip_provider = engine.copy_nodes
    v.done = []

    def run(command, args):  # what the window does: run the command, then redraw from the engine
        try:
            v.done.append((command, getattr(engine, command)(**args)))
        except CommandError as e:
            v.done.append((command, e))
        QTimer.singleShot(0, refresh)  # the window redraws after the worker answers, never inside a press

    def refresh():
        v.set_graph(engine.describe_graph())
        v.set_status(engine.node_status()["nodes"])

    v.editRequested.connect(run)
    v.nodesMoved.connect(lambda pos: run("set_node_layout", {"positions": pos}))
    v.resize(1200, 700)
    v.show()
    v.set_graph(engine.describe_graph())
    app.processEvents()
    yield v
    for _ in range(3):  # redraws still queued by the test's last action
        QApplication.processEvents()
    v.close()


def settle():
    for _ in range(3):
        QApplication.processEvents()


def links(e):
    return {(x["from"], x["out"], x["to"], x["in"]) for x in e.scene.graph["links"]}


def at_node(v, k):
    return v.mapFromScene(v.items_by_id[k].sceneBoundingRect().center())


def select(v, *ids):
    v.scene().clearSelection()
    for k in ids:
        v.items_by_id[k].setSelected(True)


def test_copy_paste_duplicate_and_cut_are_one_step_each(view, engine):
    select(view, "g", "t")
    steps = len(engine.get_history()["undo"])
    view.setFocus()
    QTest.keyClick(view, Qt.Key_C, Qt.ControlModifier)
    settle()
    QTest.mouseMove(view.viewport(), QPoint(900, 500))
    QTest.keyClick(view, Qt.Key_V, Qt.ControlModifier)
    settle()
    pasted = view.done[-1][1]["pasted"]
    assert set(pasted) == {"g", "t"} and (pasted["g"], "geometry", pasted["t"], "geometry") in links(engine)
    select(view, "g")
    QTest.keyClick(view, Qt.Key_D, Qt.ShiftModifier)
    settle()
    assert view.done[-1][0] == "paste_nodes"
    assert len(engine.get_history()["undo"]) == steps + 2
    select(view, pasted["g"], pasted["t"])
    QTest.keyClick(view, Qt.Key_X, Qt.ControlModifier)
    settle()
    assert pasted["g"] not in engine.scene.graph["nodes"] and len(engine.get_history()["undo"]) == steps + 3
    assert view.clipboard_nodes()["nodes"].keys() == {pasted["g"], pasted["t"]}


def test_shift_click_adds_a_node_and_takes_it_away(view, engine):
    a, b = list(view.items_by_id.values())[:2]
    at = [view.mapFromScene(i.sceneBoundingRect().center().x(), i.sceneBoundingRect().top() + 14.0) for i in (a, b)]
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier, at[0])
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.ShiftModifier, at[1])
    assert set(view.selected_nodes()) == {a.node["id"], b.node["id"]}
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.ShiftModifier, at[1])
    assert view.selected_nodes() == [a.node["id"]]


def test_a_double_click_on_a_number_takes_all_of_it(view, engine):
    item, prm = next((i, p[0]) for i in view.items_by_id.values() for p in i.lay.params)
    ed = view.start_typing(item, prm)
    ed.setText("0.250")
    ed.deselect()
    QTest.mouseDClick(ed, Qt.LeftButton, Qt.NoModifier, ed.rect().center())
    QTest.mouseRelease(ed, Qt.LeftButton)
    assert ed.selectedText() == "0.250"
    view._end_typing(commit=False)


def test_a_node_dropped_on_a_wire_goes_onto_it(view, engine):
    engine.create_node("attribute_delete", "ad", {}, pos=[150.0, 700.0])
    view.set_graph(engine.describe_graph())
    edge = next(x for x in view.edges if x.edge["from"] == "g")
    mid = view.mapFromScene(edge.path().pointAtPercent(0.5))
    item = view.items_by_id["ad"]
    start = at_node(view, "ad")
    QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, start)
    for i in range(1, 9):  # drag the node's middle onto the wire's middle
        QTest.mouseMove(view.viewport(), start + (mid - start) * i / 8)
    assert edge.hint and view._insert_hint is edge
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, mid)
    settle()
    assert ("g", "geometry", "ad", "geometry") in links(engine) and ("ad", "geometry", "t", "geometry") in links(engine)
    assert ("g", "geometry", "t", "geometry") not in links(engine) and item is not None


def every_row(menu) -> list:
    """The menu's rows and those of the menus inside it, however deep."""
    return [r for a in menu.actions() for r in (every_row(a.menu()) if a.menu() else [a])]


def test_a_wire_dropped_on_empty_space_offers_only_nodes_that_take_it(view, engine):
    out = view.items_by_id["t"].socket_pos("geometry", False)
    p0 = view.mapFromScene(out)
    QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, p0)
    QTest.mouseMove(view.viewport(), p0 + QPoint(150, 120))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, p0 + QPoint(150, 120))
    settle()
    m = view._wire_menu
    labels = [a.text() for a in m.actions() if a.isVisible() and not a.menu()]
    rows = every_row(m)
    names = {a.text() for a in rows}
    assert "Delete Geometry" in names and "Grid" not in names and "Fluid Solver" not in names  # takes geometry only
    assert not any("Paste" in t for t in labels)
    blast = next(a for a in rows if a.text() == "Delete Geometry")
    m.close()
    blast.trigger()
    settle()
    new = view.done[-1][1]["node"]["id"]
    assert ("t", "geometry", new, "geometry") in links(engine)


def test_reroute_dots_add_move_and_remove(view, engine):
    edge = next(x for x in view.edges if x.edge["from"] == "g")
    pt = edge.path().pointAtPercent(0.5)
    edge.add_dot(pt + QPointF(0, 60))
    settle()
    edge = next(x for x in view.edges if x.edge["from"] == "g")
    assert len(edge.dots) == 1 and edge.path().length() > 0
    d = edge.dots[0]
    p = view.mapFromScene(d.scenePos())
    QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, p)
    QTest.mouseMove(view.viewport(), p + QPoint(30, 40))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, p + QPoint(30, 40))
    settle()
    via = next(x for x in engine.scene.graph["links"] if x["from"] == "g")["via"]
    assert view.done[-1][0] == "move_network_items" and via[0][1] > pt.y() / L.SPREAD[1]
    edge = next(x for x in view.edges if x.edge["from"] == "g")
    edge.dots[0].setSelected(True)
    assert view.delete_selected_decor()
    assert "via" not in next(x for x in engine.scene.graph["links"] if x["from"] == "g")


def test_network_box_holds_moves_folds_and_renames(view, engine):
    select(view, "g", "t")
    view.setFocus()
    QTest.keyClick(view, Qt.Key_O, Qt.ShiftModifier)
    settle()
    box = engine.scene.graph["boxes"][0]
    assert box["nodes"] == ["g", "t"]
    item = view.boxes[box["id"]]
    assert item.frame().contains(view.items_by_id["g"].sceneBoundingRect())
    QApplication.processEvents()  # the name field opens on the new box
    ed = view._typing
    assert ed is not None and ed.objectName() == "nodeBoxName"
    ed.setText("Wall")
    QTest.keyClick(ed, Qt.Key_Return)
    settle()
    assert engine.scene.graph["boxes"][0]["title"] == "Wall"
    # drag the box by its name: what it holds moves with it, one step
    item = view.boxes[box["id"]]
    g0 = engine.scene.graph["nodes"]["g"]["pos"]
    tab = view.mapFromScene(item.mapToScene(item.tab_rect().center() - QPointF(30, 0)))
    QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, tab)
    QTest.mouseMove(view.viewport(), tab + QPoint(60, 50))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, tab + QPoint(60, 50))
    settle()
    g1 = engine.scene.graph["nodes"]["g"]["pos"]
    assert view.done[-1][0] == "move_network_items" and g1[0] > g0[0] and g1[1] > g0[1]
    # fold: the nodes hide and the wires meet the bar
    engine.create_node("blast", "after", {}, pos=[900.0, 900.0])
    engine.connect("t", "geometry", "after", "geometry")
    view.set_graph(engine.describe_graph())
    item = view.boxes[box["id"]]
    fold = view.mapFromScene(item.mapToScene(item.fold_rect().center()))
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier, fold)
    settle()
    assert engine.scene.graph["boxes"][0]["folded"]
    item = view.boxes[box["id"]]
    assert not view.items_by_id["g"].isVisible()
    out = next(x for x in view.edges if x.edge["from"] == "t")
    assert out.path().pointAtPercent(0) == item.port(False)


def test_a_node_dragged_out_of_its_box_leaves_it(view, engine):
    engine.set_network_box(title="Model", nodes=["g", "t"])
    view.set_graph(engine.describe_graph())
    start = at_node(view, "t")
    QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, start)
    QTest.mouseMove(view.viewport(), start + QPoint(200, 260))
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, start + QPoint(200, 260))
    settle()
    assert engine.scene.graph["boxes"][0]["nodes"] == ["g"]


def test_sticky_note_opens_for_writing(view, engine):
    view.setFocus()
    QTest.mouseMove(view.viewport(), QPoint(500, 300))
    QTest.keyClick(view, Qt.Key_P, Qt.ShiftModifier)
    settle()
    note = engine.scene.graph["notes"][0]
    item = view.notes[note["id"]]
    assert item.text.hasFocus()
    QTest.keyClicks(view, "Wave side is +X")  # I, A, W... are text here, not the editor's keys
    QTest.keyClick(view, Qt.Key_Escape)  # Esc (or a click elsewhere) ends writing and keeps the text
    settle()
    QApplication.processEvents()
    assert engine.scene.graph["notes"][0]["text"] == "Wave side is +X"
    assert view.notes[note["id"]].rotation() == D.NOTE_TILT


def test_swap_and_align(view, engine):
    m = view.swap_menu("t")
    blast = next(a for a in every_row(m) if a.text() == "Delete Geometry")
    blast.trigger()
    settle()
    assert engine.scene.graph["nodes"]["t"]["type"] == "blast" and ("g", "geometry", "t", "geometry") in links(engine)
    select(view, "g", "t")
    moved = view.align("row")
    assert moved["g"][1] == moved["t"][1]


def test_a_breaking_edit_is_kept_and_the_node_turns_red(view, engine):
    engine.create_node("copy_to_points", "ctp")
    r = engine.connect("ctp", "objects", "rigid_solver", "objects")
    assert r["broken"]["node"] == "ctp"
    view.set_graph(engine.describe_graph())
    view.set_status(engine.node_status()["nodes"])
    assert view.items_by_id["ctp"].status["error"]


def _ratio(a: str, b: str) -> float:
    def lum(h):
        c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_decor_text_is_readable():
    for fg, bg, need in D.DECOR_CONTRAST:
        assert _ratio(D.token(fg).name(), D.token(bg).name()) >= need, (fg, bg)


def test_editor_places_dots_on_the_wire_path():
    a, b = QPointF(0, 0), QPointF(400, 0)
    p = D.path_through([a, QPointF(200, 120), b], "curved")
    assert p.pointAtPercent(0) == a and p.pointAtPercent(1) == b
    assert any(abs(p.pointAtPercent(i / 50).y() - 120) < 2 for i in range(51))
    assert to_view([1, 1]) == QPointF(L.SPREAD[0], L.SPREAD[1])


def test_copied_nodes_on_the_clipboard_do_not_crash_the_exit():
    """Ctrl+C puts a Python-made QMimeData on the clipboard; Qt used to delete it after Python shut down and the
    process segfaulted at exit (long UI monkey runs). The copy hooks a clipboard clear for while Python still runs."""
    import subprocess
    import sys

    script = (
        "from PySide6.QtCore import QMimeData\n"
        "from PySide6.QtWidgets import QApplication\n"
        "from orrunfx.app import node_editor\n"
        "app = QApplication([])\n"
        "md = QMimeData()\n"
        "md.setText('nodes')\n"
        "QApplication.clipboard().setMimeData(md)\n"
        "node_editor._clear_clipboard_at_exit()\n"
    )
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, timeout=120)
    assert done.returncode == 0, done.stderr.decode()[-2000:]
