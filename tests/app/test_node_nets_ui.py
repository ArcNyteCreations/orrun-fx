# SPDX-License-Identifier: GPL-3.0-or-later
"""The network layer in the node editor (node networks N3): levels, path bar, rails, wires across a subnet's
edge, assets looked into and edited in place, help cards, the full view's shot inset, settings dragged on."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QMimeData, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QDropEvent, QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QGraphicsItem  # noqa: E402

from orrunfx.app import node_nets as NN  # noqa: E402
from orrunfx.app.node_editor import NodeView  # noqa: E402
from orrunfx.core import nets as N  # noqa: E402
from orrunfx.core import nodegraph as G  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_ASSET_DIR", str(tmp_path / "lib"))
    before = set(G.NODE_VERSIONS)
    yield
    for t in set(G.NODE_VERSIONS) - before:
        G.NODE_VERSIONS.pop(t, None)
        G.NODE_TYPES.pop(t, None)


@pytest.fixture
def engine():
    e = Engine()
    e.create_node("grid", "g", {}, pos=[0.0, 0.0])
    e.create_node("scatter", "sc", {"count": 40}, pos=[150.0, 0.0])
    e.connect("g", "geometry", "sc", "geometry")
    e.create_node("transform_geometry", "lift", {"translate": [0, 0, 1]}, pos=[300.0, 0.0])
    e.connect("sc", "geometry", "lift", "geometry")
    e.create_node("blast", "after", {"group": "0-3"}, pos=[450.0, 0.0])
    e.connect("lift", "geometry", "after", "geometry")
    e.set_node_flag("after", "display")
    e.create_subnet(["sc", "lift"], "Lifted points")
    return e


@pytest.fixture
def view(app, engine):
    v = NodeView()
    v.node_types = engine.describe_node_types()
    v.info_provider = engine.node_info
    v.preview_provider = engine.geometry
    v.asset_provider = engine.look_inside_asset
    v.help_provider = engine.node_help
    v.resize(1200, 700)
    v.show()
    v.set_graph(engine.describe_graph())
    v.set_status(engine.node_status()["nodes"])
    app.processEvents()
    yield v
    v.close()


def refresh(v, e):
    v.set_graph(e.describe_graph())
    v.set_status(e.node_status()["nodes"])


def paint(v) -> QImage:
    """Draw the view as it shows (the path bar, card and inset are drawn in paint, like on screen)."""
    return v.viewport().grab().toImage()


def test_top_level_shows_the_subnet_as_one_node(view):
    assert set(view.items_by_id) == {"g", "after", "lifted_points"}
    sub = view.items_by_id["lifted_points"].node
    assert sub["subnet"] and sub["socket_labels"] == {"sc.geometry": "geometry", "lift.geometry": "geometry"}
    assert view.items_by_id["lifted_points"].status.get("counts")  # counts from the node its output comes from
    assert not view._bar_shown()  # at the top of a drawer: no path bar in the way


def test_enter_and_up(view):
    levels = []
    view.levelChanged.connect(levels.append)
    view.select_node("lifted_points")
    QTest.keyClick(view, Qt.Key_Return)
    assert view.current_net == "lifted_points" and levels == ["lifted_points"]
    assert set(view.items_by_id) == {"sc", "lift", N.IN, N.OUT}
    assert [c["label"] for c in view.path()] == ["Scene", "Lifted points"]
    rail = view.items_by_id[N.IN]
    assert not (QGraphicsItem.flags(rail) & QGraphicsItem.ItemIsMovable)  # the rails stay where the view puts them
    paint(view)
    assert view._bar_hits, "the path bar is drawn inside a subnet"
    crumb = next(r for r, a in view._bar_hits if a == ("crumb", None))
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier, crumb.center().toPoint())
    assert view.current_net is None and levels[-1] is None
    view.enter("lifted_points")
    QTest.keyClick(view, Qt.Key_U)
    assert view.current_net is None and view.selected_nodes() == ["lifted_points"]


def test_wires_across_the_edge_are_the_real_ones(view, engine):
    links = []
    view.linkAdded.connect(lambda *a: links.append(a))
    sub, g = view.items_by_id["lifted_points"], view.items_by_id["g"]
    view._link(g, "geometry", sub, "sc.geometry")
    assert links[-1] == ("g", "geometry", "sc", "geometry")
    menu = view._subnet_drop_menu(g, "geometry", sub, "geometry")
    texts = [a.text() for a in menu.actions() if a.text()]
    assert any(t.startswith("Scatter") or "sc" in t or "geometry" in t for t in texts)
    view.enter("lifted_points")
    rail_in, sc = view.items_by_id[N.IN], view.items_by_id["sc"]
    view._link(rail_in, "g.geometry", sc, "geometry")
    assert links[-1] == ("g", "geometry", "sc", "geometry")
    asked = []
    view.request = lambda name, args: asked.append((name, args))  # onto the subnet's output: what took it outside takes this
    view._link(sc, "geometry", view.items_by_id[N.OUT], "lift.geometry")
    assert asked == [("set_subnet_output", {"net": "lifted_points", "output": "lift.geometry", "source": "sc", "socket": "geometry"})]
    edge = next(e for e in view.edges if e.a.node["id"] == N.IN)
    edge.setSelected(True)
    assert {k: view.selected_link()[k] for k in ("from", "out", "to", "in")} == {"from": "g", "out": "geometry", "to": "sc",
                                                                         "in": "geometry"}


def test_new_level_after_undo_climbs_out(view, engine):
    view.enter("lifted_points")
    engine.explode_subnet("lifted_points")
    refresh(view, engine)
    assert view.current_net is None and "sc" in view.items_by_id


def test_help_card(view, app):
    card = view.show_help("g")
    assert card["type"] == "grid" and card["example"]["reads"]
    img = paint(view)
    assert view._help_hits and not img.isNull()
    asked = []
    view.exampleRequested.connect(lambda t, pos: asked.append((t, pos)))
    button = next(r for r, a in view._help_hits if a == ("button", "example"))
    QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier, button.center().toPoint())
    assert asked and asked[0][0] == "grid" and view._help is None
    assert view.show_help("lifted_points")["category"] == "subnet"
    QTest.keyClick(view, Qt.Key_Escape)
    assert view._help is None


def test_look_inside_an_asset_then_edit_it(view, engine, app):
    engine.explode_subnet("lifted_points")
    a = engine.create_asset(["sc", "lift"], "Lifted scatter", save=False)["node"]
    refresh(view, engine)
    assert view.dive(a)
    assert {n for n in view.items_by_id} == {"sc", "lift"} and view.path()[-1]["label"].endswith("read only")
    paint(view)
    assert ("button", "edit") in [act for _r, act in view._bar_hits]
    asked = []
    view.editAssetRequested.connect(asked.append)
    QTest.keyClick(view, Qt.Key_E)
    assert asked == [a]
    view.pending_net = a  # what MainWindow.edit_asset_in_place does before the command
    engine.edit_asset(a)
    view.asset_look = None
    refresh(view, engine)
    app.processEvents()
    assert view.current_net == a and "sc" in view.items_by_id
    paint(view)
    keys = [act for _r, act in view._bar_hits]
    assert ("button", "save") in keys and ("button", "putback") in keys
    engine.finish_asset_edit(a)
    refresh(view, engine)
    assert view.current_net is None and engine.scene.graph["nodes"][a]["version"] == 2


def test_full_view_inset_follows_the_display_flag(view, app):
    view.set_full_view(True)
    assert view._bar_shown()
    wait_until(lambda: view._inset_img is not None, 20, pump=app.processEvents)
    img = paint(view)
    assert not img.isNull()
    view.set_full_view(False)


def test_drag_a_setting_onto_a_subnet_promotes_it(view, app):
    got = []
    view.promoteRequested.connect(lambda net, p: got.append((net, p)))
    md = QMimeData()
    md.setData(NN.PARAM_MIME, b"sc.count")
    item = view.items_by_id["lifted_points"]
    at = view.mapFromScene(item.sceneBoundingRect().center())
    ev = QDropEvent(QPointF(at), Qt.CopyAction, md, Qt.LeftButton, Qt.NoModifier)
    view.dropEvent(ev)
    assert got == [("lifted_points", "sc.count")]


def test_collapse_key(view):
    got = []
    view.collapseRequested.connect(got.append)
    view.select_node("g")
    QTest.keyClick(view, Qt.Key_C, Qt.ShiftModifier)
    QTest.keyClick(view, Qt.Key_G, Qt.ControlModifier)
    assert got == [["g"], ["g"]]
