# SPDX-License-Identifier: GPL-3.0-or-later
"""The network layer in the window (node networks N3): a subnet made from the Graph, new nodes landing inside
it, its Lens with promoted settings, an asset edited in place, and the Graph's full view in the Stage."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QLabel, QPushButton  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.core import nets as N  # noqa: E402
from orrunfx.core import nodegraph as G  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=60):
    wait_until(cond, timeout, pump=app.processEvents)


def test_subnets_lens_and_full_view_in_the_stage(app, tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_ASSET_DIR", str(tmp_path / "lib"))
    before = set(G.NODE_VERSIONS)
    e = Engine()
    e.create_node("grid", "g", {}, pos=[0.0, 0.0])
    e.create_node("scatter", "sc", {"count": 30}, pos=[150.0, 0.0])
    e.connect("g", "geometry", "sc", "geometry")
    e.create_node("transform_geometry", "lift", {"translate": [0, 0, 1]}, pos=[300.0, 0.0])
    e.connect("sc", "geometry", "lift", "geometry")
    e.set_node_flag("lift", "display")
    w = MainWindow(engine=e, end_frame=24, layout="stage")
    try:
        w.show()
        w.resize(1366, 768)
        w._refresh_scene()
        w.toggle_drawer("Graph", True)
        app.processEvents()
        v = w.node_view
        # Shift+C on two nodes: a subnet in their place
        v.collapseRequested.emit(["sc", "lift"])
        wait(app, lambda: "subnet" in v.items_by_id)
        assert set(v.items_by_id) == {"g", "subnet"}
        # inside it, nodes from the app land there; the drawer caption says where you are
        v.enter("subnet")
        assert w.engine.view_net == "subnet"
        w.add_node("grid", [100, 200])
        wait(app, lambda: len(N.members(w.engine.scene.graph, "subnet")) == 3)
        w._stage_sync()
        assert "SUBNET" in w.stage.drawers["Graph"].caption.text()
        # promote a setting (as a drop from the Lens does) and see it in the subnet's Lens
        v.promoteRequested.emit("subnet", "sc.count")
        wait(app, lambda: N.nets(w.engine.scene.graph)["subnet"].get("params"))
        v.go_up()
        assert w.engine.view_net is None
        v.select_node("subnet")
        w._on_graph_node("subnet")
        lens = w.params_layout.parentWidget()
        assert any(lab.text().startswith("Count") for lab in lens.findChildren(QLabel))
        assert any(b.objectName() == "subnetUnpack" for b in lens.findChildren(QPushButton))
        # the full view: the Graph fills the stage, the shot in an inset; again (or closing it) goes back
        small = w.stage.slots()["Graph"]
        w.toggle_graph_full()
        slots = w.stage.slots()
        big, lens_r = slots["Graph"], slots.get("Lens")
        assert v.full_view and big.height() > small.height() * 2
        # full view fills the view between the two Ls, up to an open right drawer (the Lens), never under it
        assert big.left() == w.stage.left_x() and big.top() == w.stage.top_y()
        assert big.right() < lens_r.left() if lens_r is not None else big.right() >= small.right() - 20
        w.toggle_maximize(w.node_dock)  # Ctrl+Space over the Graph
        assert not v.full_view
        w.toggle_graph_full(True)
        w.toggle_drawer("Graph", False)
        assert not v.full_view and not w.stage.full
        # an asset: look inside, open it in place, save the next version
        w.toggle_drawer("Graph", True)
        v.enter(None)
        w._graph_edit("explode_subnet", net="subnet")
        wait(app, lambda: "subnet" not in N.nets(w.engine.scene.graph))
        w.package_asset(["sc", "lift"], name="Lifted")
        wait(app, lambda: "lifted" in w.engine.scene.graph["nodes"])
        wait(app, lambda: "lifted" in v.items_by_id)
        assert v.dive("lifted") and v.asset_look is not None
        w.edit_asset_in_place("lifted")
        wait(app, lambda: v.current_net == "lifted")
        v.finishAssetRequested.emit("lifted", True)
        wait(app, lambda: w.engine.scene.graph["nodes"].get("lifted", {}).get("version") == 2)
        wait(app, lambda: v.current_net is None)
    finally:
        w.close()
        for t in set(G.NODE_VERSIONS) - before:
            G.NODE_VERSIONS.pop(t, None)
            G.NODE_TYPES.pop(t, None)
