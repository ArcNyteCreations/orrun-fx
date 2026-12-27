# SPDX-License-Identifier: GPL-3.0-or-later
"""Packaging nodes as an asset from the node editor, adding it from the Add menu, and unpacking it."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.core import nodegraph as G  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=60):
    wait_until(cond, timeout, pump=app.processEvents)


def package_rows(w, node):
    v = w.node_view
    m = w.menus.node(v, v.items_by_id[node], False)
    return [b.text() for a in m.actions() if a.text() == "Package" for b in a.menu().actions()]


def test_package_add_and_unpack(app, tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_ASSET_DIR", str(tmp_path))
    e = Engine()
    e.create_node("grid", "g", {})
    e.create_node("transform_geometry", "lift", {"translate": [0, 0, 1]})
    e.connect("g", "geometry", "lift", "geometry")
    w = MainWindow(engine=e, end_frame=24)
    w.resize(1400, 900)
    w.show()
    w._refresh_scene()
    app.processEvents()
    w.node_view.select_node("lift")
    assert "Save as an Asset…" in package_rows(w, "lift")
    w.package_asset(["lift"])  # the dialog never blocks
    dlg = w.asset_dialog
    assert dlg.isVisible()
    dlg.edit.setText("Lift up")
    dlg.accept()
    wait(app, lambda: not w.busy)
    nodes = e.scene.graph["nodes"]
    asset = next(k for k, n in nodes.items() if n["type"] == "asset.lift_up")
    assert "asset.lift_up" in w.node_view.node_types
    m = w.node_view.add_menu()
    assert "Lift up" in [b.text() for a in m.actions() if a.menu() is not None for b in a.menu().actions()]
    assert (tmp_path / "lift_up-v1.orrunasset").is_file()
    w.node_view.select_node(asset)
    assert "Unpack Asset" in package_rows(w, asset)
    w.node_view.unpackRequested.emit(asset)
    wait(app, lambda: not w.busy)
    assert "lift" in e.scene.graph["nodes"] and asset not in e.scene.graph["nodes"]
    w.close()
    G.NODE_VERSIONS.pop("asset.lift_up", None)
    G.NODE_TYPES.pop("asset.lift_up", None)
