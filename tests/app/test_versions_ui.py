# SPDX-License-Identifier: GPL-3.0-or-later
"""An older node version shows a v1 badge and an Upgrade button; upgrading is one undoable edit."""

import os
import sys
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QToolButton  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.core import nodegraph as G  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent.parent / "core"))
from test_versions import _add_v2, scale_v2  # noqa: E402, F401


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=60):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "timed out"
        app.processEvents()
        time.sleep(0.01)


def test_outdated_node_badge_and_upgrade_button(app, scale_v2, tmp_path):  # noqa: F811
    name, _ = scale_v2
    e = Engine()
    e.create_node("grid", "g", {})
    e.create_node(name, "s", {"amount": 2.0})
    e.connect("g", "geometry", "s", "geometry")
    _add_v2(name)
    w = MainWindow(engine=e, end_frame=24)
    w.resize(1400, 900)
    w.show()
    w._refresh_scene()
    app.processEvents()
    item = w.node_view.items_by_id["s"]
    assert item.outdated and "version 2 is" in item.toolTip()
    w.node_view.select_node("s")
    w._on_graph_node("s")
    w.toggle_drawer("Lens", True)
    app.processEvents()
    buttons = [b for b in w.params.findChildren(QToolButton) if b.objectName() == "upgradeButton" and b.isVisible()]
    assert len(buttons) == 1 and buttons[0].text() == "Upgrade to 2"
    w.grab()
    buttons[0].click()
    wait(app, lambda: not w.busy)
    assert e.get_node("s")["version"] == 2 and e.get_node("s")["params"] == {"factor": 4.0}
    app.processEvents()
    assert not w.node_view.items_by_id["s"].outdated
    w.undo()
    wait(app, lambda: not w.busy)
    assert e.get_node("s")["version"] == 1
    w.close()
    assert G.NODE_TYPES[name].version == 2
