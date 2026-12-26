# SPDX-License-Identifier: GPL-3.0-or-later
"""Simulate > Effect Where Things Hit."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402


def test_the_menu_throws_sparks_where_the_selected_thing_hits():
    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=12)
    settle = lambda: wait_until(lambda: not w.busy, 60, pump=app.processEvents)  # noqa: E731
    try:
        w.show()
        w.autocook_btn.setChecked(False)
        w.act_find_hits.trigger()  # nothing there yet: said so
        w.send("create_object", kind="animated_box", name="sword", half_extents=[0.02, 0.005, 0.5], keys=[{"time": 0, "position": [0, -1, 1]}, {"time": 0.25, "position": [0, 1, 1]}])
        w.send("create_object", kind="animated_box", name="post", half_extents=[0.05, 0.05, 1.0], keys=[{"time": 0, "position": [0, 0, 1]}])
        settle()
        w.select("sword")
        next(a for a in w.hits_menu.actions() if a.text() == "Sparks").trigger()
        settle()
        nodes = w.engine.scene.graph["nodes"]
        (k,) = [k for k, n in nodes.items() if n["type"] == "hits"]
        assert nodes[k]["params"]["of"] == "sword" and '"b":"post"' in nodes[k]["params"]["found"]
        was = nodes[k]["params"]["found"]
        w.act_find_hits.trigger()
        settle()
        assert w.engine.scene.graph["nodes"][k]["params"]["found"] == was
    finally:
        w.close()
