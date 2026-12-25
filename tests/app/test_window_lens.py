# SPDX-License-Identifier: GPL-3.0-or-later
"""The Lens of a window that stands in the scene (app/subnet_lens.py)."""

import copy
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from orrunfx.app import subnet_lens  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.core import nets  # noqa: E402


def test_the_parts_come_from_the_graph_the_lens_looked_at():
    """An edit on the worker's thread can swap the engine's graph while the Lens is being filled: the window was then
    looked for in a graph without it, and the Lens failed with StopIteration (UI monkey, seed 1)."""
    QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=24)
    w.engine.create_window("status")
    graph = copy.deepcopy(w.engine.scene.graph)
    net = next(n for n in nets.nets(graph) if any(graph["nodes"][k]["type"] == "window" for k in nets.inside(graph, n)))
    w.engine.new_scene()  # the graph the engine has by the time the parts are listed
    before = len(w.findChildren(QPushButton))
    subnet_lens._window_parts(w, graph, net)
    assert len(w.findChildren(QPushButton)) > before
    w.close()
