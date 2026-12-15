# SPDX-License-Identifier: GPL-3.0-or-later
"""The node editor at 50k nodes meets the node-editor-scale brief's bars (node_editor_bench.GATES): pan and drag
at 60 fps at mid and near zoom, zoom at 60 fps at mid, a click under 20 ms and open under 5 s. An edit of one
node under 100 ms waits for the engine's change list (node_editor_bench.waiting): it is printed, not failed. Speed limits go through check_speed: they fail on strict runs (the owner's PC, nightly on our own
machines) and warn on GitHub's shared runners. The node-editor-scale workflow prints the full tables."""

from __future__ import annotations

import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from orrunfx_testing import check_speed  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import node_editor_bench as B  # noqa: E402

pytestmark = [pytest.mark.serial, pytest.mark.nightly]  # 50k nodes for a minute: alone, at night


def test_node_editor_meets_the_bars_at_50k_nodes():
    app = QApplication.instance() or QApplication([])
    res = B.run_size(app, 50_000, B.template(), 20, 1600, 900, 10**9, print)
    for level in ("mid", "near"):  # correctness first: the drags moved what they held
        z = res["zooms"][level]
        assert z["drag1_moved"] and z["drag200_pressed_selected"] == 200
    for note in B.waiting(res):
        print(f"node editor at 50k nodes, still to meet: {note}")
    missed = B.misses(res)
    check_speed(not missed, "node editor at 50k nodes: " + "; ".join(missed))
