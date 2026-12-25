# SPDX-License-Identifier: GPL-3.0-or-later
"""Simulate > Draw a Crack: a line dragged over a breakable in the shot."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.destruction.build import cracks_of  # noqa: E402


def test_a_dragged_line_lands_on_the_wall_and_x_takes_it_away():
    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=24)
    settle = lambda: wait_until(lambda: not w.busy, 60, pump=app.processEvents)  # noqa: E731
    try:
        w.show()
        w.autocook_btn.setChecked(False)
        w.act_crack.trigger()
        assert w.edit_mode.mode != "crack"  # nothing to draw on yet
        w.send("create_object", kind="breakable", name="wall", position=[0, 0, 1], half_extents=[1, 0.1, 1])
        settle()
        w.select("wall")
        w.act_crack.trigger()
        m = w.crack_mode
        assert w.edit_mode.mode == "crack" and m.target == "wall"
        want = np.array([[x, 0.0, 1.0 + 0.3 * x] for x in np.linspace(-0.6, 0.6, 12)])
        xy, _ = m.project(want)
        assert m.press(QPointF(*xy[0]))
        for q in xy[1:]:
            m.move(QPointF(*q))
        m.release(QPointF(*xy[-1]))
        settle()
        (line,) = cracks_of(w.engine.scene.breakables[0]).lines
        assert len(line) > 5
        P = np.array(line)
        assert (np.abs(np.abs(P) - [1, 0.1, 0]) < 1e-3)[:, :2].any(1).all() or (np.abs(P[:, 2] - 2) < 1e-3).any()  # on its faces
        back, _ = m.project(P)  # and right where the pointer went
        assert max(np.abs(back - q).sum(1).min() for q in xy[[0, -1]]) < 6
        m.key(Qt.Key.Key_X, False)
        settle()
        assert cracks_of(w.engine.scene.breakables[0]) is None
        w.edit_mode.set_mode("object")
        assert not m.active
    finally:
        w.close()
