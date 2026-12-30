# SPDX-License-Identifier: GPL-3.0-or-later
"""Plant mode: branches drawn onto a tree and trimmed off it, with the mouse in the shot (docs/PLANTS.md "By hand")."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from orrunfx.app import theme as T  # noqa: E402
from orrunfx.core.plant_commands import plant_chain  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def win(app):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow(layout="stage")
    w.show()
    app.processEvents()
    w.resize(1600, 1000)
    wait_until(lambda: not w.busy, 30, pump=app.processEvents)
    yield w
    w.close()
    T.use_theme("classic")


def done(app, win):
    wait_until(lambda: not win.busy, 60, pump=app.processEvents)
    for _ in range(4):
        app.processEvents()


def drag(app, w, points):
    QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, points[0])
    for q in points[1:]:
        QApplication.sendEvent(w, QMouseEvent(QEvent.MouseMove, QPointF(q), QPointF(w.mapToGlobal(q)), Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
    QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, points[-1])
    app.processEvents()


def shaped(win, kind, key):
    g = win.engine.scene.graph
    n = next((g["nodes"][k] for k in plant_chain(g, win.plant_mode.node) if g["nodes"][k]["type"] == kind), None)
    return json.loads(n["params"].get(key) or "[]") if n else []


def a_birch(app, win):
    """Plant mode on a birch, all of it in view; planted here when no earlier test did (CI spreads tests over workers)."""
    if win.edit_mode.mode != "plant":
        win._graph_edit("plants_add", what="one birch", center=[3.0, 1.0, 0.0])
        wait_until(lambda: not win.busy, 90, pump=app.processEvents)
        done(app, win)
        win.pick_node("birch")
        app.processEvents()
        win.plant_panel.findChild(QPushButton).click()
        assert win.edit_mode.mode == "plant"
        m, vp = win.plant_mode, win.viewport
        m.wait()
        assert m.wood is not None, m.error
        wait_until(m.panel.isVisible, 30, pump=app.processEvents, what="its tools on the sidebar's Tool page")
        assert np.allclose(m.own[0], [3.0, 1.0, 0.0])  # drawn where it stands, kept in its own metres
        lo, hi = m.wood.min(0), m.wood.max(0)
        vp.camera.target, vp.camera.distance = (lo + hi) / 2, 3.2 * float(np.linalg.norm(hi - lo))
    return win.plant_mode


def test_there_has_to_be_a_tree(app, win):
    if win.edit_mode.mode == "plant":  # (the tests share the window, and run in any order)
        win.edit_mode.set_mode("object")
    win.send("new_scene")
    done(app, win)
    assert not win.edit_mode.set_mode("plant") and win.edit_mode.mode == "object"


def test_draw_a_branch_then_trim_it(app, win):
    m, vp = a_birch(app, win), win.viewport
    before = float(m.wood[:, 2].max())
    top = m.wood[np.argmax(m.wood[:, 2])]
    xy = m.project([top])[0][0]
    c = QPoint(int(xy[0]), int(xy[1]))
    drag(app, vp, [c, c + QPoint(-8, -30), c + QPoint(4, -60), c + QPoint(10, -90)])
    done(app, win)
    line = shaped(win, "plant_branches", "lines")
    assert len(line) == 1 and len(line[0]) >= 3
    assert np.linalg.norm(np.add(line[0][0], [3.0, 1.0, 0.0]) - top) < 0.6  # it starts at the wood
    m.wait()
    grown = float(m.wood[:, 2].max())
    assert grown > before + 0.5
    QTest.keyClick(vp, Qt.Key_T)
    assert m.tool == "trim" and m.panel.boxes["size"][1].isVisible() and not m.panel.boxes["shoots"][1].isVisible()
    QTest.keyClick(vp, Qt.Key_BracketRight)
    assert m.size == pytest.approx(0.5)
    end = m.project([m.wood[np.argmax(m.wood[:, 2])]])[0][0]
    e = QPoint(int(end[0]), int(end[1]))
    drag(app, vp, [e, e + QPoint(0, 12), e + QPoint(0, 24)])
    done(app, win)
    assert shaped(win, "plant_trim", "cuts")
    m.wait()
    assert float(m.wood[:, 2].max()) < grown - 0.2
    vp.repaint()
    m.overlay.repaint()
    m.panel.clear.click()
    done(app, win)
    m.wait()
    assert float(m.wood[:, 2].max()) == pytest.approx(before, abs=1e-6) and not m.panel.clear.isEnabled() or not shaped(win, "plant_trim", "cuts")


def test_a_stroke_can_be_dropped_and_the_plant_can_go(app, win):
    m, vp = a_birch(app, win), win.viewport
    m.set_tool("branch")
    xy = m.project([m.wood[len(m.wood) // 2]])[0][0]
    QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, QPoint(int(xy[0]), int(xy[1])))
    assert m.drag is not None
    QTest.keyClick(vp, Qt.Key_Escape)
    assert m.drag is None
    QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, QPoint(int(xy[0]), int(xy[1])))
    win._graph_edit("new_scene")
    done(app, win)
    vp.repaint()
    assert win.edit_mode.mode == "object" and not m.active and not m.panel.isVisible()  # another scene: out of the mode
