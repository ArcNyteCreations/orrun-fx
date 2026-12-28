# SPDX-License-Identifier: GPL-3.0-or-later
"""Village mode: single buildings picked, moved, turned, changed and taken out in the shot (docs/VILLAGES.md "In the shot")."""

from __future__ import annotations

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
    wait_until(lambda: not win.busy, 120, pump=app.processEvents)
    for _ in range(4):
        app.processEvents()
    win.village_mode.wait()
    win.village_mode.refresh()


def village(app, win):
    """Village mode on a hamlet seen from above, its first house picked; made here when no earlier test did."""
    m = win.village_mode
    if not m.layouts():
        for kind, name, params in (("village_people", "folk", {"count": 40, "threat": 0.0}), ("village_buildings", "list", {}), ("village_layout", "hamlet_layout", {})):  # its stones are not built: slow, and not looked at here
            win._graph_edit("create_node", type=kind, name=name, params=params)
        win._graph_edit("connect", source="folk", output="people", target="list", input="people")
        win._graph_edit("connect", source="list", output="buildings", target="hamlet_layout", input="buildings")
        done(app, win)
    if win.edit_mode.mode != "village":
        win.pick_node("hamlet_layout")
        app.processEvents()
        win.findChild(QPushButton, "villageEdit").click()
    assert win.edit_mode.mode == "village" and m.node == "hamlet_layout"
    m.wait()
    assert m.places, m.error
    cam = win.viewport.camera
    cam.target, cam.distance, cam.pitch = np.array([0.0, 0.0, 0.0]), 130.0, 1.0
    return m


def spot(m, name) -> QPoint:
    xy = m.project([m.corners(name).mean(0)])[0][0]
    return QPoint(int(xy[0]), int(xy[1]))


def test_there_has_to_be_a_village(app, win):
    win.edit_mode.set_mode("object")
    win.send("new_scene")  # without the village another test made
    done(app, win)
    assert not win.edit_mode.set_mode("village") and win.edit_mode.mode == "object"


def test_click_a_building_and_drag_it_where_it_should_stand(app, win):
    m, vp = village(app, win), win.viewport
    name = next(k for k in m.places if k.startswith(("cottage", "house", "farmhouse", "hut")))
    a = spot(m, name)
    QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, a)
    assert m.picked == name and m.panel.names.currentText() == name and m.places[name].need.why in m.panel.why.text()
    was = np.array([m.places[name].x, m.places[name].y])
    to = a + QPoint(70, 25)
    want = was + m.ground(QPointF(to), m.places[name].z) - m.ground(QPointF(a), m.places[name].z)
    QApplication.sendEvent(vp, QMouseEvent(QEvent.MouseMove, QPointF(to), QPointF(vp.mapToGlobal(to)), Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
    QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, to)
    done(app, win)
    now = m.places[name]
    assert np.allclose([now.x, now.y], want, atol=0.02) and np.hypot(*(want - was)) > 3.0
    win._graph_edit("undo")
    done(app, win)
    assert np.allclose([m.places[name].x, m.places[name].y], was, atol=1e-6)


def test_turn_change_put_back_and_take_out(app, win):
    m, vp = village(app, win), win.viewport
    name = next(k for k in m.places if k.startswith(("cottage", "house", "farmhouse", "hut")))
    m.pick(name)
    turn = np.degrees(m.places[name].turn)
    vp.setFocus()
    QTest.keyClick(vp, Qt.Key_BracketLeft)
    done(app, win)
    assert abs((np.degrees(m.places[name].turn) - turn - 15.0 + 180) % 360 - 180) < 0.2
    for _ in range(4):  # held down: faster than the village is laid out again
        QTest.keyClick(vp, Qt.Key_BracketLeft)
    wait_until(lambda: not win.busy and not win.pending, 120, pump=app.processEvents)
    QTest.keyClick(vp, Qt.Key_BracketRight)  # the edits are in, the new layout may not be
    done(app, win)
    assert abs((np.degrees(m.places[name].turn) - turn - 60.0 + 180) % 360 - 180) < 0.2
    m.panel.boxes["storeys"].setValue(3)
    done(app, win)
    assert len(m.places[name].design.parts[0].storeys) == 3 and m.panel.back.isEnabled()
    m.panel.back.click()
    done(app, win)
    assert not m.changes() and len(m.places[name].design.parts[0].storeys) < 3
    before = len(m.places)
    QTest.keyClick(vp, Qt.Key_Delete)
    done(app, win)
    assert name not in m.places and len(m.places) == before - 1 and m.picked is None
    QTest.keyClick(vp, Qt.Key_Tab)
    assert win.edit_mode.mode == "object" and not m.panel.isVisible()


def test_a_great_tree_is_picked_by_its_crown_and_has_no_walls_to_resize(app, win):
    m = village(app, win)
    win._graph_edit("set_node_param", name="folk", param="people", value="elf")
    done(app, win)
    name = next(k for k in m.places if k.startswith("great tree"))
    win.viewport.camera.pitch = 0.5
    p = m.places[name]
    crown = m.project([[*m.corners(name).mean(0)[:2], p.z + 0.8 * p.design.tall()]])[0][0]
    m.pick(m.under(QPointF(*crown)))
    assert m.picked is not None and m.places[m.picked].design.tall() > 10.0
    m.pick(name)
    assert not any(m.panel.boxes[k].isEnabled() for k in ("wide", "deep", "storeys")) and m.panel.boxes["turn"].isEnabled()
    win._graph_edit("undo")  # the other tests look for cottages
    done(app, win)
