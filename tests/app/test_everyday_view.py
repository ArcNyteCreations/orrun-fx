# SPDX-License-Identifier: GPL-3.0-or-later
"""Turning the view round what is under the mouse, saved views, finding and arranging nodes, lengths typed with a unit
(docs/plans/everyday-interface.md, C1 to C5)."""

import math
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from orrunfx.app.main_window import MainWindow
from orrunfx.app.viewport import OrbitCamera
from orrunfx.core.commands import Engine
from orrunfx_testing import wait_until


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def settle(app, w):
    wait_until(lambda: not w.busy and w.pending == 0, 60, pump=app.processEvents, step=0.01)
    for _ in range(3):
        app.processEvents()


@pytest.fixture(scope="module")
def win(app):
    e = Engine()
    e.create_node("grid", "ground", {}, pos=[0.0, 0.0])
    e.create_node("scatter", "stones", {"count": 30}, pos=[0.0, 10.0])
    e.connect("ground", "geometry", "stones", "geometry")
    e.create_node("transform_geometry", "lift", {"translate": [0, 0, 1]}, pos=[5.0, 0.0])
    e.connect("stones", "geometry", "lift", "geometry")
    e.create_node("field_box", "snowdrift", {}, pos=[20.0, 0.0])
    w = MainWindow(engine=e, end_frame=20, layout="stage")
    w.resize(1500, 900)
    w.show()
    w._refresh_scene()
    settle(app, w)
    yield w
    w.close()


# -- C1 ----------------------------------------------------------------------------------------------------------------
def test_a_point_stays_put_while_the_camera_turns_round_it():
    c = OrbitCamera()
    p = np.array([0.4, -0.3, 0.2])
    at, z = c.project(p, 800, 600)
    eye = c.eye()
    c.aim_at(p)
    assert np.allclose(c.eye(), eye) and np.allclose(c.project(p, 800, 600)[0], at), "aiming changes no picture"
    c.turn_about(p, c.yaw + 0.7, c.pitch - 0.3)
    now, z2 = c.project(p, 800, 600)
    assert np.allclose(now, at, atol=1e-6) and z2[0] == pytest.approx(z[0])
    assert not np.allclose(c.eye(), eye)


def test_the_view_turns_slides_and_zooms_by_what_is_under_the_mouse(app, win, monkeypatch):
    vp, c = win.viewport, win.viewport.camera
    at = QPointF(vp.width() * 0.3, vp.height() * 0.6)
    o, d = vp._ray(at)
    p = np.asarray(o) + 3.0 * np.asarray(d)
    monkeypatch.setattr(vp, "surface_at", lambda _pos: p)
    size = vp.width(), vp.view_height()
    before = c.project(p, *size)[0]
    vp._nav_from(at)
    vp._navigate(c, "orbit", 60.0, 25.0)
    assert np.allclose(c.project(p, *size)[0], before, atol=0.01)
    vp._navigate(c, "pan", 40.0, 10.0)
    assert np.allclose(c.project(p, *size)[0] - before, [[40.0, 10.0]], atol=0.5), "what was grabbed goes with the mouse"
    monkeypatch.setattr(vp, "surface_at", lambda _pos: None)
    target = np.array(c.target)
    vp._nav_from(at)
    vp._navigate(c, "orbit", 60.0, 0.0)
    assert vp._pivot is None and np.allclose(c.target, target), "over empty space: round the centre, as before"


# -- C2 ----------------------------------------------------------------------------------------------------------------
def test_a_saved_view_comes_back(app, win):
    w, c = win, win.viewport.camera
    c.yaw, c.pitch, c.distance = 0.5, 0.4, 7.0
    c.target = np.array([1.0, 2.0, 0.5])
    w.saved_views.save("Shore")
    settle(app, w)
    assert [v["name"] for v in w.engine.list_views()] == ["Shore"]
    c.yaw, c.distance = 2.0, 1.0
    w.act_views[0].trigger()
    assert (c.yaw, c.pitch, c.distance) == pytest.approx((0.5, 0.4, 7.0)) and np.allclose(c.target, [1.0, 2.0, 0.5])
    from PySide6.QtWidgets import QMenu

    m = QMenu()
    w.saved_views.fill(m)
    c.yaw = 2.0
    next(a for a in m.actions() if a.text() == "Shore").trigger()
    assert c.yaw == pytest.approx(0.5)
    w.saved_views.rename(0, "Lake shore")
    settle(app, w)
    assert any(e.title == "Saved view: Lake shore" for e in w.palette_entries())
    w.saved_views.remove(0)
    settle(app, w)
    assert not w.saved_views.go(0), "an empty slot says so and moves nothing"


# -- C3, C4 ------------------------------------------------------------------------------------------------------------
def test_a_node_is_found_by_name_inside_a_subnet_too(app, win):
    w, v = win, win.node_view
    w._set_drawer("Graph", True)
    app.processEvents()
    v.setFocus()
    assert v.edit_key(Qt.Key.Key_F, "ctrl") and w.palette.isVisible()
    w.palette.input.setText("snow")
    assert w.palette._shown[0].title.startswith("snowdrift") or "Snow" in w.palette._shown[0].title
    w.palette.run_current()
    settle(app, w)
    assert v.selected_nodes() == ["snowdrift"]
    mid = v.mapToScene(v.viewport().rect().center())
    assert v.items_by_id["snowdrift"].sceneBoundingRect().adjusted(-60, -60, 60, 60).contains(mid)
    v.collapseRequested.emit(["stones", "lift"])
    wait_until(lambda: "stones" not in v.items_by_id, 60, pump=app.processEvents, step=0.01)
    settle(app, w)
    w.go_to_node("stones")
    assert v.current_net and v.selected_nodes() == ["stones"]
    v.enter(None)
    w.undo()
    settle(app, w)


def test_arranging_is_one_undo_step_and_leaves_the_shot_alone(app, win):
    w, v = win, win.node_view
    v._deselect_nodes()
    graph = w.engine.scene.graph["nodes"]
    was = {k: list(n["pos"]) for k, n in graph.items()}
    steps = len(w.engine.get_history()["undo"])
    v.tidy()
    settle(app, w)
    now = {k: n["pos"] for k, n in w.engine.scene.graph["nodes"].items()}
    assert now["ground"][0] < now["stones"][0] < now["lift"][0]
    assert len(w.engine.get_history()["undo"]) == steps + 1
    w.undo()
    settle(app, w)
    assert {k: list(n["pos"]) for k, n in w.engine.scene.graph["nodes"].items()} == was


def test_a_box_keeps_its_nodes_when_arranged(app, win):
    w, v = win, win.node_view
    w._network_edit("set_network_box", {"title": "Rocks", "nodes": ["stones", "lift"]})
    settle(app, w)
    v._deselect_nodes()
    v.tidy()
    settle(app, w)
    box = next(iter(v.boxes.values()))
    f = box.sceneBoundingRect()
    assert all(f.contains(v.items_by_id[k].sceneBoundingRect().center()) for k in ("stones", "lift"))
    assert not any(f.intersects(v.items_by_id[k].sceneBoundingRect().adjusted(6, 6, -6, -6)) for k in ("ground", "snowdrift"))


# -- C5 ----------------------------------------------------------------------------------------------------------------
def test_typed_lengths_in_edit_mode_are_metres():
    from types import SimpleNamespace as NS

    from orrunfx.app.edit_mode import EditMode

    def typed(kind, text):
        return EditMode.typed_value(NS(), NS(kind=kind, typed=text))  # type: ignore[arg-type]

    assert typed("extrude", "0.5") == pytest.approx(0.5) and typed("bevel", "5mm") == pytest.approx(0.005)
    assert typed("inset", "2cm") == pytest.approx(0.02) and typed("extrude", "5c") is None
    assert typed("rotate", "45") == 45.0 and typed("crease", "3") == 1.0


def test_a_length_field_takes_a_unit(app):
    from orrunfx.app.main_window import ScrubSpinBox

    s = ScrubSpinBox()
    s.setRange(-10.0, 10.0)
    s.setDecimals(3)
    s.setSuffix(" m")
    s.lineEdit().setText("5cm")
    s.interpretText()
    assert s.value() == pytest.approx(0.05)
    s.setSuffix(" kg")
    s.setValue(1.0)
    s.lineEdit().setText("5cm")
    s.interpretText()
    assert not math.isclose(s.value(), 0.05)
