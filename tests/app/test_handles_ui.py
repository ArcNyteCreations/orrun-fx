# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport handles in the window: shown for the selected node, picked and dragged with the mouse."""

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QCursor, QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app import handles_view as HV  # noqa: E402
from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.app.viewport import OrbitCamera  # noqa: E402
from orrunfx.core import handles as H  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=60):
    wait_until(cond, timeout, pump=app.processEvents)


@pytest.fixture
def window(app):
    e = Engine()
    e.create_node("sphere_mesh", "ball", {"radius": 0.3, "center": [0, 0, 0.5]})
    e.create_node("transform_geometry", "xf", {"pivot": [0, 0, 0.5]})
    e.connect("ball", "geometry", "xf", "geometry")
    e.set_node_flag("xf", "display")
    w = MainWindow(engine=e, end_frame=24)
    w.resize(1400, 900)
    w.show()
    w._refresh_scene()
    app.processEvents()
    w.viewport.camera.target[:] = [0, 0, 0.5]
    w.viewport.camera.distance = 2.0
    yield w
    w.close()


def screen_of(w, point):
    vp = w.viewport
    x0, vw = vp.view_span()
    p, _ = vp.camera.project(np.asarray([point], float), vw, vp.height())
    return QPoint(int(round(p[0][0] + x0)), int(round(p[0][1])))


def mouse(w, kind, pos, buttons=Qt.LeftButton, mods=Qt.NoModifier, button=Qt.LeftButton):
    t = {"press": QMouseEvent.MouseButtonPress, "move": QMouseEvent.MouseMove,
         "release": QMouseEvent.MouseButtonRelease}[kind]
    btn = button if kind != "move" else Qt.NoButton
    ev = QMouseEvent(t, pos, w.viewport.mapToGlobal(pos), btn, buttons if kind != "release" else Qt.NoButton,
                     mods)
    QApplication.sendEvent(w.viewport, ev)


def test_selecting_a_node_shows_its_handles_and_chips(app, window):
    w = window
    assert w.viewport.handles == []
    w._on_graph_node("xf")
    assert [g.name for g in w.viewport.handles] == ["translate"]
    assert [b.text() for b in w.handle_buttons] == ["Translate", "Rotate", "Scale", "Pivot"]
    assert w.handle_bar.isVisible()
    w.handle_buttons[1].click()
    assert w.viewport.handles[0].desc["kind"] == "rotate"
    w._on_graph_node("ball")  # first handle of another type; the choice for xf is remembered
    assert w.viewport.handles[0].name == "center" and w.handle_bar.isVisible()
    w._on_graph_node("xf")
    assert w.viewport.handles[0].name == "rotate"
    w.deselect()
    w.selected_node = None
    w._refresh_handles()
    assert w.viewport.handles == [] and not w.handle_bar.isVisible()


def test_dragging_the_z_arrow_moves_and_undoes_in_one_step(app, window):
    w = window
    w._on_graph_node("xf")
    g = w.viewport.handles[0]
    L = g.unit(w.viewport.camera, w.viewport.height())
    tip = np.array(g.desc["origin"]) + np.array([0, 0, L])
    start = screen_of(w, tip)
    assert HV.pick(w.viewport.handles, w.viewport.camera, w.viewport.width(), w.viewport.height(),
                   start.x(), start.y())[1] == "z"
    mouse(w, "move", start, Qt.NoButton)  # hover lights the part
    assert g.hot == "z"
    mouse(w, "press", start)
    end = screen_of(w, tip + np.array([0, 0, 0.3]))
    for i in range(1, 6):
        mouse(w, "move", start + (end - start) * i / 5)
    preview_settled(app, w)  # the last preview runs once the 30 per second limit allows
    assert w.viewport.overlay_display is not None
    assert w.viewport.overlay_display.points[:, 2].max() == pytest.approx(0.8 + 0.3, abs=0.03)  # live preview
    assert w.engine.get_node("xf")["params"]["translate"] == [0, 0, 0]  # nothing applied yet
    mouse(w, "release", end)
    wait(app, lambda: not w.busy)
    t = w.engine.get_node("xf")["params"]["translate"]
    assert t[0] == pytest.approx(0, abs=1e-9) and t[2] == pytest.approx(0.3, abs=0.03)
    w.undo()
    wait(app, lambda: not w.busy)
    assert w.engine.get_node("xf")["params"]["translate"] == [0, 0, 0]


def test_dragging_on_an_animated_channel_keys_the_frame(app, window):
    w = window
    w.engine.set_keyframe("xf", "translate", 0, 0.0, component="z")
    w.engine.set_keyframe("xf", "translate", 20, 0.0, component="z")
    w._refresh_scene()
    w.go_to(10)
    w._on_graph_node("xf")
    g = w.viewport.handles[0]
    w._on_handle(g, "z", {"by": [0, 0, 0.25]}, True)
    wait(app, lambda: not w.busy)
    keys = w.engine.get_animation("xf")["channels"]["translate.z"]["keys"]
    assert [k[0] for k in keys] == [0, 10, 20] and keys[1][1] == pytest.approx(0.25)


def test_drag_maths_for_each_kind():
    cam = OrbitCamera()
    cam.target[:] = [0, 0, 0]
    cam.distance = 3
    w, h = 1000, 700
    for t, specs in H.HANDLES.items():
        from orrunfx.core import nodegraph as G

        p = dict(G.NODE_TYPES[t].defaults)
        for s in specs:
            g = HV.Gizmo("n", t, H.describe(s, p))
            shapes = g.shapes(cam, h)
            assert shapes, (t, s.name)
            for part in H.describe(s, p)["parts"]:
                d = HV.Drag(g, part, cam, h, cam.ray(w / 2, h / 2, w, h), (w / 2, h / 2))
                args = d.args(cam.ray(w / 2 + 30, h / 2 - 20, w, h), (w / 2 + 30, h / 2 - 20))
                if args is not None:
                    try:
                        H.drag(s, p, part, **args)
                    except H.HandleError:
                        pass  # e.g. a line tip dragged onto its origin: refused, not a crash


def test_handles_keep_their_size_on_screen():
    cam = OrbitCamera()
    g = HV.Gizmo("n", "grid", H.describe(H.spec("grid", "center"), {"center": [0, 0, 0], "size": [1, 1, 0]}))
    sizes = []
    for dist in (1.0, 10.0, 100.0):
        cam.distance = dist
        tip = g.shapes(cam, 800)[2].dots[0]  # the z arrow's tip
        pts, _ = cam.project(np.array([[0, 0, 0], tip]), 1200, 800)
        sizes.append(np.linalg.norm(pts[1] - pts[0]))
    assert max(sizes) - min(sizes) < 1.0


def start_z_drag(app, w, dz=0.3, mods=Qt.NoModifier):
    """Press on the translate handle's z arrow and drag it up by dz (world units of mouse movement)."""
    w._on_graph_node("xf")
    g = w.viewport.handles[0]
    tip = np.array(g.desc["origin"]) + np.array([0, 0, g.unit(w.viewport.camera, w.viewport.height())])
    start, end = screen_of(w, tip), screen_of(w, tip + np.array([0, 0, dz]))
    mouse(w, "press", start)
    for i in range(1, 6):
        mouse(w, "move", start + (end - start) * i / 5, mods=mods)
    preview_settled(app, w)
    return end


def preview_settled(app, w):
    """Wait until the handle preview held back by the 30-a-second limit has run. A fixed 0.1 s of event pumping
    ended before that timer fired on a busy Windows runner, and the preview checked was the one before
    (issues 292, 296)."""
    wait(app, lambda: getattr(w, "_preview_pending", None) is None and not getattr(w, "_preview_timer_on", False))


def test_esc_or_right_click_cancels_a_drag_and_changes_nothing(app, window):
    from PySide6.QtGui import QKeyEvent

    w = window
    for how in ("esc", "right"):
        undo0 = len(w.engine._undo)
        end = start_z_drag(app, w)
        assert w.viewport.overlay_display.points[:, 2].max() == pytest.approx(1.1, abs=0.03)  # previewing
        if how == "esc":
            QApplication.sendEvent(w.viewport, QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
        else:
            mouse(w, "press", end, Qt.LeftButton | Qt.RightButton, button=Qt.RightButton)
        assert w.viewport._handle_drag is None
        mouse(w, "release", end)  # letting go afterwards commits nothing either
        wait(app, lambda: not w.busy)
        assert w.engine.get_node("xf")["params"]["translate"] == [0, 0, 0], how
        assert len(w.engine._undo) == undo0
        assert w.viewport.overlay_display.points[:, 2].max() == pytest.approx(0.8, abs=0.01)  # preview dropped
        assert "cancelled" in w.status_left.text()


def test_shift_drag_is_fine_and_ctrl_drag_snaps(app, window):
    w = window
    end = start_z_drag(app, w, dz=0.3, mods=Qt.ShiftModifier)
    mouse(w, "release", end)
    wait(app, lambda: not w.busy)
    z = w.engine.get_node("xf")["params"]["translate"][2]
    assert z == pytest.approx(0.03, abs=0.01)  # a tenth of the mouse movement
    w.undo()
    wait(app, lambda: not w.busy)
    end = start_z_drag(app, w, dz=0.27, mods=Qt.ControlModifier)
    mouse(w, "release", end)
    wait(app, lambda: not w.busy)
    z = w.engine.get_node("xf")["params"]["translate"][2]
    assert z == pytest.approx(0.3, abs=1e-9)  # snapped to the 0.1 grid


def test_snapping_maths():
    cam = OrbitCamera()
    cam.distance = 3
    w, h = 1000, 700
    from orrunfx.core import nodegraph as G

    p = {**G.NODE_TYPES["transform_geometry"].defaults, "rotate": [12.0, 0, 0]}
    s = H.spec("transform_geometry", "rotate")
    g = HV.Gizmo("n", "transform_geometry", H.describe(s, p))
    for part in ("x", "y", "z"):
        d = HV.Drag(g, part, cam, h, cam.ray(w / 2 + 40, h / 2, w, h), (w / 2 + 40, h / 2))
        a = d.args(cam.ray(w / 2 + 10, h / 2 + 60, w, h), (w / 2 + 10, h / 2 + 60), snap=True)
        if a is None:
            continue
        new = H.drag(s, p, part, **a)["rotate"][H.AXES.index(part)]
        assert new / HV.SNAP_ANGLE == pytest.approx(round(new / HV.SNAP_ANGLE), abs=1e-6), (part, new)
    s = H.spec("sphere_mesh", "radius")
    q = {**G.NODE_TYPES["sphere_mesh"].defaults}
    g = HV.Gizmo("n", "sphere_mesh", H.describe(s, q))
    d = HV.Drag(g, "radius", cam, h, cam.ray(w / 2, h / 2, w, h), (w / 2, h / 2))
    a = d.args(cam.ray(w / 2 + 77, h / 2 - 13, w, h), (w / 2 + 77, h / 2 - 13), snap=True)
    r = H.drag(s, q, "radius", **a)["radius"]
    assert r / HV.SNAP_STEP == pytest.approx(round(r / HV.SNAP_STEP), abs=1e-6)


def test_keys_show_hide_and_cycle_handles(app, window):
    w = window
    assert w.act_handles.shortcut().toString() == "Ctrl+`"
    assert (w.act_handle_prev.shortcut().toString(), w.act_handle_next.shortcut().toString()) == ("[", "]")
    w._on_graph_node("xf")
    assert w.viewport.handles[0].name == "translate"
    w.act_handle_next.trigger()
    assert w.viewport.handles[0].name == "rotate" and w.handle_buttons[1].isChecked()
    w.act_handle_prev.trigger()
    w.act_handle_prev.trigger()  # wraps round to the last one
    assert w.viewport.handles[0].name == "pivot"
    w.act_handles.trigger()
    assert w.viewport.handles == [] and not w.handle_bar.isVisible() and not w.handles_on
    w.act_handles.trigger()
    assert w.viewport.handles[0].name == "pivot" and w.handle_bar.isVisible()


def test_release_flashes_the_changed_node(app, window, monkeypatch):
    w = window
    monkeypatch.setattr(type(w.node_view), "FLASH_MS", 60_000)  # long enough to see it under any load
    w._on_graph_node("xf")
    g = w.viewport.handles[0]
    w._on_handle(g, "z", {"by": [0, 0, 0.2]}, False)
    w._on_handle(g, "z", {"by": [0, 0, 0.2]}, True)
    wait(app, lambda: not w.busy)
    assert w.node_view.items_by_id["xf"].flash
    w._refresh_scene()  # the ring survives the network being rebuilt
    assert w.node_view.items_by_id["xf"].flash
    w.node_view._unflash("xf")  # what the timer does when the second is up
    assert not w.node_view.items_by_id["xf"].flash


def test_handles_refresh_survives_the_scene_changing_underneath(app, window, monkeypatch):
    """The worker can publish a new scene while the handles refresh (the node got packaged into an asset):
    the refresh reads one snapshot, so it never looks a node up in a scene where it is gone (UI monkey 12825)."""
    w = window
    w._on_graph_node("xf")
    old = w.engine.scene
    gone = type(old).from_dict({**old.to_dict(), "graph": {**old.graph, "nodes": {
        k: n for k, n in old.graph["nodes"].items() if k != "xf"}, "edges": []}})
    calls = {"n": 0}
    cls = type(w.engine)

    def scene_swapped(self):  # first read: the old scene; every later read: the new one without "xf"
        calls["n"] += 1
        return old if calls["n"] == 1 else gone

    w.handle_buttons.clear()  # force the chips to be rebuilt
    monkeypatch.setattr(cls, "scene", property(scene_swapped, lambda self, v: None), raising=False)
    w._refresh_handles()
    assert [g.node for g in w.viewport.handles] == ["xf"]


def test_object_handle_follows_the_object_and_the_box_follows_the_mouse(app):
    """Tora, Dec 13: dragging a box's handle moved only the handle, and after a sim carried the box away the
    handle stayed at the start place, so the box could not be grabbed again."""
    from orrunfx.app.worker import Snapshot

    e = Engine()
    e.create_object(kind="rigid_box", name="box1", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
    w = MainWindow(engine=e, end_frame=24)
    w.resize(1400, 900)
    w.show()
    w._refresh_scene()
    app.processEvents()
    vp = w.viewport
    vp.camera.target[:] = [0, 0, 0.5]
    vp.camera.distance = 3.0
    w.select("box1")
    g = vp.handles[0]
    assert g.name == "position" and g.desc["origin"] == pytest.approx([0, 0, 0.5])
    # the sim carried the box 0.4 m along x: its handle goes with it
    vp.snapshot = Snapshot(0, 0.0, bodies=np.array([[0.4, 0.0, 0.5, 0, 0, 0, 1.0]]))
    vp.follow_handles()
    assert g.desc["origin"] == pytest.approx([0.4, 0, 0.5])
    assert g.raw["origin"] == pytest.approx([0, 0, 0.5])
    # grab the centre where the box is shown and drag: the drawn box moves with the mouse during the drag
    L = g.unit(vp.camera, vp.height())
    tip = np.array(g.desc["origin"]) + np.array([0, 0, L])
    start = screen_of(w, tip)
    assert HV.pick(vp.handles, vp.camera, vp.width(), vp.height(), start.x(), start.y())[1] == "z"
    mouse(w, "press", start)
    end = screen_of(w, tip + np.array([0, 0, 0.2]))
    for i in range(1, 6):
        mouse(w, "move", start + (end - start) * i / 5)
    off = vp.ghost_offset("box1")
    assert off is not None and off[2] == pytest.approx(0.2, abs=0.03)
    assert g.desc["origin"][2] == pytest.approx(0.7, abs=0.03)  # the handle stays under the mouse
    mouse(w, "release", end)
    wait(app, lambda: not w.busy)
    assert vp.ghost is None
    pos = w.engine.get_node("box1")["params"]["position"]
    assert pos[0] == pytest.approx(0) and pos[2] == pytest.approx(0.7, abs=0.03)  # the start place moved by the drag
    t0 = time.time()
    while time.time() - t0 < 0.3:  # let the last preview timer and the rebuild settle before closing
        app.processEvents()
    w.close()


def test_a_floating_panel_can_go_back_or_close(app):
    """Tora, Dec 13: the Character panel floated in the middle of the window with no way to close it.
    Every panel's title bar has Close, a put-back button while floating, and double-click toggles floating."""
    from PySide6.QtTest import QTest

    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    d = w.character_dock
    d.show()
    d.setFloating(True)
    app.processEvents()
    assert d.dock_btn.isVisible() and d.close_btn.isVisible()
    d.dock_btn.click()
    app.processEvents()
    assert not d.isFloating() and not d.dock_btn.isVisible()
    QTest.mouseDClick(d.titleBarWidget(), Qt.LeftButton)
    app.processEvents()
    assert d.isFloating()
    d.close_btn.click()
    app.processEvents()
    assert not d.isVisible()
    w.params_dock.max_btn.click()  # the header's Maximize fills the window with that panel, not the viewport
    assert w._max_area is w.params_dock
    w.close()


def test_g_grabs_the_selection_and_esc_puts_it_back(app, window):
    """Judges, round 7 (Mira): G moves the selected object with the mouse at once, as in Blender."""
    w = window
    w.add_object("rigid_box")
    wait(app, lambda: w.selected is not None and not w.busy)
    name = w.selected
    moved = []
    w.viewport.on_move = lambda n, off: moved.append((n, off))
    vp = w.viewport
    centre = QPoint(vp.width() // 2, vp.height() // 2)
    QCursor.setPos(vp.mapToGlobal(centre))
    w.grab_selected()
    assert w.ops.moving and vp.ghost is not None and vp.ghost[0] == name
    mouse(w, "move", QPoint(centre.x() + 60, centre.y()), buttons=Qt.NoButton)
    assert np.linalg.norm(vp.ghost[1]) > 1e-4, "the object follows the mouse with no button held"
    QTest.keyClick(w, Qt.Key_Escape)  # focus may be anywhere in the window (judges, round 8)
    assert not w.ops.moving and vp.ghost is None and not moved, "Esc puts it back"
    w.grab_selected()
    mouse(w, "move", QPoint(centre.x() + 60, centre.y()), buttons=Qt.NoButton)
    mouse(w, "press", QPoint(centre.x() + 60, centre.y()))
    mouse(w, "release", QPoint(centre.x() + 60, centre.y()))
    assert moved and moved[0][0] == name, "a click places it"


def test_g_pressed_while_a_button_is_held_keeps_moving_until_the_click(app, window):
    """ui-stress seeds 28103, 29217: G during a drag, then the button's release ended the move's drag but left the
    grab on, and the next click crashed the window (end_grab unpacked a drag that was gone)."""
    w = window
    w.add_object("rigid_box")
    wait(app, lambda: w.selected is not None and not w.busy)
    name = w.selected
    moved = []
    w.viewport.on_move = lambda n, off: moved.append((n, off))
    vp = w.viewport
    centre = QPoint(vp.width() // 2, vp.height() // 2)
    QCursor.setPos(vp.mapToGlobal(centre))
    w.grab_selected()
    mouse(w, "release", centre)  # the release of a button held before G
    assert w.ops.moving and vp.ghost is not None, "a release is not the click that places"
    mouse(w, "move", QPoint(centre.x() + 60, centre.y()), buttons=Qt.NoButton)
    mouse(w, "press", QPoint(centre.x() + 60, centre.y()))
    mouse(w, "release", QPoint(centre.x() + 60, centre.y()))
    assert not w.ops.moving and moved and moved[0][0] == name, "the click places it"


def test_shift_a_opens_the_add_menu_at_the_mouse(app, window):
    w = window
    w.add_here()
    app.processEvents()
    assert w.add_menu.isVisible()
    w.add_menu.close()


def test_a_node_added_with_one_selected_is_wired_under_it(app, window):
    """Judges, round 10 (Theo): Tab-add with a node selected arrived loose; Houdini wires it."""
    w = window
    w.node_view.select_node("ball")
    w.add_node("transform_geometry", [0, 0])
    wait(app, lambda: not w.busy)
    links = w.engine.scene.graph["links"]
    new = [k for k in w.engine.scene.graph["nodes"] if k.startswith("transform_geometry")]
    assert new and any(lk["from"] == "ball" and lk["to"] == new[0] for lk in links), links


def test_hide_says_so_and_the_chip_shows_it(app, window):
    w = window
    w.add_object("rigid_box")
    wait(app, lambda: w.selected is not None and not w.busy)
    w.toggle_selected_hidden()
    assert w.selected in w.viewport.hidden
    assert not w.handle_bar.isVisible()
    w.show_all()
    assert not w.viewport.hidden
