# SPDX-License-Identifier: GPL-3.0-or-later
"""The Parts workspace by mouse and keys, in the real window: a hull gets panels, a cut, ribs, bolts and a hatch that opens,
the fit check finds a planted fault and its button puts it right (docs/plans/parts-tab.md)."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent, QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402

R = 0.5
NONE = Qt.KeyboardModifier.NoModifier
SHIFT = Qt.KeyboardModifier.ShiftModifier


def on(x: float, deg: float) -> np.ndarray:
    """A point of the hull: a barrel along X, ``deg`` round from its top towards +Y."""
    a = np.radians(deg)
    return np.array([x, R * np.sin(a), R * np.cos(a)])


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def w(app, monkeypatch):
    from orrunfx.app.vk import surface

    monkeypatch.setattr(surface.VkSurfaceWidget, "_show_frame", lambda self: None)  # software Vulkan takes a second a frame
    e = Engine()
    e.new_scene()
    e.create_node("field_cylinder", "hull", {"radius": R, "height": 2.0, "rotation": [0, 90, 0]})
    e.set_node_flag("hull", "display", True)
    win = MainWindow(engine=e, end_frame=24)
    win.autocook_btn.setChecked(False)
    win.resize(1100, 700)
    win.show()
    win._refresh_scene()
    win.pick_node("hull")
    win._stage_verb("Parts")
    cam = win.viewport.camera  # from above
    cam.target, cam.distance, cam.yaw, cam.pitch = np.array([0.0, 0.0, 0.3]), 2.6, -np.pi / 2, 1.35
    settle(win)
    yield win
    win.edit_mode.set_mode("object")
    win.cancel_cook()
    win.close()


def settle(w) -> None:
    wait_until(lambda: w.pending == 0, 60, pump=QApplication.processEvents)
    w.parts_mode.wait()
    QApplication.processEvents()


def mouse(w, kind, pos, mods=NONE) -> None:
    held = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseButtonRelease else Qt.MouseButton.LeftButton
    button = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseMove else Qt.MouseButton.LeftButton
    QApplication.sendEvent(w.viewport, QMouseEvent(kind, pos, w.viewport.mapToGlobal(pos), button, held, mods))


def px(w, x) -> QPointF:
    return QPointF(*w.parts_mode.project(x)[0][0])


def drag(w, a, b, mods=NONE) -> None:
    p, q = px(w, a), px(w, b)
    mouse(w, QEvent.Type.MouseButtonPress, p, mods)
    for t in (0.3, 0.7, 1.0):
        mouse(w, QEvent.Type.MouseMove, p + t * (q - p), mods)
    mouse(w, QEvent.Type.MouseButtonRelease, q, mods)
    settle(w)


def click(w, a, mods=NONE) -> None:
    mouse(w, QEvent.Type.MouseMove, px(w, a))
    mouse(w, QEvent.Type.MouseButtonPress, px(w, a), mods)
    mouse(w, QEvent.Type.MouseButtonRelease, px(w, a), mods)
    settle(w)


def key(w, k, mods=NONE) -> None:
    for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
        QApplication.sendEvent(w.viewport, QKeyEvent(kind, k, mods))
    settle(w)


def test_a_bolted_hatch_is_built_with_the_mouse_alone(w):
    m = w.parts_mode
    assert m.active and w.edit_mode.mode == "parts" and w.stage.open_group == "Parts"
    assert list(w.stage.tool_buttons) and m.node is None, "opening the tab changes nothing in the scene"
    alone = [k for k, b in m.panel.buttons.items() if b.parentWidget() is None]
    assert not alone, f"shown before a layout takes them, these are windows of their own for a moment: {alone}"
    drag(w, on(-0.6, -35), on(0.0, 0))
    assert m.node is not None and [p["id"] for p in m.data()["panels"]] == ["p1"]
    drag(w, on(0.01, -34), on(0.6, 0.5))  # beside it: snaps to the seam and to its upper edge
    a, b = (np.asarray(p["corners"]) for p in m.data()["panels"])
    assert np.isclose(b[:, 0].min(), a[:, 0].max(), atol=1e-6), "the two panels share the seam"
    key(w, Qt.Key.Key_K)  # cut the second in two
    click(w, on(0.3, -30))
    assert len(m.data()["panels"]) == 3
    m.pick(None)
    m.panel.buttons["ribs"].click()
    settle(w)
    assert len(m.data()["ribs"]) >= 7
    key(w, Qt.Key.Key_F)
    click(w, on(-0.3, -17), SHIFT)  # all round the first
    held = m.build.held
    assert len(held) >= 8 and all(h["panel"] == "p1" and h["ribs"] for h in held.values())
    assert m.found["gaps"] and all(g["ok"] for g in m.found["gaps"]), "the gap is the set one everywhere"
    before = len(m.data()["bolts"])
    w.engine.undo()
    w.parts_mode.refresh()
    assert len(m.data()["bolts"]) == 0 and before
    key(w, Qt.Key.Key_P)
    drag(w, on(-0.58, 2), on(0.58, 40))
    hatch = m.picked[0]
    key(w, Qt.Key.Key_H)
    m.view.camera.pitch = 0.9
    m.view.camera.yaw = np.pi / 2
    click(w, on(0.0, 39.5))
    assert m.part(hatch)["hinge"] is not None
    drag(w, on(0.1, 15), on(0.1, 15) + [0, 0.12, 0.3])
    assert 5 < m.part(hatch)["open"] <= 110


def test_a_size_is_typed_and_a_fault_is_put_right(w):
    m = w.parts_mode
    p = px(w, on(-0.5, -30))
    mouse(w, QEvent.Type.MouseButtonPress, p)
    mouse(w, QEvent.Type.MouseMove, px(w, on(0.0, 0)))
    for k in "400x250":
        key(w, Qt.Key.Key_X if k == "x" else Qt.Key(ord(k)))
    assert m.typed == "400 x 250"
    key(w, Qt.Key.Key_Return)
    mouse(w, QEvent.Type.MouseButtonRelease, px(w, on(0.0, 0)))
    c = np.asarray(m.data()["panels"][0]["corners"])
    assert np.isclose(np.ptp(c[:, 0]), 0.4, atol=1e-4) and np.isclose(np.linalg.norm(c[2] - c[1]), 0.25, atol=1e-4)
    assert [f["kind"] for f in m.found["findings"]] == ["not held"]
    fix = next(b for b in m.panel.rows.findChildren(type(m.panel.fix_all)) if b.objectName() == "partsFix")
    fix.click()
    settle(w)
    assert m.data()["bolts"] and m.data()["ribs"] and not m.found["findings"]
    m.pick("p1")
    m.panel.fields["t"].committed.emit(6.0)
    settle(w)
    assert m.part("p1")["t"] == pytest.approx(0.006)
    key(w, Qt.Key.Key_X)
    assert not m.data()["panels"]


def test_parts_are_pulled_apart_looked_at_alone_and_put_together(w):
    m = w.parts_mode
    drag(w, on(-0.5, -20), on(-0.02, 20))
    drag(w, on(0.02, -20), on(0.5, 20))
    m.fix(None)  # ribs and bolts
    settle(w)
    before = m.data()
    home = {k: m.outline(k) for k in ("p1", "p2", m.data()["bolts"][0]["id"])}
    m.panel.apart._set(100)
    assert all(np.linalg.norm((m.outline(k) - at).mean(0)) > 0.05 for k, at in home.items()), "every part has left its place"
    assert m.tool == "select" and m.view.parts_core is None
    click(w, m.outline("p1").mean(0) + [0, 0, 0.003])
    assert m.picked == ["p1"], "a part is picked where it is seen"
    cam = m.view.camera
    was = (np.array(cam.target), cam.distance)
    w.toggle_local_view()
    assert m.look(m.node, "p2", "panel", (1, 1, 1)) is None and m.look(m.node, "p1", "panel", (1, 1, 1)) is not None
    assert cam.distance < was[1] and m.panel.only.isChecked()
    m.panel.only.click()
    assert np.allclose(cam.target, was[0]) and cam.distance == was[1]
    m.panel.apart._set(0)
    assert all(np.allclose(m.outline(k), at) for k, at in home.items()) and m.data() == before, "together again, unchanged"
    m.panel.apart._set(60)
    key(w, Qt.Key.Key_P)  # a tool that makes parts puts them back first
    assert m.apart == 0 and m.panel.apart.value == 0


def test_nothing_to_build_on_is_said(app):
    e = Engine()
    e.new_scene()
    win = MainWindow(engine=e, end_frame=24)
    win.show()
    win._stage_verb("Parts")
    assert not win.parts_mode.active and "base shape" in win._refused[0]
    win.close()


def test_a_press_where_the_hull_has_no_clear_outside_is_told(w, monkeypatch):
    """The error went out of the event filter into Qt, through every other filter, and the app crashed (ui-stress, seed 48601)."""
    from orrunfx.app import parts_mode
    from orrunfx.assembly.spec import AssemblyError

    def nowhere(*_a, **_k):
        raise AssemblyError("the base shape has no clear outside there")

    said = []
    monkeypatch.setattr(w, "notice", lambda text, *_a, **_k: said.append(text))
    monkeypatch.setattr(parts_mode.E, "frame", nowhere)
    for k in (Qt.Key.Key_P, Qt.Key.Key_R):
        key(w, k)
        click(w, on(0.0, 0))
        assert w.parts_mode.drag is None
    assert said and all("no clear outside" in t for t in said)


def test_a_new_panel_gets_every_setting_shown_and_undo_and_redo_keep_the_mode_on_it(w):
    m = w.parts_mode
    m.choose("panel")
    m.change({"slope": 10.0, "lift": 0.005})
    drag(w, on(-0.5, -20), on(0.0, 10))
    p = m.data()["panels"][0]
    assert (p["slope"], p["lift"]) == (10.0, 0.005)
    node = m.node
    for act in (w.act_undo, w.act_undo, w.act_redo, w.act_redo):
        act.trigger()
        settle(w)
    assert m.active and m.node == node and len(m.data()["panels"]) == 1, "the panel that came back can be worked on"


def test_the_mode_is_about_its_own_assembly_and_shows_it_where_it_stands(w):
    from orrunfx.app.field_store import live_field, shown_live
    from orrunfx.app.vk.rendered import parts_pose

    m, e = w.parts_mode, w.engine
    drag(w, on(-0.5, -20), on(0.0, 10))
    node = m.node
    m.pull_apart(1.0)
    assert m.look("another", "p1", "panel", (1, 1, 1)) == ((1, 1, 1), None), "a p1 of another assembly stays where it is"
    live = live_field(node, e.field(node))
    pose = parts_pose(w.viewport, live)
    assert pose is not None and any(isinstance(q, bytes) for part in pose for q in part), "Rendered pulls them apart too"
    m.pull_apart(0.0)
    assert parts_pose(w.viewport, live) is None
    assert shown_live(e.field(node), "other").pieces, "another node that hands the parts on shows them"
    w.edit_mode.set_mode("object")
    e.create_node("field_transform", "moved", {"translate": [0.0, 0.0, 1.0]})
    e.connect(node, "field", "moved", "field")
    e.set_node_flag("moved", "display", True)
    w._refresh_scene()
    w.pick_node("moved")
    w._stage_verb("Parts")
    settle(w)
    assert m.node == node and m.shown() == node, "the parts are edited where they stand"


def test_the_simple_view_draws_the_parts_too(software_view, w):
    """Without Vulkan: each part in its place, in its own colour, and gone when it is taken off."""
    m, v = w.parts_mode, w.viewport
    assert type(v).__name__ == "Viewport"

    def middle() -> np.ndarray:
        img = v.grab().toImage()
        q = px(w, on(-0.25, -5))
        c = img.pixelColor(int(q.x() * img.devicePixelRatio()), int(q.y() * img.devicePixelRatio()))
        return np.array([c.red(), c.green(), c.blue()])

    drag(w, on(-0.5, -20), on(0.0, 10))
    shown = middle()
    m.through(True)
    gone = middle()
    assert np.abs(shown - gone).max() > 20, "what is seen through is not drawn"
    m.through(False)
    assert np.array_equal(middle(), shown)
