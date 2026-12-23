# SPDX-License-Identifier: GPL-3.0-or-later
"""The live cutter and Edit Bevel in the window, by real mouse and key events (docs/plans/live-cutter.md)."""

import copy
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow
from orrunfx.core.commands import Engine


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class Hand:
    """The mouse and keyboard on the view; every press counts as an action."""

    def __init__(self, app, w):
        self.app, self.w, self.v, self.actions = app, w, w.viewport, 0

    def wait(self, cond, timeout=60):
        wait_until(cond, timeout, pump=self.app.processEvents)

    def px(self, p) -> QPoint:
        xy, _ = self.v.camera.project(np.array([p], float), self.v.width(), self.v.height())
        return QPoint(round(xy[0][0]), round(xy[0][1]))

    def drag(self, a, b, mods=Qt.NoModifier):
        self.actions += 1
        QTest.mousePress(self.v, Qt.LeftButton, Qt.NoModifier, self.px(a))
        self.move(b, mods, Qt.LeftButton)
        QTest.mouseRelease(self.v, Qt.LeftButton, mods, self.px(b))

    def move(self, p, mods=Qt.NoModifier, buttons=Qt.NoButton):
        from PySide6.QtCore import QEvent
        from PySide6.QtGui import QMouseEvent

        at = QPointF(p if isinstance(p, QPoint) else self.px(p))
        self.app.sendEvent(self.v, QMouseEvent(QEvent.MouseMove, at, self.v.mapToGlobal(at), Qt.NoButton, buttons, mods))

    def key(self, k):
        self.actions += 1
        QTest.keyClick(self.v, k)

    def click(self, p):
        self.actions += 1
        QTest.mouseClick(self.v, Qt.LeftButton, Qt.NoModifier, p if isinstance(p, QPoint) else self.px(p))

    def wheel(self, by):
        at = QPointF(self.v.rect().center())
        self.app.sendEvent(self.v, QWheelEvent(at, self.v.mapToGlobal(at), QPoint(), QPoint(0, 120 * by), Qt.NoButton,
                                               Qt.NoModifier, Qt.NoScrollPhase, False))  # fmt: skip

    def nodes(self):
        return self.w.engine.scene.graph["nodes"]

    def shown(self):
        return self.w.engine.field(self.w.engine.scene.graph["display"])


TOP = 0.02


@pytest.fixture
def hand(app):
    e = Engine()
    e.create_node("field_box", "plate", {"size": [0.4, 0.3, 0.04]})
    e.set_node_flag("plate", "display")
    w = MainWindow(engine=e, end_frame=24)
    w.resize(1400, 900)
    w.show()
    w._refresh_scene()
    h = Hand(app, w)
    h.wait(lambda: w.viewport.overlay_field is not None)
    c = w.viewport.camera
    c.target, c.yaw, c.pitch, c.distance = [0.0, 0.0, 0.0], 0.9, 0.9, 0.8
    w.set_draw_cut(shape="box", mode="cut", depth=0.01)
    yield h
    w.close()


def test_a_cut_stays_live_and_shows_itself_until_a_click(hand):
    w, v = hand.w, hand.v
    before = copy.deepcopy(w.engine.scene.graph)
    hand.drag((-0.05, -0.05, TOP), (0.05, 0.03, TOP))
    cm = w.cut_mode
    assert cm.cut is not None and "Cut box" in v.field_label[0]
    at = hand.px((0.05, 0.03, TOP))
    hand.move(at + QPoint(0, 60))  # down the screen, into the part
    assert cm.cut.depth > 0.02
    hand.wait(lambda: v.overlay_field.field.distance(np.array([[0.0, 0.0, 0.01]]))[0] > 0)  # the real cut, live
    assert w.engine.scene.graph == before
    hand.key(Qt.Key_B)
    hand.move(at + QPoint(30, 60))
    assert cm.cut.p["corner"] > 0
    hand.key(Qt.Key_C)
    assert cm.cut.p["corner_style"] == "flat" and "Corners flat" in v.field_label[0]
    hand.key(Qt.Key_V)
    hand.wheel(1)
    assert cm.cut.p["count"] == len(v.field_preview) == 4
    v.grab()
    hand.key(Qt.Key_Tab)
    p = copy.deepcopy(cm.cut.p)
    hand.move(at + QPoint(-90, 0))
    assert cm.paused and cm.cut.p == p
    hand.click(at)  # goes on
    assert not cm.paused and cm.cut is not None
    want = cm.cut.params()
    hand.click(at)
    assert cm.cut is None and v.field_label is None and v.field_preview is None
    hand.wait(lambda: len(hand.nodes()) == 3 and not w.busy)
    new = next(n for n in hand.nodes().values() if n["type"] == "field_outline")
    assert {k: new["params"][k] for k in want} == want
    w.send("undo")
    hand.wait(lambda: len(hand.nodes()) == 1 and not w.busy)  # one step
    assert w.engine.scene.graph["display"] == "plate"


@pytest.mark.parametrize("how", ["esc", "right", "tool", "undo", "mode"])
def test_giving_up_leaves_the_part_alone(hand, how):
    w, v = hand.w, hand.v
    before = copy.deepcopy(w.engine.scene.graph)
    hand.drag((-0.05, -0.05, TOP), (0.05, 0.03, TOP))
    hand.move(hand.px((0.05, 0.03, TOP)) + QPoint(0, 40))
    hand.wait(lambda: v.overlay_field.field.distance(np.array([[0.0, 0.0, 0.019]]))[0] > 0)
    if how == "esc":
        hand.key(Qt.Key_Escape)
    elif how == "right":
        QTest.mouseClick(v, Qt.RightButton, Qt.NoModifier, QPoint(300, 300))
    elif how == "undo":
        QTest.keyClick(v, Qt.Key_Z, Qt.ControlModifier)
    elif how == "mode":
        assert w.edit_mode.set_mode("edit")
    else:
        w.set_tool("select")
    assert w.cut_mode.cut is None and v.overlay_field.node == "plate"  # at once, not when the view is cooked again
    assert w.cut_mode.cut is None and v.field_label is None and v.field_preview is None
    hand.wait(lambda: v.overlay_field.field.distance(np.array([[0.0, 0.0, 0.019]]))[0] < 0)
    assert w.engine.scene.graph == before


def test_space_cuts_through_and_l_reopens(hand):
    w = hand.w
    hand.drag((-0.05, -0.05, TOP), (0.05, 0.03, TOP))
    hand.key(Qt.Key_Space)  # no depth set yet: right through
    hand.wait(lambda: len(hand.nodes()) == 3 and not w.busy)
    assert hand.shown().distance(np.array([[0.0, 0.0, -0.0199]]))[0] > 0
    hand.wait(lambda: w.viewport.overlay_field is not None)
    hand.key(Qt.Key_L)
    assert w.cut_mode.cut is not None and w.cut_mode.cut.cutter is not None
    hand.key(Qt.Key_G)
    at = hand.px((0.0, 0.0, TOP))
    hand.move(at)
    w.cut_mode._regrab()
    hand.move((0.06, 0.05, TOP), Qt.ControlModifier)
    hand.move((0.0, 0.0, TOP), Qt.ControlModifier)
    hand.move((0.08, 0.02, TOP), Qt.ControlModifier)
    hand.key(Qt.Key_J)
    hand.key(Qt.Key_Return)
    hand.wait(lambda: any(n["params"].get("mode") == "union" for n in hand.nodes().values()) and not w.busy)
    assert len(hand.nodes()) == 3


def test_square_from_the_centre_and_a_custom_shape(hand):
    w = hand.w
    hand.drag((0.0, 0.0, TOP), (0.05, 0.03, TOP), Qt.ShiftModifier | Qt.AltModifier)
    p = w.cut_mode.cut.p
    assert p["size"][0] == pytest.approx(p["size"][1]) == pytest.approx(0.1, abs=2e-3)
    assert w.cut_mode.cut.at == pytest.approx([0, 0, TOP], abs=1e-3)
    w.cut_mode.cut.p["corner"] = 0.01
    hand.key(Qt.Key_Y)
    hand.key(Qt.Key_Escape)
    hand.drag((0.05, 0.05, TOP), (0.15, 0.1, TOP))
    assert w.cut_mode.cut.p["shape"] == "lasso" and w.cut_mode.cut.p["size"][:2] == pytest.approx([0.1, 0.05], abs=2e-3)


def test_edit_bevel_drags_switches_and_removes(hand):
    w, v = hand.w, hand.v
    w.send("set_node_param", name="plate", param="corner_radius", value=0.01)
    hand.wait(lambda: hand.nodes()["plate"]["params"]["corner_radius"] == 0.01 and not w.busy)
    s = 0.01 * (1 - np.sqrt(0.5))
    eye = v.camera.eye()
    x = 0.2 * np.sign(eye[0])
    spot = (x - np.sign(x) * s, 0.0, TOP - s)
    hand.wait(lambda: abs(v.overlay_field.field.distance(np.array([spot]))[0]) < 1e-6)
    w.set_field_tool("editbevel")
    at = hand.px(spot)
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, at)
    hand.move(at + QPoint(0, -20), buttons=Qt.LeftButton)
    hand.wait(lambda: v.field_label is not None and "every edge of the box" in v.field_label[0])
    hand.key(Qt.Key_C)
    assert "Flat" in v.field_label[0]
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, at + QPoint(0, -20))
    hand.wait(lambda: hand.nodes()["plate"]["params"]["corner_style"] == "flat" and not w.busy)
    assert hand.nodes()["plate"]["params"]["corner_radius"] > 0.0105 and v.field_label is None
    hand.move(at)
    hand.key(Qt.Key_C)
    hand.wait(lambda: hand.nodes()["plate"]["params"]["corner_style"] == "round" and not w.busy)
    hand.key(Qt.Key_Delete)
    hand.wait(lambda: hand.nodes()["plate"]["params"]["corner_radius"] == 0.0 and not w.busy)
    assert "plate" in hand.nodes()


def test_a_panel_takes_fewer_actions_than_before(hand):
    """Gate 11: a pocket with cut corners and a bevelled floor, four mirrored through holes, and a flat bevel on every
    edge of it all. (F4b's panel of 12 commands has other parts: the counts show the order of size, not a race.)"""
    w = hand.w
    hand.drag((-0.08, -0.06, TOP), (0.08, 0.06, TOP))
    for k in (Qt.Key_B, Qt.Key_Q):
        hand.key(k)
    hand.click((0.08, 0.06, TOP))
    hand.wait(lambda: len(hand.nodes()) == 3 and not w.busy)
    w.set_draw_cut(shape="circle", mode="cut")
    hand.actions += 1
    hand.wait(lambda: w.viewport.overlay_field is not None)
    hand.drag((0.16, 0.11, TOP), (0.17, 0.11, TOP))
    hand.key(Qt.Key_1)
    hand.key(Qt.Key_2)
    hand.key(Qt.Key_Space)
    hand.wait(lambda: len(hand.nodes()) == 4 and not w.busy)
    f = hand.shown()
    holes = np.array([[x, y, 0.0] for x in (-0.16, 0.16) for y in (-0.11, 0.11)])
    assert (f.distance(holes) > 0).all()
    w.bevel_every_edge("chamfer")
    hand.actions += 1
    hand.wait(lambda: any(n["type"] == "field_filter" for n in hand.nodes().values()) and not w.busy)
    assert hand.actions < 12


def test_no_key_reaches_the_scene_and_a_changed_part_ends_the_cut(hand):
    w = hand.w
    w.pick_node("plate")
    hand.drag((-0.05, -0.05, TOP), (0.05, 0.03, TOP))
    for k in (Qt.Key_Delete, Qt.Key_Backspace, Qt.Key_F, Qt.Key_BracketLeft):
        hand.key(k)
    assert "plate" in hand.nodes() and w.cut_mode.cut is not None and not w.pending
    w.send("set_node_param", name="plate", param="corner_radius", value=0.004)
    hand.wait(lambda: w.cut_mode.cut is None)
    assert w.viewport.field_label is None and w.viewport.field_preview is None


def test_the_next_cut_can_be_drawn_before_the_last_one_has_landed(hand):
    w = hand.w
    hand.drag((-0.15, -0.1, TOP), (-0.1, -0.05, TOP))
    hand.move(hand.px((-0.1, -0.05, TOP)) + QPoint(0, 30))
    hand.wait(lambda: w.viewport.overlay_field.node != "plate")
    hand.key(Qt.Key_Return)
    hand.drag((0.05, 0.0, TOP), (0.1, 0.05, TOP))
    hand.wait(lambda: len(hand.nodes()) == 3 and not w.busy)
    assert w.cut_mode.cut is not None
    hand.key(Qt.Key_Return)
    hand.wait(lambda: len(hand.nodes()) == 4 and not w.busy)


def test_a_drawn_box_is_pulled_up_into_a_block(hand):
    w, v = hand.w, hand.v
    hand.drag((-0.05, -0.05, TOP), (0.05, 0.03, TOP))
    at = hand.px((0.05, 0.03, TOP))
    hand.move(at + QPoint(0, -120))
    cut = w.cut_mode.cut
    assert cut.mode == "join" and "Join box" in v.field_label[0]
    hand.wait(lambda: v.overlay_field.field.distance(np.array([[0.0, 0.0, TOP + 0.5 * cut.depth]]))[0] < 0)
    hand.move(at + QPoint(0, 40))
    assert cut.mode == "cut"
    hand.move(at + QPoint(0, -120))
    high = cut.depth
    hand.click(at + QPoint(0, -120))
    hand.wait(lambda: len(hand.nodes()) == 3 and not w.busy)
    assert abs(hand.shown().distance(np.array([[0.0, 0.0, TOP + high]]))[0]) < 1e-6
    assert w.field_tool_settings["mode"] == "cut"  # the next one is a cut again, as deep as cuts were
    assert w.field_tool_settings["cut_depth"] == pytest.approx(0.01)


def test_l_takes_the_cut_under_the_mouse_and_steps_back(hand):
    w = hand.w
    for a, b, n in (((-0.15, -0.1, TOP), (-0.05, -0.02, TOP), 3), ((0.05, 0.0, TOP), (0.13, 0.08, TOP), 4)):
        hand.wait(lambda: w.viewport.overlay_field is not None)
        hand.drag(a, b)
        hand.key(Qt.Key_Return)
        hand.wait(lambda n=n: len(hand.nodes()) == n and not w.busy)
    first, second = (k for k, n in hand.nodes().items() if n["type"] == "field_outline")
    before = copy.deepcopy(w.engine.scene.graph)
    floor = np.array([[-0.1, -0.06, 0.01]])
    hand.wait(lambda: abs(w.viewport.overlay_field.field.distance(floor)[0]) < 1e-6)
    hand.move(tuple(floor[0]))
    hand.key(Qt.Key_L)
    assert w.cut_mode.cut.cutter == first
    hand.key(Qt.Key_L)
    assert w.cut_mode.cut.cutter == second
    hand.key(Qt.Key_L)
    assert w.cut_mode.cut.cutter == first
    hand.key(Qt.Key_J)  # changed by a key alone: L must not drop it
    hand.key(Qt.Key_L)
    assert w.cut_mode.cut.cutter == first and w.cut_mode.cut.mode == "join"
    hand.key(Qt.Key_Escape)
    assert w.engine.scene.graph == before
    hand.move((0.0, 0.14, TOP))  # on no cut: the last one
    hand.key(Qt.Key_L)
    assert w.cut_mode.cut.cutter == second


def test_ctrl_double_click_repeats_the_last_cut(hand):
    w, v = hand.w, hand.v
    hand.drag((-0.15, -0.1, TOP), (-0.05, -0.02, TOP))
    hand.key(Qt.Key_B)
    hand.key(Qt.Key_E)
    hand.move(hand.px((-0.05, -0.02, TOP)) + QPoint(0, 20))
    hand.key(Qt.Key_Return)
    hand.wait(lambda: len(hand.nodes()) == 3 and not w.busy)
    last = w.cut_mode.last
    spot = hand.px((0.1, 0.05, TOP))
    QTest.mousePress(v, Qt.LeftButton, Qt.ControlModifier, spot)
    hand.move(spot + QPoint(2, 1), Qt.ControlModifier, Qt.LeftButton)  # the hand slips a little
    QTest.mouseRelease(v, Qt.LeftButton, Qt.ControlModifier, spot + QPoint(2, 1))
    assert w.cut_mode.cut is None
    QTest.mouseDClick(v, Qt.LeftButton, Qt.ControlModifier, spot)
    cut = w.cut_mode.cut
    assert cut is not None and cut is not last and cut.cutter is None and v.field_drag is None
    assert cut.at == pytest.approx([0.1, 0.05, TOP], abs=2e-3) and cut.depth == last.depth
    assert cut.p["corner"] == last.p["corner"] > 0 and cut.p["size"] == last.p["size"]
    assert cut.p["mirror_at"][:2] == pytest.approx([-0.1, -0.05], abs=2e-3)  # still the middle of the part
    hand.key(Qt.Key_Space)  # as deep as the last one, not right through
    hand.wait(lambda: len(hand.nodes()) == 4 and not w.busy)
    assert abs(hand.shown().distance(np.array([[0.1, 0.05, TOP - last.depth]]))[0]) < 1e-6
