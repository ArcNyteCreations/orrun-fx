# SPDX-License-Identifier: GPL-3.0-or-later
"""Painting skin weights on a person with the mouse (docs/POSING.md, "Skin weights")."""

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QDialogButtonBox, QDoubleSpinBox, QPushButton, QSlider

from orrunfx.character import weights as W
from orrunfx.solvers.character import load_character

from test_pose_page import _xy, ann, app, find, package, settle, w  # noqa: F401 - fixtures


def share(w, joint, at=None):  # noqa: F811
    """How much of the skin follows ``joint`` in the scene; ``at``: at these places."""
    ch = load_character(ann(w))
    net = W.net_of(ch)
    s = W.dense(ch.body, len(ch.skeleton.joints))[net.first][:, net.section(joint)].sum(1)
    return s if at is None else s[at]


def on(w, app):  # noqa: F811
    find(w, QPushButton, "weights").click()
    app.processEvents()
    assert w.weights.on and w.rig.gizmos() == []
    return w.weights


def spot(w, p, joint, out=0.0):  # noqa: F811
    """A place of the skin that faces the view, near the middle of ``joint``'s bone: (its number, where it is on the screen)."""
    k = p.net.bone(joint)
    mid = 0.5 * (p.net.at[k] + p.net.tip(k))
    near = p.net.tree.query_ball_point(mid, 0.09)
    for i in sorted(near, key=lambda i: np.linalg.norm(p.net.x[p.net.first[i]] - mid)):
        x, y = _xy(w, p._pts[i])
        hit = p.hit(QPointF(x, y))
        if hit is not None and np.linalg.norm(hit[0] - p._pts[i]) < 0.004:
            return i, QPoint(round(x), round(y))
    raise AssertionError(f"no skin of {joint} faces the view")


def move(v, at):
    """The mouse goes there (QTest's own move is not sent while the window is not the active one)."""
    e = QMouseEvent(QEvent.Type.MouseMove, QPointF(at), QPointF(v.mapToGlobal(at)), Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(v, e)


def test_a_drag_paints_and_undo_takes_it_back(w, app):  # noqa: F811
    p = on(w, app)
    p.pick("l_lowarm")
    i, at = spot(w, p, "l_uparm")
    before = share(w, "l_lowarm", i)
    assert before < 0.05
    colour = p._rgb[i].copy()
    v = w.viewport
    p.set("strength", 0.8)
    move(v, at)
    assert "Left upper arm" in p.here.text() or "shoulder" in p.here.text().lower(), p.here.text()
    QTest.mousePress(v, Qt.MouseButton.LeftButton, pos=at)
    move(v, at + QPoint(3, 3))
    assert p.w[i, p.net.section("l_lowarm")].sum() > 0.7  # the skin shows it before the button is let go
    assert p._rgb[i][0] > colour[0]  # from blue towards red
    assert share(w, "l_lowarm", i) == before
    QTest.mouseRelease(v, Qt.MouseButton.LeftButton, pos=at + QPoint(3, 3))
    settle(w, app, lambda: share(w, "l_lowarm", i) > 0.7)
    assert np.allclose(p.w, W.dense(load_character(ann(w)).body, len(p.net.joints))[p.net.first], atol=1e-3)
    w.engine.undo()
    assert share(w, "l_lowarm", i) == before


def test_ctrl_takes_away_shift_smooths_escape_calls_it_off(w, app):  # noqa: F811
    p, v = on(w, app), w.viewport
    p.pick("l_lowarm")
    i, at = spot(w, p, "l_lowarm")
    was = p.w.copy()
    QTest.mousePress(v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier, at)
    assert p._stroke[0] == "subtract" and p.w[i, p.net.section("l_lowarm")].sum() < was[i, p.net.section("l_lowarm")].sum()
    QTest.keyClick(v, Qt.Key.Key_Escape)
    assert p._stroke is None and np.array_equal(p.w, was) and "weights" not in ann(w).rig
    QTest.mouseRelease(v, Qt.MouseButton.LeftButton, pos=at)
    i, at = spot(w, p, "l_lowarm")
    QTest.mousePress(v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier, at)
    assert p._stroke[0] == "smooth"
    QTest.mouseRelease(v, Qt.MouseButton.LeftButton, pos=at)
    settle(w, app, lambda: "weights" in ann(w).rig)


def test_the_brush_by_keys_and_by_the_page(w, app):  # noqa: F811
    p, v = on(w, app), w.viewport
    QTest.keyClick(v, Qt.Key.Key_BracketRight)
    assert p.radius > 0.03
    size = w.pose_page.findChild(QSlider, "weights_radius_slider")
    size.setValue(1000)
    assert abs(p.radius - 0.25) < 1e-6
    QTest.keyClick(v, Qt.Key.Key_X)
    assert p.mirror and w.pose_page.findChild(QCheckBox, "weights_mirror").isChecked()
    w.pose_page.findChild(QPushButton, "weights_set").click()
    assert p.how == "set" and w.pose_page.findChild(QSlider, "weights_value_slider").isEnabled()
    _i, at = spot(w, p, "l_lowleg")
    move(v, at)
    r = p.radius
    QTest.keyClick(v, Qt.Key.Key_F)
    move(v, at - QPoint(40, 0))
    assert p.radius < r
    QTest.mouseClick(v, Qt.MouseButton.RightButton, pos=at - QPoint(40, 0))
    assert p.radius == r  # called off
    move(v, at)
    QTest.keyClick(v, Qt.Key.Key_I)
    assert p.joint == "l_lowleg"  # the bone under the mouse


def test_the_tools_and_the_lock(w, app):  # noqa: F811
    p = on(w, app)
    p.pick("l_lowarm")
    page = w.pose_page
    page.findChild(QPushButton, "weights_tool_envelope").click()
    d = p.dialog
    d.findChild(QDoubleSpinBox, "weights_radius").setValue(0.12)
    had = share(w, "l_lowarm").sum()
    d.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
    settle(w, app, lambda: share(w, "l_lowarm").sum() > had + 1)
    page.findChild(QPushButton, "weights_tool_mirror").click()
    settle(w, app, lambda: abs(share(w, "r_lowarm").sum() / share(w, "l_lowarm").sum() - 1) < 0.05)
    page.findChild(QPushButton, "weights_restore_all").click()
    settle(w, app, lambda: "weights" not in ann(w).rig)
    page.findChild(QCheckBox, "weights_lock").click()
    settle(w, app, lambda: ann(w).rig.get("weight_locks") == ["l_lowarm"])
    _i, at = spot(w, p, "l_lowarm")
    QTest.mouseClick(w.viewport, Qt.MouseButton.LeftButton, pos=at)
    assert p._stroke is None and "weights" not in ann(w).rig


def test_leaving_brings_the_controls_back(w, app):  # noqa: F811
    on(w, app)
    QTest.keyClick(w.viewport, Qt.Key.Key_Escape)
    assert not w.weights.on and w.rig.gizmos() and not w.viewport.live_characters
    w.paint_weights()
    assert w.weights.on
    w.rig.set_on(False)
    assert not w.weights.on
