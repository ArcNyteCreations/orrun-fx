# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 - pytest fixtures shared from test_object_ops
"""What the testers of 2026-12-27 still found: the Bone tool that did nothing on a moving object, fog that took the default
light away, and labels and lines that ran under the bars."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QImage, QPainter  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from test_object_ops import add, app, settle, w  # noqa: E402,F401 - fixtures


def spot(w, key, dz, frame):
    p = np.array(w.engine.object_middle(key, frame)) + [0.0, 0.0, dz]
    x = w.viewport.project(p)[0][0]
    return QPoint(int(x[0]), int(x[1]))


def test_the_bone_tool_works_on_an_object_that_has_moved_and_says_why_a_click_misses(app, w):
    key = add(app, w, "field_box")
    w.engine.key_objects([key], 0.0)
    w.engine.place_object(key, location=[0.0, 3.0, 0.5], frame=10.0)
    w.engine.key_objects([key], 10.0)
    w._refresh_scene()
    w.slider.setValue(10)
    settle(app, w)
    w.edit_mode.set_mode("rig")
    m = w.rig_mode
    m.rig_node, node = None, m.rig_node  # Bone pressed before the rig is made: it starts by itself then
    m.start_bone()
    assert not m.bone_placing
    m.rig_node = node
    settle(app, w)
    assert m.bone_placing and m.rig_node
    assert w.slider.value() == 0 and "frame 0" in m.why_no_joints()
    w.frame_selected() if hasattr(w, "frame_selected") else None
    settle(app, w)
    r = w.viewport.clear_rect()
    QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, QPoint(int(r.left()) + 90, int(r.bottom()) - 60))
    settle(app, w)
    assert not m.bones() and "No bone there" in m.why_no_joints() and "No bone there" in w.rig_panel.list_label.text()
    for dz in (-0.2, 0.2):
        QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, spot(w, key, dz, 0.0))
        settle(app, w)
    assert len(m.bones()) == 1 and not m.bone_why
    b = next(iter(m.bones().values()))  # from click to click: a block has one middle, and both ends landed on it
    assert b["tail"][2] - b["head"][2] > 0.25


def test_fog_keeps_the_default_light(app, w):
    add(app, w, "field_box")
    said = []
    w.stage.set_light, before = lambda label, *_a: said.append(label), w.stage.set_light
    for change, label, lamps in (({"atmosphere": {}}, "Default studio", 0), ({"backdrop": {}}, "Default studio", 0),
                                 ({"world": {"kind": "sky"}}, "Custom light", 1)):
        w.engine.set_lighting(**change)
        w._show_light()
        assert said[-1] == label and len(w.loose.lamps()) == lamps
    w.stage.set_light = before
    w.lighting_panel.reload()
    assert not w.lighting_panel.fog_note.isHidden()  # the view of now draws no fog, and the page says so


def test_the_dope_sheet_calls_objects_by_their_names(app, w):
    key = add(app, w, "field_box")
    w.engine.place_object(key, location=[0.0, 1.0, 0.5])
    w.engine.key_objects([key], 0.0)
    w._refresh_scene()
    w._refresh_dope()
    m = w.scene_dope.sheet.model
    assert [m.label(r) for r in m.rows() if r[0] == "node"] == ["Cube"]


def test_labels_and_the_view_stay_between_the_bars(app, w):
    add(app, w, "field_box")
    r = w.viewport.clear_rect()
    assert r.top() >= w.stage.main_l.geometry().top() + w.stage.main_l.arm_h
    assert r.right() <= w.stage.region().width() < w.viewport.width()
    img = QImage(w.viewport.size(), QImage.Format_ARGB32)
    for at in (QPointF(r.right() - 2, r.top() + 90), QPointF(w.viewport.width() + 500, 5000), QPointF(-50, -50)):
        img.fill(0)
        p = QPainter(img)
        w.edit_mode._paint_label(p, "Bevel round R 20 mm\nwheel: segments", at)
        p.end()
        a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[..., 3]
        ys, xs = np.nonzero(a)
        assert r.adjusted(0, 0, 1, 1).contains(QRectF(QPointF(xs.min(), ys.min()), QPointF(xs.max(), ys.max())))


def test_a_new_camera_shows_its_settings_and_play_controls_have_their_menu(app, w):  # noqa: F811
    w.cameras_panel.new_camera()
    settle(app, w)
    settle(app, w)
    assert w.loose.picked() in w.loose.cameras(), "the new camera is what is picked"
    assert w.act_play in w.play_menu.actions() and w.act_play not in w.simulate_menu.actions()


def test_land_is_framed_before_the_terrain_bench_was_ever_open(app, w):  # noqa: F811
    assert getattr(w, "map_card", None) is None
    add(app, w, "field_box")
    w._frame_land()
