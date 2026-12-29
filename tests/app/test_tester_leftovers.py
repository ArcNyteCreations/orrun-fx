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
from PySide6.QtWidgets import QWidget  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402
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
    assert m.rig_node is None and not any(n["type"] == "rig" for n in w.engine.scene.graph["nodes"].values())  # looking changes nothing
    m.start_bone()  # the first tool makes the rig, and starts by itself then
    assert not m.bone_placing
    settle(app, w)
    assert m.bone_placing and m.rig_node
    assert w.slider.value() == 10  # the bones go where the object is at this frame, so the time stays
    w.frame_selected() if hasattr(w, "frame_selected") else None
    settle(app, w)
    r = w.viewport.clear_rect()
    QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, QPoint(int(r.left()) + 90, int(r.bottom()) - 60))
    settle(app, w)
    assert not m.bones() and "No bone there" in m.why_no_joints() and "No bone there" in w.rig_panel.list_label.text()
    for dz in (-0.2, 0.2):
        QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, spot(w, key, dz, 10.0))
        settle(app, w)
    assert len(m.bones()) == 1 and not m.bone_why
    b = next(iter(m.bones().values()))  # from click to click: a block has one middle, and both ends landed on it
    assert b["tail"][2] - b["head"][2] > 0.25
    first = m.bone
    assert m.bone_placing and "tail" in m.why_no_joints()  # it goes on from there until Esc
    QTest.mouseClick(w.viewport, Qt.LeftButton, Qt.NoModifier, spot(w, key, -0.2, 10.0))
    settle(app, w)
    assert len(m.bones()) == 2 and m.bone != first
    assert np.allclose(m.bones()[m.bone]["head"], b["tail"], atol=1e-6)
    end = m._project([m.bones()[m.bone]["tail"]])[0][0]  # it ends behind the click, not at a middle further off (judges, 2026-12-28)
    assert np.hypot(*(np.array(end[:2]) - [spot(w, key, -0.2, 10.0).x(), spot(w, key, -0.2, 10.0).y()])) < 6
    assert set(m.bones()) == {"Bone", "Bone.001"}  # a cube has no left or right limbs: Blender's names
    w.viewport.grab()
    tags = m._tags
    assert not any(a.intersects(b) for i, a in enumerate(tags) for b in tags[i + 1:])
    QTest.keyClick(w.viewport, Qt.Key.Key_Escape)
    assert not m.bone_placing


def test_fog_keeps_the_default_light(app, w):
    add(app, w, "field_box")
    said = []
    w.stage.set_light, before = lambda label, *_a: said.append(label), w.stage.set_light
    for change, label, lamps in (({"atmosphere": {}}, "Default Studio", 0), ({"backdrop": {}}, "Default Studio", 0),
                                 ({"world": {"kind": "sky"}}, "Custom Light", 1)):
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


def test_another_scene_asks_to_save_this_one_first(app, w, tmp_path, monkeypatch):  # noqa: F811
    from orrunfx.app.stage import dialogs

    add(app, w, "field_box")
    w.ask_to_save, asked = True, []
    answers = iter(["cancel", "save"])
    monkeypatch.setattr(dialogs, "ask_save", lambda *a, **k: asked.append(a[-1]) or next(answers))
    w.new_scene()
    settle(app, w)
    assert len(asked) == 1 and len(w.engine.scene.graph["nodes"]) > 0, "Cancel keeps the scene"
    w.scene_path = str(tmp_path / "kept.orrun")
    w.new_scene()
    settle(app, w)
    assert len(asked) == 2 and "field_box" in (tmp_path / "kept.orrun").read_text() and w.scene_path is None
    w.ask_to_save = False


def test_t_over_the_graph_editor_is_not_the_views_key(app, w, monkeypatch):  # noqa: F811
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent

    add(app, w, "field_box")
    e = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_T, Qt.KeyboardModifier.NoModifier, "t")
    monkey = []
    w.viewport.on_view_key = lambda ev: monkey.append(ev.key()) or True
    w.curves_dock.show()
    w.curves.show()
    w.curves.setFocus()
    monkeypatch.setattr("orrunfx.app.viewport.QApplication.focusWidget", lambda: w.curves)
    w.viewport.keyPressEvent(e)
    assert monkey == []
    monkeypatch.undo()
    w.viewport.setFocus()
    w.viewport.keyPressEvent(e)
    assert monkey == [Qt.Key.Key_T]


def test_bevel_takes_the_edges_of_a_picked_face(app, w):  # noqa: F811
    add(app, w, "field_box")
    m = w.edit_mode
    m.set_mode("edit")
    settle(app, w)
    m.set_select_mode("face")
    m.selection = [next(s.name for s in m._features() if s.kind == "face")]
    m.start("bevel")
    assert m.modal is not None and m.modal.kind == "bevel" and len(m.selection) == 4
    m.cancel_modal()


def test_an_opened_scene_is_in_view_and_a_new_one_has_the_usual_range(app, w, tmp_path):  # noqa: F811
    add(app, w, "field_box")
    path = str(tmp_path / "far.orrun")
    w.engine.save_scene(path)
    w.set_play_range(0, 60)
    w._keep_range()
    settle(app, w)
    w.viewport.camera.distance = 500.0
    w.open_path(path)
    settle(app, w)
    wait_until(lambda: w.viewport.camera.distance < 50.0, 20, pump=app.processEvents)
    w.new_scene()
    settle(app, w)
    assert w.slider.range_out == w._usual_end


def test_a_bevel_shows_its_segments_and_profile_and_is_marked_where_it_is(app, w):  # noqa: F811
    add(app, w, "field_box")
    m = w.edit_mode
    m.set_mode("edit")
    settle(app, w)
    m.set_select_mode("edge")
    edge = next(s.name for s in m._features() if s.kind == "edge")
    m.selection = [edge]
    m._send_op("bevel", [edge], 0.2, profile="round", segments=0)
    settle(app, w)
    m.active_op = 0
    m._sync_ui()
    box = w.findChild(QWidget, "editModeProfile")
    assert box is not None and box.currentText() == "Round"
    assert len(m._bevelled[edge]) == 2, "the two lines where the bevel meets its faces"
    box.setCurrentIndex(box.findData("chamfer"))
    box.activated.emit(box.currentIndex())
    settle(app, w)
    assert '"chamfer"' in w.engine.scene.graph["nodes"][m.edit_node()]["params"]["ops"]


def test_a_place_field_has_its_key_diamond(app, w):  # noqa: F811
    from orrunfx.app.main_window import KeyButton

    def state():
        settle(app, w)
        settle(app, w)
        return {b.accessibleName(): b for b in w.findChildren(KeyButton) if b.accessibleName().startswith("key ")}

    add(app, w, "field_box")
    assert state()["key location X"].state == "none"
    w.ops.key("location")
    now = state()
    assert now["key location X"].state == "keyed" and now["key rotation X"].state == "none"
    now["key location X"].clicked.emit()
    now = state()
    assert now["key location X"].state == "none" and now["key location Y"].state == "keyed"


def test_a_new_scene_and_jump_to_start_go_to_the_first_frame(app, w):
    w.slider.setValue(20)
    w.new_scene()
    settle(app, w)
    assert w.slider.value() == 0
    w.set_play_range(5, 60)
    w.slider.setValue(30)
    w.jump_start()
    assert w.slider.value() == 5


def test_a_nodes_field_shows_a_keyed_value_at_this_frame(app, w):
    key = add(app, w, "field_sphere")
    node = w.engine.scene.graph["display"] if key not in w.engine.scene.graph["nodes"] else key
    w._graph_edit("set_keyframe", node=node, param="radius", frame=0.0, value=0.2)
    w._graph_edit("set_keyframe", node=node, param="radius", frame=20.0, value=0.6)
    settle(app, w)
    item = w.node_view.items_by_id[node]
    for frame, value in ((0, 0.2), (10, 0.4), (20, 0.6)):
        w.slider.setValue(frame)
        settle(app, w)
        wait_until(lambda value=value: item.param_now("radius") == pytest.approx(value, abs=0.02), 10, pump=app.processEvents)


def test_a_new_armature_goes_into_the_picked_shape_also_while_another_is_rigged(app, w):
    first = add(app, w, "field_box")
    w.add_armature()
    settle(app, w)
    second = add(app, w, "field_sphere")
    w.ops.select(second)
    w.add_armature()
    settle(app, w)
    assert w.rig_mode.active and w.rig_mode.came_with == [second] != [first]
    assert w.rig_mode.bones()


def test_the_first_light_is_alone_also_in_a_scene_with_fog(app, w):
    w.engine.set_lighting(atmosphere={})
    w.engine.add_light("sun")
    assert [li["name"] for li in w.engine.get_lighting()["lights"]] == ["Sun"]


def test_a_simulated_object_says_what_is_kept_of_it(app, w):
    w.add_object("rigid_box")
    settle(app, w)
    name = w.engine.scene.object_names()[0]
    w.selected = name
    w._fill_props()
    settle(app, w)
    assert "simulated" in w.cache_label.text() or "frames" in w.cache_label.text()


def test_the_dope_sheet_is_in_the_window_menu(app, w):
    w.window_menu.aboutToShow.emit()
    assert not w.act_dope.isEnabled() and "press I" in w.act_dope.toolTip()
    key = add(app, w, "field_box")
    w.engine.key_objects([key], 0.0)
    w._refresh_scene()
    w._refresh_dope()
    w.window_menu.aboutToShow.emit()
    assert w.act_dope.isEnabled() and w.act_dope.isChecked() and not w.scene_dope.isHidden()
    w.act_dope.trigger()
    assert w.scene_dope.isHidden() and w.scene_dope.wanted_height() == 0
    w.act_dope.trigger()
    assert not w.scene_dope.isHidden()


def test_a_free_handle_leaves_the_object_page_whole_and_undo_stops_at_the_opened_file(app, w, tmp_path):
    """A key with handles is stored in another form, and the page came up empty; Ctrl+Z after opening a file went back to the
    scene before it, under the file's name (judges, 2026-12-28)."""
    key = add(app, w, "field_box")
    got = w.engine.key_object(key, 0.0)
    w.engine.set_keyframes(got["node"], "translate.x", [{"f": 0.0, "v": 0.0, "i": "bezier", "ht": "free", "hl": [-1.0, 0.0], "hr": [1.0, 0.0]}, [10.0, 1.0]])
    w._refresh_scene()
    w.ops.select(key)
    settle(app, w)
    assert w._chan_state(got["node"], "translate.x") == "keyed"
    path = str(tmp_path / "s.orrun")
    w.engine.save_scene(path)
    w.open_path(path, asked=True)
    settle(app, w)
    assert not w.undo_btn.isEnabled()
    w.undo()
    settle(app, w)
    assert w.engine.list_objects()["objects"]
    w.engine.add_shape("field_sphere", "Ball")
    w._refresh_scene()
    w._update_undo_buttons()
    assert w.undo_btn.isEnabled()


def test_next_object_walks_through_shapes(app, w):
    a, b = add(app, w, "field_box"), add(app, w, "field_sphere")
    w.ops.set_picked([a])
    w.act_select_next.trigger()
    assert w.ops.several() == [b]
    w.act_select_next.trigger()
    assert w.ops.several() == [a]
    w._fill_select_menu()
    assert [x.isChecked() for x in w.select_objects_menu.actions()] == [True, False]


def test_a_rigid_body_is_picked_when_made_and_has_a_place_in_the_view(app, w):
    """Simulate > Rigid Bodies left the hidden shape selected, and Frame Selected went nowhere (judges, 2026-12-28)."""
    key = add(app, w, "field_box")
    w.field_to_physical()
    settle(app, w)
    settle(app, w)
    body = f"{key}_body"
    assert w.ops.several() == [body]
    corners = w.viewport.object_corners(body)
    assert corners is not None and abs((corners.max(0) - corners.min(0)) - 1.0).max() < 0.05


def test_an_eye_in_the_outliner_keeps_the_selection(app, w):
    """Clicking another row's eye selected that row (judges, 2026-12-28)."""
    a, b = add(app, w, "field_box"), add(app, w, "field_sphere")
    w.ops.set_picked([a])
    settle(app, w)
    tree = w.outliner
    row = next(it for it in tree.findItems("*", Qt.MatchWildcard | Qt.MatchRecursive) if w._row_key(it) == b)
    tree.scrollToItem(row)
    at = tree.visualItemRect(row).center()
    at.setX(tree.columnViewportPosition(1) + tree.columnWidth(1) // 2)
    QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.NoModifier, at)
    settle(app, w)
    assert w.ops.several() == [a] and not w.ops.shown(b)


def test_i_over_a_field_keys_that_setting(app, w, monkeypatch):
    """As in Blender: I keys the field under the mouse, and the object's place only elsewhere (judges, 2026-12-28)."""
    from PySide6.QtWidgets import QApplication, QDoubleSpinBox

    add(app, w, "field_box")
    settle(app, w)
    spin = next(s for s in w.findChildren(QDoubleSpinBox) if hasattr(s, "insert_key"))
    monkeypatch.setattr(QApplication, "widgetAt", staticmethod(lambda *_: spin.lineEdit()))
    QTest.keyClick(w.viewport, Qt.Key_I)
    settle(app, w)
    keyed = [(k, c) for k, n in w.engine.scene.graph["nodes"].items() for c in (n.get("anim") or {})]
    assert len(keyed) == 1


def test_g_in_the_dope_sheet_never_moves_the_object(app, w):
    key = add(app, w, "field_box")
    w.engine.key_objects([key], 0.0)
    w._refresh_scene()
    w.ops.select(key)
    settle(app, w)
    sheet = w.scene_dope.sheet
    sheet.model.selected = set()
    sheet.setFocus()
    QTest.keyClick(sheet, Qt.Key_G)
    QTest.keyClick(sheet, Qt.Key_S)
    assert not w.ops.moving


def test_object_menu_grays_what_cannot_work_and_says_why(app, w):
    add(app, w, "field_box")
    settle(app, w)
    w._object_can()
    for a in (w.boolean_menu.menuAction(), w.act_let_go, w.act_hang):
        assert not a.isEnabled() and a.toolTip()
    w._menu_shut()
    assert w.act_let_go.isEnabled()


def test_the_side_views_find_the_first_shape_of_a_new_scene(app, w):
    w.resize(1920, 1080)
    add(app, w, "field_box")
    w.set_workspace("Animate")
    settle(app, w)
    v = w.viewport
    for p in v.each_view():
        v.camera.frame([-4000.0] * 3, [4000.0] * 3)  # they stood back for a landscape
    w._may_leave = lambda: True
    w.new_scene()
    settle(app, w)
    add(app, w, "field_box")
    settle(app, w)
    assert len(v.view_list) == 3
    for p in v.each_view():
        if p is not v.view_now:
            assert v.camera.distance < 20, p.id


def test_scrolling_past_a_field_leaves_the_keys_where_they_are(app, w):
    from PySide6.QtWidgets import QAbstractSpinBox, QComboBox

    add(app, w, "field_box")
    fields = [f for f in w.params.findChildren(QAbstractSpinBox) + w.params.findChildren(QComboBox) if f.isVisible()]
    assert fields and not [f.accessibleName() for f in fields if f.focusPolicy() == Qt.FocusPolicy.WheelFocus]
