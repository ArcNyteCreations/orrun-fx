# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: F811 (the fixtures `app` and `w` are imported)
"""Edit > Preferences: every setting has a field that changes it, a way back, and the user's own keys reach the editors."""

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QCheckBox, QComboBox
from orrunfx.app import keymap as KM
from orrunfx.app import prefs as P
from orrunfx.app import prefs_names as N
from orrunfx.app import viewport as VP
from orrunfx.app.own_keys import OwnKeys, tables
from orrunfx.app.preferences_window import KeyBox
from test_object_ops import add, app, settle, w  # noqa: F401 - the fixtures too


@pytest.fixture
def page(app, w):
    w.show_preferences()
    yield w.preferences
    w.preferences.close()


def rid(action, context):
    return KM.row_id(next(k for k in KM.KEYMAP if k.action == action and k.context == context))


def other(s):
    if s.kind == "bool":
        return not s.default
    if s.kind == "choice":
        return next(o for o in s.options() if o != s.default)
    return s.default + s.step if s.default + s.step <= s.hi else s.default - s.step


def test_every_setting_has_a_field_that_changes_it_and_a_way_back(app, w, page, monkeypatch):
    monkeypatch.setattr(w.prefs_link, "_apply", lambda *_: None)  # what each does is test_prefs.py's
    seen = set()
    for name in P.SECTIONS:
        page.open_section(name)
        for key, row in list(page.rows.items()):
            seen.add(key)
            s = row.s
            if s.kind in ("path", "text"):
                new = "/somewhere"
                row.edit.setText(new)
                row.edit.editingFinished.emit()
            else:
                try:
                    new = other(s)
                except StopIteration:  # one graphics card on this computer: nothing else to choose
                    continue
                if isinstance(row.field, QCheckBox):
                    row.field.click()
                elif isinstance(row.field, QComboBox):
                    i = row.field.findData(new)
                    row.field.setCurrentIndex(i)
                    row.field.activated.emit(i)
                else:
                    row.field.setValue(new)
            assert page.prefs.get(key) == pytest.approx(new) if s.kind == "float" else page.prefs.get(key) == new, key
            assert not row.mark.isHidden() and not row.back.isHidden(), key
            row.back.click()
            assert page.prefs.get(key) == s.default and row.mark.isHidden(), key
        if page.extra is not None:
            seen |= {s.key for s in P.SETTINGS if s.section == name and s.kind == "map"}
    assert seen == {s.key for s in P.SETTINGS}


def test_search_finds_a_setting_of_any_section(app, w, page):
    page.finder.setText("smooth view")
    assert "nav.smooth_view" in page.rows
    page.finder.setText("no such thing at all")
    assert not page.rows
    page.open_section("save")
    assert "save.prompt" in page.rows and not page.finder.text()


def test_a_section_and_all_settings_go_back(app, w, page):
    w.prefs.set("nav.orbit_speed", 2.0)
    w.prefs.set("edit.precision", 0.5)
    page.open_section("navigation")
    page.buttons["section"].click()
    assert w.prefs.get("nav.orbit_speed") == 1.0 and w.prefs.get("edit.precision") == 0.5


def test_settings_go_to_a_file_and_come_back(app, w, page, tmp_path):
    w.prefs.set("nav.orbit_speed", 2.0)
    page.export_to(str(tmp_path / "mine.json"))
    w.prefs.reset_all()
    page.import_from(str(tmp_path / "mine.json"))
    assert w.prefs.get("nav.orbit_speed") == 2.0 and "Took 1 setting" in page.said.text()


def test_one_window_and_the_menu_row_opens_it(app, w):
    w.act_preferences.trigger()
    first = w.preferences
    w.act_preferences.trigger()
    assert w.preferences is first and first.isVisible()
    first.close()
    w.act_preferences.trigger()
    assert w.preferences.isVisible()
    w.preferences.close()


# -- keys --------------------------------------------------------------------------------------------------------
def test_a_taken_key_is_named_and_refused(app, w, page):
    k = next(k for k in KM.KEYMAP if k.action == "Save Scene")
    box = KeyBox(page, k, w.prefs)
    QTest.keyClick(box, Qt.Key.Key_O, Qt.KeyboardModifier.ControlModifier)
    assert "Open Scene" in box.words.text() and not box.ok.isEnabled()
    QTest.keyClick(box, Qt.Key.Key_F7)
    assert box.keys == "F7" and box.ok.isEnabled()
    box.take("")
    assert box.keys == "" and box.ok.isEnabled()


def test_the_keymap_page_shows_and_resets_a_key(app, w, page):
    page.open_section("keymap")
    save = rid("Save Scene", "window")
    page.extra.put(save, "F7")
    assert page.extra.items[save].text(1) == "F7" and w.act_save_quick.shortcut().toString() == "F7"
    page.extra.tree.setCurrentItem(page.extra.items[save])
    page.extra.reset.click()
    assert w.act_save_quick.shortcut().toString() == "Ctrl+S"
    assert set(page.extra.items) == {KM.row_id(k) for k in KM.KEYMAP if k.status == "live"}


def test_an_editors_key_moves_and_the_old_one_goes_quiet(app, w):
    add(app, w, "field_sphere")
    w.prefs.set("keymap.overrides", {rid("Rotate", "viewport"): "J"})
    QTest.keyClick(w.viewport, Qt.Key.Key_R)
    assert not w.ops.moving
    QTest.keyClick(w.viewport, Qt.Key.Key_J)
    assert w.ops.moving and w.ops.kind == "turn"
    w.ops.cancel()
    w.prefs.reset("keymap.overrides")
    QTest.keyClick(w.viewport, Qt.Key.Key_R)
    assert w.ops.moving
    w.ops.cancel()


def test_a_cloth_tools_key_moves_too(app, w):
    was = w.workspace
    w.set_workspace("Cloth")
    w.prefs.set("keymap.overrides", {rid("Pin Tool", "viewport.cloth"): "J"})
    try:
        assert w.key_context(w.viewport) == "viewport.cloth"
        QTest.keyClick(w.viewport, Qt.Key.Key_P)
        assert getattr(w, "cloth_tool", None) != "cloth_pin"
        QTest.keyClick(w.viewport, Qt.Key.Key_J)
        assert w.cloth_tool == "cloth_pin"
    finally:
        w.prefs.reset("keymap.overrides")
        w.set_tool("select")
        w.set_workspace(was)


def test_two_editor_keys_swap(app, w):
    r, s = rid("Rotate", "viewport"), rid("Scale", "viewport")
    assert KM.override_problems({r: "S", s: "R"}) == []
    assert tables({r: "S", s: "R"})["viewport"] == {"S": "R", "R": "S"}


def test_a_wider_key_never_becomes_a_narrower_editors_own(app, w):
    own = OwnKeys(w, w.key_context)
    own.tables = tables({rid("Frame Selected", "viewport"): "J"})
    assert own.stands_for("viewport.model", "J") == (True, "F")
    assert own.stands_for("viewport.edit", "J") == (False, "J")  # F is Grid Fill in Edit Mode


# -- what the new settings do ------------------------------------------------------------------------------------
def test_the_view_says_only_what_is_asked(app, w):
    if w.stage is None:
        pytest.skip("Stage layout only")
    w.prefs.set("interface.view_name", False)
    w.prefs.set("interface.object_info", False)
    assert "Perspective" not in w.stage.view_text.text() and "(" not in w.stage.view_text.text()
    w.prefs.set("interface.nav_gizmo", False)
    assert w.stage.axis_ball.isHidden() and all(b.isHidden() for b in w.stage.nav_buttons.values())
    w.prefs.set("interface.nav_gizmo", True)
    w.prefs.set("interface.nav_size", 140)
    assert w.stage.axis_ball.width() == 140


def test_the_view_glides_and_a_drag_ends_it_where_it_was_going(app, w):
    v = w.viewport
    v.glide_ms = 60_000
    was = v.camera.pose_now()
    v.set_view("top")
    assert v.camera.pose_now() == pytest.approx(was)
    v.settle()
    assert v.camera.pitch == pytest.approx(np.radians(v.camera.VIEWS["top"][1]))
    v.set_view("front")
    v.nav_drag("orbit", 0, 0)
    assert v.camera.yaw == pytest.approx(np.radians(v.camera.VIEWS["front"][0]))
    v.glide_ms = 0


def test_orbit_turns_about_what_is_picked(app, w):
    add(app, w, "field_sphere")
    v, mid = w.viewport, w._middle_of_picked()
    v.camera.target = np.asarray(mid) + [3.0, 0.0, 0.0]
    w.prefs.set("nav.orbit_selection", True)
    far = np.linalg.norm(v.camera.eye() - mid)
    v.nav_drag("orbit", 80, 0)
    assert np.linalg.norm(v.camera.eye() - mid) == pytest.approx(far, rel=1e-6)


def test_zoom_axis_threshold_and_handle_size(app, w):
    from orrunfx.app import handles_view as HV

    v = w.viewport
    w.prefs.set("nav.zoom_axis", "horizontal")
    d = v.camera.distance
    v.nav_drag("zoom", 0, 50)
    assert v.camera.distance == pytest.approx(d)
    v.nav_drag("zoom", 50, 0)
    assert v.camera.distance < d
    w.prefs.set("edit.handle_size", 150)
    w.prefs.set("edit.drag_threshold", 12)
    assert HV.SIZE == 150 and VP.DRAG_START == 12
    w.prefs.reset_all()
    assert HV.SIZE == 90 and VP.DRAG_START == 5


def test_numbers_as_the_number_pad(app, w):
    QTest.keyClick(w.viewport, Qt.Key.Key_7)
    assert not w.view_buttons["top"].isChecked()
    w.prefs.set("nav.emulate_numpad", True)
    QTest.keyClick(w.viewport, Qt.Key.Key_7)
    assert w.view_buttons["top"].isChecked()


def test_insert_keyframe_keys_what_is_asked(app, w, monkeypatch):
    add(app, w, "field_sphere")
    sent = []
    monkeypatch.setattr(w, "_graph_edit", lambda name, **kw: sent.append(kw["what"]))
    w.prefs.set("anim.key_channels", "rotation")
    QTest.keyClick(w.viewport, Qt.Key.Key_I)
    assert sent == ["rotation"]


def test_a_new_shape_opens_in_edit_mode(app, w):
    w.prefs.set("edit.enter_edit", True)
    add(app, w, "field_sphere")
    assert w.edit_mode.mode == "edit"


def test_no_save_prompt_when_it_is_off(app, w, monkeypatch):
    monkeypatch.setattr(w, "ask_to_save", True)
    monkeypatch.setattr(w, "unsaved", lambda: True)
    assert w._may_close(lambda: "cancel") is False
    w.prefs.set("save.prompt", False)
    assert w._may_close(lambda: "cancel") is True
    monkeypatch.undo()


def test_temporary_files_go_where_they_are_told(app, w, tmp_path):
    import tempfile

    was = tempfile.gettempdir()
    w.prefs.set("paths.temp", str(tmp_path))
    assert tempfile.gettempdir() == str(tmp_path)
    w.prefs.set("paths.temp", str(tmp_path / "missing"))
    assert tempfile.gettempdir() == str(tmp_path) and "stay where they were" in w.notice_label.text()
    w.prefs.reset("paths.temp")
    assert tempfile.gettempdir() == was


def test_every_live_row_of_an_editor_can_be_changed_or_is_a_gesture():
    fixed = [k.keys for k in KM.KEYMAP if k.status == "live" and k.context != "palette" and not KM.rebindable(k)]
    assert all(any(x in f for x in ("lick", "Drag", "Wheel", "LMB", "RMB", ", ", " / ")) for f in fixed), fixed
    assert KM.key_text("Enter") == "Return" and KM.key_text("Ctrl+Enter") == "Ctrl+Return" and KM.key_text("Num+Enter") == "Num+Enter"
    assert N.setting("nav.smooth_view")
