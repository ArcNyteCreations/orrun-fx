# SPDX-License-Identifier: GPL-3.0-or-later
"""The one hotkey map (app/keymap.py): no clashes, and every live shortcut in the app is listed in it."""

import pytest
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QApplication

from orrunfx.app import keymap as KM


def test_no_clashes():
    assert KM.clashes() == []


def test_a_clash_is_caught():
    bad = (KM.Key("window", "G", "Move Tool"), KM.Key("window", "G", "Grab Everything"),
           KM.Key("viewport", "G", "Something Else"))  # fmt: skip
    found = KM.clashes(bad)
    assert any("Grab Everything" in c for c in found) and any("shadow=True" in c for c in found)


def test_precedence_is_blenders():
    assert KM.lookup("viewport.sculpt", "F").action == "Brush Radius"
    assert KM.lookup("viewport", "F").action == "Frame Selected"
    assert KM.lookup("node_editor", "Home").action == "Frame All"
    assert KM.lookup("node_editor", "Ctrl+S").action == "Save Scene"  # falls through to the window


def test_every_context_is_known_and_every_row_complete():
    for k in KM.KEYMAP:
        assert k.context in KM.CONTEXTS, k
        assert k.status in ("live", "planned") and k.action and k.action[0].isupper(), k


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow()
    yield w
    w.close()


def test_every_live_window_shortcut_is_in_the_keymap(window):
    listed = {QKeySequence(k.keys).toString() for k in KM.KEYMAP if k.context == "window"}
    missing = []
    for a in window.actions():
        for seq in a.shortcuts():
            text = seq.toString()
            if text and text not in listed:
                missing.append(f"{text} ({a.text()})")
    assert not missing, f"add these to app/keymap.py: {missing}"


def test_overrides_rebind_and_refuse_clashes():
    save = KM.row_id(next(k for k in KM.KEYMAP if k.action == "Save Scene"))
    assert save == "window|Save Scene|Ctrl+S"
    km = KM.with_overrides({save: "Ctrl+Alt+S"})
    assert any(k.keys == "Ctrl+Alt+S" and k.action == "Save Scene" for k in km)
    assert not any(k.action == "Save Scene" for k in KM.with_overrides({save: ""}))  # unbound
    assert KM.override_problems({save: "Ctrl+Alt+S"}) == []
    assert KM.override_problems({save: "Ctrl+O"})  # Open Scene has it
    assert KM.override_problems({"viewport|Frame Selected|F": "G"})  # Move has it
    assert KM.override_problems({"viewport|Frame Selected|F": "J"}) == []
    assert KM.override_problems({"viewport|Object Menu (Add Menu on nothing)|Right-click": "J"})  # a gesture stays
    assert KM.override_problems({"window|Nope|Q": "Q"})


def test_every_rebindable_row_has_its_action(window):
    rows = [KM.row_id(k) for k in KM.KEYMAP if k.context == "window" and KM.rebindable(k)]
    assert sorted(rows) == sorted(window.prefs_link.key_actions)


def test_preferences_rebind_live(window):
    save = "window|Save Scene|Ctrl+S"
    window.prefs.set("keymap.overrides", {save: "Ctrl+Alt+S"})
    assert window.act_save_quick.shortcut().toString() == QKeySequence("Ctrl+Alt+S").toString()
    window.prefs.set("keymap.overrides", {save: "Ctrl+O"})  # clashes with Open: refused, the old key stays
    assert window.act_save_quick.shortcut().toString() == QKeySequence("Ctrl+Alt+S").toString()
    assert "Keymap not changed" in window.notice_label.text()
    window.prefs.reset("keymap.overrides")
    assert window.act_save_quick.shortcut().toString() == QKeySequence("Ctrl+S").toString()
