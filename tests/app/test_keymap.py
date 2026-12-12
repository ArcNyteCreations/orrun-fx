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
