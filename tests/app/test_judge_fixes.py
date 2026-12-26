# SPDX-License-Identifier: GPL-3.0-or-later
"""Fixes for what the AI judge panel found (December 2026): dark dialogs and popups, Ctrl+S and F3, keys
going to the editor under the mouse, no setup window on top of the start screen, no launch deadlock."""

from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QColor, QEnterEvent, QKeyEvent, QPalette
from PySide6.QtWidgets import QApplication

from orrunfx.app.theme import TOKENS, palette


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    from orrunfx.app.main_window import MainWindow

    w = MainWindow()
    w.show()
    app.processEvents()
    yield w
    w.close()


def _contrast(a: QColor, b: QColor) -> float:
    def lum(c):
        ch = [x / 255 for x in (c.red(), c.green(), c.blue())]
        ch = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in ch]
        return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]

    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_the_whole_app_wears_the_dark_palette(window, app):
    """Message boxes, combo popups and file dialogs were white with light text (about 1.1:1)."""
    p = app.palette()
    assert p.color(QPalette.Window) == QColor(TOKENS["bg.panel"])
    for bg, fg in ((QPalette.Window, QPalette.WindowText), (QPalette.Base, QPalette.Text),
                   (QPalette.Button, QPalette.ButtonText), (QPalette.ToolTipBase, QPalette.ToolTipText)):  # fmt: skip
        assert _contrast(p.color(bg), p.color(fg)) >= 4.5, (bg, fg)
    assert app.property("orrunfx_theme")
    assert palette().color(QPalette.Highlight) == QColor(TOKENS["accent.fill"])


def test_ctrl_s_asks_once_then_saves_in_place(window, tmp_path, monkeypatch):
    from orrunfx.app import main_window as M

    target = str(tmp_path / "shot.orrun")
    asked = []
    monkeypatch.setattr(M.QFileDialog, "getSaveFileName", lambda *a, **k: (asked.append(1), (target, ""))[1])
    sent = []
    monkeypatch.setattr(window, "send", lambda name, **kw: sent.append((name, kw)))
    window.act_save_quick.trigger()
    window.act_save_quick.trigger()
    assert asked == [1]  # the second Ctrl+S saves without a dialog
    assert sent == [("save_scene", {"path": target})] * 2
    assert window.scene_label.text() == "shot" and window.stage.saved_label.accessibleName() == "saving…"
    window.new_scene()
    assert window.scene_path is None


def test_f3_opens_search_like_blender(window):
    f3 = [a for a in window.actions() if any(s.toString() == "F3" for s in a.shortcuts())]
    assert f3
    f3[0].trigger()
    assert window.palette.isVisible()
    window.palette.hide()


def test_hovering_an_editor_gives_it_the_keys(window, app):
    """Tab, F and Home did nothing in the node editor until it was clicked, and Home reset the sim."""
    nv = window.node_view
    window.set_workspace("FX")
    app.processEvents()
    window.activateWindow()
    app.sendEvent(nv, QEnterEvent(QPointF(5, 5), QPointF(5, 5), QPointF(5, 5)))
    if window.isActiveWindow():  # offscreen platforms may not activate windows
        assert nv.hasFocus()
    override = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_Home, Qt.NoModifier)
    app.sendEvent(nv, override)
    assert override.isAccepted()  # Home goes to the editor, not to Reset Simulation
    ctrl = QKeyEvent(QEvent.ShortcutOverride, Qt.Key_S, Qt.ControlModifier)
    ctrl.ignore()
    app.sendEvent(nv, ctrl)
    assert not ctrl.isAccepted()  # Ctrl+S still reaches the window


def test_no_setup_window_on_top_of_the_start_screen():
    src = (Path(__file__).resolve().parents[2] / "src/orrunfx/app/__main__.py").read_text()
    assert "elif start is None:\n        offer_first_run(w)" in src


def test_usd_is_loaded_on_the_main_thread_before_the_worker():
    from orrunfx.app import __main__ as entry

    entry.preload_native_libraries()  # never raises, with or without USD
    src = Path(entry.__file__).read_text()
    assert src.index("preload_native_libraries()\n") < src.index("w = MainWindow(settings=qs")
