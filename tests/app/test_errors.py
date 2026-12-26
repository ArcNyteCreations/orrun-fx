# SPDX-License-Identifier: GPL-3.0-or-later
"""Uncaught errors show a toast and reach the log instead of failing silently."""

import threading

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMainWindow

from orrunfx.app import errors


@pytest.fixture
def setup(tmp_path):
    app = QApplication.instance() or QApplication([])
    win = QMainWindow()
    win.resize(900, 600)
    win.show()
    rep = errors.ErrorReporter(win, tmp_path)
    yield app, win, rep, tmp_path
    rep.uninstall()
    win.close()


def pump(app, n=20):
    for _ in range(n):
        app.processEvents()


def save_scene_quick():
    raise PermissionError("the scene folder is read-only")


def test_error_in_a_slot_shows_a_toast_and_is_logged(setup):
    app, win, rep, folder = setup
    QTimer.singleShot(0, save_scene_quick)  # a slot that raises, as a button click would
    pump(app)
    assert rep.shown and rep.shown[-1] == ("Save Scene Quick failed", "PermissionError: the scene folder is read-only")
    t = rep.toast
    assert t.isVisible() and t.parentWidget() is win and t.isWindow() is False  # inside the window, not a modal
    assert "Traceback" in t.details and "save_scene_quick" in t.details
    log = (folder / errors.LOG_NAME).read_text(encoding="utf-8")
    assert "PermissionError" in log and "save_scene_quick" in log
    assert win.isVisible()  # the app keeps going
    t.copy()
    assert "read-only" in QApplication.clipboard().text()
    t.show_details()
    pump(app)
    assert t._dialog is not None and not t._dialog.isModal()
    t._dialog.close()


def test_repeats_are_counted_not_stacked(setup):
    app, _, rep, _ = setup
    for _ in range(3):
        QTimer.singleShot(0, save_scene_quick)
    pump(app)
    assert rep.toast.count.text() == "×3"


def test_errors_in_threads_reach_the_main_thread(setup):
    app, _, rep, folder = setup

    def cook_frames():
        raise RuntimeError("solver blew up")

    th = threading.Thread(target=cook_frames, name="cook")
    th.start()
    th.join()
    pump(app)
    assert rep.shown[-1] == ("Cook Frames failed (in cook)", "RuntimeError: solver blew up")
    assert "solver blew up" in (folder / errors.LOG_NAME).read_text(encoding="utf-8")


def test_summary_names_the_innermost_frame_outside_python():
    try:
        save_scene_quick()
    except PermissionError as e:
        title, reason = errors.summary(type(e), e, e.__traceback__)
    assert title == "Save Scene Quick failed" and reason.startswith("PermissionError")


def test_uninstall_restores_previous_hooks(tmp_path):
    import sys

    before = (sys.excepthook, threading.excepthook)
    rep = errors.ErrorReporter(None, tmp_path)
    assert sys.excepthook == rep.excepthook
    rep.uninstall()
    assert (sys.excepthook, threading.excepthook) == before


def test_the_app_installs_it():
    from pathlib import Path

    src = (Path(errors.__file__).parent / "__main__.py").read_text(encoding="utf-8")
    assert "errors.install(w" in src  # with the log folder from Preferences > File Paths


def test_a_native_crash_is_in_the_log_at_the_next_start(tmp_path):
    """A crash in a driver or in Qt ended the app without a word (a bot, 2026-12-25): now the next start's log says where."""
    import subprocess
    import sys

    code = ("import ctypes, sys; from pathlib import Path; from orrunfx.app import errors\n"
            "errors.ErrorReporter(None, Path(sys.argv[1]))\n"
            "if sys.argv[2] == 'crash':\n    ctypes.string_at(0)")
    for how in ("crash", "clean"):
        subprocess.run([sys.executable, "-c", code, str(tmp_path), how], capture_output=True, timeout=120)
    log = (tmp_path / errors.LOG_NAME).read_text(encoding="utf-8")
    assert "crashed last time" in log and "string_at" in log
