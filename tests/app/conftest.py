# SPDX-License-Identifier: GPL-3.0-or-later
"""Free every window a test made. Closing a window only hides it; without this each MainWindow (and its GL
framebuffers) stayed alive, ~10 MB a test offscreen and ~120 MB under xcb, which is how one tests/app
process reached 12-13 GB. Windows that existed before the test (module fixtures) are left alone."""

from __future__ import annotations

import gc

import pytest


@pytest.fixture(autouse=True)
def _free_new_windows():
    try:
        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtWidgets import QApplication
    except ImportError:  # pragma: no cover - app tests skip without Qt anyway
        yield
        return
    app = QApplication.instance()
    before = {id(w) for w in app.topLevelWidgets()} if app else set()
    yield
    app = QApplication.instance()
    if app is None:
        return
    new = [w for w in app.topLevelWidgets() if id(w) not in before]
    for w in new:
        timer = getattr(w, "play_timer", None)
        if timer is not None:
            timer.stop()
        w.close()
        w.deleteLater()
    if new:
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
    del new
    gc.collect()
