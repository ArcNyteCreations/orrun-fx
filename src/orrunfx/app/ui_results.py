# SPDX-License-Identifier: GPL-3.0-or-later
"""The one way a worker thread's result reaches the window (issue 388 and its pattern).

A result from a background thread must run its UI code on the GUI thread, only while the window that asked
for it is alive, and only if nothing newer of the same kind was asked for since. Hand-rolled bridges got
this wrong once already: ``RigControls`` is not a QObject, so Qt could not tie the live flesh's callback to
the window's lifetime, and a pose that finished during teardown ran on a closed window (an access
violation on Windows that took the app and the user's work with it).

``UiResults`` is a QObject made on the GUI thread and parented to the window (or a widget of it):

* ``post(fn, *args, kind=, job=)`` may be called from any thread. ``fn(*args)`` then runs on the GUI
  thread through a queued signal, never inline, even when posted from the GUI thread.
* ``job(kind)`` starts a new job of ``kind`` and returns its id; a result posted with an older id is
  dropped on arrival (newest wins, like ``GeoJobs``).
* ``close()`` (or the parent going away) drops everything still queued and refuses new posts; ``post``
  returns False then, so a worker can stop early.

Rule for new code (tests/app/test_ui_results.py checks it): a module of ``orrunfx.app`` that starts a
thread or a pool delivers its results through ``UiResults``, unless the UI thread polls the result itself
(a Future or a thread it checks from a QTimer or paint), noted in that test's allow-list with the reason.
``ORRUNFX_CHECK_THREADS=1`` (the app tests set it) makes a delivery off the GUI thread raise.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable

from PySide6.QtCore import QCoreApplication, QObject, Qt, QThread, Signal, Slot


def on_gui_thread() -> bool:
    app = QCoreApplication.instance()
    return app is not None and QThread.currentThread() is app.thread()


class UiResults(QObject):
    """Queued, job-guarded delivery of worker results to the GUI thread (see the module docstring)."""

    _posted = Signal(object)

    def __init__(self, parent: QObject | None = None, name: str = ""):
        super().__init__(parent)
        if QCoreApplication.instance() is not None and not on_gui_thread():
            raise RuntimeError("UiResults must be made on the GUI thread (it delivers to the thread it lives on)")
        self.setObjectName(name or "ui-results")
        self._lock = threading.Lock()
        self._latest: dict[str, int] = {}
        self._closed = False
        self.delivered = 0  # results handed to the UI (tests and dump_ui read it)
        self.dropped = 0  # results that arrived superseded or after close
        self._check = os.environ.get("ORRUNFX_CHECK_THREADS") == "1"
        self._posted.connect(self._deliver, Qt.ConnectionType.QueuedConnection)

    # ------------------------------------------------------------------ jobs
    def job(self, kind: str = "") -> int:
        """A new job of ``kind``: results of older jobs of this kind are dropped from now on."""
        with self._lock:
            n = self._latest.get(kind, 0) + 1
            self._latest[kind] = n
            return n

    def current(self, kind: str, job: int) -> bool:
        with self._lock:
            return not self._closed and self._latest.get(kind, 0) == job

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    # ------------------------------------------------------------------ delivery
    def post(self, fn: Callable[..., object], *args, kind: str = "", job: int | None = None) -> bool:
        """Run ``fn(*args)`` on the GUI thread later; from any thread. ``job`` (from ``job(kind)``) makes
        the call depend on no newer job of ``kind`` being started first. False when closed (nothing queued)."""
        with self._lock:  # close() takes this lock too, so nothing is queued after close() returns
            if self._closed:
                return False
            try:
                self._posted.emit((kind, job, fn, args))
            except RuntimeError:  # the C++ object is gone (window deleted under a worker)
                self._closed = True
                return False
        return True

    @Slot(object)
    def _deliver(self, item) -> None:
        kind, job, fn, args = item
        if self._check and not on_gui_thread():
            raise RuntimeError(f"UiResults delivered {getattr(fn, '__qualname__', fn)} off the GUI thread")
        with self._lock:
            ok = not self._closed and (job is None or self._latest.get(kind, 0) == job)
        if not ok:
            self.dropped += 1
            return
        self.delivered += 1
        fn(*args)

    def close(self) -> None:
        """Drop what is queued and refuse new posts (the owner is closing)."""
        with self._lock:
            self._closed = True
