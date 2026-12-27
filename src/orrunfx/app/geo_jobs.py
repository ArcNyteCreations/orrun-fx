# SPDX-License-Identifier: GPL-3.0-or-later
"""Node geometry for the viewport, cooked off the UI thread (backlog B16).

Scrubbing, flag toggles and handle drags used to run ``Engine.node_status`` and ``Engine.geometry`` on the UI
thread. Both take the engine's geometry lock, which a cook on the command thread can hold for seconds, so the
window froze. ``GeoJobs`` runs that work on one background thread instead. Jobs have a kind ("flags",
"handle"): a newer job of a kind replaces one of the same kind still waiting, and a result is handed back
(on the UI thread) only if no newer job of its kind was submitted since, so the view always ends on the last
request and never flickers back to an older one.

``ORRUNFX_UI_GEO_SYNC=1`` runs every job inline (the app tests use it, so a test can look at the overlay right
after the call that made it; tests/app/test_geo_jobs.py covers the threaded path).
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable

from PySide6.QtCore import QObject

from .ui_results import UiResults


class GeoJobs:
    """One worker thread, latest job wins per kind."""

    def __init__(self, sync: bool | None = None, parent: QObject | None = None):
        self.sync = os.environ.get("ORRUNFX_UI_GEO_SYNC") == "1" if sync is None else sync
        self._gen: dict[str, int] = {}
        self._waiting: dict[str, tuple[int, Callable, Callable]] = {}
        self._cv = threading.Condition()
        self._busy = 0  # jobs submitted and not yet handed back
        self._closed = False
        self._thread: threading.Thread | None = None
        self._back = UiResults(parent, name="geo-jobs")  # results come back queued, dropped with the window

    def submit(self, kind: str, work: Callable[[], object], apply: Callable[[object], None]) -> None:
        """Run ``work()`` off the UI thread, then ``apply(result)`` on the UI thread unless a newer job of this
        kind came in meanwhile. An exception in ``work`` drops the job (the view keeps what it shows)."""
        if self._closed:
            return
        gen = self._gen.get(kind, 0) + 1
        self._gen[kind] = gen
        if self.sync:
            try:
                result = work()
            except Exception:  # noqa: BLE001 - no overlay this time, never an error
                return
            apply(result)
            return
        with self._cv:
            if kind not in self._waiting:
                self._busy += 1
            self._waiting[kind] = (gen, work, apply)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="orrunfx-geo", daemon=True)
                self._thread.start()
            self._cv.notify()

    def waiting(self, kind: str) -> bool:
        """Whether a newer job of ``kind`` waits: the one that runs is out of date."""
        with self._cv:
            return kind in self._waiting or self._closed

    def tell(self, fn: Callable, *args) -> None:
        """From inside a job: call ``fn(*args)`` on the UI thread, before the job is done."""
        self._back.post(fn, *args)

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._waiting and not self._closed:
                    self._cv.wait()
                if self._closed:
                    return
                kind = next(iter(self._waiting))
                job = self._waiting.pop(kind)
            self._one(kind, *job)

    def between(self, kind: str) -> bool:
        """Inside a job's work, between two of its steps: run the waiting job of ``kind``, if there is one."""
        with self._cv:
            if self._closed or kind not in self._waiting:
                return False
            job = self._waiting.pop(kind)
        self._one(kind, *job)
        return True

    def _one(self, kind: str, gen: int, work: Callable, apply: Callable) -> None:
        from ..core.progress import Stopped
        from ..paint.quick import Superseded

        try:
            result, ok = work(), True
        except (Exception, Superseded, Stopped):  # noqa: BLE001
            result, ok = None, False
        if not self._back.post(self._deliver, kind, gen, apply, result, ok):
            with self._cv:
                self._busy = max(0, self._busy - 1)

    def _deliver(self, kind, gen, apply, result, ok) -> None:
        with self._cv:
            self._busy = max(0, self._busy - 1)
            closed = self._closed
        if ok and not closed and self._gen.get(kind) == gen:
            apply(result)

    @property
    def idle(self) -> bool:
        with self._cv:
            return self._busy == 0

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._busy = max(0, self._busy - len(self._waiting))
            self._waiting.clear()
            self._cv.notify()
