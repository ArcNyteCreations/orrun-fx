# SPDX-License-Identifier: GPL-3.0-or-later
"""The window-stall log: when the window's thread is stuck (no events answered) for ``ORRUNFX_STALL_S`` seconds
(default 20; 0 turns it off), every thread's Python stack is appended to ``stall.log`` in the log folder, and the
app goes on. A freeze report then carries its cause (December 2026: Rendered froze the window for minutes on a
shared GPU and nothing said where).

How: a QTimer on the window's thread re-arms ``faulthandler.dump_traceback_later`` every second. Its watchdog is a
C thread that needs no Python lock, so it writes even while the window's thread holds the lock in native code
(SlangPy holds it while it waits on the GPU). When the window answers again, a line says when and for how long.
Only one such timer exists per process; this module owns it in the app."""

from __future__ import annotations

import faulthandler
import os
import time
from pathlib import Path

from PySide6.QtCore import QObject, QTimer

STALL_S = 20.0
BEAT_MS = 1000
LOG_NAME = "stall.log"


def stall_seconds() -> float:
    try:
        return float(os.environ.get("ORRUNFX_STALL_S", STALL_S))
    except ValueError:
        return STALL_S


class StallLog(QObject):
    """Arms the watchdog from the window's thread; ``stop()`` disarms it."""

    def __init__(self, folder: Path, stall_s: float, parent: QObject | None = None):
        super().__init__(parent)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / LOG_NAME
        self.stall_s = float(stall_s)
        self._f = open(self.path, "a", encoding="utf-8")  # noqa: SIM115 - faulthandler writes to it until stop()
        self._size = self._f.tell()
        self._last = time.time()
        self.stalls = 0  # stalls written since start (tests, dump_ui)
        self._timer = QTimer(self)
        self._timer.setInterval(BEAT_MS)
        self._timer.timeout.connect(self._beat)
        self._beat()
        self._timer.start()

    def _beat(self) -> None:
        now = time.time()
        try:
            size = os.fstat(self._f.fileno()).st_size
        except (OSError, ValueError):
            return
        # the watchdog wrote while this window was stuck. Every open app writes to the same file: one that answered
        # all along must not claim another's stall (2026-12-21: "answered again" under a window that never did)
        if size > self._size and now - self._last >= self.stall_s:
            self.stalls += 1
            self._f.write(f"--- the window answered again at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now))}"
                          f" after about {now - self._last:.0f} s without answering (pid {os.getpid()})\n\n")
            self._f.flush()
            size = os.fstat(self._f.fileno()).st_size
        self._size = size
        self._last = now
        faulthandler.dump_traceback_later(self.stall_s, repeat=False, file=self._f, exit=False)

    def stop(self) -> None:
        self._timer.stop()
        faulthandler.cancel_dump_traceback_later()
        try:
            self._f.close()
        except OSError:
            pass


def install(parent: QObject, folder: Path | None = None) -> StallLog | None:
    """Start the stall log for the app's window (None when ``ORRUNFX_STALL_S`` is 0)."""
    s = stall_seconds()
    if s <= 0:
        return None
    if folder is None:
        from .errors import log_dir

        folder = log_dir()
    try:
        return StallLog(folder, s, parent)
    except OSError as e:  # no log folder: the app runs without it
        import sys

        print(f"stall log not started: {e}", file=sys.stderr)
        return None
