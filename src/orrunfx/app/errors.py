# SPDX-License-Identifier: GPL-3.0-or-later
"""App-wide error reporting: no more silent failures.

Without this, an exception in a Qt slot only printed to stderr: the artist saw nothing and the click
simply did nothing. ``install(window)`` (called by the app at start) routes every uncaught error to
the same place:

* ``sys.excepthook``: errors in slots, timers and event handlers on the main thread;
* ``threading.excepthook``: errors in worker and helper threads;
* Qt's message handler: Qt's own warnings go to the log, critical ones are shown too.

Each error is written, with its traceback, to a rotating log (``orrunfx.log``, 1 MB x 5) in the app's log
folder, and shown as a small non-modal toast at the bottom right of the window ("Save Scene Quick failed:
PermissionError: ...") with Details and Copy. Nothing quits and nothing blocks: undo history is untouched, so
Ctrl+Z still works. A crash in native code (a graphics driver, Qt) ends the app with no chance to say anything: the
interpreter then writes where every thread was to ``crash.log`` beside the log, and the next start moves that into the log.
Errors from other threads are passed to the main thread before any widget is touched.
"""

from __future__ import annotations

import faulthandler
import logging
import logging.handlers
import os
import sys
import threading
import traceback
from pathlib import Path

from PySide6.QtCore import (
    QObject,
    Qt,
    QTimer,
    QtMsgType,
    Signal,
    qInstallMessageHandler,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..folders import app_dir
from .theme import TOKENS
from .stage import dialogs as DLG

LOG_NAME = "orrunfx.log"
TOAST_MS = 12000


def log_dir() -> Path:
    """Where the log goes: ORRUNFX_LOG_DIR, else %LOCALAPPDATA%\\Orrastra\\logs on Windows, else
    $XDG_STATE_HOME (or ~/.local/state)/orrastra/logs."""
    if os.environ.get("ORRUNFX_LOG_DIR"):
        return Path(os.environ["ORRUNFX_LOG_DIR"])
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return app_dir(os.environ["LOCALAPPDATA"]) / "logs"
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return app_dir(base) / "logs"


def summary(exc_type, exc, tb) -> tuple[str, str]:
    """("Save Scene Quick failed", "PermissionError: ...") from an exception: where it happened (the innermost
    frame in orrunfx, else outside Python's own libraries, as words) and what went wrong."""
    import sysconfig

    lib = tuple(str(Path(p)) for p in {sysconfig.get_paths()["stdlib"], sysconfig.get_paths()["purelib"],
                                         sysconfig.get_paths()["platlib"]})
    frames = traceback.extract_tb(tb)
    ours = [f for f in frames if "/orrunfx/" in f.filename.replace("\\", "/")]
    if not ours:  # not from the app's code (a plug-in, a script): the innermost frame outside Python itself
        ours = [f for f in frames if not str(Path(f.filename)).startswith(lib)]
    where = ours[-1].name if ours else ""
    what = f"{exc_type.__name__}: {exc}" if str(exc) else exc_type.__name__
    if where in ("", "<module>", "<lambda>"):
        return "Something failed", what
    return f"{where.strip('_').replace('_', ' ').title()} failed", what


class _Bridge(QObject):
    """Carries reports from any thread to the main thread."""

    report = Signal(str, str, str)  # title, reason, details


class Toast(QFrame):
    """A non-modal error card at the bottom right of the window, with Details, Copy and close."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("errorToast")
        self.setStyleSheet(
            f"QFrame#errorToast {{ background: {TOKENS['bg.raised']}; border: 1px solid {TOKENS['state.error']};"
            f" border-radius: 6px; }} QLabel#errorTitle {{ color: {TOKENS['state.error']}; font-weight: 600; }}"
            f" QLabel#errorReason {{ color: {TOKENS['text']}; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 8, 8)
        lay.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.title = QLabel()
        self.title.setObjectName("errorTitle")
        top.addWidget(self.title, 1)
        self.count = QLabel()
        self.count.setObjectName("errorReason")
        top.addWidget(self.count)
        close = QToolButton()
        close.setText("×")
        close.setToolTip("Dismiss")
        close.clicked.connect(self.hide)
        top.addWidget(close)
        lay.addLayout(top)
        self.reason = QLabel()
        self.reason.setObjectName("errorReason")
        self.reason.setWordWrap(True)
        self.reason.setMaximumWidth(420)
        lay.addWidget(self.reason)
        row = QHBoxLayout()
        row.setSpacing(4)
        row.addStretch(1)
        self.details_btn = QToolButton()
        self.details_btn.setText("Details…")
        self.details_btn.clicked.connect(self.show_details)
        self.copy_btn = QToolButton()
        self.copy_btn.setText("Copy")
        self.copy_btn.setToolTip("Copy the error and its traceback, for a bug report")
        self.copy_btn.clicked.connect(self.copy)
        row.addWidget(self.details_btn)
        row.addWidget(self.copy_btn)
        lay.addLayout(row)
        self.details = ""
        self.repeats = 0
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._maybe_hide)
        self._dialog = None
        self.hide()

    def show_error(self, title: str, reason: str, details: str) -> None:
        same = self.isVisible() and title == self.title.text() and reason == self.reason.text()
        self.repeats = self.repeats + 1 if same else 1
        self.title.setText(title)
        self.reason.setText(reason)
        self.count.setText(f"×{self.repeats}" if self.repeats > 1 else "")
        self.details = details
        self.adjustSize()
        self.place()
        self.show()
        self.raise_()
        self._timer.start(TOAST_MS)

    def place(self) -> None:
        par = self.parentWidget()
        if par is not None:
            self.move(max(8, par.width() - self.width() - 16), max(8, par.height() - self.height() - 40))

    def _maybe_hide(self) -> None:
        if self.underMouse():  # reading it: wait
            self._timer.start(2000)
        else:
            self.hide()

    def copy(self) -> None:
        QApplication.clipboard().setText(f"{self.title.text()}: {self.reason.text()}\n\n{self.details}")

    def show_details(self) -> None:
        d = DLG.StageDialog(self.window(), "info")
        d.setWindowTitle(self.title.text())
        d.setModal(False)
        lay = QVBoxLayout(d)
        text = QPlainTextEdit(f"{self.reason.text()}\n\n{self.details}\nLog: {log_dir() / LOG_NAME}")
        text.setReadOnly(True)
        text.setMinimumSize(640, 320)
        lay.addWidget(text)
        box = QDialogButtonBox(QDialogButtonBox.Close)
        copy = box.addButton("Copy", QDialogButtonBox.ActionRole)
        copy.clicked.connect(self.copy)
        box.rejected.connect(d.close)
        lay.addWidget(box)
        d.setAttribute(Qt.WA_DeleteOnClose)
        d.show()
        self._dialog = d


class ErrorReporter:
    """Installs the hooks; ``uninstall()`` puts the previous ones back (tests)."""

    def __init__(self, window: QWidget | None, folder: Path | None = None):
        self.window = window
        self.folder = Path(folder) if folder is not None else log_dir()
        self.log = logging.getLogger("orrunfx.errors")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        self.handler = None
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            self.handler = logging.handlers.RotatingFileHandler(self.folder / LOG_NAME, maxBytes=1_000_000,
                                                                backupCount=5, encoding="utf-8")
            self.handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            self.log.addHandler(self.handler)
            self.bake_log = logging.getLogger("orrunfx.bake")  # core/commands.py: how each bake began and ended
            self.bake_log.setLevel(logging.INFO)
            self.bake_log.addHandler(self.handler)
        except OSError as e:  # a read-only home: still show toasts
            print(f"error log not opened: {e}", file=sys.stderr)
        self.crash_file = self._watch_for_crashes(self.folder) if self.handler is not None else None
        self.toast = Toast(window) if window is not None else None
        self.bridge = _Bridge()
        self.bridge.report.connect(self._show, Qt.QueuedConnection)
        self.shown: list[tuple[str, str]] = []
        self._busy = False
        self._prev = (sys.excepthook, threading.excepthook)
        sys.excepthook = self.excepthook
        threading.excepthook = self.thread_hook
        self._prev_qt = qInstallMessageHandler(self.qt_message)

    def uninstall(self) -> None:
        sys.excepthook, threading.excepthook = self._prev
        qInstallMessageHandler(self._prev_qt)
        if self.handler is not None:
            self.log.removeHandler(self.handler)
            self.bake_log.removeHandler(self.handler)
            self.handler.close()
        if self.crash_file is not None:
            faulthandler.disable()
            self.crash_file.close()
            Path(self.crash_file.name).unlink(missing_ok=True)
        if self.toast is not None:
            self.toast.hide()

    def _watch_for_crashes(self, folder: Path):
        """Keep ``crash-<pid>.log`` open for the interpreter to write to when native code crashes, and put what earlier runs
        left there into the log. Returns the file, or None."""
        from .recovery import pid_alive

        try:
            for old in folder.glob("crash-*.log"):
                pid = old.stem.removeprefix("crash-")
                if pid.isdigit() and int(pid) != os.getpid() and pid_alive(int(pid)):
                    continue  # another window's
                if text := old.read_text(encoding="utf-8", errors="replace").strip():
                    self.log.error("The app crashed last time (process %s):\n%s", pid, text)
                old.unlink()
            if faulthandler.is_enabled():  # someone's already (a test run): theirs stays
                return None
            f = open(folder / f"crash-{os.getpid()}.log", "w", encoding="utf-8")  # noqa: SIM115 - faulthandler keeps it
            faulthandler.enable(file=f, all_threads=True)
            return f
        except (OSError, ValueError) as e:
            self.log.warning("crash reports are off: %s", e)
            return None

    # -- hooks ---------------------------------------------------------------------------------
    def excepthook(self, exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            self._prev[0](exc_type, exc, tb)
            return
        self.report(exc_type, exc, tb)

    def thread_hook(self, args) -> None:
        if args.exc_type is SystemExit:
            return
        self.report(args.exc_type, args.exc_value, args.exc_traceback,
                    thread=args.thread.name if args.thread else "a thread")

    def qt_message(self, kind, context, message) -> None:
        level = {QtMsgType.QtDebugMsg: logging.DEBUG, QtMsgType.QtInfoMsg: logging.INFO,
                 QtMsgType.QtWarningMsg: logging.WARNING}.get(kind, logging.ERROR)
        if level >= logging.WARNING:
            self.log.log(level, "Qt: %s", message)
        if level >= logging.ERROR:
            self.bridge.report.emit("Qt reported an error", message, "")

    def report(self, exc_type, exc, tb, thread: str | None = None) -> None:
        if self._busy:  # an error while reporting an error: print it and stop
            traceback.print_exception(exc_type, exc, tb)
            return
        self._busy = True
        try:
            details = "".join(traceback.format_exception(exc_type, exc, tb))
            title, reason = summary(exc_type, exc, tb)
            if thread:
                title += f" (in {thread})"
            self.log.error("%s: %s\n%s", title, reason, details)
            print(details, file=sys.stderr, end="")
            self.bridge.report.emit(title, reason, details)
        finally:
            self._busy = False

    def _show(self, title: str, reason: str, details: str) -> None:
        self.shown.append((title, reason))
        if self.toast is not None:
            self.toast.show_error(title, reason, details)


_installed: ErrorReporter | None = None


def install(window: QWidget | None = None, folder: Path | None = None) -> ErrorReporter:
    """Install the hooks once per process (a second call moves the toast to the new window)."""
    global _installed
    if _installed is not None:
        _installed.uninstall()
    _installed = ErrorReporter(window, folder)
    return _installed
