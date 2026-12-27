# SPDX-License-Identifier: GPL-3.0-or-later
"""The Agent panel and the bridge that lets agents work on the open scene.

``orrunfx-mcp`` (Claude, Hermes, any MCP client) talks to the app through :class:`~orrunfx.mcp.live.LiveServer`.
Each call crosses to the UI thread here, is logged, and joins the same worker queue as the artist's own
commands: one engine, one undo history, and the viewport moves as the agent steps. The panel shows whether
the link is up, every call an agent made, lets the artist pause agents, and copies the setup for Claude and
Hermes.
"""

from __future__ import annotations

import time
from concurrent.futures import Future

from PySide6.QtCore import QObject, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..character.anim_tools import TOOL_READS
from ..character.hide_commands import HIDE_READS, PATTERN_FILES
from ..character.skin_commands import SKIN_READS
from ..core.camera_commands import CAMERA_COMMANDS
from ..core.commands import CommandError
from ..core.match_commands import MATCH_COMMANDS
from ..core.photo_commands import PHOTO_COMMANDS
from ..flesh.commands import FLESH_READS
from ..library.commands import LIBRARY_CHANGES, LIBRARY_COMMANDS
from ..mcp.live import CALL_TIMEOUT, LiveServer
from .theme import TOKENS

PAUSED = "the artist has paused agents in the Orrastra app (Agent panel); ask them to turn agents back on"

# commands that only read: they never stop playback or clear the cooked frames
READ_PREFIXES = ("get_", "describe_", "list_")
READS = {"graph_status", "profile_graph", "node_cache_info", "clear_node_cache", "save_scene", "export_cache", "export_scene", "start_recording", "add_marker", "remove_marker",
         "list_markers", "set_render_settings", "render_final", "set_node_layout", "step", "build", "reset", "capture_view", "scene_image", "contact_sheet",
         "compare_images", "graph_image", "dump_ui", "api_info", "search_api", "api_docs",
         # saved views and presets on disk: the simulation knows neither
         "save_view", "rename_view", "remove_view", "save_setting_preset", "delete_setting_preset", "save_face_expression", "delete_face_expression",
         # network layout (node networks N2): boxes, notes and dots never cook
         "copy_nodes", "move_network_items", "set_wire_dots", "set_network_box",
         "set_sticky_note", "delete_sticky_note",
         *(n for n in LIBRARY_COMMANDS if n not in LIBRARY_CHANGES),  # saving to the library leaves the scene alone
         *SKIN_READS, *TOOL_READS,  # the physics ghost, contacts and scores only look
         *CAMERA_COMMANDS,  # a camera never changes the simulation
         *(n for n in PHOTO_COMMANDS if n != "photo_paint"),  # nor does matching one; painting the land does
         *HIDE_READS, *PATTERN_FILES,  # a pattern is a file of its own; who wears it is drawn again (MainWindow.pattern_changed)
         *FLESH_READS, *MATCH_COMMANDS}  # matched points between body files never change the simulation


def changes_scene(name: str) -> bool:
    """Whether an agent's command edits the scene, so cooked frames are stale and playback stops."""
    return not (name.startswith(READ_PREFIXES) or name in READS)


class AgentLink(QObject):
    """Carries agent calls from the link's server thread to the UI thread and waits for their answer."""

    request = Signal(str, object, object)  # name, args, Future (to the window, on the UI thread)
    called = Signal(str, object, bool, str)  # name, args, ok, error (to the panel)
    _ui = Signal(object, object)  # a function to run on the UI thread, and the Future for its answer

    def __init__(self, parent=None):
        super().__init__(parent)
        self.enabled = True
        self.server: LiveServer | None = None
        self._ui.connect(self._run_ui)

    @Slot(object, object)
    def _run_ui(self, fn, fut: Future) -> None:
        try:
            fut.set_result(fn())
        except Exception as e:  # noqa: BLE001 - the agent gets the error, the UI carries on
            fut.set_exception(e)

    def on_ui(self, fn, timeout: float = 60.0):
        """Run fn on the UI thread and wait for its answer (for tools that look at widgets). Server thread only."""
        if not self.enabled:
            raise CommandError(PAUSED)
        fut: Future = Future()
        self._ui.emit(fn, fut)
        return fut.result(timeout=timeout)

    def dispatch(self, name: str, args: dict):
        """Run on the server thread: never call it from the UI thread (it waits for the UI)."""
        if not self.enabled:
            raise CommandError(PAUSED)
        fut: Future = Future()
        self.request.emit(name, args, fut)
        return fut.result(timeout=CALL_TIMEOUT)

    def start(self, port: int = 0, path=None, extra: dict | None = None) -> LiveServer:
        self.server = LiveServer(self.dispatch, port=port, path=path, extra=extra)
        self.server.on_call = lambda n, a, ok, err: self.called.emit(n, a, ok, err)
        return self.server.start()

    def stop(self) -> None:
        if self.server is not None:
            self.server.stop()
            self.server = None


class AgentPanel(QWidget):
    """Status of the live link, the agents' calls, a pause switch and setup snippets."""

    undoRequested = Signal()

    def __init__(self, link: AgentLink, parent=None):
        super().__init__(parent)
        self.link = link
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)
        self.status = QLabel()
        self.status.setObjectName("agentStatus")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.progress = QProgressBar()  # what the agent is running right now (a long step, a contact sheet)
        self.progress.setObjectName("cook")  # the thin cook bar style: the words go in a label above it
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.progress_text = QLabel()
        self.progress_text.setObjectName("agentProgress")
        self.progress_text.setWordWrap(True)
        self.progress_text.hide()
        lay.addWidget(self.progress_text)
        lay.addWidget(self.progress)
        self.allow = QCheckBox("Let agents work on this scene")
        self.allow.setChecked(True)
        self.allow.setToolTip("Off: agents' calls are refused with a note that you paused them. Your work is untouched.")
        self.allow.toggled.connect(self._set_enabled)
        lay.addWidget(self.allow)
        row = QHBoxLayout()
        self.copy_claude = QPushButton("Copy Claude setup")
        self.copy_claude.setToolTip("Copies the `claude mcp add orrastra -- ...` command for Claude Code. If you connected it "
                                    "when the app was called Orrun FX, run `claude mcp remove orrun-fx` too")
        self.copy_claude.clicked.connect(self.copy_claude_setup)
        self.copy_hermes = QPushButton("Copy Hermes setup")
        self.copy_hermes.setToolTip("Copies the mcp_servers block for Hermes' config.yaml")
        self.copy_hermes.clicked.connect(self.copy_hermes_setup)
        row.addWidget(self.copy_claude)
        row.addWidget(self.copy_hermes)
        lay.addLayout(row)
        self.calls = QListWidget()
        self.calls.setObjectName("agentCalls")
        self.calls.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.calls.setTextElideMode(Qt.ElideRight)
        self.calls.setMinimumHeight(150)  # several calls stay readable even in a short dock
        lay.addWidget(self.calls, 1)
        self.undo_btn = QPushButton("Undo last agent change")
        self.undo_btn.setEnabled(False)
        self.undo_btn.clicked.connect(self.undoRequested)
        lay.addWidget(self.undo_btn)
        link.called.connect(self.add_call)
        self._timer = QTimer(self)  # "last call 12 s ago" stays true
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        self.refresh()

    @Slot(bool)
    def _set_enabled(self, on: bool) -> None:
        self.link.enabled = on
        self.refresh()

    @Slot(str, object, bool, str)
    def add_call(self, name: str, args: dict, ok: bool, error: str) -> None:
        if name == "run_script":  # one entry per script (one undo step); its code is in the tooltip
            code = str((args or {}).get("code", ""))
            label = (args or {}).get("label") or (code.strip().splitlines() or [""])[0]
            short = f"script \"{label}\", {code.count(chr(10)) + 1} lines"
            text = f"{'✓' if ok else '✗'}  {short}" + ("" if ok else f"  {error}")
            tip = text + "\n\n" + code
        else:
            short = ", ".join(f"{k}={v}" for k, v in (args or {}).items())
            text = tip = f"{'✓' if ok else '✗'}  {name}({short})" + ("" if ok else f"  {error}")
        item = QListWidgetItem(text[:300])
        item.setToolTip(tip[:2000])
        item.setForeground(QColor(TOKENS["text"] if ok else TOKENS["state.error"]))
        self.calls.addItem(item)
        while self.calls.count() > 500:
            self.calls.takeItem(0)
        self.calls.scrollToBottom()
        self.refresh()

    @Slot(int, int, str)
    def set_progress(self, done: int, total: int, message: str) -> None:
        """The agent's running command: a bar while it runs, hidden when it ends (total 0)."""
        if total <= 0:
            self.progress.hide()
            self.progress_text.hide()
            return
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        self.progress_text.setText(f"Agent is running {message}  ({done} / {total})")
        self.progress.show()
        self.progress_text.show()

    def set_last_undo(self, label: str | None) -> None:
        """The newest undo step: the button undoes it only when an agent made it."""
        agent = bool(label) and label.startswith("Agent: ")
        self.undo_btn.setEnabled(agent)
        self.undo_btn.setToolTip(f"Undo {label}" if agent else "The last change was not an agent's")

    def refresh(self) -> None:
        s = self.link.server
        if s is None:
            text, colour = "Live link off: agents get a private scene of their own.", TOKENS["text.dim"]
        elif not self.link.enabled:
            text, colour = "Agents paused: their calls are refused until you turn them back on.", TOKENS["state.warning"]
        else:
            ago = "" if s.last_call is None else f" · last call {_ago(time.time() - s.last_call)}"
            text = f"● Live: agents share this scene · port {s.port} · {s.calls} calls{ago}"
            colour = TOKENS["state.cached"] if s.last_call and time.time() - s.last_call < 60 else TOKENS["active"]
        self.status.setText(text)
        self.status.setStyleSheet(f"color: {colour};")

    def copy_claude_setup(self) -> str:
        from ..agent.cli import claude_code_command

        text = claude_code_command()  # the installed app's orrunfx-mcp.exe, or the orrunfx-mcp script
        QGuiApplication.clipboard().setText(text)
        return text

    def copy_hermes_setup(self) -> str:
        from ..agent.cli import hermes_config

        text = hermes_config()
        QGuiApplication.clipboard().setText(text)
        return text


def _ago(seconds: float) -> str:
    if seconds < 60:
        return f"{int(seconds)} s ago"
    if seconds < 3600:
        return f"{int(seconds // 60)} min ago"
    return f"{int(seconds // 3600)} h ago"
