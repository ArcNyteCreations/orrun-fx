# SPDX-License-Identifier: GPL-3.0-or-later
"""The Stage frame laid over the shot: rail, title pill, selection chip and status cluster.

The frame only shows and asks; MainWindow owns what happens (StageChrome takes callbacks). Slots never change
job and never move when the selection changes: each part is placed from the viewport's size alone.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..theme import TOKENS
from .components import Chip, GlassFrame, StageButton, state_mark, ui_font


@dataclass(frozen=True)
class Verb:
    name: str
    workspace: (
        str | None
    )  # the workspace it opens today; None = not built yet (the rail says so, honestly)
    tip: str


# The ten verbs in their fixed order (design system, "Layout frame"). A verb whose tools are not built yet
# stays on the rail, disabled, with a one-line reason: the lit verb is always true.
VERBS: tuple[Verb, ...] = (
    Verb("Model", "Layout", "Build the scene: objects, nodes and the timeline"),
    Verb("Sculpt", None, "Sculpt tools are not built yet"),
    Verb("Dress", "Cloth", "Patterns, sewing and cloth on the body"),
    Verb("Groom", None, "Groom tools are not built yet"),
    Verb("Rig", None, "Rig tools are not built yet"),
    Verb("Animate", None, "Animation tools are not built yet"),
    Verb("Simulate", "FX", "Solvers, the node network and the spreadsheet"),
    Verb("Paint", None, "Paint is not built yet"),
    Verb("Light", None, "Light tools are not built yet"),
    Verb("Render", "Review", "Watch the shot in the film look"),
)

# Docked drawers: name -> (side, what it holds). Their keys are rows in keymap.py.
DRAWERS = {
    "Find": ("left", "Every object in the scene, with filters"),
    "Lens": ("right", "The selected thing's settings"),
    "Timeline": ("bottom", "Frames, keys and playback"),
    "Graph": ("bottom", "The node network"),
}

MARGIN = 8  # px between a frame part and the window edge (4 px grid)


class StageChrome(QObject):
    """The frame parts, as children of the viewport, placed on every resize."""

    def __init__(
        self,
        host: QWidget,
        on_verb: Callable[[str], None],
        on_drawer: Callable[[str], None],
        on_select_chip: Callable[[], None],
        on_search: Callable[[], None],
        menu=None,
    ):
        super().__init__(host)
        self.host = host
        self.on_verb = on_verb
        self.on_drawer = on_drawer
        self.on_place: Callable[[], None] | None = (
            None  # called after the parts move (others dodge them)
        )
        # rail: ten verbs, fixed order, words not bare icons
        self.rail = GlassFrame("chrome", host)
        self.rail.setObjectName("stageRail")
        rl = QVBoxLayout(self.rail)
        rl.setContentsMargins(
            TOKENS["space.1"], TOKENS["space.3"], TOKENS["space.1"], TOKENS["space.3"]
        )
        rl.setSpacing(TOKENS["space.1"])
        self.verb_buttons: dict[str, StageButton] = {}
        for v in VERBS:  # verb keys (1-0) arrive with the keymap layers (S4); no digit until the key works
            b = StageButton(v.name, v.tip, checkable=True)
            b.setEnabled(v.workspace is not None)
            b.clicked.connect(lambda _=False, n=v.name: self._verb(n))
            rl.addWidget(b)
            self.verb_buttons[v.name] = b
        # title pill: menus, scene name, saved state, cache, search and the drawers
        self.pill = GlassFrame("chrome", host)
        self.pill.setObjectName("stagePill")
        pl = QHBoxLayout(self.pill)
        pl.setContentsMargins(TOKENS["space.2"], 0, TOKENS["space.2"], 0)
        pl.setSpacing(TOKENS["space.2"])
        self.menu_btn = StageButton("☰", "Menus")
        if menu is not None:
            self.menu_btn.setMenu(menu)
            self.menu_btn.setPopupMode(StageButton.InstantPopup)
        pl.addWidget(self.menu_btn)
        self.scene_label = QLabel("")
        self.scene_label.setObjectName("stageScene")
        self.scene_label.setFont(ui_font("size.md", bold=True))
        pl.addWidget(self.scene_label)
        self.saved_label = QLabel("")
        self.saved_label.setObjectName("stageSaved")
        self.saved_label.setFont(ui_font("size.xs"))
        pl.addWidget(self.saved_label)
        self.cache_label = QLabel("")
        self.cache_label.setObjectName("stageCache")
        self.cache_label.setFont(ui_font("size.xs", mono=True))
        pl.addWidget(self.cache_label)
        self.search_btn = StageButton("Search", "Search objects and commands  (Ctrl+K)")
        self.search_btn.hint = "Ctrl K"
        self.search_btn.clicked.connect(on_search)
        pl.addWidget(self.search_btn)
        self.drawer_buttons: dict[str, StageButton] = {}
        for name, (_side, tip) in DRAWERS.items():
            b = StageButton(name, tip, checkable=True)
            b.clicked.connect(lambda _=False, n=name: self.on_drawer(n))
            pl.addWidget(b)
            self.drawer_buttons[name] = b
        # selection chip: bottom centre, what is selected and that clicking opens it
        self.chip = Chip("Nothing selected", None, host)
        self.chip.setObjectName("stageSelection")
        self.chip.setToolTip("The selection. Click to open it in the Lens")
        self.chip.clicked.connect(on_select_chip)
        # status cluster: bottom right, cook state and the frame (numbers in mono)
        self.status = GlassFrame("chrome", host)
        self.status.setObjectName("stageStatus")
        sl = QHBoxLayout(self.status)
        sl.setContentsMargins(TOKENS["space.3"], 0, TOKENS["space.3"], 0)
        sl.setSpacing(TOKENS["space.3"])
        self.cook_label = QLabel("")
        self.cook_label.setObjectName("stageCook")
        self.cook_label.setFont(ui_font("size.xs"))
        sl.addWidget(self.cook_label)
        self.frame_btn = StageButton(
            "", "The current frame. Click to open the Timeline"
        )
        self.frame_btn.setObjectName("stageFrame")
        self.frame_btn.clicked.connect(lambda: self.on_drawer("Timeline"))
        sl.addWidget(self.frame_btn)
        self.parts = (self.rail, self.pill, self.chip, self.status)
        for w in self.parts:
            w.setFocusPolicy(Qt.NoFocus)
        self.set_scene("Untitled", saved=True)
        self.set_status("cooked", "Ready", 0, 0)
        host.installEventFilter(self)
        self.place()

    # -- what the frame shows ------------------------------------------------------------------------
    def _verb(self, name: str) -> None:
        self.on_verb(name)

    def set_verb(self, name: str | None) -> None:
        """Light one verb (the one the open tools belong to), or none."""
        for n, b in self.verb_buttons.items():
            b.setChecked(n == name)

    def set_drawers(self, open_: set[str]) -> None:
        for n, b in self.drawer_buttons.items():
            b.setChecked(n in open_)

    def set_scene(self, name: str, saved: bool, cached: int | None = None) -> None:
        self.scene_label.setText(name)
        c, glyph = state_mark("cooked" if saved else "stale")
        word = "saved" if saved else "not saved"
        self.saved_label.setText(f"<span style='color:{c}'>{glyph}</span> {word}")
        self.saved_label.setToolTip(
            "Ctrl+S saves" if not saved else "Everything is saved"
        )
        self.cache_label.setText("" if cached is None else f"cached to {cached}")
        self.cache_label.setVisible(cached is not None)
        self._fit(self.pill)

    def set_selection(self, name: str | None) -> None:
        self.chip.set(name or "Nothing selected", None)
        self._fit(self.chip)

    def set_status(self, state: str, word: str, frame: int, end: int) -> None:
        c, glyph = state_mark(state)
        self.cook_label.setText(f"<span style='color:{c}'>{glyph}</span> {word}")
        self.frame_btn.setText(f"{frame} / {end}")
        self._fit(self.status)

    # -- placement -----------------------------------------------------------------------------------
    def _fit(self, w: QWidget) -> None:
        w.adjustSize()
        self.place()

    def place(self) -> None:
        W, H = self.host.width(), self.host.height()
        row = TOKENS["size.row"]
        self.rail.adjustSize()
        self.rail.move(MARGIN, max(MARGIN, (H - self.rail.height()) // 2))
        self.pill.resize(self.pill.sizeHint().width(), row + TOKENS["space.2"])
        self.pill.move(max(MARGIN, (W - self.pill.width()) // 2), MARGIN)
        self.chip.resize(self.chip.sizeHint())
        self.chip.move((W - self.chip.width()) // 2, H - MARGIN - self.chip.height())
        self.status.resize(self.status.sizeHint().width(), row + TOKENS["space.2"])
        self.status.move(
            W - MARGIN - self.status.width(), H - MARGIN - self.status.height()
        )
        for w in self.parts:
            w.raise_()
        if self.on_place is not None:
            self.on_place()

    def show(self, on: bool = True) -> None:
        for w in self.parts:
            w.setVisible(on)
        if on:
            self.place()

    def eventFilter(self, obj, event) -> bool:
        if obj is self.host and event.type() == QEvent.Resize:
            self.place()
        return False
